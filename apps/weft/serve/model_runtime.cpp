#include "serve/model_runtime.hpp"

#include "serve/context_window.hpp"
#include "serve/load_plan.hpp"
#include "serve/session_factory.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <utility>

#include "udf/backends/compute_backend.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/backends/vision_runtime.hpp"
#include "udf/core/gguf.hpp"
#include "udf/core/vision.hpp"
#include "udf/core/chat_template.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/kv_tier_manager.hpp"
#include "udf/core/model_advisor.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/vram_arena.hpp"
#include "udf/pal/http_server.hpp"
#include "udf/pal/sys_probe.hpp"
#include "udf/pal/mapped_file.hpp"
#include "weft_commands.hpp"

namespace weft {

namespace {

void populate_gpu_health(const udf::backends::IExecutionSession* session,
                         const udf::core::AdvisorHardware& hw,
                         HealthSnapshot& h) {
    if (session) {
        h.multi_gpu = session->multi_gpu_telemetry();
    }
    const auto live = udf::backends::probe_live_hardware();
    if (!live.gpu_devices.empty()) {
        h.gpu_devices = live.gpu_devices;
    } else if (!hw.gpus.empty()) {
        h.gpu_devices = hw.gpus;
    }
    if (live.available && live.eligible_gpu_count > 1U) {
        h.device_name = live.device_name;
        if (live.est_bandwidth_gbps > 0.0) {
            h.device_bw_gbps = live.est_bandwidth_gbps;
        }
    }
}

std::string lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

bool is_qwen25_vl_arch(const std::string& arch) {
    return arch == "qwen2vl" || arch == "qwen2.5vl" || arch == "qwen2_5vl" ||
           arch.find("qwen2vl") != std::string::npos;
}

// Finds a companion vision projector next to a GGUF model file. Prefers an F16
// mmproj when several are present.
std::string find_companion_mmproj(const std::filesystem::path& model_file) {
    std::error_code ec;
    const std::filesystem::path dir = model_file.parent_path();
    std::vector<std::filesystem::path> candidates;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() != ".gguf") continue;
        const std::string name = lower_ascii(entry.path().filename().string());
        if (name.find("mmproj") == std::string::npos) continue;
        candidates.push_back(entry.path());
    }
    if (candidates.empty()) return {};
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) {
                  const std::string an = lower_ascii(a.filename().string());
                  const std::string bn = lower_ascii(b.filename().string());
                  auto rank = [](const std::string& s) {
                      if (s.find("f16") != std::string::npos) return 0;
                      if (s.find("bf16") != std::string::npos) return 1;
                      return 2;
                  };
                  const int ra = rank(an), rb = rank(bn);
                  return ra != rb ? ra < rb : an < bn;
              });
    return candidates.front().string();
}

std::uint64_t fnv1a64_bytes(const void* data, std::size_t len) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

}  // namespace

LoadedModelRuntime::LoadedModelRuntime()
    : payload_pool_(static_cast<std::size_t>(256)) {}

LoadedModelRuntime::~LoadedModelRuntime() {
    stop_engine_.store(true, std::memory_order_release);
    wake_cv_.notify_all();
    if (engine_thread_.joinable()) {
        engine_thread_.join();
    }
    if (vision_runtime_) {
        vision_runtime_->release();
        vision_runtime_.reset();
    }
    vision_model_.reset();
    mmproj_region_.reset();
    // Release the execution session and its device buffers synchronously before the
    // destructor returns so a following model load sees the freed VRAM immediately.
    scheduler_.reset();
    engine_.reset();
    if (session_) {
        (void)session_->synchronize();
        session_.reset();
    }
    draft_.reset();
    gguf_set_.clear();
    tokenizer_.reset();
}

std::uint32_t LoadedModelRuntime::vision_out_hidden() const noexcept {
    return vision_model_ ? vision_model_->cfg.out_hidden_size : 0U;
}

std::uint32_t LoadedModelRuntime::vision_spatial_merge() const noexcept {
    return vision_model_ ? vision_model_->cfg.spatial_merge_size : 2U;
}

udf::core::Status LoadedModelRuntime::encode_image_data_url(const std::string& data_url,
                                                            std::vector<float>& features,
                                                            udf::core::ImageGrid& grid,
                                                            std::uint64_t& hash,
                                                            double& encode_ms) {
    if (!has_vision()) {
        return udf::core::Status::InvalidArgument("Loaded model has no vision encoder");
    }
    std::lock_guard<std::mutex> lk(vision_mu_);
    const std::uint64_t url_key = fnv1a64_bytes(data_url.data(), data_url.size());
    if (auto it = vision_cache_.find(url_key); it != vision_cache_.end()) {
        auto& entry = it->second;
        entry.stamp = ++vision_cache_clock_;
        features = entry.features;
        grid = entry.grid;
        hash = entry.hash;
        encode_ms = 0.0;
        {
            std::lock_guard<std::mutex> hlk(health_.mu);
            health_.vision_encode_ms = 0.0;
        }
        return udf::core::Status::Ok();
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto input = udf::core::preprocess_image_data_url(data_url, vision_model_->cfg);
    if (!input.ok()) return input.status();
    auto st = vision_runtime_->encode(*vision_model_, input.value(), features);
    const auto t1 = std::chrono::steady_clock::now();
    encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!st.ok()) return st;
    grid = input.value().grid;
    hash = input.value().hash;
    {
        constexpr std::size_t kMaxCacheBytes = 128ULL * 1024ULL * 1024ULL;
        const std::size_t entry_bytes = features.size() * sizeof(float) + 64U;
        if (entry_bytes <= kMaxCacheBytes) {
            while (!vision_cache_.empty() &&
                   vision_cache_bytes_ + entry_bytes > kMaxCacheBytes) {
                auto victim = vision_cache_.begin();
                for (auto it = vision_cache_.begin(); it != vision_cache_.end(); ++it) {
                    if (it->second.stamp < victim->second.stamp) victim = it;
                }
                vision_cache_bytes_ -=
                    victim->second.features.size() * sizeof(float) + 64U;
                vision_cache_.erase(victim);
            }
            VisionCacheEntry entry;
            entry.features = features;
            entry.grid = grid;
            entry.hash = hash;
            entry.stamp = ++vision_cache_clock_;
            vision_cache_bytes_ += entry_bytes;
            vision_cache_.emplace(url_key, std::move(entry));
        }
    }
    {
        std::lock_guard<std::mutex> hlk(health_.mu);
        health_.vision_encode_ms = encode_ms;
        health_.vision_peak_mb =
            static_cast<double>(vision_runtime_->peak_device_bytes()) / (1024.0 * 1024.0);
        health_.vram_used_mb =
            static_cast<double>(session_->allocated_device_bytes() +
                                vision_runtime_->device_bytes()) /
            (1024.0 * 1024.0);
    }
    return udf::core::Status::Ok();
}

std::shared_ptr<LoadedModelRuntime> LoadedModelRuntime::create(const ServeCliOptions& opts_in,
                                                               std::string model_dir,
                                                               udf::pal::IHttpServer* server,
                                                               std::string& err,
                                                               const StageCallback& stage,
                                                               const ProgressCallback& progress) {
    const auto report = [&stage, &progress](std::string_view value, int pct = -1) {
        if (stage) stage(value);
        if (progress) progress(value, pct);
    };
    ServeCliOptions opts = opts_in;
    auto rt = std::make_shared<LoadedModelRuntime>();
    rt->model_dir_ = std::move(model_dir);
    const std::filesystem::path dir(rt->model_dir_);
    PreparedLoad prepared;
    if (!prepare_load_options(opts, prepared, err)) return nullptr;
    const bool cuda_backend = prepared.cuda_backend;
    const udf::core::KvCacheQuant kv_quant = prepared.kv_quant;
    const std::uint32_t engine_max_seqs = prepared.engine_max_seqs;
    auto apply_model_plan = [&](const ModelLoadPlanResult& plan) {
        rt->context_ = plan.context;
        rt->context_.adjustments.insert(rt->context_.adjustments.begin(),
                                        prepared.adjustments.begin(),
                                        prepared.adjustments.end());
        opts.max_seq_len = rt->context_.max_seq_len;
        if (prepared.tiered_active && opts.kv_cache_dir.empty()) {
            opts.kv_cache_dir = default_kv_cache_dir();
        }
        if (prepared.tiered_active && !opts.kv_tier0_blocks_set &&
            rt->context_.kv_tier0_blocks > 0U) {
            opts.kv_tier0_blocks = rt->context_.kv_tier0_blocks;
            opts.kv_tier0_blocks_set = true;
        }
        if (plan.hybrid) {
            opts.gpu_layers = plan.gpu_layers;
            opts.gguf_moe_hybrid = plan.moe_hybrid;
            opts.hot_expert_slots = plan.hot_expert_slots;
        }
    };
    auto reconcile_arena = [&]() {
        if (!rt->session_) return;
        const auto arena = rt->session_->arena_telemetry();
        if (arena.kv_tiering_active && !prepared.tiered_active) {
            rt->context_.adjustments.push_back(LoadAdjustment{
                "kv_tiered", "false", "true", "auto_tiering_visible",
                "KV overflowed live VRAM headroom so tiered KV activated automatically"});
        }
        if (prepared.tiered_active && arena.kv_tiering_active &&
            rt->context_.kv_tier0_blocks != arena.kv_tier0_capacity_blocks) {
            rt->context_.adjustments.push_back(LoadAdjustment{
                "kv_tier0_blocks", std::to_string(rt->context_.kv_tier0_blocks),
                std::to_string(arena.kv_tier0_capacity_blocks), "clamped_tier0_blocks",
                "Backend pinned Tier-0 blocks differ from the planner estimate"});
            rt->context_.kv_tier0_blocks = arena.kv_tier0_capacity_blocks;
        }
    };

    if (std::filesystem::is_regular_file(dir) && dir.extension() == ".gguf") {
        report("reading_weights", 5);
        if (auto st = map_gguf_set_ro(rt->model_dir_, rt->gguf_set_); !st.ok()) {
            err = "Failed to mmap GGUF: " + st.message();
            return nullptr;
        }
        rt->gguf_set_.advise_sequential();
        udf::core::GgufModelLoader loader;
        if (auto st = open_gguf_model_from_set(rt->gguf_set_, loader); !st.ok()) {
            err = "Failed to parse GGUF: " + st.message();
            return nullptr;
        }
        rt->tokenizer_ = std::make_unique<udf::core::BpeTokenizer>();
        if (auto st = loader.init_tokenizer(*rt->tokenizer_); !st.ok()) {
            err = "Failed to init GGUF tokenizer: " + st.message();
            return nullptr;
        }
        const udf::core::ModelConfig base_cfg = loader.config();
        std::uint64_t gguf_weight_bytes = 0;
        for (const auto& t : loader.reader().tensors()) gguf_weight_bytes += t.byte_size;
        std::string companion_mmproj;
        if (!opts.mmproj_path.empty()) {
            companion_mmproj = opts.mmproj_path;
        } else if (is_qwen25_vl_arch(base_cfg.model_name)) {
            companion_mmproj = find_companion_mmproj(dir);
        }
        if (!companion_mmproj.empty()) {
            std::error_code v_ec;
            const auto v_sz = std::filesystem::file_size(companion_mmproj, v_ec);
            if (!v_ec) gguf_weight_bytes += static_cast<std::uint64_t>(v_sz);
        }
        if (!cuda_backend && opts.gpu_layers >= 0 &&
            static_cast<std::uint32_t>(opts.gpu_layers) < base_cfg.num_hidden_layers &&
            opts.gpu_layers > 0) {
            err = "GGUF hybrid gpu_layers requires the CUDA backend";
            return nullptr;
        }
        ModelLoadSpec spec;
        spec.is_gguf = true;
        spec.base_cfg = base_cfg;
        spec.weight_bytes = gguf_weight_bytes;
        if (cuda_backend) {
            spec.layout = gguf_weight_layout(loader);
            probe_host_memory_for_load(opts, spec.host_total_bytes, spec.host_available_bytes);
        }
        const ModelLoadPlanResult plan = plan_model_load(opts, prepared, spec);
        if (!plan.ok) {
            err = plan.error.empty() ? "GGUF load plan is not feasible" : plan.error;
            return nullptr;
        }
        apply_model_plan(plan);
        const udf::core::ModelConfig& cfg = plan.final_cfg;
        const std::uint32_t max_batch_tokens =
            std::max<std::uint32_t>({opts.prefill_chunk, engine_max_seqs, 7U});
        udf::backends::KvTierOptions kv_tier;
        kv_tier.kv_cache_dir = opts.kv_cache_dir;
        kv_tier.ram_kv_budget_bytes =
            (plan.moe_hybrid && prepared.tiered_active)
                ? (plan.host_kv_bytes > 0ULL ? plan.host_kv_bytes : 1ULL)
                : opts.ram_kv_budget_bytes;
        kv_tier.kv_sparse_offload = opts.kv_sparse_offload;
        kv_tier.kv_sparse_topk = opts.kv_sparse_topk;
        kv_tier.radix_prefix_cache = opts.enable_radix_cache && cuda_backend;
        if (opts.kv_tier0_blocks_set) kv_tier.tier0_kv_blocks_cap = opts.kv_tier0_blocks;
        rt->draft_ = std::make_unique<DraftRuntime>();
        if (!opts.speculative.draft_model.empty()) {
            err = "Speculative draft models are not supported with GGUF yet";
            return nullptr;
        }
        rt->session_ = create_gguf_session(
            opts, loader, cfg, kv_tier, engine_max_seqs, max_batch_tokens, err,
            [&report](int pct) {
                report("reading_weights", 5 + (std::clamp(pct, 0, 100) * 70) / 100);
            });
        if (!rt->session_) return nullptr;
        reconcile_arena();
        report("allocating_vram", 82);
        rt->engine_ = std::make_unique<udf::core::MvpEngine>();
        if (auto st = rt->engine_->initialize(cfg, rt->session_->model_weights(),
                                             rt->session_.get(), max_batch_tokens,
                                             engine_max_seqs, opts.max_seq_len, kv_quant);
            !st.ok()) {
            err = "MvpEngine init failed: " + st.message();
            return nullptr;
        }
        {
            std::string mmproj_path = companion_mmproj;
            if (!mmproj_path.empty()) {
                report("allocating_vram", 86);
                auto mmreg = udf::pal::open_mapped_file_ro(mmproj_path);
                if (!mmreg.ok()) {
                    err = "Failed to mmap mmproj: " + mmreg.status().message();
                    return nullptr;
                }
                mmreg.value()->advise_sequential(0, mmreg.value()->size());
                udf::core::GgufReader mmreader;
                if (auto st = mmreader.open(mmreg.value()->data(), mmreg.value()->size());
                    !st.ok()) {
                    err = "Failed to parse mmproj GGUF: " + st.message();
                    return nullptr;
                }
                auto vmodel = std::make_unique<udf::core::VisionModel>();
                if (auto st = vmodel->load_from_mmproj(mmreader); !st.ok()) {
                    err = "Failed to load vision tower: " + st.message();
                    return nullptr;
                }
                std::unique_ptr<udf::core::IVisionRuntime> vr;
                const std::string backend = rt->session_->backend_name();
                if (backend == "cuda" && udf::backends::is_cuda_vision_available()) {
                    vr = udf::backends::create_cuda_vision_runtime();
                } else if (backend == "metal" && udf::backends::is_metal_vision_available()) {
                    vr = udf::backends::create_metal_vision_runtime();
                }
                if (vr && !vr->load(*vmodel).ok()) {
                    vr.reset();
                }
                if (!vr) {
                    vr = udf::backends::create_cpu_vision_runtime();
                    if (!vr || !vr->load(*vmodel).ok()) {
                        err = "Failed to initialize vision runtime";
                        return nullptr;
                    }
                }
                rt->mmproj_region_ = std::move(mmreg.value());
                rt->vision_model_ = std::move(vmodel);
                rt->vision_runtime_ = std::move(vr);
                rt->mmproj_path_ = mmproj_path;
                rt->vision_backend_ = rt->vision_runtime_->name();
            }
        }
        const bool kv_tiered = rt->session_->arena_telemetry().kv_tiering_active;
        report("warming_up", 92);
        rt->model_id_ = opts.served_model_name.empty() ? dir.filename().string()
                                                       : opts.served_model_name;
        rt->chat_kind_ = loader.chat_template_kind();
        const std::int32_t think_open_id = rt->tokenizer_->token_id("<think>");
        const std::int32_t think_close_id = rt->tokenizer_->token_id("</think>");
        rt->thinking_model_ = udf::core::detect_thinking_model(
            cfg.model_name, rt->model_id_, {}, think_open_id >= 0);
        rt->default_enable_thinking_ =
            opts.thinking_mode == "off" ? std::optional<bool>(false)
            : opts.thinking_mode == "on" ? std::optional<bool>(true)
                                          : std::nullopt;
        udf::core::SchedulerConfig scfg;
        scfg.max_active_seqs = opts.max_concurrency;
        scfg.engine_max_seqs = engine_max_seqs;
        scfg.max_waiting_requests = 128U;
        scfg.max_seq_len = opts.max_seq_len;
        scfg.prefill_chunk_size = opts.prefill_chunk;
        scfg.decode_steps_per_prefill_chunk = 4U;
        scfg.interleave_prefill_tokens = 64U;
        scfg.align_decode_buckets = (rt->session_->backend_name() == "cuda");
        scfg.enable_radix_cache = opts.enable_radix_cache &&
                                  (!kv_tiered || rt->session_->backend_name() == "cuda");
        const char* disable_snap_env = std::getenv("WEFT_DISABLE_STATE_SNAPSHOTS");
        scfg.enable_state_snapshots =
            !(disable_snap_env && disable_snap_env[0] == '1');
        scfg.enable_delay_hit = scfg.enable_radix_cache;
        scfg.delay_hit_min_tokens = 64U;
        scfg.delay_hit_timeout_steps = 1024U;
        scfg.enable_thinking_kv = rt->thinking_model_ && think_open_id >= 0 &&
                                  think_close_id >= 0;
        scfg.think_open_token_id = think_open_id;
        scfg.think_close_token_id = think_close_id;
        scfg.default_max_thinking_tokens = opts.max_thinking_tokens;
        {
            const auto close_seq = rt->tokenizer_->encode("\n</think>\n", false);
            if (close_seq.ok() && !close_seq.value().empty() &&
                std::find(close_seq.value().begin(), close_seq.value().end(), think_close_id) !=
                    close_seq.value().end()) {
                scfg.think_close_token_ids = close_seq.value();
            } else if (think_close_id >= 0) {
                scfg.think_close_token_ids = {think_close_id};
            }
        }
        scfg.enable_shadow_prefill = scfg.enable_thinking_kv && scfg.enable_radix_cache;
        scfg.shadow_max_visible_tokens = 512U;
        scfg.shadow_reserve_blocks = 32U;
        scfg.eos_token_id = rt->tokenizer_->eos_token_id();
        scfg.im_end_token_id = rt->tokenizer_->im_end_token_id();
        scfg.enable_ngram_spec = opts.speculative.ngram_enabled();
        scfg.ngram_max_draft = opts.speculative.max_draft;
        rt->scheduler_ = std::make_unique<udf::core::ContinuousScheduler>();
        if (auto st = rt->scheduler_->initialize(scfg, rt->engine_.get()); !st.ok()) {
            err = "Scheduler init failed: " + st.message();
            return nullptr;
        }
        read_text_file(opts.profile_path, rt->profile_json_);
        auto& h = rt->health_;
        h.backend = rt->session_->backend_name();
        h.model = rt->model_id_;
        h.thinking = rt->thinking_model_;
        h.thinking_default = rt->thinking_default_enabled();
        h.kv_quant = udf::core::kv_cache_quant_name(opts.kv_quant);
        h.vram_used_mb = static_cast<double>(rt->session_->allocated_device_bytes() +
                                             (rt->vision_runtime_ ? rt->vision_runtime_->device_bytes() : 0ULL)) /
                         (1024.0 * 1024.0);
        h.vision = rt->has_vision();
        h.vision_model = rt->has_vision() ? rt->mmproj_path_ : std::string();
        h.vision_backend = rt->vision_backend_;
        h.vram_budget_mb = static_cast<double>(rt->session_->wired_budget_bytes()) /
                           (1024.0 * 1024.0);
        {
            const auto off = rt->session_->offload_telemetry();
            h.offload_active = off.active;
            h.offload_gpu_layers = off.total_layers > 0 ? off.gpu_layers : 0U;
            h.offload_total_layers =
                off.total_layers > 0 ? off.total_layers : cfg.num_hidden_layers;
            h.offload_ram_weights_mb = off.ram_weights_mb;
            h.offload_moe_hybrid = off.moe_hybrid;
            h.offload_gpu_experts = off.gpu_experts;
            h.offload_total_experts = off.total_experts;
            h.offload_hot_hit_rate = off.hot_hit_rate;
            h.offload_hot_migrations = off.hot_migrations;
            h.offload_ram_expert_mb = off.ram_expert_mb;
        }
        h.kv_blocks_free = rt->engine_->free_kv_block_count();
        h.kv_blocks_total = rt->engine_->total_kv_block_count();
        h.chat_template = udf::core::chat_template_name(rt->chat_kind_);
        h.active_step_mb = static_cast<double>(
                               rt->session_->weight_stats().active_decode_weight_bytes) /
                           (1024.0 * 1024.0);
        h.device_bw_gbps = resolve_baseline_bw_gbps(opts.profile_path, h.backend);
        h.device_kind = h.backend;
        h.device_name = h.backend == "cuda" ? "CUDA device"
                        : h.backend == "metal" ? "Apple Metal GPU"
                                               : "CPU";
        {
            const auto hw = udf::core::advisor_hardware_from_profile_json(rt->profile_json_);
            h.ram_bytes = hw.ram_bytes;
            h.usable_ram_bytes = (hw.ram_bytes / 10U) * 8U;
            if (!hw.device_name.empty()) h.device_name = hw.device_name;
            if (hw.device_bw_gbps > 0.0) h.device_bw_gbps = hw.device_bw_gbps;
            if (!hw.backend.empty()) h.device_kind = hw.backend;
            populate_gpu_health(rt->session_.get(), hw, h);
        }
        {
            const auto arena = rt->session_->arena_telemetry();
            h.kv_tiering_active = arena.kv_tiering_active;
            h.kv_sparse_active = arena.kv_sparse_active;
            h.kv_disk_read_bytes = arena.kv_disk_read_bytes;
            h.kv_swaps_out = arena.kv_tier_swaps_out;
            h.kv_swaps_in = arena.kv_tier_swaps_in;
            h.kv_tier0_blocks = arena.kv_tier0_capacity_blocks;
            h.kv_tier1_blocks = arena.kv_tier1_capacity_blocks;
            h.kv_tier2_blocks = arena.kv_tier2_capacity_blocks;
            h.hiradix_ram_hits = arena.kv_hiradix_ram_hits;
            h.hiradix_disk_hits = arena.kv_hiradix_disk_hits;
            h.pooled_kv_tokens =
                (static_cast<std::uint64_t>(h.kv_tier0_blocks) + h.kv_tier1_blocks +
                 h.kv_tier2_blocks) *
                udf::core::kKvBlockTokens;
        }
        h.max_seq_len = rt->context_.max_seq_len;
        h.model_max_context = rt->context_.model_max_context;
        h.radix_enabled = scfg.enable_radix_cache;
        h.requested_max_seq_len = rt->context_.requested_max_seq_len;
        h.native_max_seq_len = rt->context_.native_max_seq_len;
        h.rope_extended = rt->context_.rope_extended;
        h.max_concurrency = opts.max_concurrency;
        h.ram_kv_budget_mb =
            prepared.tiered_active
                ? static_cast<double>(opts.ram_kv_budget_bytes > 0
                                          ? opts.ram_kv_budget_bytes
                                          : (512ULL * 1024ULL * 1024ULL)) /
                      (1024.0 * 1024.0)
                : 0.0;
        h.kv_sparse_topk = opts.kv_sparse_topk;
        h.adjustments = rt->context_.adjustments;
        rt->engine_max_seqs_ = engine_max_seqs;
        report("ready", 100);
        rt->start_engine(server);
        return rt;
    }

    std::string tok_json;
    std::string tok_cfg_json;
    if (!read_text_file(dir / "tokenizer.json", tok_json)) {
        err = "Missing tokenizer.json in " + rt->model_dir_;
        return nullptr;
    }
    read_text_file(dir / "tokenizer_config.json", tok_cfg_json);

    rt->tokenizer_ = std::make_unique<udf::core::BpeTokenizer>();
    if (auto st = rt->tokenizer_->load_from_json_bytes(tok_json, tok_cfg_json); !st.ok()) {
        err = "Failed to parse tokenizer.json: " + st.message();
        return nullptr;
    }

    auto opener = [](const std::string& path)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(path);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };
    udf::core::HfModelLoader loader(opener);
    if (auto st = loader.open(rt->model_dir_); !st.ok()) {
        err = "Failed to load HF model: " + st.message();
        return nullptr;
    }
    if (rt->tokenizer_->vocab_id_limit() > loader.config().vocab_size) {
        err = "Model logits do not cover tokenizer IDs";
        return nullptr;
    }

    std::uint64_t hf_weight_bytes = 0;
    for (const auto& t : loader.weights().list_tensors()) hf_weight_bytes += t.byte_size;
    const udf::core::ModelConfig base_cfg = loader.config();
    ModelLoadSpec spec;
    spec.is_gguf = false;
    spec.base_cfg = base_cfg;
    spec.weight_bytes = hf_weight_bytes;
    const ModelLoadPlanResult plan = plan_model_load(opts, prepared, spec);
    if (!plan.ok) {
        err = plan.error.empty() ? "HF load plan is not feasible" : plan.error;
        return nullptr;
    }
    apply_model_plan(plan);
    const udf::core::ModelConfig& cfg = plan.final_cfg;

    const std::uint32_t max_batch_tokens =
        std::max<std::uint32_t>({opts.prefill_chunk, engine_max_seqs, 7U});

    rt->draft_ = std::make_unique<DraftRuntime>();
    if (auto st = rt->draft_->load(opts.speculative, rt->model_dir_, cfg,
                                   opts.backend, opts.profile_path, opts.max_seq_len,
                                   engine_max_seqs, max_batch_tokens, opts.vram_budget_bytes,
                                   opts.threads);
        !st.ok()) {
        err = "Draft load failed: " + st.message();
        return nullptr;
    }

    udf::backends::KvTierOptions kv_tier;
    kv_tier.speculative_enabled = !opts.speculative.draft_model.empty();
    kv_tier.kv_cache_dir = opts.kv_cache_dir;
    kv_tier.ram_kv_budget_bytes = opts.ram_kv_budget_bytes;
    kv_tier.kv_sparse_offload = opts.kv_sparse_offload;
    kv_tier.kv_sparse_topk = opts.kv_sparse_topk;
    kv_tier.radix_prefix_cache = opts.enable_radix_cache && cuda_backend;
    if (opts.kv_tier0_blocks_set) kv_tier.tier0_kv_blocks_cap = opts.kv_tier0_blocks;

    report("reading_weights", 5);
    rt->session_ = create_session(
        opts, loader, cfg, kv_tier, engine_max_seqs, max_batch_tokens, err,
        [&report](int pct) {
            report("reading_weights", 5 + (std::clamp(pct, 0, 100) * 70) / 100);
        });
    if (!rt->session_) return nullptr;
    reconcile_arena();

    report("allocating_vram", 82);
    rt->engine_ = std::make_unique<udf::core::MvpEngine>();
    if (auto st = rt->engine_->initialize(cfg, rt->session_->model_weights(),
                                          rt->session_.get(), max_batch_tokens, engine_max_seqs,
                                          opts.max_seq_len, kv_quant);
        !st.ok()) {
        err = "MvpEngine init failed: " + st.message();
        return nullptr;
    }

    const bool kv_tiered = rt->session_->arena_telemetry().kv_tiering_active;
    rt->model_id_ = opts.served_model_name.empty() ? dir.filename().string()
                                                   : opts.served_model_name;
    rt->chat_kind_ =
        udf::core::detect_chat_template(cfg.model_name, tok_cfg_json);
    const std::int32_t think_open_id = rt->tokenizer_->token_id("<think>");
    const std::int32_t think_close_id = rt->tokenizer_->token_id("</think>");
    rt->thinking_model_ = udf::core::detect_thinking_model(
        cfg.model_name, rt->model_id_, tok_cfg_json, think_open_id >= 0);
    rt->default_enable_thinking_ =
        opts.thinking_mode == "off" ? std::optional<bool>(false)
        : opts.thinking_mode == "on" ? std::optional<bool>(true)
                                      : std::nullopt;
    udf::core::SchedulerConfig scfg;
    scfg.max_active_seqs = opts.max_concurrency;
    scfg.engine_max_seqs = engine_max_seqs;
    scfg.max_waiting_requests = 128U;
    scfg.max_seq_len = opts.max_seq_len;
    scfg.prefill_chunk_size = opts.prefill_chunk;
    scfg.decode_steps_per_prefill_chunk = 4U;
    scfg.interleave_prefill_tokens = 64U;
    scfg.align_decode_buckets = (rt->session_->backend_name() == "cuda");
    scfg.enable_radix_cache = opts.enable_radix_cache &&
                              (!kv_tiered || rt->session_->backend_name() == "cuda");
    scfg.enable_delay_hit = scfg.enable_radix_cache;
    scfg.delay_hit_min_tokens = 64U;
    scfg.delay_hit_timeout_steps = 256U;
    scfg.enable_thinking_kv = rt->thinking_model_ && think_open_id >= 0 &&
                              think_close_id >= 0;
    scfg.think_open_token_id = think_open_id;
    scfg.think_close_token_id = think_close_id;
    scfg.default_max_thinking_tokens = opts.max_thinking_tokens;
    {
        const auto close_seq = rt->tokenizer_->encode("\n</think>\n", false);
        if (close_seq.ok() && !close_seq.value().empty() &&
            std::find(close_seq.value().begin(), close_seq.value().end(), think_close_id) !=
                close_seq.value().end()) {
            scfg.think_close_token_ids = close_seq.value();
        } else if (think_close_id >= 0) {
            scfg.think_close_token_ids = {think_close_id};
        }
    }
    scfg.enable_shadow_prefill = scfg.enable_thinking_kv && scfg.enable_radix_cache;
    scfg.shadow_max_visible_tokens = 512U;
    scfg.shadow_reserve_blocks = 32U;
    scfg.eos_token_id = rt->tokenizer_->eos_token_id();
    scfg.im_end_token_id = rt->tokenizer_->im_end_token_id();
    scfg.enable_ngram_spec = opts.speculative.ngram_enabled();
    scfg.ngram_max_draft = opts.speculative.max_draft;

    rt->scheduler_ = std::make_unique<udf::core::ContinuousScheduler>();
    if (auto st = rt->scheduler_->initialize(scfg, rt->engine_.get()); !st.ok()) {
        err = "Scheduler init failed: " + st.message();
        return nullptr;
    }
    if (rt->draft_->session) {
        udf::core::SpeculativeConfig config;
        config.max_draft_tokens = opts.speculative.max_draft;
        config.confidence_threshold = opts.speculative.stop_prob;
        if (auto st = rt->scheduler_->enable_speculation(&rt->draft_->engine, config); !st.ok()) {
            err = "Speculative scheduler init failed: " + st.message();
            return nullptr;
        }
    }

    read_text_file(opts.profile_path, rt->profile_json_);

    auto& h = rt->health_;
    h.backend = rt->session_->backend_name();
    h.model = rt->model_id_;
    h.thinking = rt->thinking_model_;
    h.thinking_default = rt->thinking_default_enabled();
    h.kv_quant = udf::core::kv_cache_quant_name(kv_quant);
    h.vram_used_mb = static_cast<double>(rt->session_->allocated_device_bytes() +
                                         rt->draft_->reserved_device_bytes) /
                     (1024.0 * 1024.0);
    h.vram_budget_mb = static_cast<double>(rt->draft_->session && rt->draft_->joint_device_budget_bytes
                                               ? rt->draft_->joint_device_budget_bytes
                                               : rt->session_->wired_budget_bytes()) /
                       (1024.0 * 1024.0);
    {
        const auto off = rt->session_->offload_telemetry();
        h.offload_active = off.active;
        h.offload_gpu_layers = off.total_layers > 0 ? off.gpu_layers : 0U;
        h.offload_total_layers =
            off.total_layers > 0 ? off.total_layers : cfg.num_hidden_layers;
        h.offload_ram_weights_mb = off.ram_weights_mb;
        h.offload_moe_hybrid = off.moe_hybrid;
        h.offload_gpu_experts = off.gpu_experts;
        h.offload_total_experts = off.total_experts;
        h.offload_hot_hit_rate = off.hot_hit_rate;
        h.offload_hot_migrations = off.hot_migrations;
        h.offload_ram_expert_mb = off.ram_expert_mb;
    }
    h.kv_blocks_free = rt->engine_->free_kv_block_count();
    h.kv_blocks_total = rt->engine_->total_kv_block_count();
    h.chat_template = udf::core::chat_template_name(rt->chat_kind_);
    h.active_step_mb = static_cast<double>(rt->session_->weight_stats().active_decode_weight_bytes) /
                       (1024.0 * 1024.0);
    h.device_bw_gbps = resolve_baseline_bw_gbps(opts.profile_path, h.backend);
    h.device_kind = h.backend;
    h.device_name = h.backend == "cuda" ? "CUDA device"
                    : h.backend == "metal" ? "Apple Metal GPU"
                                           : "CPU";
    {
        const auto hw = udf::core::advisor_hardware_from_profile_json(rt->profile_json_);
        h.ram_bytes = hw.ram_bytes;
        h.usable_ram_bytes = (hw.ram_bytes / 10U) * 8U;
        if (!hw.device_name.empty()) h.device_name = hw.device_name;
        if (hw.device_bw_gbps > 0.0) h.device_bw_gbps = hw.device_bw_gbps;
        if (!hw.backend.empty()) h.device_kind = hw.backend;
        populate_gpu_health(rt->session_.get(), hw, h);
    }
    {
        const auto arena = rt->session_->arena_telemetry();
        h.kv_tiering_active = arena.kv_tiering_active;
        h.kv_sparse_active = arena.kv_sparse_active;
        h.kv_disk_read_bytes = arena.kv_disk_read_bytes;
        h.kv_swaps_out = arena.kv_tier_swaps_out;
        h.kv_swaps_in = arena.kv_tier_swaps_in;
        h.kv_tier0_blocks = arena.kv_tier0_capacity_blocks;
        h.kv_tier1_blocks = arena.kv_tier1_capacity_blocks;
        h.kv_tier2_blocks = arena.kv_tier2_capacity_blocks;
        h.hiradix_ram_hits = arena.kv_hiradix_ram_hits;
        h.hiradix_disk_hits = arena.kv_hiradix_disk_hits;
        h.pooled_kv_tokens =
            (static_cast<std::uint64_t>(h.kv_tier0_blocks) + h.kv_tier1_blocks +
             h.kv_tier2_blocks) *
            udf::core::kKvBlockTokens;
        if (arena.kv_tiering_active) rt->fidelity_.set_reason(udf::core::kFidelityColdKvInt8);
        if (arena.kv_sparse_active) rt->fidelity_.set_reason(udf::core::kFidelitySparseAttention);
    }
    h.max_seq_len = rt->context_.max_seq_len;
    h.model_max_context = rt->context_.model_max_context;
    h.radix_enabled = scfg.enable_radix_cache;
    h.requested_max_seq_len = rt->context_.requested_max_seq_len;
    h.native_max_seq_len = rt->context_.native_max_seq_len;
    h.rope_extended = rt->context_.rope_extended;
    h.max_concurrency = opts.max_concurrency;
    h.ram_kv_budget_mb =
        prepared.tiered_active
            ? static_cast<double>(opts.ram_kv_budget_bytes > 0
                                      ? opts.ram_kv_budget_bytes
                                      : (512ULL * 1024ULL * 1024ULL)) /
                  (1024.0 * 1024.0)
            : 0.0;
    h.kv_sparse_topk = opts.kv_sparse_topk;
    h.adjustments = rt->context_.adjustments;

    rt->engine_max_seqs_ = engine_max_seqs;
    report("warming_up", 94);
    report("ready", 100);
    rt->start_engine(server);
    return rt;
}

void LoadedModelRuntime::start_engine(udf::pal::IHttpServer* server) {
    const std::uint32_t engine_max_seqs = engine_max_seqs_;
    engine_thread_ = std::thread([this, server, engine_max_seqs]() {
        std::vector<udf::core::StepEvent> step_evs(engine_max_seqs * 8U + 16U);
        while (!stop_engine_.load(std::memory_order_acquire)) {
            ServeInboundCmd cmd;
            while (req_ring_.try_pop(cmd)) {
                if (cmd.kind == InboundCmdKind::Enqueue) {
                    auto& slot = payload_pool_[cmd.pool_slot];
                    scheduler_->set_request_drafts(cmd.request_id,
                                                   std::move(slot.deterministic_drafts));
                    auto st = scheduler_->enqueue_request(slot.spec);
                    slot.in_use.store(false, std::memory_order_release);
                    if (!st.ok()) {
                        ServeOutboundEv err{};
                        err.kind = udf::core::StepEventKind::Error;
                        err.request_id = cmd.request_id;
                        std::snprintf(err.error_msg, sizeof(err.error_msg), "%s",
                                      st.message().c_str());
                        while (!ev_ring_.try_push(err) &&
                               !stop_engine_.load(std::memory_order_acquire)) {
                            std::this_thread::yield();
                        }
                        if (server) server->wake();
                    }
                } else if (cmd.kind == InboundCmdKind::Abort) {
                    (void)scheduler_->abort_request(cmd.request_id);
                } else if (cmd.kind == InboundCmdKind::ToolHint) {
                    scheduler_->apply_tool_retention_hint(
                        cmd.request_id,
                        static_cast<udf::core::ToolRetentionHint>(cmd.aux));
                }
            }

            if (!scheduler_->has_pending_work()) {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait_for(lk, std::chrono::milliseconds(50), [this]() {
                    return stop_engine_.load(std::memory_order_acquire) || !req_ring_.empty();
                });
                continue;
            }

            std::uint32_t ev_cnt = 0;
            (void)scheduler_->step_once(
                step_evs.data(), static_cast<std::uint32_t>(step_evs.size()), ev_cnt);

            if (ev_cnt > 0U) {
                for (std::uint32_t i = 0; i < ev_cnt; ++i) {
                    const auto& se = step_evs[i];
                    ServeOutboundEv oe{};
                    oe.kind = se.kind;
                    oe.request_id = se.request_id;
                    oe.token_id = se.token_id;
                    oe.prompt_tokens = se.prompt_tokens_total;
                    oe.prefix_cached_tokens = se.prefix_cached_tokens;
                    oe.generated_tokens = se.generated_tokens;
                    oe.stopped_by_eos = se.stopped_by_eos;
                    oe.thinking_clamped = se.thinking_clamped;
                    if (!se.error_status.ok()) {
                        std::snprintf(oe.error_msg, sizeof(oe.error_msg), "%s",
                                      se.error_status.message().c_str());
                    }
                    while (!ev_ring_.try_push(oe) &&
                           !stop_engine_.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                }
                if (server) server->wake();
            }

            {
                std::lock_guard<std::mutex> lk(health_.mu);
                health_.kv_blocks_free = engine_->free_kv_block_count();
                const auto arena = session_->arena_telemetry();
                health_.kv_tiering_active = arena.kv_tiering_active;
                health_.kv_sparse_active = arena.kv_sparse_active;
                health_.kv_disk_read_bytes = arena.kv_disk_read_bytes;
                health_.kv_swaps_out = arena.kv_tier_swaps_out;
                health_.kv_swaps_in = arena.kv_tier_swaps_in;
                health_.kv_tier0_blocks = arena.kv_tier0_capacity_blocks;
                health_.kv_tier1_blocks = arena.kv_tier1_capacity_blocks;
                health_.kv_tier2_blocks = arena.kv_tier2_capacity_blocks;
                health_.hiradix_ram_hits = arena.kv_hiradix_ram_hits;
                health_.hiradix_disk_hits = arena.kv_hiradix_disk_hits;
                health_.pooled_kv_tokens =
                    (static_cast<std::uint64_t>(health_.kv_tier0_blocks) +
                     health_.kv_tier1_blocks + health_.kv_tier2_blocks) *
                    udf::core::kKvBlockTokens;
                const auto off = session_->offload_telemetry();
                health_.offload_active = off.active;
                health_.offload_gpu_layers =
                    off.total_layers > 0 ? off.gpu_layers : 0U;
                if (off.total_layers > 0) {
                    health_.offload_total_layers = off.total_layers;
                }
                health_.offload_ram_weights_mb = off.ram_weights_mb;
                health_.offload_moe_hybrid = off.moe_hybrid;
                health_.offload_gpu_experts = off.gpu_experts;
                health_.offload_total_experts = off.total_experts;
                health_.offload_hot_hit_rate = off.hot_hit_rate;
                health_.offload_hot_migrations = off.hot_migrations;
                health_.offload_ram_expert_mb = off.ram_expert_mb;
                health_.multi_gpu = session_->multi_gpu_telemetry();
                health_.sched = scheduler_->stats();
            }
        }
    });
}

std::int32_t LoadedModelRuntime::acquire_payload_slot() {
    if (draining()) return -1;
    for (std::size_t i = 0; i < payload_pool_.size(); ++i) {
        bool expected = false;
        if (payload_pool_[i].in_use.compare_exchange_strong(expected, true,
                                                            std::memory_order_acq_rel)) {
            return static_cast<std::int32_t>(i);
        }
    }
    return -1;
}

void LoadedModelRuntime::release_payload_slot(std::size_t slot) {
    if (slot < payload_pool_.size()) {
        payload_pool_[slot].in_use.store(false, std::memory_order_release);
    }
}

InboundPayloadSlot& LoadedModelRuntime::payload(std::size_t slot) { return payload_pool_[slot]; }

bool LoadedModelRuntime::push_enqueue(std::uint64_t rid, std::uint32_t slot) {
    ServeInboundCmd cmd{InboundCmdKind::Enqueue, slot, rid};
    return req_ring_.try_push(cmd);
}

void LoadedModelRuntime::push_abort(std::uint64_t rid) {
    ServeInboundCmd cmd{InboundCmdKind::Abort, 0U, rid};
    (void)req_ring_.try_push(cmd);
}

void LoadedModelRuntime::push_tool_hint(std::uint64_t rid, std::uint32_t hint) {
    ServeInboundCmd cmd;
    cmd.kind = InboundCmdKind::ToolHint;
    cmd.request_id = rid;
    cmd.aux = hint;
    (void)req_ring_.try_push(cmd);
}

void LoadedModelRuntime::wake_engine() {
    { std::lock_guard<std::mutex> lk(wake_mu_); }
    wake_cv_.notify_one();
}

bool LoadedModelRuntime::pop_event(ServeOutboundEv& ev) { return ev_ring_.try_pop(ev); }

void LoadedModelRuntime::register_request(std::uint64_t rid) {
    std::lock_guard<std::mutex> lk(live_mu_);
    live_requests_.insert(rid);
}

void LoadedModelRuntime::unregister_request(std::uint64_t rid) {
    std::lock_guard<std::mutex> lk(live_mu_);
    live_requests_.erase(rid);
}

void LoadedModelRuntime::drain() {
    draining_.store(true, std::memory_order_release);
    std::vector<std::uint64_t> live;
    {
        std::lock_guard<std::mutex> lk(live_mu_);
        live.assign(live_requests_.begin(), live_requests_.end());
    }
    for (const auto rid : live) push_abort(rid);
    if (!live.empty()) wake_engine();
}

}  // namespace weft
