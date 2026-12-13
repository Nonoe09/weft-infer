#include "serve/model_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <utility>

#include "udf/backends/compute_backend.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/chat_template.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/kv_tier_manager.hpp"
#include "udf/core/model_advisor.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/vram_arena.hpp"
#include "udf/pal/http_server.hpp"
#include "udf/pal/mapped_file.hpp"
#include "weft_commands.hpp"

namespace weft {

namespace {

bool read_text(const std::filesystem::path& path, std::string& out) {
    return read_text_file(path, out);
}

/// Loads `model_dir` into `session`, honouring the backend selection and its documented
/// fallbacks. Returns a status message in `err` on failure.
std::unique_ptr<udf::backends::IExecutionSession> create_session(
    const ServeCliOptions& opts,
    const udf::core::HfModelLoader& loader,
    const udf::backends::KvTierOptions& kv_tier,
    std::uint32_t engine_max_seqs,
    std::uint32_t max_batch_tokens,
    std::string& err) {
    std::unique_ptr<udf::backends::IExecutionSession> session;
    auto init_cpu = [&]() -> bool {
        udf::backends::CpuSessionOptions copts;
        copts.profile_path = opts.profile_path;
        copts.threads_override = opts.threads;
        copts.max_seq_len = opts.max_seq_len;
        copts.max_seqs = engine_max_seqs;
        copts.kv_tier = kv_tier;
        session = udf::backends::create_cpu_execution_session(copts);
        return session
            ->load_from_safetensors(loader.config(), loader.weights(), max_batch_tokens)
            .ok();
    };

    if (opts.backend == "cuda" ||
        (opts.backend == "auto" && udf::backends::is_cuda_device_available())) {
        udf::backends::CudaSessionOptions copts;
        copts.profile_path = opts.profile_path;
        copts.max_seq_len = opts.max_seq_len;
        copts.max_seqs = engine_max_seqs;
        // CUDA Graphs cannot be captured across the speculative verification head.
        copts.enable_cuda_graphs =
            opts.enable_cuda_graphs && opts.speculative.draft_model.empty();
        copts.vram_budget_bytes = opts.vram_budget_bytes;
        copts.hetero_mode = opts.hetero_mode;
        copts.cpu_threads_override = opts.threads;
        copts.kv_tier = kv_tier;
        session = udf::backends::create_cuda_execution_session(copts);
        auto st =
            session->load_from_safetensors(loader.config(), loader.weights(), max_batch_tokens);
        if (!st.ok()) {
            if (opts.backend == "cuda" || opts.vram_budget_bytes > 0) {
                err = "CUDA init failed: " + st.message();
                return nullptr;
            }
            if (!init_cpu()) {
                err = "CPU fallback init failed";
                return nullptr;
            }
        }
    } else if (opts.backend == "metal" ||
               (opts.backend == "auto" && udf::backends::is_metal_device_available())) {
        udf::backends::MetalSessionOptions mopts;
        mopts.profile_path = opts.profile_path;
        mopts.max_seq_len = opts.max_seq_len;
        mopts.max_seqs = engine_max_seqs;
        mopts.vram_budget_bytes = opts.vram_budget_bytes;
        mopts.kv_tier = kv_tier;
        session = udf::backends::create_metal_execution_session(mopts);
        auto st =
            session->load_from_safetensors(loader.config(), loader.weights(), max_batch_tokens);
        if (!st.ok()) {
            if (opts.backend == "metal" || opts.vram_budget_bytes > 0) {
                err = "Metal init failed: " + st.message();
                return nullptr;
            }
            if (!init_cpu()) {
                err = "CPU fallback init failed";
                return nullptr;
            }
        }
    } else if (!init_cpu()) {
        err = "CPU init failed";
        return nullptr;
    }
    return session;
}

std::unique_ptr<udf::backends::IExecutionSession> create_gguf_session(
    const ServeCliOptions& opts,
    const udf::core::GgufModelLoader& loader,
    const udf::backends::KvTierOptions& kv_tier,
    std::uint32_t engine_max_seqs,
    std::uint32_t max_batch_tokens,
    std::string& err) {
    std::unique_ptr<udf::backends::IExecutionSession> session;
    auto init_cpu = [&]() -> bool {
        udf::backends::CpuSessionOptions copts;
        copts.profile_path = opts.profile_path;
        copts.threads_override = opts.threads;
        copts.max_seq_len = opts.max_seq_len;
        copts.max_seqs = engine_max_seqs;
        copts.kv_tier = kv_tier;
        session = udf::backends::create_cpu_execution_session(copts);
        return session &&
               session->load_from_gguf(loader.config(), loader, max_batch_tokens).ok();
    };
    if (opts.backend == "cuda" ||
        (opts.backend == "auto" && udf::backends::is_cuda_device_available())) {
        udf::backends::CudaSessionOptions copts;
        copts.profile_path = opts.profile_path;
        copts.max_seq_len = opts.max_seq_len;
        copts.max_seqs = engine_max_seqs;
        copts.enable_cuda_graphs = opts.enable_cuda_graphs;
        copts.vram_budget_bytes = opts.vram_budget_bytes;
        copts.hetero_mode = opts.hetero_mode;
        copts.cpu_threads_override = opts.threads;
        copts.kv_tier = kv_tier;
        session = udf::backends::create_cuda_execution_session(copts);
        auto st = session
                      ? session->load_from_gguf(loader.config(), loader, max_batch_tokens)
                      : udf::core::Status::NotSupported("CUDA unavailable");
        if (!st.ok()) {
            if (opts.backend == "cuda" || opts.vram_budget_bytes > 0) {
                err = "CUDA GGUF init failed: " + st.message();
                return nullptr;
            }
            if (!init_cpu()) {
                err = "CPU GGUF fallback init failed";
                return nullptr;
            }
        }
    } else if (opts.backend == "metal" ||
               (opts.backend == "auto" && udf::backends::is_metal_device_available())) {
        udf::backends::MetalSessionOptions mopts;
        mopts.profile_path = opts.profile_path;
        mopts.max_seq_len = opts.max_seq_len;
        mopts.max_seqs = engine_max_seqs;
        mopts.vram_budget_bytes = opts.vram_budget_bytes;
        mopts.kv_tier = kv_tier;
        session = udf::backends::create_metal_execution_session(mopts);
        auto st = session
                      ? session->load_from_gguf(loader.config(), loader, max_batch_tokens)
                      : udf::core::Status::NotSupported("Metal unavailable");
        if (!st.ok()) {
            if (opts.backend == "metal" || opts.vram_budget_bytes > 0) {
                err = "Metal GGUF init failed: " + st.message();
                return nullptr;
            }
            if (!init_cpu()) {
                err = "CPU GGUF fallback init failed";
                return nullptr;
            }
        }
    } else if (!init_cpu()) {
        err = "CPU GGUF init failed";
        return nullptr;
    }
    return session;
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
}

std::shared_ptr<LoadedModelRuntime> LoadedModelRuntime::create(const ServeCliOptions& opts_in,
                                                               std::string model_dir,
                                                               udf::pal::IHttpServer* server,
                                                               std::string& err,
                                                               const StageCallback& stage) {
    const auto report = [&stage](std::string_view value) {
        if (stage) stage(value);
    };
    ServeCliOptions opts = opts_in;
    auto rt = std::make_shared<LoadedModelRuntime>();
    rt->model_dir_ = std::move(model_dir);
    const std::filesystem::path dir(rt->model_dir_);

    if (std::filesystem::is_regular_file(dir) && dir.extension() == ".gguf") {
        report("loading_weights");
        auto region = udf::pal::open_mapped_file_ro(rt->model_dir_);
        if (!region.ok()) {
            err = "Failed to mmap GGUF: " + region.status().message();
            return nullptr;
        }
        rt->gguf_region_ = std::move(region.value());
        udf::core::GgufModelLoader loader;
        if (auto st = loader.open(rt->gguf_region_->data(), rt->gguf_region_->size()); !st.ok()) {
            err = "Failed to parse GGUF: " + st.message();
            return nullptr;
        }
        rt->tokenizer_ = std::make_unique<udf::core::BpeTokenizer>();
        if (auto st = loader.init_tokenizer(*rt->tokenizer_); !st.ok()) {
            err = "Failed to init GGUF tokenizer: " + st.message();
            return nullptr;
        }
        const auto& cfg = loader.config();
        const std::uint32_t engine_max_seqs = (opts.max_concurrency < 8U)
                                                  ? (opts.max_concurrency + 1U)
                                                  : opts.max_concurrency;
        const std::uint32_t max_batch_tokens =
            std::max<std::uint32_t>({opts.prefill_chunk, engine_max_seqs, 7U});
        udf::backends::KvTierOptions kv_tier;
        kv_tier.kv_cache_dir = opts.kv_cache_dir;
        kv_tier.ram_kv_budget_bytes = opts.ram_kv_budget_bytes;
        kv_tier.kv_sparse_offload = opts.kv_sparse_offload;
        kv_tier.kv_sparse_topk = opts.kv_sparse_topk;
        if (opts.kv_tier0_blocks_set) kv_tier.tier0_kv_blocks_cap = opts.kv_tier0_blocks;
        rt->draft_ = std::make_unique<DraftRuntime>();
        if (!opts.speculative.draft_model.empty()) {
            err = "Speculative draft models are not supported with GGUF yet";
            return nullptr;
        }
        rt->session_ = create_gguf_session(opts, loader, kv_tier, engine_max_seqs,
                                           max_batch_tokens, err);
        if (!rt->session_) return nullptr;
        report("building_kv");
        rt->engine_ = std::make_unique<udf::core::MvpEngine>();
        if (auto st = rt->engine_->initialize(cfg, rt->session_->model_weights(),
                                             rt->session_.get(), max_batch_tokens,
                                             engine_max_seqs, opts.max_seq_len);
            !st.ok()) {
            err = "MvpEngine init failed: " + st.message();
            return nullptr;
        }
        const bool kv_tiered = rt->session_->arena_telemetry().kv_tiering_active;
        udf::core::SchedulerConfig scfg;
        scfg.max_active_seqs = opts.max_concurrency;
        scfg.engine_max_seqs = engine_max_seqs;
        scfg.max_waiting_requests = 128U;
        scfg.max_seq_len = opts.max_seq_len;
        scfg.prefill_chunk_size = opts.prefill_chunk;
        scfg.decode_steps_per_prefill_chunk = 4U;
        scfg.align_decode_buckets = (rt->session_->backend_name() == "cuda");
        scfg.enable_radix_cache = opts.enable_radix_cache && !kv_tiered;
        scfg.eos_token_id = rt->tokenizer_->eos_token_id();
        scfg.im_end_token_id = rt->tokenizer_->im_end_token_id();
        rt->scheduler_ = std::make_unique<udf::core::ContinuousScheduler>();
        if (auto st = rt->scheduler_->initialize(scfg, rt->engine_.get()); !st.ok()) {
            err = "Scheduler init failed: " + st.message();
            return nullptr;
        }
        rt->model_id_ = opts.served_model_name.empty() ? dir.filename().string()
                                                       : opts.served_model_name;
        rt->chat_kind_ = loader.chat_template_kind();
        read_text(opts.profile_path, rt->profile_json_);
        auto& h = rt->health_;
        h.backend = rt->session_->backend_name();
        h.model = rt->model_id_;
        h.vram_used_mb = static_cast<double>(rt->session_->allocated_device_bytes()) /
                         (1024.0 * 1024.0);
        h.vram_budget_mb = static_cast<double>(rt->session_->wired_budget_bytes()) /
                           (1024.0 * 1024.0);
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
        }
        {
            const auto arena = rt->session_->arena_telemetry();
            h.kv_tiering_active = arena.kv_tiering_active;
            h.kv_sparse_active = arena.kv_sparse_active;
            h.kv_disk_read_bytes = arena.kv_disk_read_bytes;
            h.kv_swaps_out = arena.kv_tier_swaps_out;
            h.kv_swaps_in = arena.kv_tier_swaps_in;
        }
        rt->engine_max_seqs_ = engine_max_seqs;
        report("ready");
        rt->start_engine(server);
        return rt;
    }

    std::string tok_json;
    std::string tok_cfg_json;
    if (!read_text(dir / "tokenizer.json", tok_json)) {
        err = "Missing tokenizer.json in " + rt->model_dir_;
        return nullptr;
    }
    read_text(dir / "tokenizer_config.json", tok_cfg_json);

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

    const std::uint32_t engine_max_seqs = (opts.max_concurrency < 8U)
                                              ? (opts.max_concurrency + 1U)
                                              : opts.max_concurrency;
    const std::uint32_t max_batch_tokens =
        std::max<std::uint32_t>({opts.prefill_chunk, engine_max_seqs, 7U});

    rt->draft_ = std::make_unique<DraftRuntime>();
    if (auto st = rt->draft_->load(opts.speculative, rt->model_dir_, loader.config(),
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
    if (opts.kv_tier0_blocks_set) kv_tier.tier0_kv_blocks_cap = opts.kv_tier0_blocks;

    report("loading_weights");
    rt->session_ = create_session(opts_in, loader, kv_tier, engine_max_seqs, max_batch_tokens, err);
    if (!rt->session_) return nullptr;

    report("building_kv");
    rt->engine_ = std::make_unique<udf::core::MvpEngine>();
    if (auto st = rt->engine_->initialize(loader.config(), rt->session_->model_weights(),
                                          rt->session_.get(), max_batch_tokens, engine_max_seqs,
                                          opts.max_seq_len);
        !st.ok()) {
        err = "MvpEngine init failed: " + st.message();
        return nullptr;
    }

    const bool kv_tiered = rt->session_->arena_telemetry().kv_tiering_active;
    udf::core::SchedulerConfig scfg;
    scfg.max_active_seqs = opts.max_concurrency;
    scfg.engine_max_seqs = engine_max_seqs;
    scfg.max_waiting_requests = 128U;
    scfg.max_seq_len = opts.max_seq_len;
    scfg.prefill_chunk_size = opts.prefill_chunk;
    scfg.decode_steps_per_prefill_chunk = 4U;
    scfg.align_decode_buckets = (rt->session_->backend_name() == "cuda");
    scfg.enable_radix_cache = opts.enable_radix_cache && !kv_tiered;
    scfg.eos_token_id = rt->tokenizer_->eos_token_id();
    scfg.im_end_token_id = rt->tokenizer_->im_end_token_id();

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

    rt->model_id_ = opts.served_model_name.empty() ? dir.filename().string()
                                                      : opts.served_model_name;
    rt->chat_kind_ =
        udf::core::detect_chat_template(loader.config().model_name, tok_cfg_json);
    read_text(opts.profile_path, rt->profile_json_);

    auto& h = rt->health_;
    h.backend = rt->session_->backend_name();
    h.model = rt->model_id_;
    h.vram_used_mb = static_cast<double>(rt->session_->allocated_device_bytes() +
                                         rt->draft_->reserved_device_bytes) /
                     (1024.0 * 1024.0);
    h.vram_budget_mb = static_cast<double>(rt->draft_->session && rt->draft_->joint_device_budget_bytes
                                               ? rt->draft_->joint_device_budget_bytes
                                               : rt->session_->wired_budget_bytes()) /
                       (1024.0 * 1024.0);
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
    }
    {
        const auto arena = rt->session_->arena_telemetry();
        h.kv_tiering_active = arena.kv_tiering_active;
        h.kv_sparse_active = arena.kv_sparse_active;
        h.kv_disk_read_bytes = arena.kv_disk_read_bytes;
        h.kv_swaps_out = arena.kv_tier_swaps_out;
        h.kv_swaps_in = arena.kv_tier_swaps_in;
        if (arena.kv_tiering_active) rt->fidelity_.set_reason(udf::core::kFidelityColdKvInt8);
        if (arena.kv_sparse_active) rt->fidelity_.set_reason(udf::core::kFidelitySparseAttention);
    }

    rt->engine_max_seqs_ = engine_max_seqs;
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
