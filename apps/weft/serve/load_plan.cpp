#include "serve/load_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>

#include "serve/json_util.hpp"
#include "udf/backends/compute_backend.hpp"
#include "udf/core/chat_template.hpp"
#include "gguf_split_support.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/kv_tier_manager.hpp"
#include "udf/core/model_advisor.hpp"
#include "udf/core/multi_gpu_planner.hpp"
#include "udf/core/multi_gpu_topology.hpp"
#include "udf/core/paged_kv_layout.hpp"
#include "udf/pal/mapped_file.hpp"
#include "udf/pal/sys_probe.hpp"
#include "weft_commands.hpp"

namespace weft {

namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint32_t kMaxContext = 1U << 20;
constexpr std::uint32_t kMinContext = 64U;

std::string fmt_mib(std::uint64_t bytes) {
    const double mib = static_cast<double>(bytes) / static_cast<double>(kMiB);
    char buf[48];
    if (std::fabs(mib - std::round(mib)) < 0.05) {
        std::snprintf(buf, sizeof(buf), "%.0f", mib);
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f", mib);
    }
    return buf;
}

bool cuda_available_for(const ServeCliOptions& opts) {
    return opts.backend == "cuda" ||
           (opts.backend == "auto" && udf::backends::is_cuda_device_available());
}

std::string backend_name_for(const ServeCliOptions& opts, bool cuda) {
    if (opts.backend == "cpu") return "cpu";
    if (opts.backend == "cuda" || cuda) return "cuda";
    if (opts.backend == "metal" || udf::backends::is_metal_device_available()) return "metal";
    return "cpu";
}

std::string lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string companion_mmproj_path(const std::filesystem::path& model_file,
                                  const udf::core::ModelConfig& cfg,
                                  const ServeCliOptions& opts) {
    if (!opts.mmproj_path.empty()) return opts.mmproj_path;
    const std::string name = lower_ascii(cfg.model_name);
    if (name.find("qwen2vl") == std::string::npos) return {};
    std::error_code ec;
    std::vector<std::filesystem::path> found;
    for (const auto& entry :
         std::filesystem::directory_iterator(model_file.parent_path(), ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) || entry.path().extension() != ".gguf") continue;
        if (lower_ascii(entry.path().filename().string()).find("mmproj") != std::string::npos) {
            found.push_back(entry.path());
        }
    }
    if (found.empty()) return {};
    std::sort(found.begin(), found.end());
    return found.front().string();
}

}  // namespace

void probe_host_memory_for_load(const ServeCliOptions& opts, std::uint64_t& total_bytes,
                                std::uint64_t& available_bytes) {
    total_bytes = 0;
    available_bytes = 0;
    if (auto sys = udf::pal::create_sys_probe()) {
        if (auto mem = sys->probe_host_memory(); mem.ok()) {
            total_bytes = mem.value().total_ram_bytes;
            available_bytes = mem.value().available_ram_bytes;
        }
    }
    if (total_bytes == 0 && !opts.profile_path.empty()) {
        std::string ptxt;
        if (read_text_file(opts.profile_path, ptxt)) {
            total_bytes = udf::core::advisor_hardware_from_profile_json(ptxt).ram_bytes;
        }
    }
}

bool prepare_load_options(ServeCliOptions& opts, PreparedLoad& out, std::string& err,
                          std::uint64_t reclaimed_device_bytes) {
    err.clear();
    out = PreparedLoad{};
    if (opts.max_concurrency < 1U || opts.max_concurrency > 16U) {
        err = "max_concurrency must be between 1 and 16";
        return false;
    }
    std::string rope_mode =
        opts.rope_scaling.empty() || opts.rope_scaling == "auto" ? "yarn" : opts.rope_scaling;
    if (rope_mode == "none") rope_mode = "off";
    if (rope_mode != "yarn" && rope_mode != "linear" && rope_mode != "off") {
        err = "rope_scaling must be auto, yarn, linear or off";
        return false;
    }
    if (opts.allow_extended_context && rope_mode == "off") {
        err = "allow_extended_context requires rope_scaling yarn or linear";
        return false;
    }
    opts.rope_scaling = rope_mode;
    std::string thinking_mode = opts.thinking_mode.empty() ? "auto" : opts.thinking_mode;
    if (thinking_mode == "true") thinking_mode = "on";
    if (thinking_mode == "false") thinking_mode = "off";
    if (thinking_mode != "auto" && thinking_mode != "on" && thinking_mode != "off") {
        err = "thinking must be auto, on or off";
        return false;
    }
    opts.thinking_mode = thinking_mode;
    if (opts.kv_tier0_blocks_set && opts.kv_tier0_blocks > (1U << 20)) {
        err = "kv_tier0_blocks must be between 0 and 1048576";
        return false;
    }
    if (opts.ram_kv_budget_bytes > (1ULL << 44)) {
        err = "ram_kv_budget_mb is out of range";
        return false;
    }
    if (opts.kv_sparse_offload != udf::core::KvSparseOffloadMode::Off &&
        (opts.kv_sparse_topk == 0U || opts.kv_sparse_topk > 4096U)) {
        err = "kv_sparse_topk must be between 1 and 4096";
        return false;
    }

    out.cuda_backend = cuda_available_for(opts);

    // Resolve the hardware profile once so planning sees the real ceiling.
    if (opts.profile_path.empty()) {
        opts.profile_path = resolve_or_auto_profile("", false);
    }
    std::uint64_t stale_profile_budget = 0;
    if (!opts.profile_path.empty()) {
        std::string txt;
        if (read_text_file(opts.profile_path, txt)) {
            stale_profile_budget =
                udf::core::advisor_hardware_from_profile_json(txt).device_budget_bytes;
        }
    }
    auto mgpu_pol_res = udf::core::parse_multi_gpu_cli_policy(
        opts.gpus, opts.tensor_split, opts.disable_p2p);
    if (!mgpu_pol_res.ok()) {
        err = mgpu_pol_res.status().message();
        return false;
    }
    out.disable_p2p = mgpu_pol_res.value().disable_p2p;

    std::uint64_t live_ceiling = 0;
    if (out.cuda_backend && udf::backends::is_cuda_device_available()) {
        auto sel_res = udf::backends::resolve_cuda_gpu_selection(mgpu_pol_res.value());
        if (!sel_res.ok()) {
            if (opts.backend == "cuda" || opts.gpus != "auto" || !opts.tensor_split.empty()) {
                err = sel_res.status().message();
                return false;
            }
        } else {
            const auto& sel = sel_res.value();
            std::uint64_t selected_safe = 0;
            std::uint64_t selected_total = 0;
            for (const auto& d : sel.eligible_devices) {
                out.gpu_device_indices.push_back(d.device_id);
                selected_total += d.total_vram_bytes;
            }
            const auto stage_budgets = udf::core::compute_multi_gpu_stage_budgets(
                sel.eligible_devices, 0ULL, sel.normalized_split);
            for (const auto sb : stage_budgets) {
                selected_safe += sb;
            }
            out.gpu_tensor_split = sel.normalized_split;
            if (reclaimed_device_bytes > 0 && selected_safe > 0) {
                selected_safe += reclaimed_device_bytes;
                const std::uint64_t reserve =
                    std::min<std::uint64_t>(512ULL * kMiB * out.gpu_device_indices.size(),
                                            selected_total / 10ULL);
                const std::uint64_t cap =
                    selected_total > reserve ? selected_total - reserve : selected_total;
                selected_safe = std::min(selected_safe, cap);
            }
            live_ceiling = selected_safe;
        }
    } else if (out.cuda_backend) {
        out.gpu_device_indices = mgpu_pol_res.value().explicit_device_ids;
        out.gpu_tensor_split = mgpu_pol_res.value().tensor_split;
    } else if (opts.backend != "cpu") {
        const auto live = udf::backends::probe_live_hardware();
        if (live.available && live.safe_working_set_bytes > 0) {
            std::uint64_t live_safe = live.safe_working_set_bytes;
            if (reclaimed_device_bytes > 0) {
                live_safe += reclaimed_device_bytes;
                if (live.total_bytes > 0) {
                    const std::uint64_t reserve =
                        std::min<std::uint64_t>(512ULL * kMiB, live.total_bytes / 10ULL);
                    const std::uint64_t cap = live.total_bytes > reserve
                                                  ? live.total_bytes - reserve
                                                  : live.total_bytes;
                    live_safe = std::min(live_safe, cap);
                }
            }
            live_ceiling = live_safe;
        }
    }
    // Live hardware probing is the single source of truth for free VRAM; stale profile.json
    // must never clamp an idle GPU downward. Only fall back to profile_budget if live probe fails.
    std::uint64_t profile_budget =
        live_ceiling > 0 ? live_ceiling : stale_profile_budget;
    if (opts.vram_budget_bytes > 0) {
        profile_budget =
            (live_ceiling > 0) ? std::min(opts.vram_budget_bytes, live_ceiling)
                               : opts.vram_budget_bytes;
    }
    out.device_budget_bytes = profile_budget;
    if (opts.vram_budget_bytes > 0 && profile_budget > 0 &&
        profile_budget < opts.vram_budget_bytes) {
        out.adjustments.push_back(LoadAdjustment{
            "vram_budget_mib", fmt_mib(opts.vram_budget_bytes), fmt_mib(profile_budget),
            "clamped_by_live_vram",
            "Requested VRAM budget exceeds the live safe working set"});
    }
    if (profile_budget > 0) opts.vram_budget_bytes = profile_budget;

    out.tiered_active = opts.kv_tiered || opts.ram_kv_budget_bytes > 0 ||
                        (opts.kv_tier0_blocks_set && opts.kv_tier0_blocks > 0) ||
                        !opts.kv_cache_dir.empty() ||
                        opts.kv_sparse_offload != udf::core::KvSparseOffloadMode::Off;

    // Resolve KV precision exactly as the backend session will consume it.
    if (opts.kv_type == "fp16") {
        out.kv_quant = udf::core::KvCacheQuant::Fp16;
    } else if (opts.kv_type == "q8_0" || opts.kv_type == "q8") {
        if (!out.cuda_backend) {
            err = "Q8_0 KV cache requires the CUDA backend";
            return false;
        }
        out.kv_quant = udf::core::KvCacheQuant::Q8_0;
    } else if (opts.kv_type == "k8v4" || opts.kv_type == "q8q4") {
        out.kv_quant = udf::core::KvCacheQuant::K8V4;
    } else if (opts.kv_type == "q4_0" || opts.kv_type == "q4") {
        out.kv_quant = udf::core::KvCacheQuant::Q4_0;
    } else {
        const bool auto_q8 =
            out.cuda_backend &&
            (opts.max_concurrency >= 4U ||
             (opts.max_seq_len_set && opts.max_seq_len >= 8192U) || out.tiered_active);
        out.kv_quant = auto_q8 ? udf::core::KvCacheQuant::Q8_0 : udf::core::KvCacheQuant::Fp16;
    }
    opts.kv_quant = out.kv_quant;

    if (opts.kv_sparse_offload != udf::core::KvSparseOffloadMode::Off) {
        if (out.kv_quant != udf::core::KvCacheQuant::Fp16) {
            err = "kv_sparse_offload=int8 requires kv_type=fp16 (" +
                  std::string(udf::core::kv_cache_quant_name(out.kv_quant)) +
                  " KV is incompatible; Q8_0/K8V4 not supported with sparse offload)";
            return false;
        }
        if (opts.kv_tiered) {
            err = "kv_sparse_offload=int8 cannot be combined with tiered KV (HiRadix)";
            return false;
        }
        if (out.cuda_backend && opts.enable_radix_cache) {
            opts.enable_radix_cache = false;
            out.adjustments.push_back(LoadAdjustment{
                "radix_enabled", "true", "false", "sparse_kv_disables_radix",
                "Mode B int8 sparse KV requires the Radix prefix cache to be disabled"});
        }
    }
    if (out.tiered_active && !out.cuda_backend && opts.enable_radix_cache) {
        opts.enable_radix_cache = false;
        out.adjustments.push_back(LoadAdjustment{
            "radix_enabled", "true", "false", "tiered_kv_disables_radix",
            "Tiered KV disables the Radix prefix cache on non-CUDA backends"});
    }

    // Dedicated CUDA Graph pad slot is only needed when max_concurrency is not already
    // a Graph bucket and an all-active non-bucket batch has no idle slot to borrow.
    const bool needs_pad_slot =
        out.cuda_backend && opts.enable_cuda_graphs && opts.max_concurrency < 8U &&
        opts.max_concurrency != 1U && opts.max_concurrency != 2U &&
        opts.max_concurrency != 4U;
    out.engine_max_seqs = opts.max_concurrency + (needs_pad_slot ? 1U : 0U);
    return true;
}

ModelLoadPlanResult plan_model_load(const ServeCliOptions& opts, const PreparedLoad& prepared,
                                    const ModelLoadSpec& spec) {
    ModelLoadPlanResult result;
    const udf::core::ModelConfig& base = spec.base_cfg;
    const std::uint32_t native = std::clamp<std::uint32_t>(base.max_position_embeddings, 64U,
                                                           kMaxContext);
    const std::uint32_t requested = opts.max_seq_len_set ? opts.max_seq_len : 0U;
    const bool extend = opts.allow_extended_context && requested >= kMinContext && requested > native;
    const std::uint32_t ceiling = extend ? std::min(requested, kMaxContext) : native;
    udf::core::ModelConfig planning_cfg = base;
    planning_cfg.max_position_embeddings = ceiling;
    const std::uint32_t max_batch_tokens =
        std::max<std::uint32_t>({opts.prefill_chunk, prepared.engine_max_seqs, 7U});
    const std::uint32_t tier0_cap = opts.kv_tier0_blocks_set ? opts.kv_tier0_blocks : 0U;

    if (spec.is_gguf && prepared.cuda_backend) {
        GgufOffloadPlan plan = plan_gguf_offload(
            planning_cfg, spec.layout, requested, prepared.device_budget_bytes,
            spec.host_total_bytes, spec.host_available_bytes, prepared.tiered_active,
            opts.ram_kv_budget_bytes, prepared.engine_max_seqs, max_batch_tokens, opts.gpu_layers,
            prepared.kv_quant, tier0_cap,
            opts.hot_expert_slots_set ? opts.hot_expert_slots : 0U, native);
        if (!plan.feasible) {
            result.ok = false;
            result.error = plan.error.empty() ? "GGUF load plan is not feasible" : plan.error;
            return result;
        }
        if (plan.hybrid && opts.kv_sparse_offload != udf::core::KvSparseOffloadMode::Off) {
            result.ok = false;
            result.error = "kv_sparse_offload=int8 cannot be combined with hybrid GPU/CPU offload";
            return result;
        }
        result.hybrid = plan.hybrid;
        result.moe_hybrid = plan.moe_hybrid;
        result.gpu_lm_head = plan.gpu_lm_head;
        result.gpu_layers = static_cast<std::int32_t>(plan.gpu_layers);
        result.hot_expert_slots = plan.hot_expert_slots;
        result.gpu_weights_bytes = plan.gpu_weights_bytes;
        result.host_weights_bytes = plan.host_weights_bytes;
        result.host_kv_bytes = plan.host_kv_bytes;
        result.context.max_seq_len = plan.max_seq_len;
        result.context.model_max_context = plan.model_max_context;
        result.context.native_max_seq_len = plan.native_max_seq_len;
        result.context.requested_max_seq_len = plan.requested_max_seq_len;
        result.context.auto_selected = plan.auto_selected;
        result.context.rope_extended = plan.rope_extended;
        result.context.kv_tier0_blocks = plan.kv_tier0_blocks;
        result.context.adjustments = std::move(plan.adjustments);
    } else {
        result.context = plan_context_window(
            planning_cfg, requested, prepared.device_budget_bytes, spec.weight_bytes,
            prepared.tiered_active, opts.ram_kv_budget_bytes, prepared.engine_max_seqs,
            prepared.kv_quant, native, tier0_cap);
        if (result.context.max_seq_len == 0) {
            result.ok = false;
            result.error = "Context planner returned an invalid window";
            return result;
        }
    }

    result.final_cfg = base;
    const bool rope_extended = result.context.max_seq_len > native;
    result.context.model_max_context = rope_extended ? result.context.max_seq_len : native;
    result.context.native_max_seq_len = native;
    result.context.requested_max_seq_len = requested >= kMinContext ? requested : 0U;
    result.context.rope_extended = rope_extended;
    if (rope_extended) {
        result.final_cfg.max_position_embeddings = result.context.max_seq_len;
        udf::core::RopeScaling rs;
        rs.kind = opts.rope_scaling == "linear" ? udf::core::RopeScalingKind::Linear
                                                : udf::core::RopeScalingKind::Yarn;
        rs.factor = static_cast<float>(result.context.max_seq_len) /
                    static_cast<float>(native);
        rs.original_max_position_embeddings = native;
        rs.beta_fast = 32.0f;
        rs.beta_slow = 1.0f;
        result.final_cfg.rope_scaling = rs;
    }
    return result;
}

LoadReceipt preview_load_receipt(const ServeCliOptions& opts_in, const std::string& model_dir,
                                 std::uint64_t reclaimed_device_bytes) {
    LoadReceipt out;
    ServeCliOptions opts = opts_in;
    PreparedLoad prepared;
    std::string err;
    if (!prepare_load_options(opts, prepared, err, reclaimed_device_bytes)) {
        out.error = err;
        return out;
    }
    const std::filesystem::path path(model_dir);
    ModelLoadSpec spec;
    std::error_code ec;
    if (std::filesystem::is_regular_file(path, ec) && path.extension() == ".gguf") {
        MappedGgufSet gguf_set;
        if (auto st = map_gguf_set_ro(model_dir, gguf_set, /*log_redirect=*/false); !st.ok()) {
            out.error = "Failed to mmap GGUF: " + st.message();
            return out;
        }
        udf::core::GgufModelLoader loader;
        if (auto st = open_gguf_model_from_set(gguf_set, loader, /*log_skipped=*/false); !st.ok()) {
            out.error = "Failed to parse GGUF: " + st.message();
            return out;
        }
        spec.is_gguf = true;
        spec.base_cfg = loader.config();
        for (const auto& t : loader.reader().tensors()) spec.weight_bytes += t.byte_size;
        const std::string companion = companion_mmproj_path(path, spec.base_cfg, opts);
        if (!companion.empty()) {
            std::error_code sz_ec;
            const auto sz = std::filesystem::file_size(companion, sz_ec);
            if (!sz_ec) spec.weight_bytes += static_cast<std::uint64_t>(sz);
        }
        if (prepared.cuda_backend) {
            spec.layout = gguf_weight_layout(loader);
            probe_host_memory_for_load(opts, spec.host_total_bytes, spec.host_available_bytes);
        }
    } else {
        auto opener = [](const std::string& file)
            -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
            auto r = udf::pal::open_mapped_file_ro(file);
            if (!r.ok()) return r.status();
            return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
        };
        udf::core::HfModelLoader loader(opener);
        if (auto st = loader.open(model_dir); !st.ok()) {
            out.error = "Failed to load HF model: " + st.message();
            return out;
        }
        spec.base_cfg = loader.config();
        for (const auto& t : loader.weights().list_tensors()) spec.weight_bytes += t.byte_size;
    }

    ModelLoadPlanResult plan = plan_model_load(opts, prepared, spec);
    if (!plan.ok) {
        out.error = plan.error;
        return out;
    }
    out.ok = true;
    out.backend = backend_name_for(opts, prepared.cuda_backend);
    out.requested_max_seq_len = plan.context.requested_max_seq_len;
    out.effective_max_seq_len = plan.context.max_seq_len;
    out.model_native_max_seq_len = plan.context.native_max_seq_len;
    out.max_concurrency = opts.max_concurrency;
    out.kv_quant = udf::core::kv_cache_quant_name(prepared.kv_quant);
    out.kv_tiered = prepared.tiered_active;
    out.rope_extended = plan.context.rope_extended;
    out.thinking_mode = opts.thinking_mode;
    out.thinking_default =
        udf::core::detect_thinking_model(
            spec.base_cfg.model_name,
            std::filesystem::path(model_dir).filename().string(), "", false) &&
        opts.thinking_mode != "off";
    out.kv_tier0_blocks = plan.context.kv_tier0_blocks;
    out.effective_vram_budget_bytes = prepared.device_budget_bytes;
    out.adjustments = prepared.adjustments;
    out.adjustments.insert(out.adjustments.end(), plan.context.adjustments.begin(),
                           plan.context.adjustments.end());
    return out;
}

}  // namespace weft
