#include "udf/core/model_advisor.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "udf/core/paged_kv_layout.hpp"

namespace udf::core {

namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

std::uint64_t kv_bytes_per_token(const AdvisorModelSpec& s,
                                 KvCacheQuant quant = KvCacheQuant::Fp16) {
    const std::uint64_t layers = std::max<std::uint32_t>(1U, s.layers);
    const std::uint64_t kv_heads = std::max<std::uint32_t>(1U, s.kv_heads);
    const std::uint64_t head_dim = std::max<std::uint32_t>(1U, s.head_dim);
    if (quant == KvCacheQuant::Q8_0) {
        const std::size_t half = kv_block_half_bytes(kKvBlockTokens,
                                                     static_cast<std::uint32_t>(kv_heads),
                                                     static_cast<std::uint32_t>(head_dim),
                                                     sizeof(std::uint16_t), quant);
        return 2ULL * layers * half / kKvBlockTokens;
    }
    // K and V, FP16, per layer.
    return 2ULL * 2ULL * layers * kv_heads * head_dim;
}

std::string fmt_budget(std::uint64_t bytes) {
    // Round up to the next 128 MiB so the flag never under-budgets.
    const std::uint64_t step = 128ULL * kMiB;
    const std::uint64_t rounded = ((bytes + step - 1) / step) * step;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%lluMiB",
                  static_cast<unsigned long long>(rounded / kMiB));
    return buf;
}

std::string join_args(const std::vector<std::string>& args) {
    std::string out;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (i) out += " ";
        out += args[i];
    }
    return out;
}

std::uint32_t recommended_ctx_from_budget(std::uint64_t room_bytes, std::uint64_t kv_per_token,
                                          std::uint32_t native_ctx) noexcept {
    if (kv_per_token == 0U || room_bytes == 0U) return 0U;
    const std::uint64_t fit = room_bytes / kv_per_token;
    static constexpr std::uint32_t kLadder[] = {131072, 65536, 32768, 16384, 8192, 4096, 2048};
    const std::uint64_t cap = std::min<std::uint64_t>(fit, native_ctx);
    for (const std::uint32_t step : kLadder) {
        if (cap >= step) return step;
    }
    return 0U;
}

bool has_capability(const AdvisorModelSpec& spec, std::string_view cap) {
    for (const auto& item : spec.capabilities) {
        if (item == cap) return true;
    }
    if (cap == "reasoning" && (spec.id.find("r1") != std::string::npos ||
                               spec.family.find("qwen3") != std::string::npos)) {
        return true;
    }
    if (cap == "coding" && spec.id.find("coder") != std::string::npos) return true;
    if (cap == "thinking" && spec.id.find("qwen3") != std::string::npos) return true;
    return false;
}

}  // namespace

double default_bandwidth_efficiency(std::string_view backend,
                                    std::string_view quant_family) noexcept {
    const bool q4 = quant_family == "q4_k" || quant_family == "q4_0";
    const bool q8 = quant_family == "q8_0";
    if (backend == "cuda") return q4 ? 0.60 : (q8 ? 0.65 : 0.58);
    if (backend == "metal") return q4 ? 0.55 : (q8 ? 0.60 : 0.52);
    if (backend == "cpu") return q4 ? 0.52 : 0.48;
    return q4 ? 0.58 : 0.55;
}

const char* advisor_mode_name(AdvisorMode mode) noexcept {
    switch (mode) {
        case AdvisorMode::FullResident: return "FullResident";
        case AdvisorMode::HeteroMoE: return "HeteroMoE";
        case AdvisorMode::TieredLongContext: return "TieredLongContext";
        case AdvisorMode::NeedsCluster: return "NeedsCluster";
        case AdvisorMode::Unsupported: return "Unsupported";
        case AdvisorMode::HybridOffload: return "HybridOffload";
    }
    return "NeedsCluster";
}

const std::vector<AdvisorModelSpec>& advisor_model_catalog() {
    // 4-bit AWQ/GPTQ resident footprints are measured from the published
    // checkpoints (packed weights + FP16 scales), rounded up slightly.
    static const std::vector<AdvisorModelSpec> catalog = [] {
        std::vector<AdvisorModelSpec> v;
        auto add = [&](const char* id, const char* family, const char* repo, std::uint32_t layers,
                       std::uint32_t hidden, std::uint32_t kv_heads, std::uint32_t head_dim,
                       std::uint32_t ctx, double weights_gib, double params_b, const char* note) {
            AdvisorModelSpec s;
            s.id = id;
            s.family = family;
            s.hf_repo = repo;
            s.layers = layers;
            s.hidden = hidden;
            s.kv_heads = kv_heads;
            s.head_dim = head_dim;
            s.native_context = ctx;
            s.weight_bytes_int4 =
                static_cast<std::uint64_t>(weights_gib * static_cast<double>(kGiB));
            s.active_weight_bytes_int4 = s.weight_bytes_int4;
            s.total_params_b = params_b;
            s.active_params_b = params_b;
            s.note = note;
            v.push_back(std::move(s));
        };
        auto add_moe = [&](const char* id, const char* family, const char* repo,
                           std::uint32_t layers, std::uint32_t hidden, std::uint32_t kv_heads,
                           std::uint32_t head_dim, std::uint32_t ctx, double weights_gib,
                           double active_gib, double params_b, double active_b,
                           const char* note, std::uint32_t experts = 0) {
            add(id, family, repo, layers, hidden, kv_heads, head_dim, ctx, weights_gib, params_b,
                note);
            auto& s = v.back();
            s.moe = true;
            s.moe_experts = experts;
            s.active_weight_bytes_int4 =
                static_cast<std::uint64_t>(active_gib * static_cast<double>(kGiB));
            s.active_params_b = active_b;
        };

        add("qwen2.5-0.5b", "qwen2.5", "Qwen/Qwen2.5-0.5B-Instruct-AWQ", 24, 896, 2, 64, 32768,
            0.4, 0.5, "smallest Qwen2.5; ideal first-run model");
        add("qwen2.5-1.5b", "qwen2.5", "Qwen/Qwen2.5-1.5B-Instruct-AWQ", 28, 1536, 2, 128, 32768,
            1.1, 1.5, "light chat");
        add("qwen2.5-3b", "qwen2.5", "Qwen/Qwen2.5-3B-Instruct-AWQ", 36, 2048, 2, 128, 32768, 2.1,
            3.0, "balanced small model");
        add("qwen2.5-7b", "qwen2.5", "Qwen/Qwen2.5-7B-Instruct-AWQ", 28, 3584, 4, 128, 32768, 4.5,
            7.0, "default 7B workhorse");
        add("qwen2.5-14b", "qwen2.5", "Qwen/Qwen2.5-14B-Instruct-AWQ", 48, 5120, 8, 128, 32768,
            8.5, 14.0, "higher quality 14B");
        add("qwen2.5-32b", "qwen2.5", "Qwen/Qwen2.5-32B-Instruct-AWQ", 64, 5120, 8, 128, 32768,
            18.5, 32.0, "large dense model");
        add("qwen2.5-72b", "qwen2.5", "Qwen/Qwen2.5-72B-Instruct-AWQ", 80, 8192, 8, 128, 32768,
            40.0, 72.0, "flagship dense; cluster territory on 24 GB");
        add("qwen3-8b", "qwen3", "Qwen/Qwen3-8B-AWQ", 36, 4096, 8, 128, 40960, 5.2, 8.0,
            "Qwen3 dense with QK-norm");
        add_moe("qwen3-30b-a3b", "qwen3", "Qwen/Qwen3-30B-A3B-GGUF", 48, 2048, 4, 128, 40960,
                17.322835, 2.235174, 30.5, 3.3,
                "GGUF MoE: 3.3B active, 30B quality (hot experts in VRAM, cold experts on CPU)",
                128);
        add("llama3.1-8b", "llama3.1", "meta-llama/Llama-3.1-8B-Instruct", 32, 4096, 8, 128,
            131072, 5.2, 8.0, "128K context, llama3 RoPE scaling");
        add("llama3.3-70b", "llama3.3", "meta-llama/Llama-3.3-70B-Instruct", 80, 8192, 8, 128,
            131072, 40.0, 70.0, "flagship dense, 128K context");
        add("mistral-7b", "mistral", "mistralai/Mistral-7B-Instruct-v0.3", 32, 4096, 8, 128, 32768,
            4.4, 7.0, "dense GQA, [INST] template");
        add_moe("mixtral-8x7b", "mixtral", "mistralai/Mixtral-8x7B-Instruct-v0.1", 32, 4096, 8,
                128, 32768, 23.0, 6.0, 46.7, 12.9, "sparse MoE, w1/w2/w3 layout", 8);
        add_moe("mixtral-8x22b", "mixtral", "mistralai/Mixtral-8x22B-Instruct-v0.1", 56, 6144, 8,
                128, 65536, 42.0, 8.5, 141.0, 39.0, "large sparse MoE", 8);
        auto set_caps = [&](const char* id, std::vector<std::string> caps, bool vision = false,
                            const char* mmproj = "", double mmproj_gib = 0.0) {
            for (auto& s : v) {
                if (s.id != id) continue;
                s.capabilities = std::move(caps);
                s.vision = vision;
                if (mmproj && *mmproj) s.mmproj_filename = mmproj;
                s.mmproj_bytes = static_cast<std::uint64_t>(
                    mmproj_gib * static_cast<double>(kGiB));
            }
        };
        set_caps("qwen2.5-0.5b", {"general"});
        set_caps("qwen2.5-1.5b", {"general"});
        set_caps("qwen2.5-3b", {"general", "coding"});
        set_caps("qwen2.5-7b", {"general", "coding"});
        set_caps("qwen2.5-14b", {"general", "coding"});
        set_caps("qwen2.5-32b", {"general", "coding"});
        set_caps("qwen2.5-72b", {"general", "coding", "long_context"});
        set_caps("qwen3-8b", {"general", "thinking", "reasoning", "coding", "long_context"});
        set_caps("qwen3-30b-a3b", {"general", "thinking", "reasoning", "coding"});
        set_caps("llama3.1-8b", {"general", "long_context"});
        set_caps("llama3.3-70b", {"general", "thinking", "long_context"});
        set_caps("mistral-7b", {"general"});
        set_caps("mixtral-8x7b", {"general"});
        set_caps("mixtral-8x22b", {"general", "thinking"});

        // Current-generation dense / coder / reasoning / vision checkpoints covering
        // 8 GB, 12 GB, 16 GB, 24 GB and 48 GB+ machines.
        add("qwen3-4b", "qwen3", "Qwen/Qwen3-4B-GGUF", 36, 2560, 8, 128, 40960, 2.5, 4.0,
            "compact Qwen3 thinking model for 8-12 GB targets");
        add("qwen3-14b", "qwen3", "Qwen/Qwen3-14B-GGUF", 40, 5120, 8, 128, 40960, 9.3, 14.8,
            "Qwen3 14B dense with thinking");
        add("qwen3-32b", "qwen3", "Qwen/Qwen3-32B-GGUF", 64, 5120, 8, 128, 40960, 20.5, 32.8,
            "Qwen3 32B flagship for 48 GB+");
        add("qwen2.5-vl-7b", "qwen2.5-vl", "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF", 28, 3584, 4,
            128, 32768, 5.2, 7.6, "Qwen2.5-VL multimodal 7B");
        add("qwen2.5-coder-7b", "qwen2.5-coder", "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", 28, 3584,
            4, 128, 32768, 4.4, 7.6, "coding specialist 7B");
        add("qwen2.5-coder-14b", "qwen2.5-coder", "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF", 48, 5120,
            8, 128, 32768, 8.4, 14.7, "coding specialist 14B");
        add("deepseek-r1-distill-qwen-7b", "deepseek-r1", "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
            28, 3584, 4, 128, 32768, 4.4, 7.6, "R1 distilled reasoning 7B");
        add("deepseek-r1-distill-qwen-14b", "deepseek-r1",
            "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF", 48, 5120, 8, 128, 32768, 8.4, 14.7,
            "R1 distilled reasoning 14B");
        for (auto& s : v) {
            if (s.quant_family.empty()) s.quant_family = "q4_k";
        }
        set_caps("qwen3-4b", {"general", "thinking", "reasoning", "coding", "long_context"});
        set_caps("qwen3-14b", {"general", "thinking", "reasoning", "coding", "long_context"});
        set_caps("qwen3-32b", {"general", "thinking", "reasoning", "coding", "long_context"});
        set_caps("qwen2.5-vl-7b", {"general", "vision", "long_context"}, true,
                 "mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf", 1.2);
        set_caps("qwen2.5-coder-7b", {"general", "coding", "coder", "long_context"});
        set_caps("qwen2.5-coder-14b", {"general", "coding", "coder", "long_context"});
        set_caps("deepseek-r1-distill-qwen-7b", {"general", "thinking", "reasoning"});
        set_caps("deepseek-r1-distill-qwen-14b", {"general", "thinking", "reasoning"});

        // Keep the catalogue honest: only list checkpoints this engine can actually
        // load and infer. The safetensors loader accepts 4-bit AWQ/GPTQ weights and
        // the GGUF loader accepts dense / VL / MoE GGUF (Sprint 6J adds MoE hot/cold
        // expert orchestration). The entries below point at unquantized BF16 repos,
        // so mark them unloadable instead of advertising a launch that would fail.
        auto mark_unsupported = [&](const char* id, const char* reason) {
            for (auto& s : v) {
                if (s.id == id) {
                    s.engine_supported = false;
                    s.unsupported_reason = reason;
                }
            }
        };
        mark_unsupported("llama3.1-8b", "unquantized BF16 safetensors; engine requires 4-bit AWQ/GPTQ");
        mark_unsupported("llama3.3-70b", "unquantized BF16 safetensors; engine requires 4-bit AWQ/GPTQ");
        mark_unsupported("mistral-7b", "unquantized BF16 safetensors; engine requires 4-bit AWQ/GPTQ");
        mark_unsupported("mixtral-8x7b", "unquantized BF16 safetensors; engine requires 4-bit AWQ/GPTQ");
        mark_unsupported("mixtral-8x22b", "unquantized BF16 safetensors; engine requires 4-bit AWQ/GPTQ");
        add_moe("qwen3-235b-a22b", "qwen3", "Qwen/Qwen3-235B-A22B-GGUF", 94, 4096, 4, 128,
                40960, 122.0, 12.0, 235.0, 22.0,
                "GGUF MoE flagship: 22B active, 235B quality (multi-GPU hot experts + host cold RAM)",
                128);
        set_caps("qwen3-235b-a22b", {"general", "thinking", "reasoning", "coding"});
        v.back().quant_family = "q4_k";
        return v;
    }();
    return catalog;
}

AdvisorCandidate advise_model(const AdvisorModelSpec& spec, const AdvisorHardware& hw) {
    AdvisorCandidate c;
    c.model_id = spec.id;
    c.hf_repo = spec.hf_repo;
    c.note = spec.note;
    c.capabilities = spec.capabilities;
    c.needs_mmproj = spec.vision && !spec.mmproj_filename.empty();
    c.mmproj_filename = c.needs_mmproj ? spec.mmproj_filename : std::string();

    const std::uint64_t kv_per_token = kv_bytes_per_token(spec, KvCacheQuant::Fp16);
    const std::uint64_t kv_per_token_q8 = kv_bytes_per_token(spec, KvCacheQuant::Q8_0);
    c.kv_bytes_per_token_fp16 = kv_per_token;
    c.kv_bytes_per_token_q8 = kv_per_token_q8;
    const std::uint64_t budget = hw.device_budget_bytes > 0 ? hw.device_budget_bytes : hw.ram_bytes;
    const double gpu_bw = hw.device_bw_gbps > 0.0 ? hw.device_bw_gbps : 20.0;
    const double cpu_bw = hw.cpu_bw_gbps > 0.0 ? hw.cpu_bw_gbps : 10.0;
    // A calibrated machine uses its measured bandwidth efficiency; otherwise a
    // conservative per-backend default replaces the old optimistic 0.80 ceiling.
    const double eff = hw.calibrated && hw.empirical_bw_efficiency > 0.02
                           ? std::min(1.0, std::max(0.05, hw.empirical_bw_efficiency))
                           : default_bandwidth_efficiency(hw.backend, spec.quant_family);
    c.calibrated = hw.calibrated && hw.empirical_bw_efficiency > 0.02;
    c.effective_efficiency = eff;

    // Context-First joint planning: reserve a Q8_0 active-context floor before sizing
    // GPU layers / hot experts. Coding/Agent and MoE models prefer 16K; others 8K.
    const bool agent_model =
        spec.moe || has_capability(spec, "coding") || has_capability(spec, "reasoning") ||
        spec.family.find("qwen3") != std::string::npos;
    const std::uint32_t floor_raw = agent_model ? 16384U : 8192U;
    const std::uint32_t context_floor = std::min(floor_raw, spec.native_context);
    const std::uint64_t disk_cache_bytes = std::min<std::uint64_t>(
        hw.disk_cache_budget_bytes > 0
            ? hw.disk_cache_budget_bytes
            : (hw.disk_free_bytes / 10ULL),
        32ULL * kGiB);
    c.context_floor = context_floor;
    c.kv_type = "q8_0";
    c.disk_kv_mb = disk_cache_bytes / kMiB;
    c.ram_kv_mb = 512ULL;
    c.pooled_kv_tokens = context_floor;

    // Headroom for the runtime: tokenizer, activations, workspace.
    const std::uint64_t runtime_overhead = 256ULL * kMiB;
    const std::uint64_t weights_total = spec.weight_bytes_int4 + spec.mmproj_bytes;
    if (!spec.engine_supported) {
        c.mode = AdvisorMode::Unsupported;
        c.resident_bytes = 0;
        c.offloaded_bytes = weights_total;
        c.decode_tok_s = 0.0;
        c.prefill_tok_s = 0.0;
        c.safe_context = 0;
        c.kv_mode = "unsupported";
        c.note += "; not loadable by this engine: " + spec.unsupported_reason;
        return c;
    }
    // Nothing may be staged through host RAM beyond 80% of physical memory: a
    // 42 GiB MoE cannot be "offloaded" onto a 24 GiB machine.
    const std::uint64_t usable_ram = (hw.ram_bytes / 10U) * 8U;
    const bool weights_fit = weights_total + runtime_overhead < budget;
    const bool active_fits = spec.active_weight_bytes_int4 + runtime_overhead < budget;
    const bool ram_feasible =
        usable_ram == 0U || spec.weight_bytes_int4 + runtime_overhead <= usable_ram;

    // Sparse MoE only streams the active experts + shared layers + lm_head per
    // token; a dense model streams every weight.
    const std::uint64_t decode_traffic =
        spec.moe ? spec.active_weight_bytes_int4 : spec.weight_bytes_int4;
    const double traffic_gb = static_cast<double>(decode_traffic) / 1.0e9;
    // Measured 24 GB class full-GPU decode of fine-grained GGUF MoE (Qwen3-30B-A3B)
    // lands near 47 tok/s. Sparse dispatch caps effective burst efficiency below dense
    // calibration and applies a measured kernel factor on the active-weight roofline.
    const double moe_full_factor =
        (spec.moe && spec.moe_experts >= 32U)
            ? 0.2229 * std::min(1.0, 0.57 / std::max(eff, 0.05))
            : 1.0;

    if (weights_fit) {
        const std::uint64_t kv_budget =
            budget > weights_total + runtime_overhead ? budget - weights_total - runtime_overhead
                                                      : 0;
        const std::uint32_t rec_ctx =
            recommended_ctx_from_budget(kv_budget, kv_per_token, spec.native_context);
        const std::uint32_t rec_ctx_q8 =
            recommended_ctx_from_budget(kv_budget, kv_per_token_q8, spec.native_context);
        c.safe_context_q8 = rec_ctx_q8;
        if (rec_ctx >= 2048U) {
            c.mode = AdvisorMode::FullResident;
            c.resident_bytes = weights_total;
            c.offloaded_bytes = 0;
            // Decode is bandwidth bound: one pass over the per-token working set.
            c.decode_tok_s = eff * gpu_bw / std::max(traffic_gb, 1.0e-6) * moe_full_factor;
            c.prefill_tok_s = c.decode_tok_s * 8.0;
            c.safe_context = rec_ctx;
            c.kv_mode = "resident";
            c.tiered_kv = false;
            c.gpu_layers = spec.layers;
            c.pooled_kv_tokens = c.safe_context_q8;
            c.ram_kv_mb = 0;
            c.disk_kv_mb = 0;
        } else if (hw.nvme_hot_kv) {
            c.mode = AdvisorMode::TieredLongContext;
            c.resident_bytes = weights_total;
            c.offloaded_bytes = 0;
            c.decode_tok_s = eff * gpu_bw / std::max(traffic_gb, 1.0e-6) * moe_full_factor;
            c.prefill_tok_s = c.decode_tok_s * 8.0;
            c.safe_context = std::min<std::uint32_t>(spec.native_context, 32768U);
            c.safe_context_q8 = c.safe_context;
            c.kv_mode = "tiered";
            c.tiered_kv = true;
            c.gpu_layers = spec.layers;
            const std::uint64_t per_block = static_cast<std::uint64_t>(spec.layers) *
                                            kv_per_token_q8 * kKvBlockTokens;
            const std::uint64_t total_blocks =
                static_cast<std::uint64_t>(c.safe_context) / kKvBlockTokens;
            const std::uint64_t tier0_fit =
                per_block > 0 ? std::max<std::uint64_t>(32ULL, kv_budget / per_block) : 32ULL;
            c.tier0_blocks = static_cast<std::uint32_t>(
                std::min<std::uint64_t>({total_blocks, tier0_fit, 4096ULL}));
            const std::uint64_t ram_blocks = per_block > 0 ? c.ram_kv_mb * kMiB / per_block : 0;
            const std::uint64_t disk_blocks = per_block > 0 ? disk_cache_bytes / per_block : 0;
            c.pooled_kv_tokens =
                (static_cast<std::uint64_t>(c.tier0_blocks) + ram_blocks + disk_blocks) *
                kKvBlockTokens;
            c.note += "; long context via tiered KV";
        } else {
            c.mode = AdvisorMode::TieredLongContext;
            c.resident_bytes = weights_total;
            c.offloaded_bytes = 0;
            c.decode_tok_s = eff * gpu_bw / std::max(traffic_gb, 1.0e-6) * moe_full_factor;
            c.prefill_tok_s = c.decode_tok_s * 8.0;
            c.safe_context = std::min<std::uint32_t>(spec.native_context, 2048U);
            c.safe_context_q8 = c.safe_context;
            c.kv_mode = "tiered";
            c.tiered_kv = true;
            c.pooled_kv_tokens = c.safe_context;
        }
    } else if (spec.moe && active_fits && ram_feasible) {
        c.mode = AdvisorMode::HeteroMoE;
        // RFC-003 two-track model: the hot expert share runs from VRAM, the cold
        // share streams from host RAM (unified) or over PCIe (discrete).
        const std::uint64_t resident_capacity =
            budget > runtime_overhead ? budget - runtime_overhead : 0;
        // Context-First: reserve the Q8_0 active-context floor before sizing hot experts.
        // Fine-grained MoE checkpoints (active weights under 25% of the model, e.g.
        // Qwen3-30B-A3B) keep multiple concurrent sequence slots in the paged KV pool;
        // reserve the same 5-slot pool the loader plans for max_concurrency=4 plus a
        // conservative 8% shared-layer/scratch reserve. This keeps the recommended
        // hot_experts inside the loader's actual hot-slot capacity so passing it to
        // /v1/models/load is honored exactly instead of being silently clamped.
        constexpr std::uint64_t kMoEContextSeqs = 5ULL;
        constexpr std::uint64_t kMoESharedReservePct = 8ULL;
        const std::uint64_t floor_kv = kv_per_token_q8 * context_floor;
        const bool fine_grained_moe =
            spec.active_weight_bytes_int4 * 4ULL < spec.weight_bytes_int4;
        std::uint64_t gpu_weight_capacity = 0;
        if (fine_grained_moe) {
            const std::uint64_t moe_reserve =
                floor_kv * kMoEContextSeqs +
                spec.weight_bytes_int4 * kMoESharedReservePct / 100ULL;
            gpu_weight_capacity =
                resident_capacity > moe_reserve ? resident_capacity - moe_reserve : 0;
        } else {
            gpu_weight_capacity =
                resident_capacity > floor_kv ? resident_capacity - floor_kv : 0;
        }
        double r_hot = spec.weight_bytes_int4 > 0
                           ? static_cast<double>(gpu_weight_capacity) /
                                 static_cast<double>(spec.weight_bytes_int4)
                           : 1.0;
        if (r_hot < 0.0) r_hot = 0.0;
        if (r_hot > 1.0) r_hot = 1.0;
        const double hot_gb = traffic_gb * r_hot;
        const double cold_gb = traffic_gb * (1.0 - r_hot);
        // Cold GGUF experts run through the AVX2 Q8 integer kernels on host CPU;
        // bound them with a conservative measured bandwidth efficiency.
        const double cold_bw = std::max(cpu_bw * 0.65, 1.0);
        const double hot_ms = hot_gb / std::max(0.1, eff * gpu_bw) * 1000.0;
        const double cold_ms = cold_gb / cold_bw * 1000.0;
        c.decode_tok_s = 1000.0 / std::max(hot_ms + cold_ms, 0.05);
        c.prefill_tok_s = c.decode_tok_s * 4.0;
        c.resident_bytes = std::min(resident_capacity, spec.weight_bytes_int4);
        c.offloaded_bytes = spec.weight_bytes_int4 - c.resident_bytes;
        const std::uint64_t kv_budget =
            resident_capacity > floor_kv ? resident_capacity - floor_kv : 0;
        (void)kv_budget;
        c.safe_context = context_floor;
        c.safe_context_q8 = context_floor;
        c.kv_mode = "resident";
        c.gpu_layers = spec.layers;
        const std::uint64_t total_experts =
            static_cast<std::uint64_t>(spec.layers) * spec.moe_experts;
        if (total_experts > 0) {
            c.hot_experts = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(total_experts,
                                        static_cast<std::uint64_t>(r_hot * total_experts + 0.5)));
        }
        c.pooled_kv_tokens = context_floor;
        c.ram_kv_mb = 0;
        c.disk_kv_mb = 0;
        c.note += "; hot experts in VRAM, cold experts streamed";
    } else if (!spec.moe && !hw.unified_memory && hw.ram_bytes > 0 &&
               weights_total + runtime_overhead <= usable_ram) {
        // Dense Hybrid GPU+CPU offload: prefix layers + KV stay in VRAM, suffix layers
        // and lm_head stay in Host RAM; only activations cross the PCIe bridge.
        const std::uint64_t resident_capacity =
            budget > runtime_overhead ? budget - runtime_overhead : 0;
        const std::uint64_t floor_kv = kv_per_token_q8 * context_floor;
        const std::uint64_t gpu_weight_capacity =
            resident_capacity > floor_kv ? resident_capacity - floor_kv : 0;
        const std::uint64_t gpu_bytes = std::min(weights_total, gpu_weight_capacity);
        const std::uint64_t host_bytes = gpu_bytes > spec.weight_bytes_int4
                                             ? 0
                                             : (spec.weight_bytes_int4 - gpu_bytes);
        const double gpu_gb = static_cast<double>(gpu_bytes) / 1.0e9;
        const double cpu_gb = static_cast<double>(spec.weight_bytes_int4 - gpu_bytes) / 1.0e9;
        const double eff_gpu_bw = std::max(0.1, eff * gpu_bw);
        const double eff_cpu_bw = std::max(0.5, cpu_bw * 0.35);
        const double gpu_ms = gpu_gb / eff_gpu_bw * 1000.0;
        const double cpu_ms = cpu_gb / eff_cpu_bw * 1000.0;
        c.mode = AdvisorMode::HybridOffload;
        c.resident_bytes = gpu_bytes;
        c.offloaded_bytes = host_bytes;
        c.decode_tok_s = 1000.0 / std::max(gpu_ms + cpu_ms, 0.05);
        c.prefill_tok_s = c.decode_tok_s * 3.0;
        const std::uint64_t kv_budget =
            resident_capacity > gpu_bytes ? resident_capacity - gpu_bytes : 0;
        std::uint32_t ctx_q8 =
            recommended_ctx_from_budget(kv_budget, kv_per_token_q8, spec.native_context);
        if (ctx_q8 < context_floor && kv_budget >= floor_kv) ctx_q8 = context_floor;
        if (ctx_q8 < 2048U) ctx_q8 = std::min<std::uint32_t>(spec.native_context, 2048U);
        c.safe_context = ctx_q8;
        c.safe_context_q8 = ctx_q8;
        c.kv_mode = "hybrid";
        c.tiered_kv = false;
        c.gpu_layers = weights_total > 0
                           ? static_cast<std::uint32_t>(
                                 (static_cast<double>(spec.layers) *
                                  std::min(1.0, static_cast<double>(gpu_bytes) /
                                                    std::max(1.0, static_cast<double>(weights_total)))) +
                                 0.5)
                           : 0;
        c.pooled_kv_tokens = ctx_q8;
        c.ram_kv_mb = 0;
        c.disk_kv_mb = 0;
        c.note += "; hybrid GPU+CPU offload (prefix layers in VRAM, suffix in host RAM)";
    } else {
        // No single-node placement can hold the weights. Never advertise host streaming
        // unless both the VRAM and 80%-of-RAM hybrid bounds are satisfied above.
        c.mode = AdvisorMode::NeedsCluster;
        c.resident_bytes = 0;
        c.offloaded_bytes = weights_total;
        c.decode_tok_s = 0.0;
        c.prefill_tok_s = 0.0;
        c.safe_context = 0;
        c.kv_mode = "cluster";
        if (!spec.moe) {
            c.note += "; dense weights exceed VRAM and partial weight offload is not supported"
                      " (use a smaller/quantized checkpoint or a pipeline cluster)";
        } else if (weights_total + runtime_overhead > usable_ram && usable_ram > 0) {
            c.note += "; exceeds 80% host RAM, needs a pipeline cluster";
        } else {
            c.note += "; needs a pipeline cluster";
        }
    }

    // Launch recipe (copy-paste ready).
    c.launch_args.push_back("weft");
    c.launch_args.push_back("run");
    c.launch_args.push_back("--model");
    c.launch_args.push_back(spec.hf_repo);
    if (c.mode == AdvisorMode::FullResident || c.mode == AdvisorMode::TieredLongContext ||
        c.mode == AdvisorMode::HybridOffload) {
        c.launch_args.push_back("--vram-budget");
        c.launch_args.push_back(fmt_budget(c.mode == AdvisorMode::HybridOffload
                                               ? budget
                                               : weights_total + runtime_overhead));
    }
    c.launch_args.push_back("--max-seq-len");
    c.launch_args.push_back(std::to_string(c.safe_context > 0 ? c.safe_context : 2048));
    if (c.mode == AdvisorMode::TieredLongContext && hw.nvme_hot_kv) {
        c.launch_args.push_back("--kv-sparse-offload");
        c.launch_args.push_back("int8");
    }
    c.launch_args.push_back("--prompt");
    c.launch_args.push_back("\"Hello\"");
    return c;
}

AdvisorReport advise(const AdvisorHardware& hw) {
    AdvisorReport report;
    report.hardware = hw;
    const auto& catalog = advisor_model_catalog();
    report.all.reserve(catalog.size());
    for (const auto& spec : catalog) report.all.push_back(advise_model(spec, hw));

    double best_rate = 0.0;
    std::uint32_t best_ctx = 0;
    std::size_t fastest = 0, capable = 0, longest = 0;
    std::size_t practical_fastest = 0;
    double best_practical_rate = -1.0;
    bool have_any = false;

    // "Most capable" prefers a model that actually feels fluid (>= 5 tok/s);
    // only when the whole catalogue is slower does it fall back to raw capability.
    constexpr double kFluidTokPerSec = 5.0;
    auto pick_capable = [&](bool require_fluid) {
        bool found = false;
        double best_score = -1.0;
        std::size_t best_idx = capable;
        for (std::size_t i = 0; i < report.all.size(); ++i) {
            const auto& cand = report.all[i];
            if (cand.mode == AdvisorMode::NeedsCluster ||
                cand.mode == AdvisorMode::Unsupported) {
                continue;
            }
            if (require_fluid && cand.decode_tok_s < kFluidTokPerSec) continue;
            const double score = catalog[i].total_params_b;
            if (!found || score > best_score) {
                found = true;
                best_score = score;
                best_idx = i;
            }
        }
        if (found) capable = best_idx;
        return found;
    };
    const bool fluid_exists = pick_capable(true);
    if (!fluid_exists) pick_capable(false);

    for (std::size_t i = 0; i < report.all.size(); ++i) {
        const auto& c = report.all[i];
        if (c.mode == AdvisorMode::NeedsCluster || c.mode == AdvisorMode::Unsupported) continue;
        if (!have_any) {
            fastest = longest = i;
            best_rate = c.decode_tok_s;
            best_ctx = c.safe_context;
            have_any = true;
            continue;
        }
        if (c.decode_tok_s > best_rate) {
            best_rate = c.decode_tok_s;
            fastest = i;
        }
        if (catalog[i].total_params_b >= 7.0 && c.decode_tok_s > best_practical_rate) {
            best_practical_rate = c.decode_tok_s;
            practical_fastest = i;
        }
        if (c.safe_context > best_ctx ||
            (c.safe_context == best_ctx && c.safe_context > 0U &&
             catalog[i].total_params_b > catalog[longest].total_params_b)) {
            best_ctx = c.safe_context;
            longest = i;
        }
    }
    // A 24 GB workstation should not be told the "fastest" pick is a 0.5B toy when a
    // practical >=7B checkpoint is locally runnable. Fall back to raw fastest only when
    // no such checkpoint fits.
    if (best_practical_rate > 0.0) fastest = practical_fastest;
    report.fastest = fastest;
    report.most_capable = capable;
    report.longest_context = longest;
    report.has_recommendation = have_any;

    // Five task-oriented scene picks. A candidate must fit (resident preferred), satisfy
    // the scene's capability and leave a workable context window; among those we take the
    // largest capable model so a 24 GB card never falls back to a toy 0.5B model.
    struct SceneDef {
        const char* name;
        const char* cap;
        std::uint32_t min_ctx;
    };
    static constexpr SceneDef kScenes[] = {
        {"general", "general", 16384},
        {"reasoning", "reasoning", 16384},
        {"vision", "vision", 2048},
        {"coding", "coding", 16384},
        {"long_context", "long_context", 16384},
    };
    std::vector<std::string> used_ids;
    for (const auto& def : kScenes) {
        AdvisorScenePick pick;
        pick.scene = def.name;
        std::size_t best_idx = 0;
        bool found = false;
        int best_tier = -1;
        double best_score = -1.0;
        for (int pass = 0; pass < 2 && !found; ++pass) {
            const bool allow_used = pass == 1;
            for (std::size_t i = 0; i < report.all.size(); ++i) {
                const auto& cand = report.all[i];
                const auto& spec = catalog[i];
                if (cand.mode != AdvisorMode::FullResident &&
                    cand.mode != AdvisorMode::TieredLongContext &&
                    cand.mode != AdvisorMode::HybridOffload) {
                    continue;
                }
                if (!has_capability(spec, def.cap)) continue;
                if (cand.safe_context < def.min_ctx) continue;
                if (!allow_used &&
                    std::find(used_ids.begin(), used_ids.end(), cand.model_id) != used_ids.end()) {
                    continue;
                }
                const int tier = cand.mode == AdvisorMode::FullResident
                                     ? 2
                                     : (cand.mode == AdvisorMode::TieredLongContext ? 1 : 0);
                double score = spec.total_params_b;
                if (std::string_view(def.name) == "long_context") {
                    score = static_cast<double>(cand.safe_context) * 1000.0 + spec.total_params_b;
                } else if (std::string_view(def.name) == "coding" &&
                           has_capability(spec, "coder")) {
                    score += 100.0;
                }
                if (tier > best_tier || (tier == best_tier && score > best_score)) {
                    found = true;
                    best_tier = tier;
                    best_score = score;
                    best_idx = i;
                }
            }
        }
        if (found) {
            const auto& cand = report.all[best_idx];
            const auto& spec = catalog[best_idx];
            pick.available = true;
            pick.model_id = cand.model_id;
            pick.mode = advisor_mode_name(cand.mode);
            pick.kv_mode = cand.kv_mode;
            pick.recommended_ctx = cand.safe_context;
            pick.recommended_ctx_q8 = cand.safe_context_q8;
            pick.decode_tok_s = cand.decode_tok_s;
            pick.calibrated = cand.calibrated;
            pick.needs_mmproj = cand.needs_mmproj;
            pick.mmproj_filename = cand.mmproj_filename;
            used_ids.push_back(cand.model_id);
            (void)spec;
        }
        report.scenes.push_back(std::move(pick));
    }
    return report;
}

AdvisorHardware advisor_hardware_from_profile(const HardwareProfile& profile) {
    AdvisorHardware hw;
    hw.ram_bytes = profile.host_memory.total_ram_bytes;

    if (!profile.gpu_devices.empty()) {
        std::vector<GpuDeviceInfo> measured_gpus;
        std::uint64_t budget_sum = 0;
        double bw_sum = 0.0;
        BackendKind primary_kind = BackendKind::Cuda;
        MemoryArchitecture primary_arch = MemoryArchitecture::Discrete;
        std::string first_name;

        for (const auto& d : profile.gpu_devices) {
            if (d.info.probe_status != ProbeStatus::Measured) continue;
            GpuDeviceInfo g;
            g.device_id = static_cast<int>(d.info.device_index);
            g.name = d.info.name;
            g.total_vram_bytes = d.info.total_vram_bytes;
            const std::uint64_t budget =
                d.info.safe_working_set_bytes > 0 ? d.info.safe_working_set_bytes
                                                  : d.info.total_vram_bytes;
            g.free_vram_bytes = d.info.free_bytes > 0 ? d.info.free_bytes : budget;
            g.est_bandwidth_gbps = d.compute.effective_vram_bw_gbps;
            g.eligible = true;
            if (d.info.backend == BackendKind::Cuda && d.info.supports_p2p) {
                g.p2p_peer_mask = 0x2ULL; // peer bit marker when profile indicates P2P
            }
            if (measured_gpus.empty()) {
                primary_kind = d.info.backend;
                primary_arch = d.info.memory_architecture;
                first_name = d.info.name;
            }
            budget_sum += budget;
            bw_sum += d.compute.effective_vram_bw_gbps;
            measured_gpus.push_back(std::move(g));
        }

        if (!measured_gpus.empty()) {
            hw.backend = (primary_kind == BackendKind::Metal) ? "metal" : "cuda";
            hw.unified_memory = (primary_arch == MemoryArchitecture::Unified);
            hw.device_budget_bytes = budget_sum;
            hw.device_bw_gbps = bw_sum;
            hw.gpu_count = static_cast<std::uint32_t>(measured_gpus.size());
            hw.device_name = measured_gpus.size() > 1U
                                 ? (std::to_string(measured_gpus.size()) + "x " + first_name)
                                 : first_name;
            hw.gpus = std::move(measured_gpus);
        }
    }
    if (hw.device_budget_bytes == 0) {
        hw.device_budget_bytes = profile.host_memory.unified_wired_limit_bytes;
        hw.backend = "cpu";
        hw.device_name = profile.cpu_topology.model_name;
        hw.device_bw_gbps = profile.cpu_compute.all_core_gemv_bw_gbps > 0.0
                                ? profile.cpu_compute.all_core_gemv_bw_gbps
                                : 20.0;
    }
    hw.cpu_bw_gbps = profile.cpu_compute.all_core_gemv_bw_gbps;
    hw.pcie_gbps = profile.pcie_crossover.h2d_pinned_gbps;
    hw.nvme_hot_kv = false;
    for (const auto& s : profile.storage_devices) {
        if (s.tier_policy == TierPolicy::HotKvAllowed) hw.nvme_hot_kv = true;
        if (s.descriptor.free_bytes > hw.disk_free_bytes) {
            hw.disk_free_bytes = s.descriptor.free_bytes;
        }
    }
    hw.disk_cache_budget_bytes =
        std::min<std::uint64_t>((hw.disk_free_bytes / 10ULL), 32ULL * kGiB);
    return hw;
}

namespace {

// Our serializer emits one occurrence per key per device; taking the maximum picks
// the strongest device without needing a full JSON DOM in core.
double json_number_max(std::string_view text, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    double sum = 0.0;
    std::size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string_view::npos) {
        std::size_t cur = text.find(':', pos + needle.size());
        if (cur == std::string_view::npos) break;
        ++cur;
        while (cur < text.size() && (text[cur] == ' ' || text[cur] == '\t')) ++cur;
        sum += std::strtod(std::string(text.substr(cur, 40)).c_str(), nullptr);
        pos = cur;
    }
    return sum;
}

double json_number_sum_unique_gpu(std::string_view text, std::string_view key, std::size_t* out_count = nullptr) {
    // Profile JSON emits `gpu_devices` array when present; summing per-device metrics aggregates multi-GPU.
    const std::size_t gd = text.find("\"gpu_devices\"");
    const std::string_view scope = (gd != std::string_view::npos) ? text.substr(gd) : text;
    if (out_count && gd != std::string_view::npos) {
        std::size_t c = 0;
        std::size_t p = 0;
        while ((p = scope.find("\"device_index\"", p)) != std::string_view::npos) {
            ++c;
            p += 14;
        }
        *out_count = c;
    }
    return json_number_max(scope, key);
}

std::string json_string_first(std::string_view text, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    const std::size_t pos = text.find(needle);
    if (pos == std::string_view::npos) return {};
    std::size_t cur = text.find(':', pos + needle.size());
    if (cur == std::string_view::npos) return {};
    cur = text.find('"', cur);
    if (cur == std::string_view::npos) return {};
    const std::size_t end = text.find('"', cur + 1);
    if (end == std::string_view::npos) return {};
    return std::string(text.substr(cur + 1, end - cur - 1));
}

}  // namespace

AdvisorHardware advisor_hardware_from_profile_json(std::string_view json) {
    AdvisorHardware hw;
    auto json_single_max = [&](std::string_view key) -> double {
        const std::string needle = "\"" + std::string(key) + "\"";
        double best = 0.0;
        std::size_t pos = 0;
        while ((pos = json.find(needle, pos)) != std::string_view::npos) {
            std::size_t cur = json.find(':', pos + needle.size());
            if (cur == std::string_view::npos) break;
            ++cur;
            while (cur < json.size() && (json[cur] == ' ' || json[cur] == '\t')) ++cur;
            const double v = std::strtod(std::string(json.substr(cur, 40)).c_str(), nullptr);
            if (v > best) best = v;
            pos = cur;
        }
        return best;
    };
    hw.ram_bytes = static_cast<std::uint64_t>(json_single_max("total_ram_bytes"));
    std::size_t gpu_dev_cnt = 0;
    const double safe_ws = json_number_sum_unique_gpu(json, "safe_working_set_bytes", &gpu_dev_cnt);
    const double wired = json_single_max("unified_wired_limit_bytes");
    const double total_vram = json_number_sum_unique_gpu(json, "total_vram_bytes");
    const double budget = safe_ws > 0.0 ? safe_ws : (wired > 0.0 ? wired : total_vram);
    hw.device_budget_bytes = static_cast<std::uint64_t>(budget);
    hw.device_bw_gbps = (gpu_dev_cnt > 1U) ? json_number_sum_unique_gpu(json, "effective_vram_bw_gbps")
                                           : json_single_max("effective_vram_bw_gbps");
    hw.cpu_bw_gbps = json_single_max("all_core_gemv_bw_gbps");
    hw.pcie_gbps = json_single_max("h2d_pinned_gbps");
    hw.gpu_count = static_cast<std::uint32_t>(gpu_dev_cnt);

    auto has_backend = [&](std::string_view value) {
        std::size_t pos = 0;
        while ((pos = json.find("\"backend\"", pos)) != std::string_view::npos) {
            const std::size_t colon = json.find(':', pos);
            if (colon == std::string_view::npos) return false;
            const std::size_t q = json.find('"', colon + 1);
            if (q == std::string_view::npos) return false;
            const std::size_t e = json.find('"', q + 1);
            if (e == std::string_view::npos) return false;
            if (json.substr(q + 1, e - q - 1) == value) return true;
            pos = e;
        }
        return false;
    };
    if (has_backend("metal")) {
        hw.backend = "metal";
        hw.unified_memory = true;
    } else if (has_backend("cuda")) {
        hw.backend = "cuda";
    } else {
        hw.backend = "cpu";
    }
    hw.device_name = json_string_first(json, "name");
    if (hw.device_name.empty()) hw.device_name = hw.backend;
    if (hw.gpu_count > 1U && !hw.device_name.empty()) {
        hw.device_name = std::to_string(hw.gpu_count) + "x " + hw.device_name;
    }
    hw.nvme_hot_kv = json.find("HotKvAllowed") != std::string_view::npos;
    hw.disk_free_bytes = static_cast<std::uint64_t>(json_single_max("free_bytes"));
    hw.disk_cache_budget_bytes =
        std::min<std::uint64_t>((hw.disk_free_bytes / 10ULL), 32ULL * kGiB);
    return hw;
}


namespace {

/// Minimal JSON string escaping for report fields (device names and launch commands can
/// contain quotes, e.g. `--prompt "Hello"`).
std::string escape_json_field(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8U);
    for (const char ch : text) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20U) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out += ch;
                }
        }
    }
    return out;
}

}  // namespace

std::string advisor_report_to_json(const AdvisorReport& report, bool pretty) {
    std::string out;
    const char* nl = pretty ? "\n" : "";
    const char* pad = pretty ? "  " : "";
    char buf[1024];
    out += "{";
    out += nl;
    out += pad;
    out += "\"hardware\":{";
    std::snprintf(buf, sizeof(buf),
                  "\"backend\":\"%s\",\"device\":\"%s\",\"budget_bytes\":%llu,"
                  "\"device_bw_gbps\":%.1f,\"cpu_bw_gbps\":%.1f,\"pcie_gbps\":%.1f,"
                  "\"unified_memory\":%s,\"nvme_hot_kv\":%s,\"calibrated\":%s,"
                  "\"empirical_bw_efficiency\":%.4f,\"disk_free_bytes\":%llu,"
                  "\"disk_cache_budget_bytes\":%llu",
                  escape_json_field(report.hardware.backend).c_str(),
                  escape_json_field(report.hardware.device_name).c_str(),
                  static_cast<unsigned long long>(report.hardware.device_budget_bytes),
                  report.hardware.device_bw_gbps, report.hardware.cpu_bw_gbps,
                  report.hardware.pcie_gbps, report.hardware.unified_memory ? "true" : "false",
                  report.hardware.nvme_hot_kv ? "true" : "false",
                  report.hardware.calibrated ? "true" : "false",
                  report.hardware.empirical_bw_efficiency,
                  static_cast<unsigned long long>(report.hardware.disk_free_bytes),
                  static_cast<unsigned long long>(report.hardware.disk_cache_budget_bytes));
    out += buf;
    const std::uint32_t reported_gpu_cnt =
        report.hardware.gpu_count > 0U
            ? report.hardware.gpu_count
            : static_cast<std::uint32_t>(report.hardware.gpus.size());
    std::snprintf(buf, sizeof(buf), ",\"gpu_count\":%u,\"gpus\":[", reported_gpu_cnt);
    out += buf;
    for (std::size_t gi = 0; gi < report.hardware.gpus.size(); ++gi) {
        const auto& g = report.hardware.gpus[gi];
        if (gi > 0U) out += ",";
        std::string peers;
        for (int pid = 0; pid < 64; ++pid) {
            if (g.can_access_peer(pid)) {
                if (!peers.empty()) peers += ",";
                peers += std::to_string(pid);
            }
        }
        std::snprintf(buf, sizeof(buf),
                      "{\"id\":%d,\"name\":\"%s\",\"sm\":\"sm_%d%d\","
                      "\"total_vram_bytes\":%llu,\"free_vram_bytes\":%llu,"
                      "\"bandwidth_gbps\":%.1f,\"p2p_peers\":[%s],"
                      "\"eligible\":%s,\"exclude_reason\":\"%s\"}",
                      g.device_id, escape_json_field(g.name).c_str(), g.sm_major, g.sm_minor,
                      static_cast<unsigned long long>(g.total_vram_bytes),
                      static_cast<unsigned long long>(g.free_vram_bytes),
                      g.est_bandwidth_gbps, peers.c_str(), g.eligible ? "true" : "false",
                      escape_json_field(g.exclude_reason).c_str());
        out += buf;
    }
    out += "]},";
    out += nl;
    out += pad;
    out += "\"calibration\":{";
    std::snprintf(buf, sizeof(buf), "\"calibrated\":%s,\"efficiency\":%.4f}",
                  report.hardware.calibrated ? "true" : "false",
                  report.hardware.empirical_bw_efficiency);
    out += buf;
    out += ",";
    out += nl;
    out += pad;
    out += "\"models\":[";
    for (std::size_t i = 0; i < report.all.size(); ++i) {
        const auto& c = report.all[i];
        if (i) out += ",";
        out += nl;
        out += pad;
        out += pad;
        std::snprintf(buf, sizeof(buf),
                      "{\"id\":\"%s\",\"repo\":\"%s\",\"mode\":\"%s\",\"safe_context\":%u,"
                      "\"safe_context_q8\":%u,\"max_seq_len\":%u,"
                      "\"kv_bytes_per_token_fp16\":%llu,\"kv_bytes_per_token_q8\":%llu,"
                      "\"recommended_ctx\":%u,\"kv_mode\":\"%s\","
                      "\"resident_bytes\":%llu,\"offloaded_bytes\":%llu,"
                      "\"decode_tok_s\":%.2f,\"prefill_tok_s\":%.2f,"
                      "\"calibrated\":%s,\"effective_efficiency\":%.4f,"
                      "\"vision\":%s,\"needs_mmproj\":%s,\"mmproj_filename\":\"%s\","
                      "\"kv_type\":\"%s\",\"context_floor\":%u,\"tiered_kv\":%s,"
                      "\"tier0_blocks\":%u,\"hot_experts\":%u,\"gpu_layers\":%u,"
                      "\"pooled_kv_tokens\":%llu,\"ram_kv_mb\":%llu,\"disk_kv_mb\":%llu,"
                      "\"capabilities\":[",
                      escape_json_field(c.model_id).c_str(), escape_json_field(c.hf_repo).c_str(),
                      advisor_mode_name(c.mode), c.safe_context, c.safe_context_q8,
                      c.safe_context_q8,
                      static_cast<unsigned long long>(c.kv_bytes_per_token_fp16),
                      static_cast<unsigned long long>(c.kv_bytes_per_token_q8),
                      c.safe_context,
                      escape_json_field(c.kv_mode).c_str(),
                      static_cast<unsigned long long>(c.resident_bytes),
                      static_cast<unsigned long long>(c.offloaded_bytes), c.decode_tok_s,
                      c.prefill_tok_s, c.calibrated ? "true" : "false", c.effective_efficiency,
                      c.needs_mmproj ? "true" : "false", c.needs_mmproj ? "true" : "false",
                      escape_json_field(c.mmproj_filename).c_str(),
                      escape_json_field(c.kv_type).c_str(), c.context_floor,
                      c.tiered_kv ? "true" : "false", c.tier0_blocks, c.hot_experts,
                      c.gpu_layers,
                      static_cast<unsigned long long>(c.pooled_kv_tokens),
                      static_cast<unsigned long long>(c.ram_kv_mb),
                      static_cast<unsigned long long>(c.disk_kv_mb));
        out += buf;
        for (std::size_t ci = 0; ci < c.capabilities.size(); ++ci) {
            if (ci) out += ",";
            out += "\"";
            out += escape_json_field(c.capabilities[ci]);
            out += "\"";
        }
        out += "]}";
    }
    out += nl;
    out += pad;
    out += "],";
    out += nl;
    out += pad;
    out += "\"picks\":{";
    auto pick = [&](const char* key, std::size_t idx, bool last) {
        const auto& c = report.all[idx];
        const std::string args = join_args(c.launch_args);
        std::snprintf(buf, sizeof(buf),
                      "\"%s\":{\"id\":\"%s\",\"mode\":\"%s\",\"safe_context\":%u,"
                      "\"decode_tok_s\":%.2f,\"calibrated\":%s,\"launch\":\"",
                      key, escape_json_field(c.model_id).c_str(), advisor_mode_name(c.mode),
                      c.safe_context, c.decode_tok_s, c.calibrated ? "true" : "false");
        out += buf;
        out += escape_json_field(args);
        out += last ? "\"}" : "\"},";
    };
    pick("fastest", report.fastest, false);
    pick("most_capable", report.most_capable, false);
    pick("longest_context", report.longest_context, true);
    out += "},";
    out += nl;
    out += pad;
    out += "\"scenes\":[";
    for (std::size_t i = 0; i < report.scenes.size(); ++i) {
        const auto& s = report.scenes[i];
        if (i) out += ",";
        out += nl;
        out += pad;
        out += pad;
        std::snprintf(buf, sizeof(buf),
                      "{\"scene\":\"%s\",\"available\":%s,\"id\":\"%s\",\"model_id\":\"%s\","
                      "\"mode\":\"%s\",\"kv_mode\":\"%s\",\"recommended_ctx\":%u,"
                      "\"recommended_ctx_q8\":%u,"
                      "\"decode_tok_s\":%.2f,\"calibrated\":%s,"
                      "\"needs_mmproj\":%s,\"mmproj_filename\":\"%s\"}",
                      escape_json_field(s.scene).c_str(), s.available ? "true" : "false",
                      escape_json_field(s.model_id).c_str(), escape_json_field(s.model_id).c_str(),
                      escape_json_field(s.mode).c_str(), escape_json_field(s.kv_mode).c_str(),
                      s.recommended_ctx, s.recommended_ctx_q8, s.decode_tok_s,
                      s.calibrated ? "true" : "false",
                      s.needs_mmproj ? "true" : "false",
                      escape_json_field(s.mmproj_filename).c_str());
        out += buf;
    }
    out += nl;
    out += pad;
    out += "]";
    out += nl;
    out += "}";
    return out;
}

}  // namespace udf::core
