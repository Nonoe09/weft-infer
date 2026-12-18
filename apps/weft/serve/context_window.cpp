#include "serve/context_window.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "serve/json_util.hpp"
#include "udf/core/paged_kv_layout.hpp"
#include "udf/core/scratchpad.hpp"

namespace weft {

std::string default_kv_cache_dir() {
    std::filesystem::path base;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        base = xdg;
    } else if (const char* home = std::getenv("HOME"); home && *home) {
        base = std::filesystem::path(home) / ".cache";
    } else {
        base = std::filesystem::path("/tmp");
    }
    return (base / "weft" / "kv").string();
}

namespace {

// Windows we are willing to pick automatically. Powers of two keep the CUDA Graph
// decode buckets and the paged KV arithmetic aligned.
constexpr std::uint32_t kLadder[] = {131072, 65536, 32768, 16384, 8192, 4096, 2048};
constexpr std::uint32_t kMinimumContext = 2048;

std::string num_str(std::uint64_t v) { return std::to_string(v); }

void add_adjustment(std::vector<LoadAdjustment>& out, const char* field, std::string requested,
                    std::string effective, const char* reason_code, std::string detail) {
    out.push_back(LoadAdjustment{field, std::move(requested), std::move(effective), reason_code,
                                 std::move(detail)});
}

std::uint32_t clamp_to_model(std::uint64_t tokens, std::uint32_t model_max,
                             std::uint32_t native_max = 0) noexcept {
    if (tokens < kMinimumContext) return std::min(kMinimumContext, model_max);
    std::uint32_t best = 0;
    if (native_max >= kMinimumContext && native_max <= tokens && native_max <= model_max) {
        best = native_max;
    }
    for (const std::uint32_t step : kLadder) {
        if (step <= tokens && step <= model_max) {
            best = std::max(best, step);
            break;
        }
    }
    if (best == 0) best = std::min(kMinimumContext, model_max);
    return best;
}

std::uint32_t pick_tier0_blocks(std::uint32_t total_blocks, std::uint32_t cap) noexcept {
    if (total_blocks == 0) return 0;
    constexpr std::uint32_t kMinPinned = 11U;  // sink 2 + recent 8 + 1
    const std::uint32_t t =
        cap > 0U ? std::min(total_blocks, std::max(kMinPinned, cap))
                 : std::min(total_blocks, std::max<std::uint32_t>(32U, total_blocks / 4U));
    return std::max<std::uint32_t>(1U, t);
}

}  // namespace

std::string load_adjustments_json(const std::vector<LoadAdjustment>& adjustments) {
    std::string out = "[";
    for (std::size_t i = 0; i < adjustments.size(); ++i) {
        if (i != 0) out += ',';
        const auto& a = adjustments[i];
        out += "{\"field\":\"" + json_escape(a.field) + "\",\"requested\":\"" +
               json_escape(a.requested) + "\",\"effective\":\"" + json_escape(a.effective) +
               "\",\"reason_code\":\"" + json_escape(a.reason_code) + "\",\"detail\":\"" +
               json_escape(a.detail) + "\"}";
    }
    out += ']';
    return out;
}

std::uint64_t kv_bytes_per_token(const udf::core::ModelConfig& cfg,
                                 udf::core::KvCacheQuant kv_quant) noexcept {
    const std::uint64_t layers = std::max<std::uint32_t>(1U, cfg.num_hidden_layers);
    const std::uint64_t kv_heads = std::max<std::uint32_t>(1U, cfg.num_key_value_heads);
    const std::uint64_t head_dim = std::max<std::uint32_t>(1U, cfg.head_dim);
    if (kv_quant == udf::core::KvCacheQuant::Q8_0) {
        const std::uint64_t half_block = udf::core::kv_block_half_bytes(
            udf::core::kKvBlockTokens, static_cast<std::uint32_t>(kv_heads),
            static_cast<std::uint32_t>(head_dim), sizeof(std::uint16_t), kv_quant);
        return 2ULL * layers * half_block / udf::core::kKvBlockTokens;
    }
    // K and V, FP16.
    return 2ULL * layers * kv_heads * head_dim * sizeof(std::uint16_t);
}

ContextWindowPlan plan_context_window(const udf::core::ModelConfig& cfg,
                                      std::uint32_t requested,
                                      std::uint64_t device_budget_bytes,
                                      std::uint64_t weight_bytes,
                                      bool tiered,
                                      std::uint64_t ram_kv_budget_bytes,
                                      std::uint32_t max_seqs,
                                      udf::core::KvCacheQuant kv_quant,
                                      std::uint32_t native_max_seq_len,
                                      std::uint32_t kv_tier0_blocks_cap) {
    ContextWindowPlan plan;
    plan.model_max_context = std::clamp<std::uint32_t>(cfg.max_position_embeddings, 64U,
                                                       1U << 20);
    plan.native_max_seq_len =
        native_max_seq_len > 0
            ? std::clamp<std::uint32_t>(native_max_seq_len, 64U, 1U << 20)
            : plan.model_max_context;
    plan.requested_max_seq_len = requested >= 64U ? requested : 0U;
    const std::uint64_t per_token = kv_bytes_per_token(cfg, kv_quant);
    const std::uint64_t seqs = std::max<std::uint32_t>(1U, max_seqs);
    constexpr std::uint64_t kReserve = 256ULL * 1024ULL * 1024ULL;
    constexpr std::uint64_t kDefaultRam = 512ULL * 1024ULL * 1024ULL;

    auto finish_tier0 = [&](bool tiered_plan) {
        if (!tiered_plan) {
            plan.kv_tier0_blocks = 0;
            return;
        }
        const std::uint32_t blocks_per_seq =
            (plan.max_seq_len + udf::core::kKvBlockTokens - 1U) / udf::core::kKvBlockTokens;
        const std::uint32_t total =
            std::max<std::uint32_t>(1U, blocks_per_seq * static_cast<std::uint32_t>(seqs));
        plan.kv_tier0_blocks = pick_tier0_blocks(total, kv_tier0_blocks_cap);
        if (kv_tier0_blocks_cap > 0U && plan.kv_tier0_blocks != kv_tier0_blocks_cap) {
            add_adjustment(plan.adjustments, "kv_tier0_blocks", num_str(kv_tier0_blocks_cap),
                           num_str(plan.kv_tier0_blocks), "clamped_tier0_blocks",
                           "Tier-0 block cap must stay within the pinned minimum and total KV "
                           "blocks");
        }
    };

    if (requested >= 64U) {
        std::uint64_t target = std::min<std::uint64_t>(requested, plan.model_max_context);
        if (requested > plan.model_max_context) {
            add_adjustment(plan.adjustments, "max_seq_len", num_str(requested),
                           num_str(target), "clamped_by_native_rope",
                           "Requested context exceeds the model's native ceiling of " +
                               num_str(plan.model_max_context) +
                               " tokens; enable extended context (YaRN) to exceed it");
        }
        if (tiered) {
            const std::uint64_t tier0_spare =
                device_budget_bytes > weight_bytes + kReserve
                    ? device_budget_bytes - weight_bytes - kReserve
                    : 0ULL;
            const std::uint64_t single_tokens =
                per_token == 0 ? 0 : tier0_spare / per_token;
            const std::uint64_t ram_eff =
                ram_kv_budget_bytes > 0 ? ram_kv_budget_bytes : kDefaultRam;
            const std::uint64_t pooled_tokens =
                per_token == 0 ? 0 : (tier0_spare + ram_eff) / per_token;
            if (device_budget_bytes > 0 && pooled_tokens > 0 && target > pooled_tokens) {
                std::uint64_t clamped =
                    clamp_to_model(pooled_tokens, plan.model_max_context, plan.native_max_seq_len);
                clamped = std::max<std::uint64_t>(64ULL, clamped);
                const bool ram_binding = ram_kv_budget_bytes > 0 && single_tokens < target;
                add_adjustment(
                    plan.adjustments, "max_seq_len", num_str(target), num_str(clamped),
                    ram_binding ? "clamped_by_ram_budget" : "clamped_by_vram_budget",
                    ram_binding
                        ? "Tier-0 VRAM plus host RAM KV budget cannot hold the requested "
                          "context; raise ram_kv_budget_mb or lower max_seq_len"
                        : "Tier-0 VRAM reserve cannot hold the requested context; lower "
                          "max_seq_len or raise the VRAM budget");
                target = clamped;
            }
            plan.max_seq_len = static_cast<std::uint32_t>(target);
            plan.auto_selected = plan.max_seq_len != requested;
            plan.rope_extended = plan.max_seq_len > plan.native_max_seq_len;
            finish_tier0(true);
            return plan;
        }
        const std::uint64_t usable_budget = (device_budget_bytes / 5ULL) * 4ULL;
        const std::uint64_t spare =
            usable_budget > weight_bytes ? usable_budget - weight_bytes : 0ULL;
        const std::uint64_t tokens = per_token == 0 ? 0 : (spare / per_token) / seqs;
        const std::uint64_t fit_limit =
            device_budget_bytes == 0
                ? 0
                : (tokens >= kMinimumContext
                       ? clamp_to_model(tokens, plan.model_max_context, plan.native_max_seq_len)
                       : std::min<std::uint64_t>(tokens, plan.model_max_context));
        if (device_budget_bytes > 0 && target > fit_limit) {
            const std::uint64_t fallback =
                fit_limit > 0 ? fit_limit
                              : std::min<std::uint64_t>(kMinimumContext, plan.model_max_context);
            const std::uint64_t clamped = std::max<std::uint64_t>(64ULL, fallback);
            add_adjustment(
                plan.adjustments, "max_seq_len", num_str(target), num_str(clamped),
                "clamped_by_vram_budget",
                "VRAM budget cannot fit the requested context with " + num_str(seqs) +
                    " concurrent sequences; lower max_concurrency or enable tiered KV");
            target = clamped;
        }
        plan.max_seq_len = static_cast<std::uint32_t>(target);
        plan.auto_selected = plan.max_seq_len != requested;
        plan.rope_extended = plan.max_seq_len > plan.native_max_seq_len;
        finish_tier0(false);
        return plan;
    }

    plan.auto_selected = true;
    if (tiered) {
        const std::uint64_t tier0_spare =
            device_budget_bytes > weight_bytes + kReserve
                ? device_budget_bytes - weight_bytes - kReserve
                : 0ULL;
        const std::uint64_t single_tokens = per_token == 0 ? 0 : tier0_spare / per_token;
        const std::uint64_t candidate = device_budget_bytes == 0 ? 4096ULL : single_tokens;
        plan.max_seq_len =
            clamp_to_model(candidate, plan.model_max_context, plan.native_max_seq_len);
        finish_tier0(true);
        return plan;
    }
    const std::uint64_t usable_budget = (device_budget_bytes / 5ULL) * 4ULL;
    const std::uint64_t spare =
        usable_budget > weight_bytes ? usable_budget - weight_bytes : 0ULL;
    const std::uint64_t tokens = per_token == 0 ? 0 : (spare / per_token) / seqs;
    const std::uint64_t candidate = device_budget_bytes == 0 ? 4096ULL : tokens;
    plan.max_seq_len =
        clamp_to_model(candidate, plan.model_max_context, plan.native_max_seq_len);
    if (plan.max_seq_len > plan.model_max_context) plan.max_seq_len = plan.model_max_context;
    finish_tier0(false);
    return plan;
}

namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kHybridVramReserve = 256ULL * kMiB;
constexpr std::uint64_t kHostRuntimeOverhead = 512ULL * kMiB;

std::uint32_t context_floor_tokens(const udf::core::ModelConfig& cfg) noexcept {
    const std::uint32_t model_max =
        std::clamp<std::uint32_t>(cfg.max_position_embeddings, 64U, 1U << 20);
    const std::string name = cfg.model_name;
    const bool agent_model =
        cfg.arch == udf::core::ModelArchKind::SparseMoE ||
        name.find("qwen3") != std::string::npos ||
        name.find("Qwen3") != std::string::npos ||
        name.find("coder") != std::string::npos ||
        name.find("Coder") != std::string::npos;
    const std::uint32_t floor = agent_model ? 16384U : 8192U;
    return std::min(floor, model_max);
}

void append_auto_candidates(std::vector<std::uint32_t>& candidates,
                            std::uint32_t model_max,
                            std::uint32_t floor) {
    auto push = [&](std::uint32_t c) {
        if (c < 64U) return;
        c = std::min(c, model_max);
        if (std::find(candidates.begin(), candidates.end(), c) == candidates.end()) {
            candidates.push_back(c);
        }
    };
    push(floor);
    for (const std::uint32_t step : kLadder) {
        if (step <= floor) push(step);
    }
    std::uint32_t c = std::min(floor, model_max);
    while (c > 64U) {
        c /= 2U;
        if (c >= 64U) push(c);
    }
}

std::uint64_t kv_logical_block_bytes(const udf::core::ModelConfig& cfg,
                                     udf::core::KvCacheQuant quant) noexcept {
    const std::size_t half = udf::core::kv_block_half_bytes(
        udf::core::kKvBlockTokens, cfg.num_key_value_heads, cfg.head_dim,
        sizeof(std::uint16_t), quant);
    return 2ULL * static_cast<std::uint64_t>(cfg.num_hidden_layers) * half;
}

std::uint64_t align_up_u64(std::uint64_t v, std::uint64_t a) noexcept {
    return a == 0ULL ? v : ((v + a - 1ULL) & ~(a - 1ULL));
}

struct HybridFixedCosts {
    std::uint64_t scratch2_total = 0;
    std::uint64_t scratch_trim = 0;
    std::uint64_t shadow4 = 0;
    std::uint64_t xq = 0;
    std::uint64_t attn_partial = 0;
    std::uint64_t int8_wire = 0;
    std::uint64_t meta = 0;
    std::uint64_t gemm = 0;
    std::uint64_t spec = 0;
    std::uint64_t full_fixed = 0;
    std::uint64_t hybrid_gpu_fixed = 0;
    std::uint64_t hybrid_host_fixed = 0;
};

HybridFixedCosts compute_fixed_costs(const udf::core::ModelConfig& cfg,
                                     std::uint32_t max_batch_tokens,
                                     std::uint32_t max_seqs) {
    HybridFixedCosts c;
    const std::uint32_t t = std::max<std::uint32_t>(8U, max_batch_tokens);
    const std::uint32_t s = std::max<std::uint32_t>(8U, max_seqs);
    auto p2 = udf::core::ActivationScratchpadPlan::build(cfg, t, s, sizeof(std::uint16_t));
    auto p4 = udf::core::ActivationScratchpadPlan::build(cfg, t, s, sizeof(float));
    const std::size_t n = (p2.ok() && p4.ok()) ? 1U : 0U;
    const std::uint64_t end_a2 = p2.ok() ? p2.value().o_proj_out + static_cast<std::uint64_t>(t) * cfg.hidden_size * 2ULL : 0;
    const std::uint64_t end_b2 = p2.ok() ? p2.value().mlp_down + static_cast<std::uint64_t>(t) * cfg.hidden_size * 2ULL : 0;
    const std::uint64_t shared_base4 = p4.ok() ? p4.value().q_buf : 0;
    const std::uint64_t end_a4 = p4.ok() ? p4.value().o_proj_out + static_cast<std::uint64_t>(t) * cfg.hidden_size * 4ULL : 0;
    const std::uint64_t end_b4 = p4.ok() ? p4.value().mlp_down + static_cast<std::uint64_t>(t) * cfg.hidden_size * 4ULL : 0;
    const std::uint64_t S = std::max<std::uint64_t>(t, s);
    const std::uint64_t end_lh4 = shared_base4 + align_up_u64(S * cfg.hidden_size * 4ULL, 256ULL);
    (void)n;
    c.scratch2_total = p2.ok() ? p2.value().total_bytes : 0;
    c.scratch_trim = align_up_u64(std::max(end_a2, end_b2), 256ULL);
    c.shadow4 = align_up_u64(std::max({end_a4, end_b4, end_lh4}), 256ULL);
    const std::uint32_t xq_rows = std::max(t, s);
    std::uint64_t max_in = std::max<std::uint64_t>(cfg.hidden_size, cfg.intermediate_size);
    max_in = std::max<std::uint64_t>(max_in, cfg.moe_intermediate_size);
    max_in = std::max<std::uint64_t>(max_in, cfg.shared_expert_intermediate_size);
    if (max_in >= 32ULL) {
        c.xq = static_cast<std::uint64_t>(xq_rows) * (max_in / 32ULL) * 96ULL;
    }
    c.attn_partial = 8ULL * cfg.num_attention_heads * 8ULL * (cfg.head_dim + 2ULL) * 4ULL;
    c.int8_wire = static_cast<std::uint64_t>(t) * (cfg.hidden_size + 2ULL);
    c.meta = 4ULL * kMiB;
    const std::uint64_t q_dim = static_cast<std::uint64_t>(cfg.num_attention_heads) * cfg.head_dim;
    const std::uint64_t max_elems =
        std::max({q_dim * cfg.hidden_size, cfg.hidden_size * q_dim,
                  static_cast<std::uint64_t>(cfg.intermediate_size) * cfg.hidden_size,
                  static_cast<std::uint64_t>(cfg.hidden_size) * cfg.intermediate_size});
    c.gemm = align_up_u64(max_elems * 2ULL, 256ULL);
    c.spec = 64ULL * kMiB;
    c.full_fixed = c.scratch2_total + c.xq + c.attn_partial + c.int8_wire + c.meta + c.gemm + c.spec;
    c.hybrid_gpu_fixed = c.scratch_trim + c.xq + c.attn_partial + c.meta + c.gemm + 8ULL * kMiB;
    c.hybrid_host_fixed = c.scratch2_total + c.shadow4 + kHostRuntimeOverhead;
    return c;
}

}  // namespace

GgufWeightLayout gguf_weight_layout(const udf::core::GgufModelLoader& loader) {
    GgufWeightLayout out;
    const auto& cfg = loader.config();
    const std::uint32_t layers = cfg.num_hidden_layers;
    out.layer_bytes.assign(layers, 0U);
    out.layer_expert_bytes.assign(layers, 0U);
    auto add_info = [&](const std::string& name, std::uint64_t& acc, bool as_f32) -> std::uint64_t {
        bool found = false;
        const auto info = loader.tensor_info_or(name, &found);
        if (!found) return 0ULL;
        const std::uint64_t bytes =
            as_f32 ? info.element_count * 4ULL : info.byte_size;
        acc += bytes;
        return bytes;
    };
    add_info("model.embed_tokens.weight", out.embed_bytes, false);
    add_info("model.norm.weight", out.final_norm_bytes, true);
    const bool has_output = loader.find_tensor("lm_head.weight") != nullptr;
    if (has_output) {
        add_info("lm_head.weight", out.lm_head_bytes, false);
    } else if (cfg.tie_word_embeddings) {
        out.tied_lm_head = true;
        out.lm_head_bytes = out.embed_bytes;
    }
    if (has_output) out.tied_lm_head = false;
    for (std::uint32_t l = 0; l < layers; ++l) {
        const std::string lp = "model.layers." + std::to_string(l);
        std::uint64_t b = 0;
        std::uint64_t exp_b = 0;
        add_info(lp + ".input_layernorm.weight", b, true);
        add_info(lp + ".post_attention_layernorm.weight", b, true);
        if (cfg.use_qk_norm) {
            add_info(lp + ".self_attn.q_norm.weight", b, true);
            add_info(lp + ".self_attn.k_norm.weight", b, true);
        }
        auto add_lin = [&](const std::string& prefix, bool opt_bias) {
            add_info(prefix + ".weight", b, false);
            if (opt_bias) add_info(prefix + ".bias", b, true);
        };
        add_lin(lp + ".self_attn.q_proj", cfg.use_qkv_bias);
        add_lin(lp + ".self_attn.k_proj", cfg.use_qkv_bias);
        add_lin(lp + ".self_attn.v_proj", cfg.use_qkv_bias);
        add_lin(lp + ".self_attn.o_proj", false);
        if (cfg.arch == udf::core::ModelArchKind::Dense) {
            add_lin(lp + ".mlp.gate_proj", false);
            add_lin(lp + ".mlp.up_proj", false);
            add_lin(lp + ".mlp.down_proj", false);
        } else {
            add_info(lp + ".mlp.gate.weight", b, true);
            // 3-D packed expert tensors: count the packed tensor once.
            exp_b += add_info(lp + ".mlp.experts.gate_proj.weight", b, false);
            exp_b += add_info(lp + ".mlp.experts.up_proj.weight", b, false);
            exp_b += add_info(lp + ".mlp.experts.down_proj.weight", b, false);
            if (cfg.shared_expert_intermediate_size > 0) {
                add_lin(lp + ".mlp.shared_expert.gate_proj", false);
                add_lin(lp + ".mlp.shared_expert.up_proj", false);
                add_lin(lp + ".mlp.shared_expert.down_proj", false);
                add_info(lp + ".mlp.shared_expert_gate.weight", b, true);
            }
        }
        out.layer_bytes[l] = b;
        out.layer_expert_bytes[l] = exp_b;
    }
    out.total_bytes = out.embed_bytes + out.final_norm_bytes + out.lm_head_bytes;
    for (const auto b : out.layer_bytes) out.total_bytes += b;
    return out;
}

GgufOffloadPlan plan_gguf_offload(
    const udf::core::ModelConfig& cfg, const GgufWeightLayout& layout,
    std::uint32_t requested_max_seq_len, std::uint64_t device_budget_bytes,
    std::uint64_t host_ram_total_bytes, std::uint64_t host_ram_available_bytes,
    bool kv_tiered, std::uint64_t ram_kv_budget_bytes, std::uint32_t max_seqs,
    std::uint32_t max_batch_tokens, std::int32_t requested_gpu_layers,
    udf::core::KvCacheQuant kv_quant, std::uint32_t kv_tier0_blocks_cap,
    std::uint32_t requested_hot_experts, std::uint32_t native_max_seq_len) {
    GgufOffloadPlan plan;
    const std::uint32_t L = cfg.num_hidden_layers;
    plan.total_layers = L;
    plan.device_budget_bytes = device_budget_bytes;
    const std::uint32_t model_max = std::clamp<std::uint32_t>(
        cfg.max_position_embeddings, 64U, 1U << 20);
    const std::uint32_t native_max =
        native_max_seq_len > 0
            ? std::clamp<std::uint32_t>(native_max_seq_len, 64U, 1U << 20)
            : model_max;
    plan.model_max_context = model_max;
    plan.native_max_seq_len = native_max;
    plan.requested_max_seq_len = requested_max_seq_len >= 64U ? requested_max_seq_len : 0U;
    if (requested_max_seq_len > model_max) {
        add_adjustment(plan.adjustments, "max_seq_len", num_str(requested_max_seq_len),
                       num_str(model_max), "clamped_by_native_rope",
                       "Requested context exceeds the model's ceiling of " + num_str(model_max) +
                           " tokens; enable extended context (YaRN) to exceed it");
    }
    const std::uint32_t seqs = std::max<std::uint32_t>(1U, max_seqs);
    const auto fixed = compute_fixed_costs(cfg, max_batch_tokens, seqs);
    const std::uint64_t usable_host_total = (host_ram_total_bytes / 10ULL) * 8ULL;
    const std::uint64_t usable_host_avail =
        host_ram_available_bytes > 0
            ? (host_ram_available_bytes * 85ULL) / 100ULL
            : usable_host_total;
    const std::uint64_t host_budget =
        usable_host_total > 0 ? std::min(usable_host_total, usable_host_avail) : usable_host_avail;
    plan.host_ram_budget_bytes = host_budget;

    std::vector<std::uint64_t> layer_prefix(L + 1, 0);
    for (std::uint32_t i = 0; i < L; ++i) layer_prefix[i + 1] = layer_prefix[i] + layout.layer_bytes[i];
    const std::uint64_t layers_total = layer_prefix[L];
    const std::uint64_t full_gpu_weights =
        layout.embed_bytes + layout.final_norm_bytes +
        (layout.tied_lm_head ? 0ULL : layout.lm_head_bytes) + layers_total;
    const std::uint64_t vram_reserve =
        device_budget_bytes > kHybridVramReserve
            ? kHybridVramReserve
            : (device_budget_bytes * 15ULL) / 100ULL;
    const std::uint64_t hybrid_vram_budget =
        device_budget_bytes > 0 && device_budget_bytes > vram_reserve
            ? device_budget_bytes - vram_reserve
            : device_budget_bytes;

    const bool force_hybrid =
        requested_gpu_layers >= 0 && static_cast<std::uint32_t>(requested_gpu_layers) < L;
    // Full-GPU fast path is preserved verbatim when weights + fixed + reserve fit.
    if (!force_hybrid && device_budget_bytes > 0 &&
        full_gpu_weights + fixed.full_fixed <= hybrid_vram_budget) {
        plan.hybrid = false;
        plan.gpu_layers = L;
        ContextWindowPlan ctx = plan_context_window(
            cfg, requested_max_seq_len, device_budget_bytes, layout.total_bytes, kv_tiered,
            ram_kv_budget_bytes, seqs, kv_quant, native_max, kv_tier0_blocks_cap);
        plan.max_seq_len = ctx.max_seq_len;
        plan.auto_selected = ctx.auto_selected;
        plan.gpu_weights_bytes = full_gpu_weights;
        plan.host_weights_bytes = 0;
        plan.gpu_lm_head = true;
        plan.kv_tier0_blocks = ctx.kv_tier0_blocks;
        plan.model_max_context = ctx.model_max_context;
        plan.native_max_seq_len = ctx.native_max_seq_len;
        plan.requested_max_seq_len = ctx.requested_max_seq_len;
        plan.rope_extended = ctx.rope_extended;
        plan.adjustments = ctx.adjustments;
        const std::uint64_t blocks_per_seq =
            (static_cast<std::uint64_t>(ctx.max_seq_len) + udf::core::kKvBlockTokens - 1U) /
            udf::core::kKvBlockTokens;
        const std::uint64_t total_blocks = blocks_per_seq * seqs;
        const std::uint64_t ram_blocks =
            kv_tiered ? (ram_kv_budget_bytes > 0 ? ram_kv_budget_bytes : (512ULL * kMiB)) /
                            std::max<std::uint64_t>(
                                1ULL, kv_logical_block_bytes(cfg, kv_quant))
                      : 0ULL;
        plan.pooled_kv_tokens =
            kv_tiered ? (static_cast<std::uint64_t>(ctx.kv_tier0_blocks) + ram_blocks +
                         total_blocks) *
                            udf::core::kKvBlockTokens
                      : total_blocks * udf::core::kKvBlockTokens;
        return plan;
    }

    if (cfg.arch == udf::core::ModelArchKind::SparseMoE) {
        std::uint64_t total_expert_bytes = 0;
        std::uint64_t nonexpert_layers = 0;
        std::uint64_t max_one_expert = 0;
        for (std::uint32_t l = 0; l < L; ++l) {
            const std::uint64_t eb = layout.layer_expert_bytes[l];
            total_expert_bytes += eb;
            nonexpert_layers += layout.layer_bytes[l] > eb ? layout.layer_bytes[l] - eb : 0ULL;
            if (eb > 0 && cfg.num_experts > 0) {
                max_one_expert = std::max(max_one_expert, eb / cfg.num_experts);
            }
        }
        if (total_expert_bytes == 0 || max_one_expert == 0) {
            plan.feasible = false;
            plan.error = "GGUF SparseMoE checkpoint has no packed expert tensors";
            return plan;
        }
        const std::uint32_t total_experts = L * cfg.num_experts;
        const std::uint64_t slot_bytes_est =
            align_up_u64(max_one_expert + 512ULL, 256ULL);
        const std::uint64_t gpu_head_bytes =
            layout.final_norm_bytes + (layout.tied_lm_head ? 0ULL : layout.lm_head_bytes);
        const std::uint64_t resident_non_expert =
            layout.embed_bytes + nonexpert_layers + gpu_head_bytes;
        const std::uint64_t moe_fixed_extra = 64ULL * kMiB;
        const bool auto_ctx = requested_max_seq_len < 64U;
        const std::uint32_t min_hot_slots =
            auto_ctx ? std::max<std::uint32_t>(1U, (total_experts * 15U) / 100U) : 0U;
        auto try_moe = [&](std::uint32_t ctx, GgufOffloadPlan& out, int* fail) -> bool {
            if (fail) *fail = 0;
            const std::uint32_t kv_max_seq =
                std::max<std::uint32_t>(ctx, std::max<std::uint32_t>(8U, max_batch_tokens) + 64U);
            auto kvp = udf::core::PagedKvPoolPlan::build(
                cfg, kv_max_seq, seqs, 0, sizeof(std::uint16_t), kv_quant);
            if (!kvp.ok()) { if (fail) *fail = 1; return false; }
            const std::uint32_t total_blocks = kvp.value().num_blocks;
            const std::uint32_t t0_blocks =
                kv_tiered ? pick_tier0_blocks(total_blocks, kv_tier0_blocks_cap) : total_blocks;
            const std::uint64_t kv_block_bytes = 2ULL * kvp.value().k_or_v_block_bytes;
            const std::uint64_t kv_bytes = [&]() -> std::uint64_t {
                if (!kv_tiered) return kvp.value().total_kv_bytes;
                const std::uint64_t needed_blocks =
                    static_cast<std::uint64_t>(L) * static_cast<std::uint64_t>(t0_blocks);
                const std::uint64_t page_bytes =
                    std::max<std::uint64_t>(2ULL * kMiB, align_up_u64(kv_block_bytes, 256ULL));
                const std::uint64_t blocks_per_page =
                    std::max<std::uint64_t>(1ULL, page_bytes / kv_block_bytes);
                const std::uint64_t pages =
                    (needed_blocks + blocks_per_page - 1ULL) / blocks_per_page;
                return pages * page_bytes;
            }();
            const std::uint64_t fixed_gpu = fixed.hybrid_gpu_fixed + moe_fixed_extra;
            const std::uint64_t base = resident_non_expert + kv_bytes + fixed_gpu;
            if (hybrid_vram_budget == 0ULL || base > hybrid_vram_budget) {
                if (fail) *fail = 1;
                return false;
            }
            std::uint64_t remaining = hybrid_vram_budget - base;
            std::uint32_t hot_slots = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(total_experts, remaining / slot_bytes_est));
            if (requested_hot_experts > 0U) {
                hot_slots = std::min<std::uint32_t>(hot_slots, requested_hot_experts);
            }
            if (hot_slots < min_hot_slots) { if (fail) *fail = 1; return false; }
            const std::uint64_t covered_expert_bytes = std::min<std::uint64_t>(
                total_expert_bytes,
                static_cast<std::uint64_t>(hot_slots) * max_one_expert);
            const std::uint64_t cold_expert_bytes =
                total_expert_bytes > covered_expert_bytes
                    ? total_expert_bytes - covered_expert_bytes
                    : 0ULL;
            const std::uint64_t host_total = cold_expert_bytes + fixed.hybrid_host_fixed;
            if (host_budget > 0ULL && host_total > host_budget) {
                if (fail) *fail = 2;
                return false;
            }
            const std::uint64_t safe_ram_ceiling =
                host_ram_available_bytes > 0ULL ? ((host_ram_available_bytes * 85ULL) / 100ULL)
                                                : host_budget;
            const std::uint64_t ram_headroom =
                safe_ram_ceiling > host_total ? (safe_ram_ceiling - host_total) : 0ULL;
            const std::uint64_t requested_ram_kv =
                ram_kv_budget_bytes > 0ULL ? ram_kv_budget_bytes : (512ULL * kMiB);
            const std::uint64_t logical_blk_bytes =
                std::max<std::uint64_t>(1ULL, kv_logical_block_bytes(cfg, kv_quant));
            std::uint64_t ram_kv_eff = 0ULL;
            if (kv_tiered) {
                const std::uint64_t candidate_ram =
                    safe_ram_ceiling > 0ULL ? std::min(requested_ram_kv, ram_headroom)
                                            : requested_ram_kv;
                if (candidate_ram >= logical_blk_bytes) {
                    ram_kv_eff = candidate_ram;
                }
            }
            const std::uint64_t ram_blocks =
                kv_tiered ? (ram_kv_eff / logical_blk_bytes) : 0ULL;

            out.feasible = true;
            out.hybrid = true;
            out.moe_hybrid = true;
            out.gpu_layers = L;
            out.gpu_lm_head = true;
            out.hot_expert_slots = hot_slots;
            out.host_expert_bytes = cold_expert_bytes;
            out.max_seq_len = ctx;
            out.gpu_weights_bytes =
                resident_non_expert + static_cast<std::uint64_t>(hot_slots) * slot_bytes_est;
            out.host_weights_bytes = cold_expert_bytes;
            out.gpu_kv_bytes = kv_bytes;
            out.host_kv_bytes = ram_kv_eff;
            out.kv_tier0_blocks = kv_tiered ? t0_blocks : 0U;
            out.pooled_kv_tokens =
                kv_tiered
                    ? (static_cast<std::uint64_t>(t0_blocks) + ram_blocks +
                       static_cast<std::uint64_t>(total_blocks)) *
                          udf::core::kKvBlockTokens
                    : static_cast<std::uint64_t>(total_blocks) * udf::core::kKvBlockTokens;
            return true;
        };
        std::vector<std::uint32_t> candidates;
        auto push_candidate = [&](std::uint32_t c) {
            if (c < 64U) return;
            c = std::min(c, model_max);
            if (std::find(candidates.begin(), candidates.end(), c) == candidates.end()) {
                candidates.push_back(c);
            }
        };
        if (requested_max_seq_len >= 64U) {
            push_candidate(requested_max_seq_len);
            for (const std::uint32_t step : kLadder) {
                if (step < requested_max_seq_len) push_candidate(step);
            }
        } else {
            append_auto_candidates(candidates, model_max, context_floor_tokens(cfg));
        }
        const std::uint32_t target_ctx =
            requested_max_seq_len >= 64U ? std::min(requested_max_seq_len, model_max) : 0U;
        int target_fail = 0;
        std::uint64_t last_base_bytes = 0ULL;
        for (std::uint32_t ctx : candidates) {
            int fail = 0;
            if (try_moe(ctx, plan, &fail)) {
                plan.auto_selected = requested_max_seq_len < 64U || ctx != target_ctx;
                if (requested_max_seq_len >= 64U && ctx < target_ctx) {
                    add_adjustment(
                        plan.adjustments, "max_seq_len", num_str(target_ctx), num_str(ctx),
                        target_fail == 2 ? "clamped_by_ram_budget" : "clamped_by_vram_budget",
                        target_fail == 2
                            ? "Host RAM budget cannot hold the requested context with MoE cold "
                              "experts; lower max_seq_len or free host RAM"
                            : "VRAM budget cannot hold the requested context with MoE hot experts; "
                              "lower max_seq_len or raise the VRAM budget");
                }
                plan.rope_extended = plan.max_seq_len > native_max;
                return plan;
            }
            if (target_ctx != 0U && ctx == target_ctx) target_fail = fail;
            const std::uint32_t min_ctx_probe =
                std::max<std::uint32_t>(ctx, std::max<std::uint32_t>(8U, max_batch_tokens) + 64U);
            auto kv_probe = udf::core::PagedKvPoolPlan::build(
                cfg, min_ctx_probe, seqs, 0, sizeof(std::uint16_t), kv_quant);
            if (kv_probe.ok()) {
                last_base_bytes =
                    resident_non_expert + kv_probe.value().total_kv_bytes + fixed.hybrid_gpu_fixed +
                    moe_fixed_extra;
            }
        }
        plan.feasible = false;
        const std::uint64_t min_vram_req_mib =
            (last_base_bytes > 0ULL ? (last_base_bytes + vram_reserve) : resident_non_expert) / kMiB;
        const std::uint64_t given_vram_mib = device_budget_bytes / kMiB;
        plan.error =
            "ResourceExhausted: GGUF SparseMoE minimum attention skeleton + KV requires ~" +
            std::to_string(min_vram_req_mib) + " MiB VRAM (given VRAM budget=" +
            std::to_string(given_vram_mib) + " MiB)";
        return plan;
    }

    if (requested_gpu_layers >= 0 && static_cast<std::uint32_t>(requested_gpu_layers) >= L) {
        plan.feasible = false;
        plan.error =
            "Requested gpu_layers exceeds the VRAM budget for a full-GPU load; omit it for automatic hybrid offload";
        return plan;
    }
    if (force_hybrid && requested_gpu_layers < 0) {
        plan.feasible = false;
        plan.error = "Invalid gpu_layers";
        return plan;
    }

    auto try_build = [&](std::uint32_t gpu, std::uint32_t ctx, GgufOffloadPlan& out,
                         int* fail) -> bool {
        if (fail) *fail = 0;
        const std::uint32_t kv_max_seq =
            std::max<std::uint32_t>(ctx, std::max<std::uint32_t>(8U, max_batch_tokens) + 64U);
        auto kvp = udf::core::PagedKvPoolPlan::build(
            cfg, kv_max_seq, seqs, 0, sizeof(std::uint16_t), kv_quant);
        if (!kvp.ok()) { if (fail) *fail = 1; return false; }
        const auto& kv = kvp.value();
        const std::uint64_t kv_block_bytes = 2ULL * kv.k_or_v_block_bytes;
        const std::uint64_t fp16_block_bytes = kv_logical_block_bytes(
            cfg, udf::core::KvCacheQuant::Fp16);
        const std::uint32_t total_blocks = kv.num_blocks;
        const std::uint32_t t0_blocks =
            kv_tiered ? pick_tier0_blocks(total_blocks, kv_tier0_blocks_cap) : total_blocks;
        const std::uint64_t gpu_kv =
            gpu > 0U
                ? ([&]() -> std::uint64_t {
                      const std::uint64_t needed_blocks =
                          static_cast<std::uint64_t>(gpu) *
                          static_cast<std::uint64_t>(kv_tiered ? t0_blocks : total_blocks);
                      const std::uint64_t page_bytes =
                          std::max<std::uint64_t>(2ULL * kMiB,
                                                  align_up_u64(kv_block_bytes, 256ULL));
                      const std::uint64_t blocks_per_page =
                          std::max<std::uint64_t>(1ULL, page_bytes / kv_block_bytes);
                      const std::uint64_t pages =
                          (needed_blocks + blocks_per_page - 1ULL) / blocks_per_page;
                      return pages * page_bytes;
                  })()
                : 0ULL;
        const std::uint64_t head_gpu_bytes =
            layout.final_norm_bytes + (layout.tied_lm_head ? 0ULL : layout.lm_head_bytes);
        const bool head_on_gpu = gpu > 0U;
        const std::uint64_t gpu_weights =
            gpu > 0U
                ? layout.embed_bytes + layer_prefix[gpu] + head_gpu_bytes
                : 0ULL;
        const std::uint64_t fixed_gpu = gpu > 0U ? fixed.hybrid_gpu_fixed : 0ULL;
        const std::uint64_t total_gpu = gpu_weights + gpu_kv + fixed_gpu;
        if (hybrid_vram_budget > 0ULL && total_gpu > hybrid_vram_budget) {
            if (fail) *fail = 1;
            return false;
        }

        const std::uint32_t suffix = L - gpu;
        const std::uint64_t host_layer_weights = layers_total - layer_prefix[gpu];
        const std::uint64_t host_embed =
            (gpu == 0U || layout.tied_lm_head) ? layout.embed_bytes : 0ULL;
        const std::uint64_t host_head =
            head_on_gpu ? 0ULL
                        : layout.final_norm_bytes +
                              (layout.tied_lm_head ? 0ULL : layout.lm_head_bytes);
        const std::uint64_t host_weights = host_layer_weights + host_embed + host_head;
        // Hybrid CPU suffix KV is FP16 in the host worker regardless of GPU KV quant.
        const std::uint64_t host_kv =
            static_cast<std::uint64_t>(suffix) * total_blocks * fp16_block_bytes;
        const std::uint64_t ram_kv_eff =
            kv_tiered ? (ram_kv_budget_bytes > 0 ? ram_kv_budget_bytes : (512ULL * kMiB)) : 0ULL;
        const std::uint64_t total_host =
            host_weights + host_kv + fixed.hybrid_host_fixed + ram_kv_eff;
        if (host_budget > 0ULL && total_host > host_budget) {
            if (fail) *fail = 2;
            return false;
        }
        out.feasible = true;
        out.hybrid = gpu < L;
        out.gpu_layers = gpu;
        out.max_seq_len = ctx;
        out.gpu_weights_bytes = gpu_weights;
        out.host_weights_bytes = host_weights;
        out.gpu_kv_bytes = gpu_kv;
        out.host_kv_bytes = host_kv;
        out.gpu_lm_head = head_on_gpu;
        out.kv_tier0_blocks = kv_tiered ? t0_blocks : 0U;
        const std::uint64_t ram_blocks =
            kv_tiered ? ram_kv_eff / std::max<std::uint64_t>(1ULL, kv_logical_block_bytes(cfg, kv_quant))
                      : 0ULL;
        out.pooled_kv_tokens =
            kv_tiered
                ? (static_cast<std::uint64_t>(t0_blocks) + ram_blocks +
                   static_cast<std::uint64_t>(total_blocks)) *
                      udf::core::kKvBlockTokens
                : static_cast<std::uint64_t>(total_blocks) * udf::core::kKvBlockTokens;
        return true;
    };

    std::vector<std::uint32_t> candidates;
    auto push_candidate = [&](std::uint32_t c) {
        if (c < 64U) return;
        c = std::min(c, model_max);
        if (std::find(candidates.begin(), candidates.end(), c) == candidates.end()) {
            candidates.push_back(c);
        }
    };
    if (requested_max_seq_len >= 64U) {
        push_candidate(requested_max_seq_len);
        for (const std::uint32_t step : kLadder) {
            if (step < requested_max_seq_len) push_candidate(step);
        }
        std::uint32_t c = std::min(requested_max_seq_len, model_max);
        while (c > 64U) {
            c /= 2U;
            if (c >= 64U) push_candidate(c);
        }
    } else {
        append_auto_candidates(candidates, model_max, context_floor_tokens(cfg));
    }

    const std::uint32_t target_ctx =
        requested_max_seq_len >= 64U ? std::min(requested_max_seq_len, model_max) : 0U;
    int target_fail = 0;
    auto finish_hybrid = [&](std::uint32_t ctx) -> GgufOffloadPlan& {
        plan.auto_selected = requested_max_seq_len < 64U || ctx != target_ctx;
        if (requested_max_seq_len >= 64U && ctx < target_ctx) {
            add_adjustment(
                plan.adjustments, "max_seq_len", num_str(target_ctx), num_str(ctx),
                target_fail == 2 ? "clamped_by_ram_budget" : "clamped_by_vram_budget",
                target_fail == 2
                    ? "Host RAM budget cannot hold the requested hybrid offload context; lower "
                      "max_seq_len or free host RAM"
                    : "VRAM budget cannot hold the requested hybrid offload context; lower "
                      "max_seq_len or raise the VRAM budget");
        }
        if (kv_tiered && kv_tier0_blocks_cap > 0U &&
            plan.kv_tier0_blocks != kv_tier0_blocks_cap) {
            add_adjustment(plan.adjustments, "kv_tier0_blocks", num_str(kv_tier0_blocks_cap),
                           num_str(plan.kv_tier0_blocks), "clamped_tier0_blocks",
                           "Tier-0 block cap must stay within the pinned minimum and total KV "
                           "blocks");
        }
        plan.rope_extended = plan.max_seq_len > native_max;
        return plan;
    };
    for (std::uint32_t ctx : candidates) {
        int candidate_fail = 0;
        if (force_hybrid) {
            const std::uint32_t gpu =
                std::min<std::uint32_t>(static_cast<std::uint32_t>(requested_gpu_layers), L);
            int fail = 0;
            if (try_build(gpu, ctx, plan, &fail)) {
                return finish_hybrid(ctx);
            }
            candidate_fail = fail;
        } else {
            for (std::uint32_t gpu = L; gpu-- > 0U;) {
                int fail = 0;
                if (try_build(gpu, ctx, plan, &fail)) {
                    if (target_ctx != 0U && ctx == target_ctx) target_fail = 0;
                    return finish_hybrid(ctx);
                }
                if (fail == 2) candidate_fail = 2;
                else if (fail == 1 && candidate_fail == 0) candidate_fail = 1;
            }
        }
        if (target_ctx != 0U && ctx == target_ctx) target_fail = candidate_fail;
    }
    plan.feasible = false;
    plan.error =
        "VRAM + Host RAM cannot hold this GGUF checkpoint (weights + KV exceed joint budget)";
    return plan;
}

}  // namespace weft
