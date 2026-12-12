#include "udf/core/scratchpad.hpp"

#include <algorithm>

namespace udf::core {

namespace {

std::size_t align_up(std::size_t value, std::size_t align) noexcept {
    return ((value + align - 1) / align) * align;
}

std::size_t alloc_region(std::size_t& cursor, std::size_t bytes) noexcept {
    const std::size_t offset = align_up(cursor, ActivationScratchpadPlan::kAlignment);
    cursor = offset + std::max<std::size_t>(bytes, 1);
    return offset;
}

} // namespace

Result<ActivationScratchpadPlan> ActivationScratchpadPlan::build(
    const ModelConfig& cfg,
    std::uint32_t max_tokens,
    std::uint32_t max_seqs,
    std::size_t elem_bytes) {
    if (auto st = validate_model_config(cfg); !st.ok()) {
        return st;
    }
    if (max_tokens == 0 || max_seqs == 0 || (elem_bytes != 2 && elem_bytes != 4)) {
        return Status::InvalidArgument("Invalid scratchpad batch or element byte size");
    }

    ActivationScratchpadPlan plan;
    plan.max_tokens = max_tokens;
    plan.max_seqs = max_seqs;
    plan.elem_bytes = elem_bytes;

    const std::size_t T = max_tokens;
    const std::size_t S = std::max(max_seqs, max_tokens);
    const std::size_t H = cfg.hidden_size;
    const std::size_t Q_dim = static_cast<std::size_t>(cfg.num_attention_heads) * cfg.head_dim;
    const std::size_t KV_dim = static_cast<std::size_t>(cfg.num_key_value_heads) * cfg.head_dim;

    std::size_t persistent_cursor = 0;
    plan.hidden_state = alloc_region(persistent_cursor, T * H * elem_bytes);
    plan.residual = alloc_region(persistent_cursor, T * H * elem_bytes);
    plan.norm_out = alloc_region(persistent_cursor, T * H * elem_bytes);
    const std::size_t shared_base = align_up(persistent_cursor, kAlignment);

    // Interval A: Attention projections and attention output (aliases Interval B & C).
    std::size_t cur_a = shared_base;
    plan.q_buf = alloc_region(cur_a, T * Q_dim * elem_bytes);
    plan.k_buf = alloc_region(cur_a, T * KV_dim * elem_bytes);
    plan.v_buf = alloc_region(cur_a, T * KV_dim * elem_bytes);
    plan.attn_out = alloc_region(cur_a, T * Q_dim * elem_bytes);
    // o_proj_out reads attn_out and writes [T, H], safely overwriting q_buf/k_buf/v_buf if sized.
    // Keep o_proj_out non-overlapping with attn_out for strict zero-alias hazards.
    plan.o_proj_out = alloc_region(cur_a, T * H * elem_bytes);

    // Interval B: Dense MLP or Sparse MoE (reuses memory starting at shared_base).
    std::size_t cur_b = shared_base;
    if (cfg.arch == ModelArchKind::Dense) {
        const std::size_t I = cfg.intermediate_size;
        plan.mlp_gate = alloc_region(cur_b, T * I * elem_bytes);
        plan.mlp_up = alloc_region(cur_b, T * I * elem_bytes);
        // swiglu reads gate+up; keep distinct or alias after? Keep distinct to support fused/non-fused.
        plan.mlp_swiglu = alloc_region(cur_b, T * I * elem_bytes);
        plan.mlp_down = alloc_region(cur_b, T * H * elem_bytes);
    } else {
        const std::size_t E = cfg.num_experts;
        const std::size_t K = cfg.num_experts_per_tok;
        const std::size_t I = cfg.moe_intermediate_size;
        plan.moe_router_logits = alloc_region(cur_b, T * E * sizeof(float));
        plan.moe_topk_ids = alloc_region(cur_b, T * K * sizeof(std::int32_t));
        plan.moe_topk_weights = alloc_region(cur_b, T * K * sizeof(float));
        plan.moe_expert_gate = alloc_region(cur_b, T * K * I * elem_bytes);
        plan.moe_expert_up = alloc_region(cur_b, T * K * I * elem_bytes);
        plan.moe_expert_out = alloc_region(cur_b, T * K * H * elem_bytes);
        plan.moe_accum = alloc_region(cur_b, T * H * elem_bytes);
        if (cfg.shared_expert_intermediate_size > 0) {
            const std::size_t SI = cfg.shared_expert_intermediate_size;
            plan.moe_shared_gate = alloc_region(cur_b, T * SI * elem_bytes);
            plan.moe_shared_up = alloc_region(cur_b, T * SI * elem_bytes);
            plan.moe_shared_out = alloc_region(cur_b, T * H * elem_bytes);
        }
    }

    // Interval C: Final LM head logits + sampled token IDs (reuses shared_base).
    std::size_t cur_c = shared_base;
    plan.last_hidden = alloc_region(cur_c, S * H * elem_bytes);
    plan.lm_logits = alloc_region(cur_c, S * cfg.vocab_size * sizeof(float));
    plan.sampled_ids = alloc_region(cur_c, S * sizeof(std::int32_t));

    plan.total_bytes = align_up(std::max({cur_a, cur_b, cur_c}), kAlignment);
    return plan;
}

} // namespace udf::core
