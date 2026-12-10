#pragma once

#include <cstddef>
#include <cstdint>

#include "udf/core/model_config.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

/// Static byte offsets into a single pre-allocated scratchpad buffer via liveness aliasing.
struct ActivationScratchpadPlan {
    static constexpr std::size_t kAlignment = 256;

    std::uint32_t max_tokens = 0;
    std::uint32_t max_seqs = 0;
    std::size_t elem_bytes = sizeof(float);
    std::size_t total_bytes = 0;

    // Persistent across the layer loop.
    std::size_t hidden_state = 0;
    std::size_t residual = 0;
    std::size_t norm_out = 0;

    // Interval A (Attention phase) -- aliases Interval B & C after Attention finishes.
    std::size_t q_buf = 0;
    std::size_t k_buf = 0;
    std::size_t v_buf = 0;
    std::size_t attn_out = 0;
    std::size_t o_proj_out = 0;

    // Interval B (Dense MLP / Sparse MoE phase).
    std::size_t mlp_gate = 0;
    std::size_t mlp_up = 0;
    std::size_t mlp_swiglu = 0;
    std::size_t mlp_down = 0;

    std::size_t moe_router_logits = 0;
    std::size_t moe_topk_ids = 0;
    std::size_t moe_topk_weights = 0;
    std::size_t moe_expert_gate = 0;
    std::size_t moe_expert_up = 0;
    std::size_t moe_expert_out = 0;
    std::size_t moe_accum = 0;
    std::size_t moe_shared_gate = 0;
    std::size_t moe_shared_up = 0;
    std::size_t moe_shared_out = 0;

    // Interval C (LM Head + Sampling).
    std::size_t last_hidden = 0;
    std::size_t lm_logits = 0;
    std::size_t sampled_ids = 0;

    [[nodiscard]] static Result<ActivationScratchpadPlan> build(
        const ModelConfig& cfg,
        std::uint32_t max_tokens,
        std::uint32_t max_seqs,
        std::size_t elem_bytes = sizeof(float));
};

} // namespace udf::core
