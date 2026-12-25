#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "udf/core/status.hpp"
#include "udf/core/tensor_layout.hpp"

namespace udf::core {

enum class ModelArchKind : std::uint8_t {
    Dense = 0,
    SparseMoE = 1,
};

/// RoPE frequency scaling. `Llama3` is the piecewise ("llama3") scaling used by
/// Llama 3.1/3.3: low frequencies are divided by `factor`, high frequencies are
/// untouched, and the band in between is linearly interpolated.
enum class RopeScalingKind : std::uint8_t {
    None = 0,
    Llama3 = 1,
    Linear = 2,
    Yarn = 3,
};

struct RopeScaling {
    RopeScalingKind kind = RopeScalingKind::None;
    float factor = 1.0f;
    float low_freq_factor = 1.0f;
    float high_freq_factor = 4.0f;
    std::uint32_t original_max_position_embeddings = 8192;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
};

/// Pure C++20 transformer model hyperparameters covering Qwen2.5/Qwen3, Llama 3
/// and Mistral/Mixtral (Dense and Sparse MoE).
struct ModelConfig {
    std::string model_name = "qwen-mvp";
    ModelArchKind arch = ModelArchKind::Dense;

    std::uint32_t vocab_size = 151936;
    std::uint32_t hidden_size = 0;
    std::uint32_t intermediate_size = 0;
    std::uint32_t num_hidden_layers = 0;
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim = 128;

    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    RopeScaling rope_scaling{};
    bool use_qkv_bias = false;
    bool use_qk_norm = false;
    bool tie_word_embeddings = false;

    // Sparse MoE configuration (ignored when arch == ModelArchKind::Dense).
    std::uint32_t num_experts = 0;
    std::uint32_t num_experts_per_tok = 0;
    std::uint32_t moe_intermediate_size = 0;
    std::uint32_t shared_expert_intermediate_size = 0; // Optional (e.g. Qwen1.5-MoE-A2.7B)
    bool norm_topk_prob = true;
    std::uint32_t max_position_embeddings = 32768;

    // Qwen2.5-VL 3-D M-RoPE: pairs [0,s0) use t, [s0,s0+s1) use h, the rest w.
    bool use_mrope = false;
    std::uint32_t mrope_s0 = 16;
    std::uint32_t mrope_s1 = 24;

    // Generic hybrid linear-recurrent + full-attention parameters (model-agnostic;
    // zero/false defaults preserve existing pure-Transformer models identically).
    std::uint32_t full_attention_interval = 0; // 0 = all FullAttention; >0 = every Nth layer
    std::uint32_t ssm_conv_kernel = 0;
    std::uint32_t ssm_state_size = 0;
    std::uint32_t ssm_group_count = 0;
    std::uint32_t ssm_time_step_rank = 0;
    std::uint32_t ssm_inner_size = 0;
    std::uint32_t rotary_dim = 0; // 0 = full head_dim
    bool rope_is_imrope = false;
    std::array<std::uint32_t, 4> rope_sections{0, 0, 0, 0};
    bool has_attn_output_gate = false;

    // Weight quantization settings.
    std::uint32_t group_size = 128;
    QuantZeroMode quant_zero_mode = QuantZeroMode::Symmetric8;
};

[[nodiscard]] inline Status validate_model_config(const ModelConfig& cfg) {
    if (cfg.vocab_size == 0 || cfg.hidden_size == 0 || cfg.num_hidden_layers == 0) {
        return Status::InvalidArgument("vocab_size, hidden_size, and num_hidden_layers must be > 0");
    }
    if (cfg.num_attention_heads == 0 || cfg.num_key_value_heads == 0 || cfg.head_dim == 0) {
        return Status::InvalidArgument("Attention head counts and head_dim must be > 0");
    }
    if ((cfg.num_attention_heads % cfg.num_key_value_heads) != 0) {
        return Status::InvalidArgument("num_attention_heads must be divisible by num_key_value_heads");
    }
    if ((cfg.head_dim % 2) != 0) {
        return Status::InvalidArgument("head_dim must be even for RoPE");
    }
    if (cfg.group_size == 0 || (cfg.hidden_size % cfg.group_size) != 0) {
        return Status::InvalidArgument("hidden_size must be divisible by group_size");
    }
    if (cfg.arch == ModelArchKind::Dense) {
        if (cfg.intermediate_size == 0 || (cfg.intermediate_size % cfg.group_size) != 0) {
            return Status::InvalidArgument("Dense intermediate_size must be divisible by group_size");
        }
    } else {
        if (cfg.num_experts == 0 || cfg.num_experts_per_tok == 0 ||
            cfg.num_experts_per_tok > cfg.num_experts) {
            return Status::InvalidArgument("Invalid MoE expert counts");
        }
        if (cfg.moe_intermediate_size == 0 ||
            (cfg.moe_intermediate_size % cfg.group_size) != 0) {
            return Status::InvalidArgument("moe_intermediate_size must be divisible by group_size");
        }
        if (cfg.shared_expert_intermediate_size > 0 &&
            (cfg.shared_expert_intermediate_size % cfg.group_size) != 0) {
            return Status::InvalidArgument(
                "shared_expert_intermediate_size must be divisible by group_size");
        }
    }
    if (cfg.full_attention_interval > 0) {
        if (cfg.ssm_conv_kernel < 2 || cfg.ssm_state_size == 0 || cfg.ssm_group_count == 0 ||
            cfg.ssm_time_step_rank == 0 || cfg.ssm_inner_size == 0) {
            return Status::InvalidArgument(
                "Hybrid linear-recurrent config requires ssm_conv_kernel >= 2 and positive SSM dims");
        }
        if (cfg.ssm_inner_size != cfg.ssm_time_step_rank * cfg.ssm_state_size) {
            return Status::InvalidArgument(
                "ssm_inner_size must equal ssm_time_step_rank * ssm_state_size");
        }
    }
    return Status::Ok();
}

} // namespace udf::core
