#pragma once

// Rotary-embedding frequency table.
//
// Backends used to compute `1 / theta^(2d/head_dim)` inline, which cannot express
// Llama 3's piecewise scaling. The engine now builds one table in core and hands
// the same floats to every backend, so CPU/CUDA/Metal stay bit-identical for both
// plain and scaled RoPE.

#include <cstdint>
#include <vector>

#include "udf/core/model_config.hpp"

namespace udf::core {

/// `head_dim / 2` angular frequencies for the rotary pairs, index d = pair index.
/// Applies RopeScaling::Llama3 when configured; otherwise the classic formula.
[[nodiscard]] std::vector<float> compute_rope_inv_freq(const ModelConfig& cfg);

/// True when the configuration needs the (slower) scaled table.
[[nodiscard]] bool rope_scaling_active(const ModelConfig& cfg) noexcept;

}  // namespace udf::core
