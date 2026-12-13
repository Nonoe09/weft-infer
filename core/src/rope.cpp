#include "udf/core/rope.hpp"

#include <cmath>

namespace udf::core {

bool rope_scaling_active(const ModelConfig& cfg) noexcept {
    return cfg.rope_scaling.kind != RopeScalingKind::None && cfg.rope_scaling.factor > 1.0f;
}

std::vector<float> compute_rope_inv_freq(const ModelConfig& cfg) {
    const std::uint32_t head_dim = cfg.head_dim;
    std::vector<float> inv_freq(head_dim / 2U, 1.0f);
    if (head_dim == 0U) return inv_freq;

    for (std::uint32_t d = 0; d < head_dim / 2U; ++d) {
        const double exponent = static_cast<double>(2U * d) / static_cast<double>(head_dim);
        inv_freq[d] = static_cast<float>(1.0 / std::pow(static_cast<double>(cfg.rope_theta), exponent));
    }
    if (!rope_scaling_active(cfg)) return inv_freq;

    // Llama 3 piecewise scaling (transformers `_compute_llama3_parameters`).
    const auto& rs = cfg.rope_scaling;
    const double factor = static_cast<double>(rs.factor);
    const double low_freq_wavelen =
        static_cast<double>(rs.original_max_position_embeddings) /
        static_cast<double>(rs.low_freq_factor);
    const double high_freq_wavelen =
        static_cast<double>(rs.original_max_position_embeddings) /
        static_cast<double>(rs.high_freq_factor);
    for (std::uint32_t d = 0; d < head_dim / 2U; ++d) {
        const double freq = static_cast<double>(inv_freq[d]);
        const double wavelen = 2.0 * 3.14159265358979323846 / freq;
        double scaled = freq;
        if (wavelen > low_freq_wavelen) {
            scaled = freq / factor;
        } else if (wavelen >= high_freq_wavelen) {
            const double denom = low_freq_wavelen - high_freq_wavelen;
            const double smooth =
                denom > 0.0
                    ? (static_cast<double>(rs.original_max_position_embeddings) / wavelen -
                       static_cast<double>(rs.low_freq_factor)) /
                          (static_cast<double>(rs.high_freq_factor) -
                           static_cast<double>(rs.low_freq_factor))
                    : 0.0;
            const double clamped = smooth < 0.0 ? 0.0 : (smooth > 1.0 ? 1.0 : smooth);
            scaled = (1.0 - clamped) * freq / factor + clamped * freq;
        }
        inv_freq[d] = static_cast<float>(scaled);
    }
    return inv_freq;
}

}  // namespace udf::core
