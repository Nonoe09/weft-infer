#include "udf/core/rope.hpp"

#include <algorithm>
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

    const auto& rs = cfg.rope_scaling;
    const double factor = static_cast<double>(rs.factor);
    if (rs.kind == RopeScalingKind::Linear) {
        for (std::uint32_t d = 0; d < head_dim / 2U; ++d) {
            inv_freq[d] = static_cast<float>(static_cast<double>(inv_freq[d]) / factor);
        }
        return inv_freq;
    }
    if (rs.kind == RopeScalingKind::Yarn) {
        // YaRN: extrapolate high frequencies, interpolate low frequencies, and blend with
        // the standard index-domain linear ramp (transformers `_compute_yarn_parameters`).
        // Attention mscale is intentionally not folded into inv_freq; it is a separate
        // query-scale multiplier and keeping this table matches every backend's RoPE path.
        constexpr double kTwoPi = 6.28318530717958647692;
        const double orig = static_cast<double>(
            std::max<std::uint32_t>(1U, rs.original_max_position_embeddings));
        const double beta_fast = std::max(0.001, static_cast<double>(rs.beta_fast));
        const double beta_slow = std::max(0.001, static_cast<double>(rs.beta_slow));
        const double base = std::max(1.000001, static_cast<double>(cfg.rope_theta));
        const double dim = static_cast<double>(head_dim);
        const double half = static_cast<double>(head_dim / 2U);
        auto correction_dim = [&](double rotations) {
            return dim * std::log(orig / (rotations * kTwoPi)) / (2.0 * std::log(base));
        };
        const double low = std::max(0.0, std::floor(correction_dim(beta_fast)));
        const double high = std::min(half - 1.0, std::max(low + 0.001, std::ceil(correction_dim(beta_slow))));
        for (std::uint32_t d = 0; d < head_dim / 2U; ++d) {
            const double ramp = std::clamp((static_cast<double>(d) - low) / (high - low), 0.0, 1.0);
            const double freq = static_cast<double>(inv_freq[d]);
            const double extrap_weight = 1.0 - ramp;
            inv_freq[d] = static_cast<float>(freq * (extrap_weight + (1.0 - extrap_weight) / factor));
        }
        return inv_freq;
    }

    // Llama 3 piecewise scaling (transformers `_compute_llama3_parameters`).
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
