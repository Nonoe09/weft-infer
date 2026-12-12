#include "udf/core/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace udf::core {

namespace {

double next_uniform_f64(std::uint64_t& state) noexcept {
    // SplitMix64 generator: deterministic, fast, zero heap allocation.
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

} // namespace

std::int32_t sample_next_token(const float* logits,
                               std::uint32_t vocab_size,
                               const std::int32_t* history_tokens,
                               std::uint32_t history_len,
                               const SamplingParams& params,
                               std::uint64_t& rng_state,
                               SamplerScratch& scratch) noexcept {
    if (params.vocab_limit) vocab_size = std::min(vocab_size, params.vocab_limit);
    if (!logits || vocab_size == 0) {
        return 0;
    }

    // Fast greedy path avoids touching candidate array unless repetition penalty is active.
    if (params.temperature <= 0.0f &&
        (params.repetition_penalty == 1.0f || !history_tokens || history_len == 0)) {
        std::int32_t best_id = 0;
        float best_val = logits[0];
        for (std::uint32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = static_cast<std::int32_t>(i);
            }
        }
        return best_id;
    }

    std::memcpy(scratch.logits_copy.data(), logits, vocab_size * sizeof(float));
    float* work = scratch.logits_copy.data();

    if (params.repetition_penalty != 1.0f && history_tokens && history_len > 0) {
        const float pen = params.repetition_penalty;
        for (std::uint32_t h = 0; h < history_len; ++h) {
            const std::int32_t tid = history_tokens[h];
            if (tid >= 0 && static_cast<std::uint32_t>(tid) < vocab_size) {
                float& val = work[tid];
                val = (val > 0.0f) ? (val / pen) : (val * pen);
            }
        }
    }

    if (params.temperature <= 0.0f) {
        std::int32_t best_id = 0;
        float best_val = work[0];
        for (std::uint32_t i = 1; i < vocab_size; ++i) {
            if (work[i] > best_val) {
                best_val = work[i];
                best_id = static_cast<std::int32_t>(i);
            }
        }
        return best_id;
    }

    const std::uint32_t k =
        (params.top_k == 0 || params.top_k > vocab_size) ? vocab_size : params.top_k;
    for (std::uint32_t i = 0; i < vocab_size; ++i) {
        scratch.candidates[i] = SamplerScratch::Candidate{work[i], static_cast<std::int32_t>(i)};
    }

    auto* begin = scratch.candidates.data();
    auto* kth = begin + k;
    auto* end = begin + vocab_size;
    if (k < vocab_size) {
        std::nth_element(begin, kth, end, [](const auto& a, const auto& b) {
            return a.logit > b.logit || (a.logit == b.logit && a.token_id < b.token_id);
        });
    }
    std::sort(begin, kth, [](const auto& a, const auto& b) { return a.logit > b.logit || (a.logit == b.logit && a.token_id < b.token_id); });

    const float inv_temp = 1.0f / params.temperature;
    const float max_logit = begin[0].logit;
    double sum_exp = 0.0;
    for (std::uint32_t i = 0; i < k; ++i) {
        const double p = std::exp(static_cast<double>(begin[i].logit - max_logit) * inv_temp);
        begin[i].logit = static_cast<float>(p);
        sum_exp += p;
    }

    const double top_p = std::clamp<double>(params.top_p, 1e-6, 1.0);
    double cum = 0.0;
    std::uint32_t cutoff = 0;
    for (; cutoff < k; ++cutoff) {
        const double norm_p = static_cast<double>(begin[cutoff].logit) / sum_exp;
        cum += norm_p;
        if (cum >= top_p && cutoff > 0) {
            ++cutoff;
            break;
        }
    }
    if (cutoff == 0) {
        cutoff = 1;
    }

    const double u = next_uniform_f64(rng_state) * cum;
    double acc = 0.0;
    for (std::uint32_t i = 0; i < cutoff; ++i) {
        acc += static_cast<double>(begin[i].logit) / sum_exp;
        if (u <= acc) {
            return begin[i].token_id;
        }
    }
    return begin[cutoff - 1].token_id;
}

} // namespace udf::core
