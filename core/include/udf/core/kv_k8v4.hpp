#pragma once

// Portable Block-32 Q4_0 and Q8_0 KV-cache block codecs shared by CPU backend
// and cross-platform tests. Matches the exact byte layouts in `paged_kv_layout.hpp`:
// - K (Q8_0): [scales: block_size * num_kv_heads * uint16_t fp16, padded to 256 B]
//             [data:   block_size * num_kv_heads * head_dim int8_t, padded to 256 B]
// - V (Q4_0): [token][kv_head][head_dim / 32] of 18-byte blocks
//             (2 B fp16 scale d + 16 B packed 4-bit nibbles, zero-point -8).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "udf/core/paged_kv_layout.hpp"

namespace udf::core {

[[nodiscard]] inline float kv_fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h >> 15U) << 31U;
    std::uint32_t exp = (h >> 10U) & 0x1FU;
    std::uint32_t mant = h & 0x3FFU;
    std::uint32_t bits = 0;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            exp = 1U;
            while ((mant & 0x400U) == 0U) {
                mant <<= 1U;
                --exp;
            }
            mant &= 0x3FFU;
            bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13U);
    } else {
        bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

[[nodiscard]] inline std::uint16_t kv_f32_to_fp16(float x) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16U) & 0x8000U);
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
    const std::uint32_t mant = bits & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return sign;
        const std::uint32_t m = (mant | 0x800000U) >> static_cast<std::uint32_t>(1 - exp);
        return static_cast<std::uint16_t>(sign | ((m + 0x1000U) >> 13U));
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    const std::uint32_t rounded = ((mant + 0x1000U) >> 13U);
    if (rounded >= 0x400U) {
        const std::int32_t nexp = exp + 1;
        if (nexp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
        return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(nexp) << 10U));
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) | rounded);
}

/// Encodes one `(token, kv_head)` K vector of length `head_dim` into a Q8_0 paged KV block.
inline void kv_q8_write_head(std::uint8_t* k_block_base,
                             std::uint32_t block_size,
                             std::uint32_t num_kv_heads,
                             std::uint32_t head_dim,
                             std::uint32_t slot_in_blk,
                             std::uint32_t kv_head,
                             const float* src_f32) noexcept {
    const std::size_t scale_region = kv_q8_scale_region_bytes(block_size, num_kv_heads);
    const std::size_t vec_idx = static_cast<std::size_t>(slot_in_blk) * num_kv_heads + kv_head;
    auto* scales = reinterpret_cast<std::uint16_t*>(k_block_base);
    auto* qdata = reinterpret_cast<std::int8_t*>(k_block_base + scale_region) +
                  vec_idx * head_dim;

    float amax = 0.0f;
    for (std::uint32_t d = 0; d < head_dim; ++d) {
        amax = std::max(amax, std::fabs(src_f32[d]));
    }
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const std::uint16_t scale_h = kv_f32_to_fp16(scale);
    const float d_eff = kv_fp16_to_f32(scale_h);
    const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
    scales[vec_idx] = scale_h;
    for (std::uint32_t d = 0; d < head_dim; ++d) {
        const int q = static_cast<int>(std::lrintf(src_f32[d] * inv_d));
        qdata[d] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
    }
}

/// Computes dot product `Q · K_q8` for one `(token, kv_head)` entry in a Q8_0 paged KV block.
[[nodiscard]] inline float kv_q8_dot_head(const std::uint8_t* k_block_base,
                                          std::uint32_t block_size,
                                          std::uint32_t num_kv_heads,
                                          std::uint32_t head_dim,
                                          std::uint32_t slot_in_blk,
                                          std::uint32_t kv_head,
                                          const float* q_f32) noexcept {
    const std::size_t scale_region = kv_q8_scale_region_bytes(block_size, num_kv_heads);
    const std::size_t vec_idx = static_cast<std::size_t>(slot_in_blk) * num_kv_heads + kv_head;
    const auto* scales = reinterpret_cast<const std::uint16_t*>(k_block_base);
    const auto* qdata = reinterpret_cast<const std::int8_t*>(k_block_base + scale_region) +
                        vec_idx * head_dim;
    const float scale = kv_fp16_to_f32(scales[vec_idx]);
    float acc = 0.0f;
    for (std::uint32_t d = 0; d < head_dim; ++d) {
        acc += q_f32[d] * static_cast<float>(qdata[d]);
    }
    return acc * scale;
}

/// Encodes one `(token, kv_head)` V vector (`head_dim % 32 == 0`) into a Block-32 Q4_0 block.
inline void kv_q4_write_head(std::uint8_t* v_block_base,
                             std::uint32_t num_kv_heads,
                             std::uint32_t head_dim,
                             std::uint32_t slot_in_blk,
                             std::uint32_t kv_head,
                             const float* src_f32) noexcept {
    const std::size_t blocks_per_head = static_cast<std::size_t>(head_dim) / kKvQ4BlockElems;
    const std::size_t vec_idx = static_cast<std::size_t>(slot_in_blk) * num_kv_heads + kv_head;
    std::uint8_t* dst = v_block_base + vec_idx * blocks_per_head * kKvQ4BlockBytes;

    for (std::size_t b = 0; b < blocks_per_head; ++b) {
        const float* x = src_f32 + b * kKvQ4BlockElems;
        float amax = 0.0f;
        for (std::uint32_t i = 0; i < kKvQ4BlockElems; ++i) {
            amax = std::max(amax, std::fabs(x[i]));
        }
        // Zero-point -8 maps 4-bit nibbles [0..15] to [-8..+7].
        const float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
        const std::uint16_t scale_h = kv_f32_to_fp16(scale);
        const float d_eff = kv_fp16_to_f32(scale_h);
        const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        std::uint8_t* blk = dst + b * kKvQ4BlockBytes;
        std::memcpy(blk, &scale_h, sizeof(scale_h));
        std::uint8_t* qs = blk + sizeof(scale_h);
        for (std::uint32_t j = 0; j < 16U; ++j) {
            const int q0 = std::clamp(static_cast<int>(std::lrintf(x[j] * inv_d)) + 8, 0, 15);
            const int q1 =
                std::clamp(static_cast<int>(std::lrintf(x[j + 16U] * inv_d)) + 8, 0, 15);
            qs[j] = static_cast<std::uint8_t>(q0 | (q1 << 4U));
        }
    }
}

/// Dequantizes one `(token, kv_head)` V vector from Block-32 Q4_0 into `dst_f32`.
inline void kv_q4_dequant_head(const std::uint8_t* v_block_base,
                               std::uint32_t num_kv_heads,
                               std::uint32_t head_dim,
                               std::uint32_t slot_in_blk,
                               std::uint32_t kv_head,
                               float* dst_f32) noexcept {
    const std::size_t blocks_per_head = static_cast<std::size_t>(head_dim) / kKvQ4BlockElems;
    const std::size_t vec_idx = static_cast<std::size_t>(slot_in_blk) * num_kv_heads + kv_head;
    const std::uint8_t* src = v_block_base + vec_idx * blocks_per_head * kKvQ4BlockBytes;

    for (std::size_t b = 0; b < blocks_per_head; ++b) {
        const std::uint8_t* blk = src + b * kKvQ4BlockBytes;
        std::uint16_t scale_h = 0;
        std::memcpy(&scale_h, blk, sizeof(scale_h));
        const float d = kv_fp16_to_f32(scale_h);
        const std::uint8_t* qs = blk + sizeof(scale_h);
        float* y = dst_f32 + b * kKvQ4BlockElems;
        for (std::uint32_t j = 0; j < 16U; ++j) {
            const int q0 = static_cast<int>(qs[j] & 0x0FU) - 8;
            const int q1 = static_cast<int>((qs[j] >> 4U) & 0x0FU) - 8;
            y[j] = d * static_cast<float>(q0);
            y[j + 16U] = d * static_cast<float>(q1);
        }
    }
}

/// Deterministic Rademacher sign d[i] in {-1.0f, +1.0f} shared bit-for-bit across
/// CPU, Apple Metal, and NVIDIA CUDA using a fixed SplitMix64 seed.
[[nodiscard]] inline float kv_rademacher_sign(std::uint32_t i) noexcept {
    std::uint64_t z = (static_cast<std::uint64_t>(i) + 1ULL) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31U);
    return (z & 1ULL) ? -1.0f : 1.0f;
}

/// In-place normalized Fast Walsh-Hadamard Transform for a contiguous vector of length `n`
/// (`n` power of 2, scaled by 1/sqrt(n)).
inline void kv_fwht_pow2_inplace(float* x, std::uint32_t n) noexcept {
    for (std::uint32_t len = 1U; len < n; len <<= 1U) {
        const std::uint32_t step = len << 1U;
        for (std::uint32_t i = 0U; i < n; i += step) {
            for (std::uint32_t j = 0U; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(n));
    for (std::uint32_t i = 0U; i < n; ++i) {
        x[i] *= scale;
    }
}

/// Normalized FWHT: full-dimension when `head_dim` is power of 2, else 32-dim block FWHT.
inline void kv_fwht_inplace(float* x, std::uint32_t head_dim) noexcept {
    if (head_dim > 0U && (head_dim & (head_dim - 1U)) == 0U) {
        kv_fwht_pow2_inplace(x, head_dim);
    } else {
        for (std::uint32_t off = 0U; off + kKvQ4BlockElems <= head_dim; off += kKvQ4BlockElems) {
            kv_fwht_pow2_inplace(x + off, kKvQ4BlockElems);
        }
    }
}

/// Orthogonal rotation R = H * D (multiply by D, then normalized FWHT H).
inline void kv_apply_hadamard_r(float* x, std::uint32_t head_dim) noexcept {
    for (std::uint32_t i = 0U; i < head_dim; ++i) {
        x[i] *= kv_rademacher_sign(i);
    }
    kv_fwht_inplace(x, head_dim);
}

/// Inverse orthogonal rotation R^T = D * H (normalized FWHT H, then multiply by D).
inline void kv_apply_hadamard_rt(float* x, std::uint32_t head_dim) noexcept {
    kv_fwht_inplace(x, head_dim);
    for (std::uint32_t i = 0U; i < head_dim; ++i) {
        x[i] *= kv_rademacher_sign(i);
    }
}

/// Dot product `q_rot · k_q4` directly in rotated space (no inverse FWHT inside loop).
[[nodiscard]] inline float kv_q4_dot_head(const std::uint8_t* block_base,
                                          std::uint32_t num_kv_heads,
                                          std::uint32_t head_dim,
                                          std::uint32_t slot_in_blk,
                                          std::uint32_t kv_head,
                                          const float* q_rot_f32) noexcept {
    const std::size_t blocks_per_head = static_cast<std::size_t>(head_dim) / kKvQ4BlockElems;
    const std::size_t vec_idx = static_cast<std::size_t>(slot_in_blk) * num_kv_heads + kv_head;
    const std::uint8_t* src = block_base + vec_idx * blocks_per_head * kKvQ4BlockBytes;
    float acc = 0.0f;
    for (std::size_t b = 0; b < blocks_per_head; ++b) {
        const std::uint8_t* blk = src + b * kKvQ4BlockBytes;
        std::uint16_t scale_h = 0;
        std::memcpy(&scale_h, blk, sizeof(scale_h));
        const float d = kv_fp16_to_f32(scale_h);
        const std::uint8_t* qs = blk + sizeof(scale_h);
        const float* q = q_rot_f32 + b * kKvQ4BlockElems;
        float bsum = 0.0f;
        for (std::uint32_t j = 0; j < 16U; ++j) {
            const int q0 = static_cast<int>(qs[j] & 0x0FU) - 8;
            const int q1 = static_cast<int>((qs[j] >> 4U) & 0x0FU) - 8;
            bsum += q[j] * static_cast<float>(q0) + q[j + 16U] * static_cast<float>(q1);
        }
        acc += d * bsum;
    }
    return acc;
}

} // namespace udf::core
