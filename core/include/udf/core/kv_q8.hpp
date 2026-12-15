#pragma once

// Pure C++20 Q8_0 KV cache layout, quantization and reference helpers.
// The block half layout is shared with the CUDA kernels:
//   [ scale region: num_kv_heads * block_size fp16 scales, padded to 256 B ]
//   [ data region:  num_kv_heads * block_size * head_dim int8, padded to 256 B ]
// K and V each occupy one half; a physical pair is [K half][V half].

#include <cstddef>
#include <cstdint>

#include "udf/core/paged_kv_layout.hpp"

namespace udf::core {

struct KvQ8Layout {
    std::uint32_t block_size = kKvBlockTokens;
    std::uint32_t num_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::size_t scale_region_bytes = 0;
    std::size_t data_bytes = 0;
    std::size_t half_bytes = 0;

    [[nodiscard]] static KvQ8Layout build(std::uint32_t block_size,
                                          std::uint32_t num_kv_heads,
                                          std::uint32_t head_dim) noexcept;

    /// Byte offset of the fp16 scale for (kv_head, token_offset) inside a half block.
    [[nodiscard]] std::size_t scale_byte_offset(std::uint32_t kv_head,
                                                std::uint32_t token_offset) const noexcept {
        return (static_cast<std::size_t>(kv_head) * block_size + token_offset) *
               sizeof(std::uint16_t);
    }

    /// Byte offset of the int8 head vector for (kv_head, token_offset) inside a half block.
    [[nodiscard]] std::size_t data_byte_offset(std::uint32_t kv_head,
                                               std::uint32_t token_offset) const noexcept {
        return scale_region_bytes +
               (static_cast<std::size_t>(kv_head) * block_size + token_offset) * head_dim;
    }
};

/// Symmetric per-vector int8 quantization with an FP16 scale (round-to-nearest-even).
/// The quantization uses the exact FP16-rounded scale, so dequantization is bit-consistent.
void kv_q8_quantize_vector(const float* in,
                           std::uint32_t dim,
                           std::int8_t* q_out,
                           std::uint16_t* scale_fp16_out) noexcept;

void kv_q8_dequantize_vector(const std::int8_t* q_in,
                             std::uint16_t scale_fp16,
                             std::uint32_t dim,
                             float* out) noexcept;

/// Quantizes one raw half-block laid out as [num_kv_heads][block_size][head_dim] floats.
void kv_q8_quantize_half_block(const float* src,
                               std::uint32_t block_size,
                               std::uint32_t num_kv_heads,
                               std::uint32_t head_dim,
                               std::uint8_t* dst_half) noexcept;

/// Dequantizes one half-block back to [num_kv_heads][block_size][head_dim] floats.
void kv_q8_dequantize_half_block(const std::uint8_t* src_half,
                                 std::uint32_t block_size,
                                 std::uint32_t num_kv_heads,
                                 std::uint32_t head_dim,
                                 float* dst) noexcept;

} // namespace udf::core
