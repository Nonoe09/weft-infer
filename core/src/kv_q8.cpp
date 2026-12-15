#include "udf/core/kv_q8.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "udf/core/gguf_quant.hpp"

namespace udf::core {

namespace {

std::size_t align_up_bytes(std::size_t v, std::size_t a) noexcept {
    return (a == 0U) ? v : ((v + a - 1ULL) & ~(a - 1ULL));
}

} // namespace

KvQ8Layout KvQ8Layout::build(std::uint32_t block_size,
                             std::uint32_t num_kv_heads,
                             std::uint32_t head_dim) noexcept {
    KvQ8Layout layout;
    layout.block_size = block_size;
    layout.num_kv_heads = num_kv_heads;
    layout.head_dim = head_dim;
    layout.scale_region_bytes =
        align_up_bytes(static_cast<std::size_t>(block_size) * num_kv_heads *
                           sizeof(std::uint16_t),
                       kKvQ8ScaleAlignBytes);
    layout.data_bytes = align_up_bytes(
        static_cast<std::size_t>(block_size) * num_kv_heads * head_dim, kKvQ8ScaleAlignBytes);
    layout.half_bytes = layout.scale_region_bytes + layout.data_bytes;
    return layout;
}

void kv_q8_quantize_vector(const float* in,
                           std::uint32_t dim,
                           std::int8_t* q_out,
                           std::uint16_t* scale_fp16_out) noexcept {
    float amax = 0.0f;
    for (std::uint32_t i = 0; i < dim; ++i) {
        amax = std::max(amax, std::fabs(in[i]));
    }
    const std::uint16_t scale_bits = gguf_f32_to_fp16(amax > 0.0f ? (amax / 127.0f) : 0.0f);
    const float scale = gguf_fp16_to_f32(scale_bits);
    if (scale_bits == 0U || scale <= 0.0f) {
        std::memset(q_out, 0, dim);
        *scale_fp16_out = scale_bits;
        return;
    }
    const float inv = 1.0f / scale;
    for (std::uint32_t i = 0; i < dim; ++i) {
        const long rounded = std::lrint(static_cast<double>(in[i]) * static_cast<double>(inv));
        const long clamped = std::clamp<long>(rounded, -127L, 127L);
        q_out[i] = static_cast<std::int8_t>(clamped);
    }
    *scale_fp16_out = scale_bits;
}

void kv_q8_dequantize_vector(const std::int8_t* q_in,
                             std::uint16_t scale_fp16,
                             std::uint32_t dim,
                             float* out) noexcept {
    const float scale = gguf_fp16_to_f32(scale_fp16);
    for (std::uint32_t i = 0; i < dim; ++i) {
        out[i] = static_cast<float>(q_in[i]) * scale;
    }
}

void kv_q8_quantize_half_block(const float* src,
                               std::uint32_t block_size,
                               std::uint32_t num_kv_heads,
                               std::uint32_t head_dim,
                               std::uint8_t* dst_half) noexcept {
    const KvQ8Layout layout = KvQ8Layout::build(block_size, num_kv_heads, head_dim);
    std::memset(dst_half, 0, layout.half_bytes);
    for (std::uint32_t kh = 0; kh < num_kv_heads; ++kh) {
        for (std::uint32_t off = 0; off < block_size; ++off) {
            const std::size_t elem_base =
                (static_cast<std::size_t>(kh) * block_size + off) * head_dim;
            std::int8_t* q_dst = reinterpret_cast<std::int8_t*>(
                dst_half + layout.data_byte_offset(kh, off));
            std::uint16_t scale_bits = 0;
            kv_q8_quantize_vector(src + elem_base, head_dim, q_dst, &scale_bits);
            const std::size_t scale_off = layout.scale_byte_offset(kh, off);
            dst_half[scale_off] = static_cast<std::uint8_t>(scale_bits & 0xFFU);
            dst_half[scale_off + 1U] = static_cast<std::uint8_t>((scale_bits >> 8) & 0xFFU);
        }
    }
}

void kv_q8_dequantize_half_block(const std::uint8_t* src_half,
                                 std::uint32_t block_size,
                                 std::uint32_t num_kv_heads,
                                 std::uint32_t head_dim,
                                 float* dst) noexcept {
    const KvQ8Layout layout = KvQ8Layout::build(block_size, num_kv_heads, head_dim);
    for (std::uint32_t kh = 0; kh < num_kv_heads; ++kh) {
        for (std::uint32_t off = 0; off < block_size; ++off) {
            const std::size_t scale_off = layout.scale_byte_offset(kh, off);
            const std::uint16_t scale_bits = static_cast<std::uint16_t>(
                src_half[scale_off] | (static_cast<std::uint16_t>(src_half[scale_off + 1U]) << 8));
            const auto* q_src = reinterpret_cast<const std::int8_t*>(
                src_half + layout.data_byte_offset(kh, off));
            const std::size_t elem_base =
                (static_cast<std::size_t>(kh) * block_size + off) * head_dim;
            kv_q8_dequantize_vector(q_src, scale_bits, head_dim, dst + elem_base);
        }
    }
}

} // namespace udf::core
