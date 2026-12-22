#pragma once

// Reference GGUF block decoders and fused CPU GEMV.
//
// The layouts below are the on-disk ggml layouts, byte for byte. Sizes are
// `static_assert`ed so a compiler or packing change can never silently shift a
// weight. Every entry point is allocation-free; the fused GEMV is the hot path
// used by `backends/cpu`.

#include <cstddef>
#include <cstdint>

#include "udf/core/gguf.hpp"

namespace udf::core {

inline constexpr std::uint32_t kGgufQ4_0BlockElems = 32;
inline constexpr std::uint32_t kGgufQ4_0BlockBytes = 18;
inline constexpr std::uint32_t kGgufQ5_0BlockElems = 32;
inline constexpr std::uint32_t kGgufQ5_0BlockBytes = 22;
inline constexpr std::uint32_t kGgufQ8_0BlockElems = 32;
inline constexpr std::uint32_t kGgufQ8_0BlockBytes = 34;
inline constexpr std::uint32_t kGgufQ2_KBlockElems = 256;
inline constexpr std::uint32_t kGgufQ2_KBlockBytes = 84;
inline constexpr std::uint32_t kGgufQ3_KBlockElems = 256;
inline constexpr std::uint32_t kGgufQ3_KBlockBytes = 110;
inline constexpr std::uint32_t kGgufQ4_KBlockElems = 256;
inline constexpr std::uint32_t kGgufQ4_KBlockBytes = 144;
inline constexpr std::uint32_t kGgufQ5_KBlockElems = 256;
inline constexpr std::uint32_t kGgufQ5_KBlockBytes = 176;
inline constexpr std::uint32_t kGgufQ6_KBlockElems = 256;
inline constexpr std::uint32_t kGgufQ6_KBlockBytes = 210;
inline constexpr std::uint32_t kGgufIQ4_XSBlockElems = 256;
inline constexpr std::uint32_t kGgufIQ4_XSBlockBytes = 136;

/// Standard ggml nonlinear 4-bit lookup table for IQ4_NL / IQ4_XS.
inline constexpr std::int8_t kGgufIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

struct BlockQ4_0 {
    std::uint16_t d;      // fp16 scale
    std::uint8_t qs[16];  // 32 nibbles: low = elements 0..15, high = 16..31
};
struct BlockQ5_0 {
    std::uint16_t d;      // fp16 scale
    std::uint8_t qh[4];   // one high bit per element (bit j and bit j+16)
    std::uint8_t qs[16];  // 32 low nibbles: low = elements 0..15, high = 16..31
};
struct BlockQ8_0 {
    std::uint16_t d;      // fp16 scale
    std::int8_t qs[32];
};
struct BlockQ2_K {
    std::uint8_t scales[16]; // 4-bit scale (low) and 4-bit min (high) per 16 elems
    std::uint8_t qs[64];     // 256 2-bit quants
    std::uint16_t d;         // fp16 super-block scale
    std::uint16_t dmin;      // fp16 super-block min
};
struct BlockQ3_K {
    std::uint8_t hmask[32];  // high 1 bit per element
    std::uint8_t qs[64];     // low 2 bits per element
    std::uint8_t scales[12]; // packed 6-bit signed scales (offset -32)
    std::uint16_t d;         // fp16 super-block scale
};
struct BlockIQ4_XS {
    std::uint16_t d;         // fp16 super-block scale
    std::uint16_t scales_h;  // high 2 bits of 8 6-bit scales
    std::uint8_t scales_l[4];// low 4 bits of 8 6-bit scales
    std::uint8_t qs[128];    // 256 4-bit indices into kGgufIq4NlValues
};
struct BlockQ4_K {
    std::uint16_t d;        // fp16 super-block scale
    std::uint16_t dmin;     // fp16 super-block min
    std::uint8_t scales[12]; // packed 6-bit scales/mins for 8 sub-blocks
    std::uint8_t qs[128];   // 256 4-bit quants, 64 values per 32-byte group
};
struct BlockQ5_K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qh[32];
    std::uint8_t qs[128];
};
struct BlockQ6_K {
    std::uint8_t ql[128];   // low 4 bits
    std::uint8_t qh[64];    // high 2 bits
    std::int8_t scales[16]; // one 8-bit scale per 16 elements
    std::uint16_t d;        // fp16 super-block scale
};

static_assert(sizeof(BlockQ4_0) == kGgufQ4_0BlockBytes, "Q4_0 block layout drifted");
static_assert(sizeof(BlockQ5_0) == kGgufQ5_0BlockBytes, "Q5_0 block layout drifted");
static_assert(sizeof(BlockQ8_0) == kGgufQ8_0BlockBytes, "Q8_0 block layout drifted");
static_assert(sizeof(BlockQ2_K) == kGgufQ2_KBlockBytes, "Q2_K block layout drifted");
static_assert(sizeof(BlockQ3_K) == kGgufQ3_KBlockBytes, "Q3_K block layout drifted");
static_assert(sizeof(BlockQ4_K) == kGgufQ4_KBlockBytes, "Q4_K block layout drifted");
static_assert(sizeof(BlockQ5_K) == kGgufQ5_KBlockBytes, "Q5_K block layout drifted");
static_assert(sizeof(BlockQ6_K) == kGgufQ6_KBlockBytes, "Q6_K block layout drifted");
static_assert(sizeof(BlockIQ4_XS) == kGgufIQ4_XSBlockBytes, "IQ4_XS block layout drifted");

/// IEEE-754 binary16 conversions (bit-exact, no FPU flags).
[[nodiscard]] float gguf_fp16_to_f32(std::uint16_t bits) noexcept;
[[nodiscard]] std::uint16_t gguf_f32_to_fp16(float value) noexcept;

/// Bytes in one row of `cols` elements for a dense or block-quantised type.
/// Returns 0 when the type is unknown or `cols` is not block-aligned.
[[nodiscard]] std::size_t gguf_row_bytes(GgmlType type, std::uint64_t cols) noexcept;

/// Scalar reference dequantisers. `elems` must be a multiple of the block size.
/// Return false (leaving `out` unspecified) on a misaligned length.
[[nodiscard]] bool dequantize_row_q4_0(const void* blocks, float* out, std::size_t elems) noexcept;
[[nodiscard]] bool dequantize_row_q5_0(const void* blocks, float* out, std::size_t elems) noexcept;
[[nodiscard]] bool dequantize_row_q8_0(const void* blocks, float* out, std::size_t elems) noexcept;
[[nodiscard]] bool dequantize_row_q2_k(const void* blocks, float* out, std::size_t elems) noexcept;
[[nodiscard]] bool dequantize_row_q3_k(const void* blocks, float* out, std::size_t elems) noexcept;
[[nodiscard]] bool dequantize_row_q4_k(const void* blocks, float* out, std::size_t elems) noexcept;
[[nodiscard]] bool dequantize_row_q5_k(const void* blocks, float* out, std::size_t elems) noexcept;
[[nodiscard]] bool dequantize_row_q6_k(const void* blocks, float* out, std::size_t elems) noexcept;
[[nodiscard]] bool dequantize_row_iq4_xs(const void* blocks, float* out, std::size_t elems) noexcept;
/// F32 / F16 / BF16 dense rows.
[[nodiscard]] bool dequantize_row_dense(GgmlType type, const void* data, float* out,
                                        std::size_t elems) noexcept;
[[nodiscard]] bool dequantize_row(GgmlType type, const void* blocks, float* out,
                                  std::size_t elems) noexcept;

/// Fused row-major GEMV over output rows [row_begin, row_end).
/// `x` is FP32 [cols]; `y` is FP32 [rows]. `bias` is optional [rows].
/// Every block-format kernel keeps the dequantised weight in registers: no
/// temporary matrix, no allocation.
[[nodiscard]] bool gemv_q4_0(const void* blocks, const float* x, float* y, std::uint32_t rows,
                             std::uint32_t cols, std::uint32_t row_begin,
                             std::uint32_t row_end, const float* bias = nullptr) noexcept;
[[nodiscard]] bool gemv_q5_0(const void* blocks, const float* x, float* y, std::uint32_t rows,
                             std::uint32_t cols, std::uint32_t row_begin,
                             std::uint32_t row_end, const float* bias = nullptr) noexcept;
[[nodiscard]] bool gemv_q8_0(const void* blocks, const float* x, float* y, std::uint32_t rows,
                             std::uint32_t cols, std::uint32_t row_begin,
                             std::uint32_t row_end, const float* bias = nullptr) noexcept;
[[nodiscard]] bool gemv_q2_k(const void* blocks, const float* x, float* y, std::uint32_t rows,
                             std::uint32_t cols, std::uint32_t row_begin,
                             std::uint32_t row_end, const float* bias = nullptr) noexcept;
[[nodiscard]] bool gemv_q3_k(const void* blocks, const float* x, float* y, std::uint32_t rows,
                             std::uint32_t cols, std::uint32_t row_begin,
                             std::uint32_t row_end, const float* bias = nullptr) noexcept;
[[nodiscard]] bool gemv_q4_k(const void* blocks, const float* x, float* y, std::uint32_t rows,
                             std::uint32_t cols, std::uint32_t row_begin,
                             std::uint32_t row_end, const float* bias = nullptr) noexcept;
[[nodiscard]] bool gemv_q5_k(const void* blocks, const float* x, float* y, std::uint32_t rows,
                             std::uint32_t cols, std::uint32_t row_begin,
                             std::uint32_t row_end, const float* bias = nullptr) noexcept;
[[nodiscard]] bool gemv_q6_k(const void* blocks, const float* x, float* y, std::uint32_t rows,
                             std::uint32_t cols, std::uint32_t row_begin,
                             std::uint32_t row_end, const float* bias = nullptr) noexcept;
[[nodiscard]] bool gemv_iq4_xs(const void* blocks, const float* x, float* y, std::uint32_t rows,
                               std::uint32_t cols, std::uint32_t row_begin,
                               std::uint32_t row_end, const float* bias = nullptr) noexcept;

/// Dispatches the fused GEMV for any dense or quantised block type.
[[nodiscard]] bool gguf_gemv(GgmlType type, const void* blocks, const float* x, float* y,
                             std::uint32_t rows, std::uint32_t cols,
                             std::uint32_t row_begin, std::uint32_t row_end,
                             const float* bias = nullptr) noexcept;

} // namespace udf::core
