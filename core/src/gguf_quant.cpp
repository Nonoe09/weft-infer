#include "udf/core/gguf_quant.hpp"

#include <cstring>

namespace udf::core {

namespace {

inline void unpack_q4_k_scale_min(int j, const std::uint8_t* q, std::uint8_t& d,
                                  std::uint8_t& m) noexcept {
    if (j < 4) {
        d = static_cast<std::uint8_t>(q[j] & 63U);
        m = static_cast<std::uint8_t>(q[j + 4] & 63U);
    } else {
        d = static_cast<std::uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline float dot_q4_0_row(const BlockQ4_0* blocks, const float* x, std::uint32_t nblocks) noexcept {
    float sum = 0.0f;
    for (std::uint32_t b = 0; b < nblocks; ++b) {
        const BlockQ4_0& blk = blocks[b];
        const float d = gguf_fp16_to_f32(blk.d);
        float acc = 0.0f;
        const float* xb = x + static_cast<std::size_t>(b) * kGgufQ4_0BlockElems;
        for (std::uint32_t j = 0; j < 16; ++j) {
            const int lo = static_cast<int>(blk.qs[j] & 0x0F) - 8;
            const int hi = static_cast<int>(blk.qs[j] >> 4) - 8;
            acc += static_cast<float>(lo) * xb[j];
            acc += static_cast<float>(hi) * xb[j + 16];
        }
        sum += d * acc;
    }
    return sum;
}

inline float dot_q5_0_row(const BlockQ5_0* blocks, const float* x, std::uint32_t nblocks) noexcept {
    float sum = 0.0f;
    for (std::uint32_t b = 0; b < nblocks; ++b) {
        const BlockQ5_0& blk = blocks[b];
        const float d = gguf_fp16_to_f32(blk.d);
        std::uint32_t qh = 0;
        std::memcpy(&qh, blk.qh, sizeof(qh));
        float acc = 0.0f;
        const float* xb = x + static_cast<std::size_t>(b) * kGgufQ5_0BlockElems;
        for (std::uint32_t j = 0; j < 16; ++j) {
            const int lo = static_cast<int>((blk.qs[j] & 0x0F) |
                                            (((qh >> j) & 1U) << 4)) - 16;
            const int hi = static_cast<int>((blk.qs[j] >> 4) |
                                            (((qh >> (j + 16)) & 1U) << 4)) - 16;
            acc += static_cast<float>(lo) * xb[j];
            acc += static_cast<float>(hi) * xb[j + 16];
        }
        sum += d * acc;
    }
    return sum;
}

inline float dot_q8_0_row(const BlockQ8_0* blocks, const float* x, std::uint32_t nblocks) noexcept {
    float sum = 0.0f;
    for (std::uint32_t b = 0; b < nblocks; ++b) {
        const BlockQ8_0& blk = blocks[b];
        const float d = gguf_fp16_to_f32(blk.d);
        float acc = 0.0f;
        const float* xb = x + static_cast<std::size_t>(b) * kGgufQ8_0BlockElems;
        for (std::uint32_t j = 0; j < kGgufQ8_0BlockElems; ++j) {
            acc += static_cast<float>(blk.qs[j]) * xb[j];
        }
        sum += d * acc;
    }
    return sum;
}

inline void unpack_q3_k_scales(const std::uint8_t* raw, std::int8_t out[16]) noexcept {
    std::uint32_t aux[4] = {};
    std::memcpy(aux, raw, 12);
    const std::uint32_t tmp = aux[2];
    const std::uint32_t kmask1 = 0x03030303U;
    const std::uint32_t kmask2 = 0x0f0f0f0fU;
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    std::memcpy(out, aux, 16);
}

inline float dot_q2_k_row(const BlockQ2_K* blocks, const float* x, std::uint32_t nsuper) noexcept {
    float sum = 0.0f;
    for (std::uint32_t s = 0; s < nsuper; ++s) {
        const BlockQ2_K& blk = blocks[s];
        const float d = gguf_fp16_to_f32(blk.d);
        const float min_val = gguf_fp16_to_f32(blk.dmin);
        const float* xs = x + static_cast<std::size_t>(s) * kGgufQ2_KBlockElems;
        const std::uint8_t* q = blk.qs;
        int is = 0;
        for (std::uint32_t n = 0; n < kGgufQ2_KBlockElems; n += 128) {
            int shift = 0;
            for (std::uint32_t j = 0; j < 4; ++j) {
                std::uint8_t sc = blk.scales[is++];
                float dl = d * static_cast<float>(sc & 0x0FU);
                float ml = min_val * static_cast<float>(sc >> 4);
                for (std::uint32_t l = 0; l < 16; ++l) {
                    const float w = dl * static_cast<float>((q[l] >> shift) & 3U) - ml;
                    sum += w * xs[n + j * 32U + l];
                }
                sc = blk.scales[is++];
                dl = d * static_cast<float>(sc & 0x0FU);
                ml = min_val * static_cast<float>(sc >> 4);
                for (std::uint32_t l = 0; l < 16; ++l) {
                    const float w = dl * static_cast<float>((q[l + 16U] >> shift) & 3U) - ml;
                    sum += w * xs[n + j * 32U + 16U + l];
                }
                shift += 2;
            }
            q += 32;
        }
    }
    return sum;
}

inline float dot_q3_k_row(const BlockQ3_K* blocks, const float* x, std::uint32_t nsuper) noexcept {
    float sum = 0.0f;
    for (std::uint32_t s = 0; s < nsuper; ++s) {
        const BlockQ3_K& blk = blocks[s];
        const float d_all = gguf_fp16_to_f32(blk.d);
        std::int8_t scales[16];
        unpack_q3_k_scales(blk.scales, scales);
        const float* xs = x + static_cast<std::size_t>(s) * kGgufQ3_KBlockElems;
        const std::uint8_t* q = blk.qs;
        const std::uint8_t* hm = blk.hmask;
        std::uint8_t m = 1U;
        int is = 0;
        for (std::uint32_t n = 0; n < kGgufQ3_KBlockElems; n += 128) {
            int shift = 0;
            for (std::uint32_t j = 0; j < 4; ++j) {
                float dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                for (std::uint32_t l = 0; l < 16; ++l) {
                    const int qv = static_cast<int>((q[l] >> shift) & 3U) -
                                   ((hm[l] & m) ? 0 : 4);
                    sum += (dl * static_cast<float>(qv)) * xs[n + j * 32U + l];
                }
                dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                for (std::uint32_t l = 0; l < 16; ++l) {
                    const int qv = static_cast<int>((q[l + 16U] >> shift) & 3U) -
                                   ((hm[l + 16U] & m) ? 0 : 4);
                    sum += (dl * static_cast<float>(qv)) * xs[n + j * 32U + 16U + l];
                }
                shift += 2;
                m = static_cast<std::uint8_t>(m << 1);
            }
            q += 32;
        }
    }
    return sum;
}

inline float dot_iq4_xs_row(const BlockIQ4_XS* blocks, const float* x, std::uint32_t nsuper) noexcept {
    float sum = 0.0f;
    for (std::uint32_t s = 0; s < nsuper; ++s) {
        const BlockIQ4_XS& blk = blocks[s];
        const float d = gguf_fp16_to_f32(blk.d);
        const float* xs = x + static_cast<std::size_t>(s) * kGgufIQ4_XSBlockElems;
        for (std::uint32_t ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((blk.scales_l[ib / 2] >> (4U * (ib % 2))) & 0x0FU) |
                                            (((blk.scales_h >> (2U * ib)) & 3U) << 4U));
            const float dl = d * static_cast<float>(ls - 32);
            const std::uint8_t* q = blk.qs + ib * 16U;
            float acc = 0.0f;
            for (std::uint32_t j = 0; j < 16; ++j) {
                acc += static_cast<float>(kGgufIq4NlValues[q[j] & 0x0FU]) * xs[ib * 32U + j];
                acc += static_cast<float>(kGgufIq4NlValues[q[j] >> 4U]) * xs[ib * 32U + j + 16U];
            }
            sum += dl * acc;
        }
    }
    return sum;
}

inline float dot_q4_k_row(const BlockQ4_K* blocks, const float* x, std::uint32_t nsuper) noexcept {
    float sum = 0.0f;
    for (std::uint32_t s = 0; s < nsuper; ++s) {
        const BlockQ4_K& blk = blocks[s];
        const float d = gguf_fp16_to_f32(blk.d);
        const float dmin = gguf_fp16_to_f32(blk.dmin);
        const float* xs = x + static_cast<std::size_t>(s) * kGgufQ4_KBlockElems;
        const std::uint8_t* q = blk.qs;
        int is = 0;
        for (std::uint32_t j = 0; j < kGgufQ4_KBlockElems; j += 64) {
            std::uint8_t sc = 0;
            std::uint8_t m = 0;
            unpack_q4_k_scale_min(is, blk.scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            unpack_q4_k_scale_min(is + 1, blk.scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);
            float acc_lo = 0.0f;
            float acc_hi = 0.0f;
            for (std::uint32_t l = 0; l < 32; ++l) {
                acc_lo += (d1 * static_cast<float>(q[l] & 0x0F) - m1) * xs[j + l];
                acc_hi += (d2 * static_cast<float>(q[l] >> 4) - m2) * xs[j + 32 + l];
            }
            sum += acc_lo + acc_hi;
            q += 32;
            is += 2;
        }
    }
    return sum;
}

inline float dot_q5_k_row(const BlockQ5_K* blocks, const float* x, std::uint32_t nsuper) noexcept {
    float sum = 0.0f;
    for (std::uint32_t s = 0; s < nsuper; ++s) {
        const BlockQ5_K& blk = blocks[s];
        const float d = gguf_fp16_to_f32(blk.d);
        const float dmin = gguf_fp16_to_f32(blk.dmin);
        const float* xs = x + static_cast<std::size_t>(s) * kGgufQ5_KBlockElems;
        for (std::uint32_t g = 0; g < 4; ++g) {
            std::uint8_t sc = 0;
            std::uint8_t m = 0;
            unpack_q4_k_scale_min(static_cast<int>(g * 2U), blk.scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            unpack_q4_k_scale_min(static_cast<int>(g * 2U + 1U), blk.scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);
            const std::uint8_t bit_lo = static_cast<std::uint8_t>(1U << (2U * g));
            const std::uint8_t bit_hi = static_cast<std::uint8_t>(1U << (2U * g + 1U));
            for (std::uint32_t l = 0; l < 32; ++l) {
                const std::uint8_t byte = blk.qs[g * 32U + l];
                const int q_lo = static_cast<int>(byte & 0x0FU) +
                                 ((blk.qh[l] & bit_lo) ? 16 : 0);
                const int q_hi = static_cast<int>(byte >> 4U) +
                                 ((blk.qh[l] & bit_hi) ? 16 : 0);
                sum += (d1 * static_cast<float>(q_lo) - m1) * xs[g * 64U + l];
                sum += (d2 * static_cast<float>(q_hi) - m2) * xs[g * 64U + 32U + l];
            }
        }
    }
    return sum;
}

inline float dot_q6_k_row(const BlockQ6_K* blocks, const float* x, std::uint32_t nsuper) noexcept {
    float sum = 0.0f;
    for (std::uint32_t s = 0; s < nsuper; ++s) {
        const BlockQ6_K& blk = blocks[s];
        const float d = gguf_fp16_to_f32(blk.d);
        const float* xs = x + static_cast<std::size_t>(s) * kGgufQ6_KBlockElems;
        const std::uint8_t* ql = blk.ql;
        const std::uint8_t* qh = blk.qh;
        const std::int8_t* sc = blk.scales;
        for (std::uint32_t n = 0; n < kGgufQ6_KBlockElems; n += 128) {
            for (std::uint32_t l = 0; l < 32; ++l) {
                const int is = static_cast<int>(l / 16);
                const int q1 = static_cast<int>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                sum += d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1) * xs[n + l];
                sum += d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2) * xs[n + 32 + l];
                sum += d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3) * xs[n + 64 + l];
                sum += d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4) * xs[n + 96 + l];
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return sum;
}

float dot_f16_row(const std::uint16_t* row, const float* x, std::uint32_t cols) noexcept {
    float sum = 0.0f;
    for (std::uint32_t j = 0; j < cols; ++j) {
        sum += gguf_fp16_to_f32(row[j]) * x[j];
    }
    return sum;
}

float dot_bf16_row(const std::uint16_t* row, const float* x, std::uint32_t cols) noexcept {
    float sum = 0.0f;
    for (std::uint32_t j = 0; j < cols; ++j) {
        const std::uint32_t bits = static_cast<std::uint32_t>(row[j]) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        sum += v * x[j];
    }
    return sum;
}

float dot_f32_row(const float* row, const float* x, std::uint32_t cols) noexcept {
    float sum = 0.0f;
    for (std::uint32_t j = 0; j < cols; ++j) {
        sum += row[j] * x[j];
    }
    return sum;
}

bool valid_gemv_args(const void* blocks, const float* x, float* y, std::uint32_t rows,
                     std::uint32_t row_begin, std::uint32_t row_end,
                     std::uint32_t block_elems) noexcept {
    return blocks != nullptr && x != nullptr && y != nullptr && rows > 0 &&
           row_begin <= row_end && row_end <= rows && block_elems > 0;
}

} // namespace

float gguf_fp16_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16;
    std::uint32_t exp = (bits >> 10) & 0x1FU;
    std::uint32_t mant = bits & 0x03FFU;
    std::uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFU;
            out = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 0x1FU) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &out, sizeof(value));
    return value;
}

std::uint16_t gguf_f32_to_fp16(float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000U;
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 127;
    std::uint32_t mant = bits & 0x7FFFFFU;
    if (exp == 128) { // Inf / NaN
        return static_cast<std::uint16_t>(sign | 0x7C00U | (mant ? 0x0200U : 0U));
    }
    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    if (exp >= -14) {
        std::uint32_t half_exp = static_cast<std::uint32_t>(exp + 15);
        std::uint32_t half_mant = mant >> 13;
        const std::uint32_t remainder = mant & 0x1FFFU;
        if (remainder > 0x1000U || (remainder == 0x1000U && (half_mant & 1U) != 0)) {
            ++half_mant;
            if (half_mant == 0x0400U) {
                half_mant = 0;
                ++half_exp;
                if (half_exp >= 0x1FU) {
                    return static_cast<std::uint16_t>(sign | 0x7C00U);
                }
            }
        }
        return static_cast<std::uint16_t>(sign | (half_exp << 10) | half_mant);
    }
    if (exp < -24) {
        return static_cast<std::uint16_t>(sign);
    }
    mant |= 0x800000U;
    const std::int32_t shift = -exp - 14 + 13;
    std::uint32_t half_mant = mant >> shift;
    const std::uint32_t mask = (1U << shift) - 1U;
    const std::uint32_t remainder = mant & mask;
    const std::uint32_t halfway = 1U << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (half_mant & 1U) != 0)) {
        ++half_mant;
    }
    return static_cast<std::uint16_t>(sign | half_mant);
}

std::size_t gguf_row_bytes(GgmlType type, std::uint64_t cols) noexcept {
    const std::uint32_t block_elems = ggml_type_block_elems(type);
    const std::uint32_t block_bytes = ggml_type_block_bytes(type);
    if (block_elems == 0 || block_bytes == 0) {
        return 0;
    }
    if (cols % block_elems != 0) {
        return 0;
    }
    return static_cast<std::size_t>((cols / block_elems) * block_bytes);
}

bool dequantize_row_q4_0(const void* blocks, float* out, std::size_t elems) noexcept {
    if (!blocks || !out || elems % kGgufQ4_0BlockElems != 0) {
        return false;
    }
    const auto* src = static_cast<const BlockQ4_0*>(blocks);
    for (std::size_t b = 0; b < elems / kGgufQ4_0BlockElems; ++b) {
        const float d = gguf_fp16_to_f32(src[b].d);
        for (std::size_t j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * (static_cast<float>(src[b].qs[j] & 0x0F) - 8.0f);
            out[b * 32 + j + 16] = d * (static_cast<float>(src[b].qs[j] >> 4) - 8.0f);
        }
    }
    return true;
}

bool dequantize_row_q5_0(const void* blocks, float* out, std::size_t elems) noexcept {
    if (!blocks || !out || elems % kGgufQ5_0BlockElems != 0) {
        return false;
    }
    const auto* src = static_cast<const BlockQ5_0*>(blocks);
    for (std::size_t b = 0; b < elems / kGgufQ5_0BlockElems; ++b) {
        const float d = gguf_fp16_to_f32(src[b].d);
        std::uint32_t qh = 0;
        std::memcpy(&qh, src[b].qh, sizeof(qh));
        for (std::size_t j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * (static_cast<float>(
                (src[b].qs[j] & 0x0F) | (((qh >> j) & 1U) << 4)) - 16.0f);
            out[b * 32 + j + 16] = d * (static_cast<float>(
                (src[b].qs[j] >> 4) | (((qh >> (j + 16)) & 1U) << 4)) - 16.0f);
        }
    }
    return true;
}

bool dequantize_row_q8_0(const void* blocks, float* out, std::size_t elems) noexcept {
    if (!blocks || !out || elems % kGgufQ8_0BlockElems != 0) {
        return false;
    }
    const auto* src = static_cast<const BlockQ8_0*>(blocks);
    for (std::size_t b = 0; b < elems / kGgufQ8_0BlockElems; ++b) {
        const float d = gguf_fp16_to_f32(src[b].d);
        for (std::size_t j = 0; j < kGgufQ8_0BlockElems; ++j) {
            out[b * 32 + j] = d * static_cast<float>(src[b].qs[j]);
        }
    }
    return true;
}

bool dequantize_row_q2_k(const void* blocks, float* out, std::size_t elems) noexcept {
    if (!blocks || !out || elems % kGgufQ2_KBlockElems != 0) {
        return false;
    }
    const auto* src = static_cast<const BlockQ2_K*>(blocks);
    for (std::size_t s = 0; s < elems / kGgufQ2_KBlockElems; ++s) {
        const BlockQ2_K& blk = src[s];
        const float d = gguf_fp16_to_f32(blk.d);
        const float min_val = gguf_fp16_to_f32(blk.dmin);
        float* y = out + s * kGgufQ2_KBlockElems;
        const std::uint8_t* q = blk.qs;
        int is = 0;
        for (std::size_t n = 0; n < kGgufQ2_KBlockElems; n += 128) {
            int shift = 0;
            for (std::size_t j = 0; j < 4; ++j) {
                std::uint8_t sc = blk.scales[is++];
                float dl = d * static_cast<float>(sc & 0x0FU);
                float ml = min_val * static_cast<float>(sc >> 4);
                for (std::size_t l = 0; l < 16; ++l) {
                    *y++ = dl * static_cast<float>((q[l] >> shift) & 3U) - ml;
                }
                sc = blk.scales[is++];
                dl = d * static_cast<float>(sc & 0x0FU);
                ml = min_val * static_cast<float>(sc >> 4);
                for (std::size_t l = 0; l < 16; ++l) {
                    *y++ = dl * static_cast<float>((q[l + 16U] >> shift) & 3U) - ml;
                }
                shift += 2;
            }
            q += 32;
        }
    }
    return true;
}

bool dequantize_row_q3_k(const void* blocks, float* out, std::size_t elems) noexcept {
    if (!blocks || !out || elems % kGgufQ3_KBlockElems != 0) {
        return false;
    }
    const auto* src = static_cast<const BlockQ3_K*>(blocks);
    for (std::size_t s = 0; s < elems / kGgufQ3_KBlockElems; ++s) {
        const BlockQ3_K& blk = src[s];
        const float d_all = gguf_fp16_to_f32(blk.d);
        std::int8_t scales[16];
        unpack_q3_k_scales(blk.scales, scales);
        float* y = out + s * kGgufQ3_KBlockElems;
        const std::uint8_t* q = blk.qs;
        const std::uint8_t* hm = blk.hmask;
        std::uint8_t m = 1U;
        int is = 0;
        for (std::size_t n = 0; n < kGgufQ3_KBlockElems; n += 128) {
            int shift = 0;
            for (std::size_t j = 0; j < 4; ++j) {
                float dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                for (std::size_t l = 0; l < 16; ++l) {
                    const int qv = static_cast<int>((q[l] >> shift) & 3U) -
                                   ((hm[l] & m) ? 0 : 4);
                    *y++ = dl * static_cast<float>(qv);
                }
                dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                for (std::size_t l = 0; l < 16; ++l) {
                    const int qv = static_cast<int>((q[l + 16U] >> shift) & 3U) -
                                   ((hm[l + 16U] & m) ? 0 : 4);
                    *y++ = dl * static_cast<float>(qv);
                }
                shift += 2;
                m = static_cast<std::uint8_t>(m << 1);
            }
            q += 32;
        }
    }
    return true;
}

bool dequantize_row_iq4_xs(const void* blocks, float* out, std::size_t elems) noexcept {
    if (!blocks || !out || elems % kGgufIQ4_XSBlockElems != 0) {
        return false;
    }
    const auto* src = static_cast<const BlockIQ4_XS*>(blocks);
    for (std::size_t s = 0; s < elems / kGgufIQ4_XSBlockElems; ++s) {
        const BlockIQ4_XS& blk = src[s];
        const float d = gguf_fp16_to_f32(blk.d);
        float* y = out + s * kGgufIQ4_XSBlockElems;
        for (std::size_t ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((blk.scales_l[ib / 2] >> (4U * (ib % 2))) & 0x0FU) |
                                            (((blk.scales_h >> (2U * ib)) & 3U) << 4U));
            const float dl = d * static_cast<float>(ls - 32);
            const std::uint8_t* q = blk.qs + ib * 16U;
            for (std::size_t j = 0; j < 16; ++j) {
                y[ib * 32U + j] = dl * static_cast<float>(kGgufIq4NlValues[q[j] & 0x0FU]);
                y[ib * 32U + j + 16U] = dl * static_cast<float>(kGgufIq4NlValues[q[j] >> 4U]);
            }
        }
    }
    return true;
}

bool dequantize_row_q4_k(const void* blocks, float* out, std::size_t elems) noexcept {
    if (!blocks || !out || elems % kGgufQ4_KBlockElems != 0) {
        return false;
    }
    const auto* src = static_cast<const BlockQ4_K*>(blocks);
    for (std::size_t s = 0; s < elems / kGgufQ4_KBlockElems; ++s) {
        const BlockQ4_K& blk = src[s];
        const float d = gguf_fp16_to_f32(blk.d);
        const float dmin = gguf_fp16_to_f32(blk.dmin);
        float* y = out + s * kGgufQ4_KBlockElems;
        const std::uint8_t* q = blk.qs;
        int is = 0;
        for (std::size_t j = 0; j < kGgufQ4_KBlockElems; j += 64) {
            std::uint8_t sc = 0;
            std::uint8_t m = 0;
            unpack_q4_k_scale_min(is, blk.scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            unpack_q4_k_scale_min(is + 1, blk.scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);
            for (std::size_t l = 0; l < 32; ++l) {
                y[j + l] = d1 * static_cast<float>(q[l] & 0x0F) - m1;
                y[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - m2;
            }
            q += 32;
            is += 2;
        }
    }
    return true;
}

bool dequantize_row_q5_k(const void* blocks, float* out, std::size_t elems) noexcept {
    if (!blocks || !out || elems % kGgufQ5_KBlockElems != 0) {
        return false;
    }
    const auto* src = static_cast<const BlockQ5_K*>(blocks);
    for (std::size_t s = 0; s < elems / kGgufQ5_KBlockElems; ++s) {
        const BlockQ5_K& blk = src[s];
        const float d = gguf_fp16_to_f32(blk.d);
        const float dmin = gguf_fp16_to_f32(blk.dmin);
        float* y = out + s * kGgufQ5_KBlockElems;
        for (std::uint32_t g = 0; g < 4; ++g) {
            std::uint8_t sc = 0;
            std::uint8_t m = 0;
            unpack_q4_k_scale_min(static_cast<int>(g * 2U), blk.scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            unpack_q4_k_scale_min(static_cast<int>(g * 2U + 1U), blk.scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);
            const std::uint8_t bit_lo = static_cast<std::uint8_t>(1U << (2U * g));
            const std::uint8_t bit_hi = static_cast<std::uint8_t>(1U << (2U * g + 1U));
            for (std::uint32_t l = 0; l < 32; ++l) {
                const std::uint8_t byte = blk.qs[g * 32U + l];
                const int q_lo = static_cast<int>(byte & 0x0FU) +
                                 ((blk.qh[l] & bit_lo) ? 16 : 0);
                const int q_hi = static_cast<int>(byte >> 4U) +
                                 ((blk.qh[l] & bit_hi) ? 16 : 0);
                y[g * 64U + l] = d1 * static_cast<float>(q_lo) - m1;
                y[g * 64U + 32U + l] = d2 * static_cast<float>(q_hi) - m2;
            }
        }
    }
    return true;
}

bool dequantize_row_q6_k(const void* blocks, float* out, std::size_t elems) noexcept {
    if (!blocks || !out || elems % kGgufQ6_KBlockElems != 0) {
        return false;
    }
    const auto* src = static_cast<const BlockQ6_K*>(blocks);
    for (std::size_t s = 0; s < elems / kGgufQ6_KBlockElems; ++s) {
        const BlockQ6_K& blk = src[s];
        const float d = gguf_fp16_to_f32(blk.d);
        float* y = out + s * kGgufQ6_KBlockElems;
        const std::uint8_t* ql = blk.ql;
        const std::uint8_t* qh = blk.qh;
        const std::int8_t* sc = blk.scales;
        for (std::size_t n = 0; n < kGgufQ6_KBlockElems; n += 128) {
            for (std::size_t l = 0; l < 32; ++l) {
                const int is = static_cast<int>(l / 16);
                const int q1 = static_cast<int>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[n + l] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                y[n + 32 + l] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                y[n + 64 + l] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                y[n + 96 + l] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return true;
}

bool dequantize_row_dense(GgmlType type, const void* data, float* out, std::size_t elems) noexcept {
    if (!data || !out) {
        return false;
    }
    if (type == GgmlType::F32) {
        std::memcpy(out, data, elems * sizeof(float));
        return true;
    }
    if (type == GgmlType::F16) {
        const auto* src = static_cast<const std::uint16_t*>(data);
        for (std::size_t i = 0; i < elems; ++i) {
            out[i] = gguf_fp16_to_f32(src[i]);
        }
        return true;
    }
    if (type == GgmlType::BF16) {
        const auto* src = static_cast<const std::uint16_t*>(data);
        for (std::size_t i = 0; i < elems; ++i) {
            const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
            std::memcpy(&out[i], &bits, sizeof(float));
        }
        return true;
    }
    return false;
}

bool dequantize_row(GgmlType type, const void* blocks, float* out, std::size_t elems) noexcept {
    switch (type) {
        case GgmlType::Q4_0: return dequantize_row_q4_0(blocks, out, elems);
        case GgmlType::Q5_0: return dequantize_row_q5_0(blocks, out, elems);
        case GgmlType::Q8_0: return dequantize_row_q8_0(blocks, out, elems);
        case GgmlType::Q2_K: return dequantize_row_q2_k(blocks, out, elems);
        case GgmlType::Q3_K: return dequantize_row_q3_k(blocks, out, elems);
        case GgmlType::Q4_K: return dequantize_row_q4_k(blocks, out, elems);
        case GgmlType::Q5_K: return dequantize_row_q5_k(blocks, out, elems);
        case GgmlType::Q6_K: return dequantize_row_q6_k(blocks, out, elems);
        case GgmlType::IQ4_XS: return dequantize_row_iq4_xs(blocks, out, elems);
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16: return dequantize_row_dense(type, blocks, out, elems);
        default: return false;
    }
}

bool gemv_q4_0(const void* blocks, const float* x, float* y, std::uint32_t rows,
               std::uint32_t cols, std::uint32_t row_begin, std::uint32_t row_end,
               const float* bias) noexcept {
    if (cols % kGgufQ4_0BlockElems != 0 ||
        !valid_gemv_args(blocks, x, y, rows, row_begin, row_end, kGgufQ4_0BlockElems)) {
        return false;
    }
    const auto* src = static_cast<const BlockQ4_0*>(blocks);
    const std::uint32_t nblocks = cols / kGgufQ4_0BlockElems;
    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        float v = dot_q4_0_row(src + static_cast<std::size_t>(r) * nblocks, x, nblocks);
        if (bias) {
            v += bias[r];
        }
        y[r] = v;
    }
    return true;
}

bool gemv_q5_0(const void* blocks, const float* x, float* y, std::uint32_t rows,
               std::uint32_t cols, std::uint32_t row_begin, std::uint32_t row_end,
               const float* bias) noexcept {
    if (cols % kGgufQ5_0BlockElems != 0 ||
        !valid_gemv_args(blocks, x, y, rows, row_begin, row_end, kGgufQ5_0BlockElems)) {
        return false;
    }
    const auto* src = static_cast<const BlockQ5_0*>(blocks);
    const std::uint32_t nblocks = cols / kGgufQ5_0BlockElems;
    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        float v = dot_q5_0_row(src + static_cast<std::size_t>(r) * nblocks, x, nblocks);
        if (bias) {
            v += bias[r];
        }
        y[r] = v;
    }
    return true;
}

bool gemv_q8_0(const void* blocks, const float* x, float* y, std::uint32_t rows,
               std::uint32_t cols, std::uint32_t row_begin, std::uint32_t row_end,
               const float* bias) noexcept {
    if (cols % kGgufQ8_0BlockElems != 0 ||
        !valid_gemv_args(blocks, x, y, rows, row_begin, row_end, kGgufQ8_0BlockElems)) {
        return false;
    }
    const auto* src = static_cast<const BlockQ8_0*>(blocks);
    const std::uint32_t nblocks = cols / kGgufQ8_0BlockElems;
    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        float v = dot_q8_0_row(src + static_cast<std::size_t>(r) * nblocks, x, nblocks);
        if (bias) {
            v += bias[r];
        }
        y[r] = v;
    }
    return true;
}

bool gemv_q2_k(const void* blocks, const float* x, float* y, std::uint32_t rows,
               std::uint32_t cols, std::uint32_t row_begin, std::uint32_t row_end,
               const float* bias) noexcept {
    if (cols % kGgufQ2_KBlockElems != 0 ||
        !valid_gemv_args(blocks, x, y, rows, row_begin, row_end, kGgufQ2_KBlockElems)) {
        return false;
    }
    const auto* src = static_cast<const BlockQ2_K*>(blocks);
    const std::uint32_t nsuper = cols / kGgufQ2_KBlockElems;
    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        float v = dot_q2_k_row(src + static_cast<std::size_t>(r) * nsuper, x, nsuper);
        if (bias) {
            v += bias[r];
        }
        y[r] = v;
    }
    return true;
}

bool gemv_q3_k(const void* blocks, const float* x, float* y, std::uint32_t rows,
               std::uint32_t cols, std::uint32_t row_begin, std::uint32_t row_end,
               const float* bias) noexcept {
    if (cols % kGgufQ3_KBlockElems != 0 ||
        !valid_gemv_args(blocks, x, y, rows, row_begin, row_end, kGgufQ3_KBlockElems)) {
        return false;
    }
    const auto* src = static_cast<const BlockQ3_K*>(blocks);
    const std::uint32_t nsuper = cols / kGgufQ3_KBlockElems;
    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        float v = dot_q3_k_row(src + static_cast<std::size_t>(r) * nsuper, x, nsuper);
        if (bias) {
            v += bias[r];
        }
        y[r] = v;
    }
    return true;
}

bool gemv_iq4_xs(const void* blocks, const float* x, float* y, std::uint32_t rows,
                 std::uint32_t cols, std::uint32_t row_begin, std::uint32_t row_end,
                 const float* bias) noexcept {
    if (cols % kGgufIQ4_XSBlockElems != 0 ||
        !valid_gemv_args(blocks, x, y, rows, row_begin, row_end, kGgufIQ4_XSBlockElems)) {
        return false;
    }
    const auto* src = static_cast<const BlockIQ4_XS*>(blocks);
    const std::uint32_t nsuper = cols / kGgufIQ4_XSBlockElems;
    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        float v = dot_iq4_xs_row(src + static_cast<std::size_t>(r) * nsuper, x, nsuper);
        if (bias) {
            v += bias[r];
        }
        y[r] = v;
    }
    return true;
}

bool gemv_q4_k(const void* blocks, const float* x, float* y, std::uint32_t rows,
               std::uint32_t cols, std::uint32_t row_begin, std::uint32_t row_end,
               const float* bias) noexcept {
    if (cols % kGgufQ4_KBlockElems != 0 ||
        !valid_gemv_args(blocks, x, y, rows, row_begin, row_end, kGgufQ4_KBlockElems)) {
        return false;
    }
    const auto* src = static_cast<const BlockQ4_K*>(blocks);
    const std::uint32_t nsuper = cols / kGgufQ4_KBlockElems;
    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        float v = dot_q4_k_row(src + static_cast<std::size_t>(r) * nsuper, x, nsuper);
        if (bias) {
            v += bias[r];
        }
        y[r] = v;
    }
    return true;
}

bool gemv_q5_k(const void* blocks, const float* x, float* y, std::uint32_t rows,
               std::uint32_t cols, std::uint32_t row_begin, std::uint32_t row_end,
               const float* bias) noexcept {
    if (cols % kGgufQ5_KBlockElems != 0 ||
        !valid_gemv_args(blocks, x, y, rows, row_begin, row_end, kGgufQ5_KBlockElems)) {
        return false;
    }
    const auto* src = static_cast<const BlockQ5_K*>(blocks);
    const std::uint32_t nsuper = cols / kGgufQ5_KBlockElems;
    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        float v = dot_q5_k_row(src + static_cast<std::size_t>(r) * nsuper, x, nsuper);
        if (bias) {
            v += bias[r];
        }
        y[r] = v;
    }
    return true;
}

bool gemv_q6_k(const void* blocks, const float* x, float* y, std::uint32_t rows,
               std::uint32_t cols, std::uint32_t row_begin, std::uint32_t row_end,
               const float* bias) noexcept {
    if (cols % kGgufQ6_KBlockElems != 0 ||
        !valid_gemv_args(blocks, x, y, rows, row_begin, row_end, kGgufQ6_KBlockElems)) {
        return false;
    }
    const auto* src = static_cast<const BlockQ6_K*>(blocks);
    const std::uint32_t nsuper = cols / kGgufQ6_KBlockElems;
    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        float v = dot_q6_k_row(src + static_cast<std::size_t>(r) * nsuper, x, nsuper);
        if (bias) {
            v += bias[r];
        }
        y[r] = v;
    }
    return true;
}

bool gguf_gemv(GgmlType type, const void* blocks, const float* x, float* y,
               std::uint32_t rows, std::uint32_t cols, std::uint32_t row_begin,
               std::uint32_t row_end, const float* bias) noexcept {
    switch (type) {
        case GgmlType::Q4_0: return gemv_q4_0(blocks, x, y, rows, cols, row_begin, row_end, bias);
        case GgmlType::Q5_0: return gemv_q5_0(blocks, x, y, rows, cols, row_begin, row_end, bias);
        case GgmlType::Q8_0: return gemv_q8_0(blocks, x, y, rows, cols, row_begin, row_end, bias);
        case GgmlType::Q2_K: return gemv_q2_k(blocks, x, y, rows, cols, row_begin, row_end, bias);
        case GgmlType::Q3_K: return gemv_q3_k(blocks, x, y, rows, cols, row_begin, row_end, bias);
        case GgmlType::Q4_K: return gemv_q4_k(blocks, x, y, rows, cols, row_begin, row_end, bias);
        case GgmlType::Q5_K: return gemv_q5_k(blocks, x, y, rows, cols, row_begin, row_end, bias);
        case GgmlType::Q6_K: return gemv_q6_k(blocks, x, y, rows, cols, row_begin, row_end, bias);
        case GgmlType::IQ4_XS: return gemv_iq4_xs(blocks, x, y, rows, cols, row_begin, row_end, bias);
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16: {
            if (!blocks || !x || !y || rows == 0 || row_begin > row_end || row_end > rows) {
                return false;
            }
            for (std::uint32_t r = row_begin; r < row_end; ++r) {
                const void* row = static_cast<const std::uint8_t*>(blocks) +
                                  static_cast<std::size_t>(r) * gguf_row_bytes(type, cols);
                float v = 0.0f;
                if (type == GgmlType::F32) {
                    v = dot_f32_row(static_cast<const float*>(row), x, cols);
                } else if (type == GgmlType::F16) {
                    v = dot_f16_row(static_cast<const std::uint16_t*>(row), x, cols);
                } else {
                    v = dot_bf16_row(static_cast<const std::uint16_t*>(row), x, cols);
                }
                if (bias) {
                    v += bias[r];
                }
                y[r] = v;
            }
            return true;
        }
        default: return false;
    }
}

} // namespace udf::core
