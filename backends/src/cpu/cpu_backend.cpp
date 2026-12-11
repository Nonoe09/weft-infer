#include "cpu_thread_team.hpp"
#include "udf/backends/compute_backend.hpp"
#include "udf/backends/cpu_kernels.hpp"
#include "udf/pal/sys_probe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#  if defined(_MSC_VER)
#    include <immintrin.h>
#  else
#    include <x86intrin.h>
#  endif
#endif

namespace udf::backends {

float fp16_bits_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;
    std::uint32_t f_bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            std::uint32_t m = mant;
            std::int32_t e = -14;
            while ((m & 0x0400U) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            const std::uint32_t f_exp = static_cast<std::uint32_t>(e + 127) << 23;
            f_bits = sign | f_exp | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000U | (mant << 13);
    } else {
        const std::uint32_t f_exp = (exp + 112U) << 23;
        f_bits = sign | f_exp | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

std::uint16_t f32_to_fp16_bits(float v) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 127;
    const std::uint32_t mant = bits & 0x007FFFFFU;

    if (exp == 128) {
        return static_cast<std::uint16_t>(sign | 0x7C00U | (mant ? 1U : 0U));
    }
    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | 0x7BFFU);
    }
    if (exp < -24) {
        return sign;
    }
    if (exp < -14) {
        const std::uint32_t m = mant | 0x00800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp + 13);
        return static_cast<std::uint16_t>(sign | (m >> shift));
    }
    const std::uint16_t h_exp = static_cast<std::uint16_t>((exp + 15) << 10);
    const std::uint16_t h_mant = static_cast<std::uint16_t>((mant + 0x00001000U) >> 13);
    return static_cast<std::uint16_t>(sign | h_exp | (h_mant & 0x03FFU));
}

void prepare_w4a8_activations(const float* x,
                              std::uint32_t batch_size,
                              std::uint32_t cols,
                              std::uint32_t group_size,
                              PreparedW4A8Input& out) noexcept {
    out.batch_size = batch_size;
    out.cols = cols;
    out.group_size = group_size;
    out.groups_per_row = cols / group_size;

    const std::size_t half_cols = cols / 2;
    out.q_even.resize(static_cast<std::size_t>(batch_size) * half_cols);
    out.q_odd.resize(static_cast<std::size_t>(batch_size) * half_cols);
    out.scales.resize(static_cast<std::size_t>(batch_size) * out.groups_per_row);
    out.sum_q_x.resize(static_cast<std::size_t>(batch_size) * out.groups_per_row);

    for (std::uint32_t b = 0; b < batch_size; ++b) {
        const float* x_row = x + static_cast<std::size_t>(b) * cols;
        std::int8_t* qe_row = out.q_even.data() + static_cast<std::size_t>(b) * half_cols;
        std::int8_t* qo_row = out.q_odd.data() + static_cast<std::size_t>(b) * half_cols;
        float* s_row = out.scales.data() + static_cast<std::size_t>(b) * out.groups_per_row;
        std::int32_t* sum_row = out.sum_q_x.data() + static_cast<std::size_t>(b) * out.groups_per_row;

        for (std::uint32_t g = 0; g < out.groups_per_row; ++g) {
            const std::uint32_t col0 = g * group_size;
            const float* gx = x_row + col0;
            const std::uint32_t half_col0 = col0 / 2;
            float amax = 0.0f;

#if defined(__aarch64__) || defined(_M_ARM64)
            {
                float32x4_t vmax = vdupq_n_f32(0.0f);
                std::uint32_t k = 0;
                for (; k + 8 <= group_size; k += 8) {
                    const float32x4_t a0 = vabsq_f32(vld1q_f32(gx + k));
                    const float32x4_t a1 = vabsq_f32(vld1q_f32(gx + k + 4));
                    vmax = vmaxq_f32(vmax, vmaxq_f32(a0, a1));
                }
                amax = vmaxvq_f32(vmax);
                for (; k < group_size; ++k) {
                    amax = std::max(amax, std::abs(gx[k]));
                }
            }
            const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_row[g] = scale;

            std::int32_t sum_q = 0;
            std::uint32_t k = 0;
            {
                const int32x4_t vmin = vdupq_n_s32(-127);
                const int32x4_t vmax_i = vdupq_n_s32(127);
                int32x4_t vsum_e = vdupq_n_s32(0);
                int32x4_t vsum_o = vdupq_n_s32(0);
                for (; k + 16 <= group_size; k += 16) {
                    const float32x4_t f0 = vmulq_n_f32(vld1q_f32(gx + k), inv_scale);
                    const float32x4_t f1 = vmulq_n_f32(vld1q_f32(gx + k + 4), inv_scale);
                    const float32x4_t f2 = vmulq_n_f32(vld1q_f32(gx + k + 8), inv_scale);
                    const float32x4_t f3 = vmulq_n_f32(vld1q_f32(gx + k + 12), inv_scale);

                    const int32x4_t i0 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(f0), vmin), vmax_i);
                    const int32x4_t i1 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(f1), vmin), vmax_i);
                    const int32x4_t i2 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(f2), vmin), vmax_i);
                    const int32x4_t i3 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(f3), vmin), vmax_i);

                    const int32x4_t ev0 = vuzp1q_s32(i0, i1);
                    const int32x4_t ev1 = vuzp1q_s32(i2, i3);
                    const int32x4_t od0 = vuzp2q_s32(i0, i1);
                    const int32x4_t od1 = vuzp2q_s32(i2, i3);

                    vsum_e = vaddq_s32(vsum_e, vaddq_s32(ev0, ev1));
                    vsum_o = vaddq_s32(vsum_o, vaddq_s32(od0, od1));

                    const int16x8_t ev16 = vcombine_s16(vqmovn_s32(ev0), vqmovn_s32(ev1));
                    const int16x8_t od16 = vcombine_s16(vqmovn_s32(od0), vqmovn_s32(od1));
                    const std::uint32_t p = k / 2;
                    vst1_s8(qe_row + half_col0 + p, vqmovn_s16(ev16));
                    vst1_s8(qo_row + half_col0 + p, vqmovn_s16(od16));
                }
                sum_q = vaddvq_s32(vaddq_s32(vsum_e, vsum_o));
            }
            for (std::uint32_t p = k / 2; p < group_size / 2; ++p) {
                const auto q0 = static_cast<std::int8_t>(
                    std::clamp<long>(std::lround(gx[2 * p] * inv_scale), -127, 127));
                const auto q1 = static_cast<std::int8_t>(
                    std::clamp<long>(std::lround(gx[2 * p + 1] * inv_scale), -127, 127));
                qe_row[half_col0 + p] = q0;
                qo_row[half_col0 + p] = q1;
                sum_q += static_cast<std::int32_t>(q0) + static_cast<std::int32_t>(q1);
            }
            sum_row[g] = sum_q;
#else
            for (std::uint32_t k = 0; k < group_size; ++k) {
                amax = std::max(amax, std::abs(gx[k]));
            }
            const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_row[g] = scale;

            std::int32_t sum_q = 0;
            for (std::uint32_t p = 0; p < group_size / 2; ++p) {
                const auto q0 = static_cast<std::int8_t>(
                    std::clamp<long>(std::lround(gx[2 * p] * inv_scale), -127, 127));
                const auto q1 = static_cast<std::int8_t>(
                    std::clamp<long>(std::lround(gx[2 * p + 1] * inv_scale), -127, 127));
                qe_row[half_col0 + p] = q0;
                qo_row[half_col0 + p] = q1;
                sum_q += static_cast<std::int32_t>(q0) + static_cast<std::int32_t>(q1);
            }
            sum_row[g] = sum_q;
#endif
        }
    }
}

namespace {

inline float fast_fp16_load(const std::uint16_t* ptr) noexcept {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h;
    std::memcpy(&h, ptr, sizeof(h));
    return static_cast<float>(h);
#else
    return fp16_bits_to_f32(*ptr);
#endif
}

struct AlignedDeleter {
    void operator()(void* ptr) const noexcept {
        if (!ptr) {
            return;
        }
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }
};

template <typename T>
using AlignedBuf = std::unique_ptr<T[], AlignedDeleter>;

template <typename T>
AlignedBuf<T> make_aligned_array(std::size_t count, std::size_t alignment = 128) {
    const std::size_t align = std::max<std::size_t>(alignment, alignof(T));
    std::size_t bytes = count * sizeof(T);
    bytes = ((bytes + align - 1) / align) * align;
    if (bytes == 0) {
        bytes = align;
    }
#if defined(_WIN32)
    void* p = _aligned_malloc(bytes, align);
#else
    void* p = std::aligned_alloc(align, bytes);
#endif
    return AlignedBuf<T>(static_cast<T*>(p));
}

inline std::int32_t resolve_group_zp(const std::uint8_t* z_row,
                                     core::QuantZeroMode mode,
                                     std::uint32_t g) noexcept {
    if (mode == core::QuantZeroMode::AsymmetricPerGroup && z_row != nullptr) {
        return static_cast<std::int32_t>(z_row[g]);
    }
    return 8;
}

void group_int4_w4a8_scalar_range(const std::uint8_t* packed_w,
                                  const std::uint16_t* scales_f16,
                                  const std::uint8_t* qzeros,
                                  core::QuantZeroMode zero_mode,
                                  const float* bias,
                                  const PreparedW4A8Input& qx,
                                  float* y,
                                  std::uint32_t rows,
                                  std::uint32_t row_begin,
                                  std::uint32_t row_end,
                                  std::size_t w_stride,
                                  std::size_t s_stride) noexcept {
    const std::uint32_t packed_cols = qx.cols / 2;
    const std::uint32_t half_gs = qx.group_size / 2;
    const std::uint32_t groups_per_row = qx.groups_per_row;
    const std::size_t w_step = (w_stride > 0) ? w_stride : packed_cols;
    const std::size_t s_step = (s_stride > 0) ? s_stride : groups_per_row;

    for (std::uint32_t b = 0; b < qx.batch_size; ++b) {
        const std::int8_t* qe = qx.q_even.data() + static_cast<std::size_t>(b) * packed_cols;
        const std::int8_t* qo = qx.q_odd.data() + static_cast<std::size_t>(b) * packed_cols;
        const float* sx = qx.scales.data() + static_cast<std::size_t>(b) * groups_per_row;
        const std::int32_t* sum_x = qx.sum_q_x.data() + static_cast<std::size_t>(b) * groups_per_row;
        float* y_row = y + static_cast<std::size_t>(b) * rows;

        for (std::uint32_t r = row_begin; r < row_end; ++r) {
            const std::uint8_t* w_row = packed_w + static_cast<std::size_t>(r) * w_step;
            const std::uint16_t* s_row = scales_f16 + static_cast<std::size_t>(r) * s_step;
            const std::uint8_t* z_row =
                (zero_mode == core::QuantZeroMode::AsymmetricPerGroup && qzeros)
                    ? (qzeros + static_cast<std::size_t>(r) * s_step)
                    : nullptr;
            float acc = bias ? bias[r] : 0.0f;
            for (std::uint32_t g = 0; g < groups_per_row; ++g) {
                const std::uint32_t p0 = g * half_gs;
                std::int32_t dot = -resolve_group_zp(z_row, zero_mode, g) * sum_x[g];
                for (std::uint32_t p = 0; p < half_gs; ++p) {
                    const std::uint8_t byte = w_row[p0 + p];
                    const std::int32_t u0 = static_cast<std::int32_t>(byte & 0x0FU);
                    const std::int32_t u1 = static_cast<std::int32_t>(byte >> 4);
                    dot += u0 * static_cast<std::int32_t>(qe[p0 + p]) +
                           u1 * static_cast<std::int32_t>(qo[p0 + p]);
                }
                acc += static_cast<float>(dot) * (fast_fp16_load(s_row + g) * sx[g]);
            }
            y_row[r] = acc;
        }
    }
}

#if defined(__aarch64__) || defined(_M_ARM64)
#  if defined(__ARM_FEATURE_DOTPROD) || defined(__GNUC__) || defined(__clang__)
#    if !defined(__ARM_FEATURE_DOTPROD)
__attribute__((target("dotprod")))
#    endif
void group_int4_w4a8_sdot_range(const std::uint8_t* packed_w,
                                const std::uint16_t* scales_f16,
                                const std::uint8_t* qzeros,
                                core::QuantZeroMode zero_mode,
                                const float* bias,
                                const PreparedW4A8Input& qx,
                                float* y,
                                std::uint32_t rows,
                                std::uint32_t row_begin,
                                std::uint32_t row_end,
                                std::size_t w_stride,
                                std::size_t s_stride) noexcept {
    const std::uint32_t packed_cols = qx.cols / 2;
    const std::uint32_t half_gs = qx.group_size / 2;
    const std::uint32_t groups_per_row = qx.groups_per_row;
    const std::size_t w_step = (w_stride > 0) ? w_stride : packed_cols;
    const std::size_t s_step = (s_stride > 0) ? s_stride : groups_per_row;
    const bool use_asym = (zero_mode == core::QuantZeroMode::AsymmetricPerGroup && qzeros != nullptr);
    const uint8x16_t mask0F = vdupq_n_u8(0x0F);

    for (std::uint32_t b = 0; b < qx.batch_size; ++b) {
        const std::int8_t* qe = qx.q_even.data() + static_cast<std::size_t>(b) * packed_cols;
        const std::int8_t* qo = qx.q_odd.data() + static_cast<std::size_t>(b) * packed_cols;
        const float* sx = qx.scales.data() + static_cast<std::size_t>(b) * groups_per_row;
        const std::int32_t* sum_x = qx.sum_q_x.data() + static_cast<std::size_t>(b) * groups_per_row;
        float* y_row = y + static_cast<std::size_t>(b) * rows;

        std::uint32_t r = row_begin;
        if (qx.group_size == 128) {
            for (; r + 4 <= row_end; r += 4) {
                const std::uint8_t* w0 = packed_w + static_cast<std::size_t>(r + 0) * w_step;
                const std::uint8_t* w1 = packed_w + static_cast<std::size_t>(r + 1) * w_step;
                const std::uint8_t* w2 = packed_w + static_cast<std::size_t>(r + 2) * w_step;
                const std::uint8_t* w3 = packed_w + static_cast<std::size_t>(r + 3) * w_step;
                const std::uint16_t* s0 = scales_f16 + static_cast<std::size_t>(r + 0) * s_step;
                const std::uint16_t* s1 = scales_f16 + static_cast<std::size_t>(r + 1) * s_step;
                const std::uint16_t* s2 = scales_f16 + static_cast<std::size_t>(r + 2) * s_step;
                const std::uint16_t* s3 = scales_f16 + static_cast<std::size_t>(r + 3) * s_step;
                const std::uint8_t* z0 = use_asym ? (qzeros + static_cast<std::size_t>(r + 0) * s_step) : nullptr;
                const std::uint8_t* z1 = use_asym ? (qzeros + static_cast<std::size_t>(r + 1) * s_step) : nullptr;
                const std::uint8_t* z2 = use_asym ? (qzeros + static_cast<std::size_t>(r + 2) * s_step) : nullptr;
                const std::uint8_t* z3 = use_asym ? (qzeros + static_cast<std::size_t>(r + 3) * s_step) : nullptr;

                float32x4_t acc_v = bias ? vld1q_f32(bias + r) : vdupq_n_f32(0.0f);

                for (std::uint32_t g = 0; g < groups_per_row; ++g) {
                    const std::uint32_t p0 = g * 64U;
                    const int8x16_t xe0 = vld1q_s8(qe + p0 + 0);
                    const int8x16_t xe1 = vld1q_s8(qe + p0 + 16);
                    const int8x16_t xe2 = vld1q_s8(qe + p0 + 32);
                    const int8x16_t xe3 = vld1q_s8(qe + p0 + 48);

                    const int8x16_t xo0 = vld1q_s8(qo + p0 + 0);
                    const int8x16_t xo1 = vld1q_s8(qo + p0 + 16);
                    const int8x16_t xo2 = vld1q_s8(qo + p0 + 32);
                    const int8x16_t xo3 = vld1q_s8(qo + p0 + 48);

                    auto dot_group_row = [&](const std::uint8_t* wp) -> int32x4_t {
                        int32x4_t d0 = vdupq_n_s32(0);
                        int32x4_t d1 = vdupq_n_s32(0);
                        const uint8x16_t pk0 = vld1q_u8(wp + p0 + 0);
                        const uint8x16_t pk1 = vld1q_u8(wp + p0 + 16);
                        const uint8x16_t pk2 = vld1q_u8(wp + p0 + 32);
                        const uint8x16_t pk3 = vld1q_u8(wp + p0 + 48);

                        d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vandq_u8(pk0, mask0F)), xe0);
                        d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vshrq_n_u8(pk0, 4)), xo0);
                        d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vandq_u8(pk1, mask0F)), xe1);
                        d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vshrq_n_u8(pk1, 4)), xo1);
                        d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vandq_u8(pk2, mask0F)), xe2);
                        d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vshrq_n_u8(pk2, 4)), xo2);
                        d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vandq_u8(pk3, mask0F)), xe3);
                        d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vshrq_n_u8(pk3, 4)), xo3);
                        return vaddq_s32(d0, d1);
                    };

                    const int32x4_t r0v = dot_group_row(w0);
                    const int32x4_t r1v = dot_group_row(w1);
                    const int32x4_t r2v = dot_group_row(w2);
                    const int32x4_t r3v = dot_group_row(w3);

                    const int32x4_t zp4 = use_asym
                        ? int32x4_t{static_cast<std::int32_t>(z0[g]),
                                    static_cast<std::int32_t>(z1[g]),
                                    static_cast<std::int32_t>(z2[g]),
                                    static_cast<std::int32_t>(z3[g])}
                        : vdupq_n_s32(8);
                    const int32x4_t sum4 = vsubq_s32(
                        vpaddq_s32(vpaddq_s32(r0v, r1v), vpaddq_s32(r2v, r3v)),
                        vmulq_n_s32(zp4, sum_x[g]));

                    const float scale_x = sx[g];
                    const float32x4_t vs = {
                        fast_fp16_load(s0 + g) * scale_x,
                        fast_fp16_load(s1 + g) * scale_x,
                        fast_fp16_load(s2 + g) * scale_x,
                        fast_fp16_load(s3 + g) * scale_x,
                    };
                    acc_v = vfmaq_f32(acc_v, vcvtq_f32_s32(sum4), vs);
                }

                vst1q_f32(y_row + r, acc_v);
            }
        }

        for (; r < row_end; ++r) {
            const std::uint8_t* w_row = packed_w + static_cast<std::size_t>(r) * w_step;
            const std::uint16_t* s_row = scales_f16 + static_cast<std::size_t>(r) * s_step;
            const std::uint8_t* z_row = use_asym ? (qzeros + static_cast<std::size_t>(r) * s_step) : nullptr;
            float total_acc = bias ? bias[r] : 0.0f;

            for (std::uint32_t g = 0; g < groups_per_row; ++g) {
                const std::uint32_t p0 = g * half_gs;
                int32x4_t d = vdupq_n_s32(0);
                std::uint32_t p = 0;
                for (; p + 16 <= half_gs; p += 16) {
                    const uint8x16_t pk = vld1q_u8(w_row + p0 + p);
                    d = vdotq_s32(d, vreinterpretq_s8_u8(vandq_u8(pk, mask0F)),
                                  vld1q_s8(qe + p0 + p));
                    d = vdotq_s32(d, vreinterpretq_s8_u8(vshrq_n_u8(pk, 4)),
                                  vld1q_s8(qo + p0 + p));
                }
                std::int32_t dot = vaddvq_s32(d) - resolve_group_zp(z_row, zero_mode, g) * sum_x[g];
                for (; p < half_gs; ++p) {
                    const std::uint8_t byte = w_row[p0 + p];
                    dot += static_cast<std::int32_t>(byte & 0x0FU) *
                               static_cast<std::int32_t>(qe[p0 + p]) +
                           static_cast<std::int32_t>(byte >> 4) *
                               static_cast<std::int32_t>(qo[p0 + p]);
                }
                total_acc += static_cast<float>(dot) * (fast_fp16_load(s_row + g) * sx[g]);
            }
            y_row[r] = total_acc;
        }
    }
}
#  endif

void group_int4_w4a8_neon_fallback_range(const std::uint8_t* packed_w,
                                         const std::uint16_t* scales_f16,
                                         const std::uint8_t* qzeros,
                                         core::QuantZeroMode zero_mode,
                                         const float* bias,
                                         const PreparedW4A8Input& qx,
                                         float* y,
                                         std::uint32_t rows,
                                         std::uint32_t row_begin,
                                         std::uint32_t row_end,
                                         std::size_t w_stride,
                                         std::size_t s_stride) noexcept {
    const std::uint32_t packed_cols = qx.cols / 2;
    const std::uint32_t half_gs = qx.group_size / 2;
    const std::uint32_t groups_per_row = qx.groups_per_row;
    const std::size_t w_step = (w_stride > 0) ? w_stride : packed_cols;
    const std::size_t s_step = (s_stride > 0) ? s_stride : groups_per_row;
    const bool use_asym = (zero_mode == core::QuantZeroMode::AsymmetricPerGroup && qzeros != nullptr);
    const uint8x16_t mask0F = vdupq_n_u8(0x0F);

    for (std::uint32_t b = 0; b < qx.batch_size; ++b) {
        const std::int8_t* qe = qx.q_even.data() + static_cast<std::size_t>(b) * packed_cols;
        const std::int8_t* qo = qx.q_odd.data() + static_cast<std::size_t>(b) * packed_cols;
        const float* sx = qx.scales.data() + static_cast<std::size_t>(b) * groups_per_row;
        const std::int32_t* sum_x = qx.sum_q_x.data() + static_cast<std::size_t>(b) * groups_per_row;
        float* y_row = y + static_cast<std::size_t>(b) * rows;

        for (std::uint32_t r = row_begin; r < row_end; ++r) {
            const std::uint8_t* w_row = packed_w + static_cast<std::size_t>(r) * w_step;
            const std::uint16_t* s_row = scales_f16 + static_cast<std::size_t>(r) * s_step;
            const std::uint8_t* z_row = use_asym ? (qzeros + static_cast<std::size_t>(r) * s_step) : nullptr;
            float total_acc = bias ? bias[r] : 0.0f;

            for (std::uint32_t g = 0; g < groups_per_row; ++g) {
                const std::uint32_t p0 = g * half_gs;
                int32x4_t acc = vdupq_n_s32(0);
                std::uint32_t p = 0;
                for (; p + 16 <= half_gs; p += 16) {
                    const uint8x16_t pk = vld1q_u8(w_row + p0 + p);
                    const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(pk, mask0F));
                    const int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(pk, 4));
                    const int8x16_t xe = vld1q_s8(qe + p0 + p);
                    const int8x16_t xo = vld1q_s8(qo + p0 + p);

                    const int16x8_t p0_lo = vmull_s8(vget_low_s8(lo), vget_low_s8(xe));
                    const int16x8_t p1_lo = vmull_s8(vget_high_s8(lo), vget_high_s8(xe));
                    const int16x8_t p0_hi = vmull_s8(vget_low_s8(hi), vget_low_s8(xo));
                    const int16x8_t p1_hi = vmull_s8(vget_high_s8(hi), vget_high_s8(xo));

                    acc = vpadalq_s16(acc, vaddq_s16(p0_lo, p0_hi));
                    acc = vpadalq_s16(acc, vaddq_s16(p1_lo, p1_hi));
                }
                std::int32_t dot = vaddvq_s32(acc) - resolve_group_zp(z_row, zero_mode, g) * sum_x[g];
                for (; p < half_gs; ++p) {
                    const std::uint8_t byte = w_row[p0 + p];
                    dot += static_cast<std::int32_t>(byte & 0x0FU) *
                               static_cast<std::int32_t>(qe[p0 + p]) +
                           static_cast<std::int32_t>(byte >> 4) *
                               static_cast<std::int32_t>(qo[p0 + p]);
                }
                total_acc += static_cast<float>(dot) * (fast_fp16_load(s_row + g) * sx[g]);
            }
            y_row[r] = total_acc;
        }
    }
}
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
__attribute__((target("avx2")))
void group_int4_w4a8_avx2_range(const std::uint8_t* packed_w,
                                const std::uint16_t* scales_f16,
                                const std::uint8_t* qzeros,
                                core::QuantZeroMode zero_mode,
                                const float* bias,
                                const PreparedW4A8Input& qx,
                                float* y,
                                std::uint32_t rows,
                                std::uint32_t row_begin,
                                std::uint32_t row_end,
                                std::size_t w_stride,
                                std::size_t s_stride) noexcept {
    const std::uint32_t packed_cols = qx.cols / 2;
    const std::uint32_t half_gs = qx.group_size / 2;
    const std::uint32_t groups_per_row = qx.groups_per_row;
    const std::size_t w_step = (w_stride > 0) ? w_stride : packed_cols;
    const std::size_t s_step = (s_stride > 0) ? s_stride : groups_per_row;
    const bool use_asym = (zero_mode == core::QuantZeroMode::AsymmetricPerGroup && qzeros != nullptr);
    const __m256i mask0F = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (std::uint32_t b = 0; b < qx.batch_size; ++b) {
        const std::int8_t* qe = qx.q_even.data() + static_cast<std::size_t>(b) * packed_cols;
        const std::int8_t* qo = qx.q_odd.data() + static_cast<std::size_t>(b) * packed_cols;
        const float* sx = qx.scales.data() + static_cast<std::size_t>(b) * groups_per_row;
        const std::int32_t* sum_x = qx.sum_q_x.data() + static_cast<std::size_t>(b) * groups_per_row;
        float* y_row = y + static_cast<std::size_t>(b) * rows;

        for (std::uint32_t r = row_begin; r < row_end; ++r) {
            const std::uint8_t* w_row = packed_w + static_cast<std::size_t>(r) * w_step;
            const std::uint16_t* s_row = scales_f16 + static_cast<std::size_t>(r) * s_step;
            const std::uint8_t* z_row = use_asym ? (qzeros + static_cast<std::size_t>(r) * s_step) : nullptr;
            float total_acc = bias ? bias[r] : 0.0f;

            for (std::uint32_t g = 0; g < groups_per_row; ++g) {
                const std::uint32_t p0 = g * half_gs;
                __m256i acc32 = _mm256_setzero_si256();
                std::uint32_t p = 0;
                for (; p + 32 <= half_gs; p += 32) {
                    const __m256i pk = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(w_row + p0 + p));
                    const __m256i lo = _mm256_and_si256(pk, mask0F);
                    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F);
                    const __m256i xe = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(qe + p0 + p));
                    const __m256i xo = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(qo + p0 + p));

                    const __m256i prod_e = _mm256_maddubs_epi16(lo, xe);
                    const __m256i prod_o = _mm256_maddubs_epi16(hi, xo);
                    acc32 = _mm256_add_epi32(
                        acc32, _mm256_madd_epi16(_mm256_add_epi16(prod_e, prod_o), ones16));
                }

                alignas(32) std::int32_t lanes[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc32);
                std::int32_t dot = -resolve_group_zp(z_row, zero_mode, g) * sum_x[g] +
                                   lanes[0] + lanes[1] + lanes[2] + lanes[3] +
                                   lanes[4] + lanes[5] + lanes[6] + lanes[7];
                for (; p < half_gs; ++p) {
                    const std::uint8_t byte = w_row[p0 + p];
                    dot += static_cast<std::int32_t>(byte & 0x0FU) *
                               static_cast<std::int32_t>(qe[p0 + p]) +
                           static_cast<std::int32_t>(byte >> 4) *
                               static_cast<std::int32_t>(qo[p0 + p]);
                }
                total_acc += static_cast<float>(dot) * (fast_fp16_load(s_row + g) * sx[g]);
            }
            y_row[r] = total_acc;
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
void group_int4_w4a8_avx512_vnni_range(const std::uint8_t* packed_w,
                                       const std::uint16_t* scales_f16,
                                       const std::uint8_t* qzeros,
                                       core::QuantZeroMode zero_mode,
                                       const float* bias,
                                       const PreparedW4A8Input& qx,
                                       float* y,
                                       std::uint32_t rows,
                                       std::uint32_t row_begin,
                                       std::uint32_t row_end,
                                       std::size_t w_stride,
                                       std::size_t s_stride) noexcept {
    const std::uint32_t packed_cols = qx.cols / 2;
    const std::uint32_t half_gs = qx.group_size / 2;
    const std::uint32_t groups_per_row = qx.groups_per_row;
    const std::size_t w_step = (w_stride > 0) ? w_stride : packed_cols;
    const std::size_t s_step = (s_stride > 0) ? s_stride : groups_per_row;
    const bool use_asym = (zero_mode == core::QuantZeroMode::AsymmetricPerGroup && qzeros != nullptr);
    const __m512i mask0F = _mm512_set1_epi8(0x0F);

    for (std::uint32_t b = 0; b < qx.batch_size; ++b) {
        const std::int8_t* qe = qx.q_even.data() + static_cast<std::size_t>(b) * packed_cols;
        const std::int8_t* qo = qx.q_odd.data() + static_cast<std::size_t>(b) * packed_cols;
        const float* sx = qx.scales.data() + static_cast<std::size_t>(b) * groups_per_row;
        const std::int32_t* sum_x = qx.sum_q_x.data() + static_cast<std::size_t>(b) * groups_per_row;
        float* y_row = y + static_cast<std::size_t>(b) * rows;

        for (std::uint32_t r = row_begin; r < row_end; ++r) {
            const std::uint8_t* w_row = packed_w + static_cast<std::size_t>(r) * w_step;
            const std::uint16_t* s_row = scales_f16 + static_cast<std::size_t>(r) * s_step;
            const std::uint8_t* z_row = use_asym ? (qzeros + static_cast<std::size_t>(r) * s_step) : nullptr;
            float total_acc = bias ? bias[r] : 0.0f;

            for (std::uint32_t g = 0; g < groups_per_row; ++g) {
                const std::uint32_t p0 = g * half_gs;
                __m512i acc32 = _mm512_setzero_si512();
                std::uint32_t p = 0;
                for (; p + 64 <= half_gs; p += 64) {
                    const __m512i pk = _mm512_loadu_si512(w_row + p0 + p);
                    const __m512i lo = _mm512_and_si512(pk, mask0F);
                    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F);
                    const __m512i xe = _mm512_loadu_si512(qe + p0 + p);
                    const __m512i xo = _mm512_loadu_si512(qo + p0 + p);

                    acc32 = _mm512_dpbusd_epi32(acc32, lo, xe);
                    acc32 = _mm512_dpbusd_epi32(acc32, hi, xo);
                }

                std::int32_t dot = _mm512_reduce_add_epi32(acc32) -
                                   resolve_group_zp(z_row, zero_mode, g) * sum_x[g];
                for (; p < half_gs; ++p) {
                    const std::uint8_t byte = w_row[p0 + p];
                    dot += static_cast<std::int32_t>(byte & 0x0FU) *
                               static_cast<std::int32_t>(qe[p0 + p]) +
                           static_cast<std::int32_t>(byte >> 4) *
                               static_cast<std::int32_t>(qo[p0 + p]);
                }
                total_acc += static_cast<float>(dot) * (fast_fp16_load(s_row + g) * sx[g]);
            }
            y_row[r] = total_acc;
        }
    }
}
#endif

} // namespace

void group_int4_gemm_ref_f32(const std::uint8_t* packed_w,
                             const std::uint16_t* scales_f16,
                             const std::uint8_t* qzeros,
                             core::QuantZeroMode zero_mode,
                             const float* bias,
                             const float* x,
                             float* y,
                             std::uint32_t batch_size,
                             std::uint32_t rows,
                             std::uint32_t cols,
                             std::uint32_t group_size,
                             std::size_t weight_row_stride_bytes,
                             std::size_t scale_row_stride_elems) noexcept {
    const std::uint32_t packed_cols = cols / 2;
    const std::uint32_t groups_per_row = cols / group_size;
    const std::size_t w_step = (weight_row_stride_bytes > 0) ? weight_row_stride_bytes : packed_cols;
    const std::size_t s_step = (scale_row_stride_elems > 0) ? scale_row_stride_elems : groups_per_row;
    const bool use_asym = (zero_mode == core::QuantZeroMode::AsymmetricPerGroup && qzeros != nullptr);

    for (std::uint32_t b = 0; b < batch_size; ++b) {
        const float* x_row = x + static_cast<std::size_t>(b) * cols;
        float* y_row = y + static_cast<std::size_t>(b) * rows;
        for (std::uint32_t r = 0; r < rows; ++r) {
            const std::uint8_t* w_row = packed_w + static_cast<std::size_t>(r) * w_step;
            const std::uint16_t* s_row = scales_f16 + static_cast<std::size_t>(r) * s_step;
            const std::uint8_t* z_row = use_asym ? (qzeros + static_cast<std::size_t>(r) * s_step) : nullptr;
            float acc = bias ? bias[r] : 0.0f;
            for (std::uint32_t g = 0; g < groups_per_row; ++g) {
                const float scale = fp16_bits_to_f32(s_row[g]);
                const int zp = resolve_group_zp(z_row, zero_mode, g);
                const std::uint32_t col_start = g * group_size;
                float g_acc = 0.0f;
                for (std::uint32_t k = 0; k < group_size; k += 2) {
                    const std::uint8_t byte = w_row[(col_start + k) / 2];
                    const int q0 = static_cast<int>(byte & 0x0FU) - zp;
                    const int q1 = static_cast<int>(byte >> 4) - zp;
                    g_acc += static_cast<float>(q0) * x_row[col_start + k] +
                             static_cast<float>(q1) * x_row[col_start + k + 1];
                }
                acc += g_acc * scale;
            }
            y_row[r] = acc;
        }
    }
}

void group_int4_w4a8_gemm_ref_f32(const std::uint8_t* packed_w,
                                  const std::uint16_t* scales_f16,
                                  const std::uint8_t* qzeros,
                                  core::QuantZeroMode zero_mode,
                                  const float* bias,
                                  const PreparedW4A8Input& qx,
                                  float* y,
                                  std::uint32_t rows,
                                  std::uint32_t row_begin,
                                  std::uint32_t row_end,
                                  std::size_t weight_row_stride_bytes,
                                  std::size_t scale_row_stride_elems) noexcept {
    group_int4_w4a8_scalar_range(
        packed_w, scales_f16, qzeros, zero_mode, bias, qx, y, rows, row_begin, row_end,
        weight_row_stride_bytes, scale_row_stride_elems);
}

const char* group_int4_w4a8_gemm_dispatch(const core::IsaCapabilities& isa,
                                          const std::uint8_t* packed_w,
                                          const std::uint16_t* scales_f16,
                                          const std::uint8_t* qzeros,
                                          core::QuantZeroMode zero_mode,
                                          const float* bias,
                                          const PreparedW4A8Input& qx,
                                          float* y,
                                          std::uint32_t rows,
                                          std::uint32_t row_begin,
                                          std::uint32_t row_end,
                                          std::size_t weight_row_stride_bytes,
                                          std::size_t scale_row_stride_elems) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
#  if defined(__ARM_FEATURE_DOTPROD) || defined(__GNUC__) || defined(__clang__)
    if (isa.arm_dotprod) {
        group_int4_w4a8_sdot_range(
            packed_w, scales_f16, qzeros, zero_mode, bias, qx, y, rows, row_begin, row_end,
            weight_row_stride_bytes, scale_row_stride_elems);
        return "arm64_w4a8_sdot";
    }
#  endif
    group_int4_w4a8_neon_fallback_range(
        packed_w, scales_f16, qzeros, zero_mode, bias, qx, y, rows, row_begin, row_end,
        weight_row_stride_bytes, scale_row_stride_elems);
    return "arm64_w4a8_neon";
#elif (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
    if (isa.avx512f && isa.avx512_vnni) {
        group_int4_w4a8_avx512_vnni_range(
            packed_w, scales_f16, qzeros, zero_mode, bias, qx, y, rows, row_begin, row_end,
            weight_row_stride_bytes, scale_row_stride_elems);
        return "x86_w4a8_avx512_vnni";
    }
    if (isa.avx2) {
        group_int4_w4a8_avx2_range(
            packed_w, scales_f16, qzeros, zero_mode, bias, qx, y, rows, row_begin, row_end,
            weight_row_stride_bytes, scale_row_stride_elems);
        return "x86_w4a8_avx2_maddubs";
    }
    group_int4_w4a8_scalar_range(
        packed_w, scales_f16, qzeros, zero_mode, bias, qx, y, rows, row_begin, row_end,
        weight_row_stride_bytes, scale_row_stride_elems);
    return "scalar_w4a8_fallback";
#else
    (void)isa;
    group_int4_w4a8_scalar_range(
        packed_w, scales_f16, qzeros, zero_mode, bias, qx, y, rows, row_begin, row_end,
        weight_row_stride_bytes, scale_row_stride_elems);
    return "scalar_w4a8_fallback";
#endif
}

std::string group_int4_gemm_dispatch_f32(const core::IsaCapabilities& isa,
                                         const std::uint8_t* packed_w,
                                         const std::uint16_t* scales_f16,
                                         const std::uint8_t* qzeros,
                                         core::QuantZeroMode zero_mode,
                                         const float* bias,
                                         const float* x,
                                         float* y,
                                         std::uint32_t batch_size,
                                         std::uint32_t rows,
                                         std::uint32_t cols,
                                         std::uint32_t group_size,
                                         std::uint32_t row_begin,
                                         std::uint32_t row_end,
                                         std::size_t weight_row_stride_bytes,
                                         std::size_t scale_row_stride_elems) {
    PreparedW4A8Input qx;
    prepare_w4a8_activations(x, batch_size, cols, group_size, qx);
    return group_int4_w4a8_gemm_dispatch(
        isa, packed_w, scales_f16, qzeros, zero_mode, bias, qx, y, rows, row_begin, row_end,
        weight_row_stride_bytes, scale_row_stride_elems);
}

namespace {

void fp16_weights_f32_scalar_range(const std::uint16_t* weights_f16,
                                   const float* x_f32,
                                   float* y_f32,
                                   std::uint32_t batch_size,
                                   std::uint32_t rows,
                                   std::uint32_t cols,
                                   std::uint32_t row_begin,
                                   std::uint32_t row_end) noexcept {
    for (std::uint32_t b = 0; b < batch_size; ++b) {
        const float* x_row = x_f32 + static_cast<std::size_t>(b) * cols;
        float* y_row = y_f32 + static_cast<std::size_t>(b) * rows;
        for (std::uint32_t r = row_begin; r < row_end; ++r) {
            const std::uint16_t* w_row = weights_f16 + static_cast<std::size_t>(r) * cols;
            float acc = 0.0f;
            for (std::uint32_t c = 0; c < cols; ++c) {
                acc += fast_fp16_load(w_row + c) * x_row[c];
            }
            y_row[r] = acc;
        }
    }
}

#if defined(__aarch64__) || defined(_M_ARM64)
#  if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FP16_FORMAT_IEEE)
void fp16_weights_f32_neon_range(const std::uint16_t* weights_f16,
                                 const float* x_f32,
                                 float* y_f32,
                                 std::uint32_t batch_size,
                                 std::uint32_t rows,
                                 std::uint32_t cols,
                                 std::uint32_t row_begin,
                                 std::uint32_t row_end) noexcept {
    for (std::uint32_t b = 0; b < batch_size; ++b) {
        const float* x_row = x_f32 + static_cast<std::size_t>(b) * cols;
        float* y_row = y_f32 + static_cast<std::size_t>(b) * rows;

        std::uint32_t r = row_begin;
        for (; r + 4 <= row_end; r += 4) {
            const std::uint16_t* w0 = weights_f16 + static_cast<std::size_t>(r) * cols;
            const std::uint16_t* w1 = weights_f16 + static_cast<std::size_t>(r + 1) * cols;
            const std::uint16_t* w2 = weights_f16 + static_cast<std::size_t>(r + 2) * cols;
            const std::uint16_t* w3 = weights_f16 + static_cast<std::size_t>(r + 3) * cols;

            float32x4_t acc0a = vdupq_n_f32(0.0f);
            float32x4_t acc0b = vdupq_n_f32(0.0f);
            float32x4_t acc1a = vdupq_n_f32(0.0f);
            float32x4_t acc1b = vdupq_n_f32(0.0f);
            float32x4_t acc2a = vdupq_n_f32(0.0f);
            float32x4_t acc2b = vdupq_n_f32(0.0f);
            float32x4_t acc3a = vdupq_n_f32(0.0f);
            float32x4_t acc3b = vdupq_n_f32(0.0f);

            std::uint32_t c = 0;
            for (; c + 16 <= cols; c += 16) {
                const float32x4_t x0 = vld1q_f32(x_row + c);
                const float32x4_t x1 = vld1q_f32(x_row + c + 4);
                const float32x4_t x2 = vld1q_f32(x_row + c + 8);
                const float32x4_t x3 = vld1q_f32(x_row + c + 12);

                const uint16x8_t hw0a = vld1q_u16(w0 + c);
                const uint16x8_t hw0b = vld1q_u16(w0 + c + 8);
                acc0a = vfmaq_f32(acc0a, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw0a))), x0);
                acc0b = vfmaq_f32(acc0b, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw0a))), x1);
                acc0a = vfmaq_f32(acc0a, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw0b))), x2);
                acc0b = vfmaq_f32(acc0b, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw0b))), x3);

                const uint16x8_t hw1a = vld1q_u16(w1 + c);
                const uint16x8_t hw1b = vld1q_u16(w1 + c + 8);
                acc1a = vfmaq_f32(acc1a, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw1a))), x0);
                acc1b = vfmaq_f32(acc1b, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw1a))), x1);
                acc1a = vfmaq_f32(acc1a, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw1b))), x2);
                acc1b = vfmaq_f32(acc1b, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw1b))), x3);

                const uint16x8_t hw2a = vld1q_u16(w2 + c);
                const uint16x8_t hw2b = vld1q_u16(w2 + c + 8);
                acc2a = vfmaq_f32(acc2a, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw2a))), x0);
                acc2b = vfmaq_f32(acc2b, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw2a))), x1);
                acc2a = vfmaq_f32(acc2a, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw2b))), x2);
                acc2b = vfmaq_f32(acc2b, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw2b))), x3);

                const uint16x8_t hw3a = vld1q_u16(w3 + c);
                const uint16x8_t hw3b = vld1q_u16(w3 + c + 8);
                acc3a = vfmaq_f32(acc3a, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw3a))), x0);
                acc3b = vfmaq_f32(acc3b, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw3a))), x1);
                acc3a = vfmaq_f32(acc3a, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw3b))), x2);
                acc3b = vfmaq_f32(acc3b, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw3b))), x3);
            }
            for (; c + 8 <= cols; c += 8) {
                const float32x4_t x0 = vld1q_f32(x_row + c);
                const float32x4_t x1 = vld1q_f32(x_row + c + 4);
                const uint16x8_t hw0 = vld1q_u16(w0 + c);
                const uint16x8_t hw1 = vld1q_u16(w1 + c);
                const uint16x8_t hw2 = vld1q_u16(w2 + c);
                const uint16x8_t hw3 = vld1q_u16(w3 + c);
                acc0a = vfmaq_f32(acc0a, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw0))), x0);
                acc0b = vfmaq_f32(acc0b, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw0))), x1);
                acc1a = vfmaq_f32(acc1a, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw1))), x0);
                acc1b = vfmaq_f32(acc1b, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw1))), x1);
                acc2a = vfmaq_f32(acc2a, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw2))), x0);
                acc2b = vfmaq_f32(acc2b, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw2))), x1);
                acc3a = vfmaq_f32(acc3a, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw3))), x0);
                acc3b = vfmaq_f32(acc3b, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw3))), x1);
            }

            float s0 = vaddvq_f32(vaddq_f32(acc0a, acc0b));
            float s1 = vaddvq_f32(vaddq_f32(acc1a, acc1b));
            float s2 = vaddvq_f32(vaddq_f32(acc2a, acc2b));
            float s3 = vaddvq_f32(vaddq_f32(acc3a, acc3b));
            for (; c < cols; ++c) {
                const float xv = x_row[c];
                s0 += fast_fp16_load(w0 + c) * xv;
                s1 += fast_fp16_load(w1 + c) * xv;
                s2 += fast_fp16_load(w2 + c) * xv;
                s3 += fast_fp16_load(w3 + c) * xv;
            }
            y_row[r] = s0;
            y_row[r + 1] = s1;
            y_row[r + 2] = s2;
            y_row[r + 3] = s3;
        }

        for (; r < row_end; ++r) {
            const std::uint16_t* w_row = weights_f16 + static_cast<std::size_t>(r) * cols;
            float32x4_t acca = vdupq_n_f32(0.0f);
            float32x4_t accb = vdupq_n_f32(0.0f);
            std::uint32_t c = 0;
            for (; c + 8 <= cols; c += 8) {
                const uint16x8_t hw = vld1q_u16(w_row + c);
                acca = vfmaq_f32(acca, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw))),
                                 vld1q_f32(x_row + c));
                accb = vfmaq_f32(accb, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw))),
                                 vld1q_f32(x_row + c + 4));
            }
            float acc = vaddvq_f32(vaddq_f32(acca, accb));
            for (; c < cols; ++c) {
                acc += fast_fp16_load(w_row + c) * x_row[c];
            }
            y_row[r] = acc;
        }
    }
}
#  endif
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
__attribute__((target("avx2,fma,f16c")))
inline float hsum256_ps(__m256 v) noexcept {
    alignas(32) float buf[8];
    _mm256_store_ps(buf, v);
    return buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
}

__attribute__((target("avx2,fma,f16c")))
void fp16_weights_f32_avx2_f16c_range(const std::uint16_t* weights_f16,
                                      const float* x_f32,
                                      float* y_f32,
                                      std::uint32_t batch_size,
                                      std::uint32_t rows,
                                      std::uint32_t cols,
                                      std::uint32_t row_begin,
                                      std::uint32_t row_end) noexcept {
    for (std::uint32_t b = 0; b < batch_size; ++b) {
        const float* x_row = x_f32 + static_cast<std::size_t>(b) * cols;
        float* y_row = y_f32 + static_cast<std::size_t>(b) * rows;

        std::uint32_t r = row_begin;
        for (; r + 4 <= row_end; r += 4) {
            const std::uint16_t* w0 = weights_f16 + static_cast<std::size_t>(r) * cols;
            const std::uint16_t* w1 = weights_f16 + static_cast<std::size_t>(r + 1) * cols;
            const std::uint16_t* w2 = weights_f16 + static_cast<std::size_t>(r + 2) * cols;
            const std::uint16_t* w3 = weights_f16 + static_cast<std::size_t>(r + 3) * cols;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            std::uint32_t c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m256 xv = _mm256_loadu_ps(x_row + c);
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + c))),
                    xv, acc0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + c))),
                    xv, acc1);
                acc2 = _mm256_fmadd_ps(
                    _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + c))),
                    xv, acc2);
                acc3 = _mm256_fmadd_ps(
                    _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + c))),
                    xv, acc3);
            }

            float s0 = hsum256_ps(acc0);
            float s1 = hsum256_ps(acc1);
            float s2 = hsum256_ps(acc2);
            float s3 = hsum256_ps(acc3);
            for (; c < cols; ++c) {
                const float xv = x_row[c];
                s0 += fp16_bits_to_f32(w0[c]) * xv;
                s1 += fp16_bits_to_f32(w1[c]) * xv;
                s2 += fp16_bits_to_f32(w2[c]) * xv;
                s3 += fp16_bits_to_f32(w3[c]) * xv;
            }
            y_row[r] = s0;
            y_row[r + 1] = s1;
            y_row[r + 2] = s2;
            y_row[r + 3] = s3;
        }
        for (; r < row_end; ++r) {
            const std::uint16_t* w_row = weights_f16 + static_cast<std::size_t>(r) * cols;
            __m256 acc_v = _mm256_setzero_ps();
            std::uint32_t c = 0;
            for (; c + 8 <= cols; c += 8) {
                acc_v = _mm256_fmadd_ps(
                    _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row + c))),
                    _mm256_loadu_ps(x_row + c), acc_v);
            }
            alignas(32) float buf[8];
            _mm256_store_ps(buf, acc_v);
            float acc = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
            for (; c < cols; ++c) {
                acc += fp16_bits_to_f32(w_row[c]) * x_row[c];
            }
            y_row[r] = acc;
        }
    }
}

__attribute__((target("avx512f")))
void fp16_weights_f32_avx512_range(const std::uint16_t* weights_f16,
                                   const float* x_f32,
                                   float* y_f32,
                                   std::uint32_t batch_size,
                                   std::uint32_t rows,
                                   std::uint32_t cols,
                                   std::uint32_t row_begin,
                                   std::uint32_t row_end) noexcept {
    for (std::uint32_t b = 0; b < batch_size; ++b) {
        const float* x_row = x_f32 + static_cast<std::size_t>(b) * cols;
        float* y_row = y_f32 + static_cast<std::size_t>(b) * rows;

        std::uint32_t r = row_begin;
        for (; r + 4 <= row_end; r += 4) {
            const std::uint16_t* w0 = weights_f16 + static_cast<std::size_t>(r) * cols;
            const std::uint16_t* w1 = weights_f16 + static_cast<std::size_t>(r + 1) * cols;
            const std::uint16_t* w2 = weights_f16 + static_cast<std::size_t>(r + 2) * cols;
            const std::uint16_t* w3 = weights_f16 + static_cast<std::size_t>(r + 3) * cols;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();

            std::uint32_t c = 0;
            for (; c + 16 <= cols; c += 16) {
                const __m512 xv = _mm512_loadu_ps(x_row + c);
                acc0 = _mm512_fmadd_ps(
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + c))),
                    xv, acc0);
                acc1 = _mm512_fmadd_ps(
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + c))),
                    xv, acc1);
                acc2 = _mm512_fmadd_ps(
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + c))),
                    xv, acc2);
                acc3 = _mm512_fmadd_ps(
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + c))),
                    xv, acc3);
            }

            float s0 = _mm512_reduce_add_ps(acc0);
            float s1 = _mm512_reduce_add_ps(acc1);
            float s2 = _mm512_reduce_add_ps(acc2);
            float s3 = _mm512_reduce_add_ps(acc3);
            for (; c < cols; ++c) {
                const float xv = x_row[c];
                s0 += fp16_bits_to_f32(w0[c]) * xv;
                s1 += fp16_bits_to_f32(w1[c]) * xv;
                s2 += fp16_bits_to_f32(w2[c]) * xv;
                s3 += fp16_bits_to_f32(w3[c]) * xv;
            }
            y_row[r] = s0;
            y_row[r + 1] = s1;
            y_row[r + 2] = s2;
            y_row[r + 3] = s3;
        }
        for (; r < row_end; ++r) {
            const std::uint16_t* w_row = weights_f16 + static_cast<std::size_t>(r) * cols;
            __m512 acc_v = _mm512_setzero_ps();
            std::uint32_t c = 0;
            for (; c + 16 <= cols; c += 16) {
                acc_v = _mm512_fmadd_ps(
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_row + c))),
                    _mm512_loadu_ps(x_row + c), acc_v);
            }
            float acc = _mm512_reduce_add_ps(acc_v);
            for (; c < cols; ++c) {
                acc += fp16_bits_to_f32(w_row[c]) * x_row[c];
            }
            y_row[r] = acc;
        }
    }
}
#endif

} // namespace

void fp16_row_to_f32(const std::uint16_t* src, float* dst, std::uint32_t count) noexcept {
    std::uint32_t i = 0;
#if (defined(__aarch64__) || defined(_M_ARM64)) && \
    (defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FP16_FORMAT_IEEE))
    for (; i + 8 <= count; i += 8) {
        const uint16x8_t hw = vld1q_u16(src + i);
        vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw))));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw))));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = fast_fp16_load(src + i);
    }
}

void fp16_weights_f32_gemm_ref(const std::uint16_t* weights_f16,
                               const float* x_f32,
                               float* y_f32,
                               std::uint32_t batch_size,
                               std::uint32_t rows,
                               std::uint32_t cols,
                               std::uint32_t row_begin,
                               std::uint32_t row_end) noexcept {
    fp16_weights_f32_scalar_range(
        weights_f16, x_f32, y_f32, batch_size, rows, cols, row_begin, row_end);
}

const char* fp16_weights_f32_gemm_dispatch(const core::IsaCapabilities& isa,
                                           const std::uint16_t* weights_f16,
                                           const float* x_f32,
                                           float* y_f32,
                                           std::uint32_t batch_size,
                                           std::uint32_t rows,
                                           std::uint32_t cols,
                                           std::uint32_t row_begin,
                                           std::uint32_t row_end) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    (void)isa;
#  if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FP16_FORMAT_IEEE)
    fp16_weights_f32_neon_range(
        weights_f16, x_f32, y_f32, batch_size, rows, cols, row_begin, row_end);
    return "arm64_fp16_neon";
#  else
    fp16_weights_f32_scalar_range(
        weights_f16, x_f32, y_f32, batch_size, rows, cols, row_begin, row_end);
    return "scalar_fp16_fallback";
#  endif
#elif (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
    if (isa.avx512f) {
        fp16_weights_f32_avx512_range(
            weights_f16, x_f32, y_f32, batch_size, rows, cols, row_begin, row_end);
        return "x86_fp16_avx512";
    }
    if (isa.avx2 && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma")) {
        fp16_weights_f32_avx2_f16c_range(
            weights_f16, x_f32, y_f32, batch_size, rows, cols, row_begin, row_end);
        return "x86_fp16_avx2_f16c";
    }
    fp16_weights_f32_scalar_range(
        weights_f16, x_f32, y_f32, batch_size, rows, cols, row_begin, row_end);
    return "scalar_fp16_fallback";
#else
    (void)isa;
    fp16_weights_f32_scalar_range(
        weights_f16, x_f32, y_f32, batch_size, rows, cols, row_begin, row_end);
    return "scalar_fp16_fallback";
#endif
}

void prepare_mode_b_query_split(const float* q_heads_f32,
                                std::uint32_t num_q_heads,
                                std::uint32_t head_dim,
                                float* out_q_sum,
                                float* out_q_pos,
                                float* out_q_neg) noexcept {
    if (!q_heads_f32 || num_q_heads == 0U || head_dim == 0U) {
        return;
    }
    for (std::uint32_t qh = 0; qh < num_q_heads; ++qh) {
        const float* qv = q_heads_f32 + static_cast<std::size_t>(qh) * head_dim;
        float* qp = out_q_pos + static_cast<std::size_t>(qh) * head_dim;
        float* qn = out_q_neg + static_cast<std::size_t>(qh) * head_dim;
        float sum = 0.0f;
        for (std::uint32_t d = 0; d < head_dim; ++d) {
            const float x = qv[d];
            sum += x;
            qp[d] = (x > 0.0f) ? x : 0.0f;
            qn[d] = (x < 0.0f) ? x : 0.0f;
        }
        out_q_sum[qh] = sum;
    }
}

void score_mode_b_metadata_simd_range(const core::IsaCapabilities& isa,
                                      const std::uint8_t* layer_meta_base,
                                      std::size_t meta_stride_bytes,
                                      std::uint32_t lb_begin,
                                      std::uint32_t lb_end,
                                      const float* q_sum,
                                      const float* q_pos,
                                      const float* q_neg,
                                      std::uint32_t num_q_heads,
                                      std::uint32_t num_kv_heads,
                                      std::uint32_t head_dim,
                                      float* out_scores) noexcept {
    if (!layer_meta_base || !out_scores || lb_begin >= lb_end || num_q_heads == 0U ||
        num_kv_heads == 0U) {
        return;
    }
    const std::uint32_t kv_dim = num_kv_heads * head_dim;
    const std::uint32_t gqa = std::max<std::uint32_t>(1U, num_q_heads / num_kv_heads);
    const std::size_t min_off =
        static_cast<std::size_t>(num_kv_heads) * 2ULL * sizeof(std::uint16_t);

#if defined(__aarch64__) || defined(_M_ARM64)
    (void)isa;
    for (std::uint32_t lb = lb_begin; lb < lb_end; ++lb) {
        const std::uint8_t* m = layer_meta_base + static_cast<std::size_t>(lb) * meta_stride_bytes;
        const auto* off_f16 = reinterpret_cast<const std::uint16_t*>(m);
        const auto* step_f16 = off_f16 + num_kv_heads;
        const std::uint8_t* min_q = m + min_off;
        const std::uint8_t* max_q = min_q + kv_dim;

        float best = -1e30f;
        for (std::uint32_t qh = 0; qh < num_q_heads; ++qh) {
            const std::uint32_t kh = qh / gqa;
            const float off_q = fast_fp16_load(off_f16 + kh);
            const float step_q = fast_fp16_load(step_f16 + kh);
            const float* qp = q_pos + static_cast<std::size_t>(qh) * head_dim;
            const float* qn = q_neg + static_cast<std::size_t>(qh) * head_dim;
            const std::uint8_t* mn = min_q + static_cast<std::size_t>(kh) * head_dim;
            const std::uint8_t* mx = max_q + static_cast<std::size_t>(kh) * head_dim;

            float32x4_t vp0 = vdupq_n_f32(0.0f);
            float32x4_t vp1 = vdupq_n_f32(0.0f);
            float32x4_t vn0 = vdupq_n_f32(0.0f);
            float32x4_t vn1 = vdupq_n_f32(0.0f);
            std::uint32_t d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                const uint8x8_t mx_u8 = vld1_u8(mx + d);
                const uint8x8_t mn_u8 = vld1_u8(mn + d);
                const uint16x8_t mx_u16 = vmovl_u8(mx_u8);
                const uint16x8_t mn_u16 = vmovl_u8(mn_u8);

                const float32x4_t mx_f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(mx_u16)));
                const float32x4_t mx_f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(mx_u16)));
                const float32x4_t mn_f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn_u16)));
                const float32x4_t mn_f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(mn_u16)));

                vp0 = vfmaq_f32(vp0, vld1q_f32(qp + d), mx_f0);
                vp1 = vfmaq_f32(vp1, vld1q_f32(qp + d + 4), mx_f1);
                vn0 = vfmaq_f32(vn0, vld1q_f32(qn + d), mn_f0);
                vn1 = vfmaq_f32(vn1, vld1q_f32(qn + d + 4), mn_f1);
            }
            float acc_p = vaddvq_f32(vaddq_f32(vp0, vp1));
            float acc_n = vaddvq_f32(vaddq_f32(vn0, vn1));
            for (; d < head_dim; ++d) {
                acc_p += qp[d] * static_cast<float>(mx[d]);
                acc_n += qn[d] * static_cast<float>(mn[d]);
            }
            const float s = off_q * q_sum[qh] + step_q * (acc_p + acc_n);
            if (s > best) {
                best = s;
            }
        }
        out_scores[lb] = best;
    }
    return;
#elif (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
    if (isa.avx2 && __builtin_cpu_supports("fma")) {
        auto run_avx2 = [&]() __attribute__((target("avx2,fma"))) {
            for (std::uint32_t lb = lb_begin; lb < lb_end; ++lb) {
                const std::uint8_t* m =
                    layer_meta_base + static_cast<std::size_t>(lb) * meta_stride_bytes;
                const auto* off_f16 = reinterpret_cast<const std::uint16_t*>(m);
                const auto* step_f16 = off_f16 + num_kv_heads;
                const std::uint8_t* min_q = m + min_off;
                const std::uint8_t* max_q = min_q + kv_dim;

                float best = -1e30f;
                for (std::uint32_t qh = 0; qh < num_q_heads; ++qh) {
                    const std::uint32_t kh = qh / gqa;
                    const float off_q = fast_fp16_load(off_f16 + kh);
                    const float step_q = fast_fp16_load(step_f16 + kh);
                    const float* qp = q_pos + static_cast<std::size_t>(qh) * head_dim;
                    const float* qn = q_neg + static_cast<std::size_t>(qh) * head_dim;
                    const std::uint8_t* mn = min_q + static_cast<std::size_t>(kh) * head_dim;
                    const std::uint8_t* mx = max_q + static_cast<std::size_t>(kh) * head_dim;

                    __m256 vp = _mm256_setzero_ps();
                    __m256 vn = _mm256_setzero_ps();
                    std::uint32_t d = 0;
                    for (; d + 8 <= head_dim; d += 8) {
                        const __m128i mx8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mx + d));
                        const __m128i mn8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn + d));
                        const __m256 mx_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mx8));
                        const __m256 mn_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mn8));
                        vp = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d), mx_f, vp);
                        vn = _mm256_fmadd_ps(_mm256_loadu_ps(qn + d), mn_f, vn);
                    }
                    alignas(32) float tp[8], tn[8];
                    _mm256_store_ps(tp, vp);
                    _mm256_store_ps(tn, vn);
                    float acc_p = tp[0] + tp[1] + tp[2] + tp[3] + tp[4] + tp[5] + tp[6] + tp[7];
                    float acc_n = tn[0] + tn[1] + tn[2] + tn[3] + tn[4] + tn[5] + tn[6] + tn[7];
                    for (; d < head_dim; ++d) {
                        acc_p += qp[d] * static_cast<float>(mx[d]);
                        acc_n += qn[d] * static_cast<float>(mn[d]);
                    }
                    const float s = off_q * q_sum[qh] + step_q * (acc_p + acc_n);
                    if (s > best) {
                        best = s;
                    }
                }
                out_scores[lb] = best;
            }
        };
        run_avx2();
        return;
    }
#endif
    (void)isa;
    for (std::uint32_t lb = lb_begin; lb < lb_end; ++lb) {
        const std::uint8_t* m = layer_meta_base + static_cast<std::size_t>(lb) * meta_stride_bytes;
        const auto* off_f16 = reinterpret_cast<const std::uint16_t*>(m);
        const auto* step_f16 = off_f16 + num_kv_heads;
        const std::uint8_t* min_q = m + min_off;
        const std::uint8_t* max_q = min_q + kv_dim;
        float best = -1e30f;
        for (std::uint32_t qh = 0; qh < num_q_heads; ++qh) {
            const std::uint32_t kh = qh / gqa;
            const float off_q = fast_fp16_load(off_f16 + kh);
            const float step_q = fast_fp16_load(step_f16 + kh);
            const float* qp = q_pos + static_cast<std::size_t>(qh) * head_dim;
            const float* qn = q_neg + static_cast<std::size_t>(qh) * head_dim;
            const std::uint8_t* mn = min_q + static_cast<std::size_t>(kh) * head_dim;
            const std::uint8_t* mx = max_q + static_cast<std::size_t>(kh) * head_dim;
            float ap = 0.0f, an = 0.0f;
            for (std::uint32_t d = 0; d < head_dim; ++d) {
                ap += qp[d] * static_cast<float>(mx[d]);
                an += qn[d] * static_cast<float>(mn[d]);
            }
            const float s = off_q * q_sum[qh] + step_q * (ap + an);
            if (s > best) {
                best = s;
            }
        }
        out_scores[lb] = best;
    }
}

namespace {

class CpuComputeBackend final : public IComputeBackend {
public:
    core::BackendKind kind() const override {
#if defined(__aarch64__) || defined(_M_ARM64)
        return core::BackendKind::CpuArm64;
#else
        return core::BackendKind::CpuX86;
#endif
    }

    std::string name() const override { return "cpu"; }

    core::Result<std::vector<core::ComputeDeviceInfo>> discover_devices() override {
        return std::vector<core::ComputeDeviceInfo>{};
    }

    core::Result<core::GpuComputeBench> benchmark_device(std::uint32_t, std::size_t) override {
        return core::Status::NotSupported("CPU backend is benchmarked via benchmark_cpu_group_int4");
    }

    core::Result<core::PcieTransferBench> benchmark_pcie_transfers(std::uint32_t) override {
        return core::Status::NotSupported("CPU backend has no PCIe device transfers");
    }

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
void stream_triad_avx2_range(const float* a,
                             const float* b,
                             float* c,
                             std::size_t begin,
                             std::size_t end,
                             float scalar) noexcept {
    std::size_t i = begin;
    while (i < end && ((reinterpret_cast<std::uintptr_t>(c + i) & 31U) != 0U)) {
        c[i] = a[i] + scalar * b[i];
        ++i;
    }
    const bool ab_aligned = ((reinterpret_cast<std::uintptr_t>(a + i) & 31U) == 0U) &&
                            ((reinterpret_cast<std::uintptr_t>(b + i) & 31U) == 0U);
    const __m256 v_sc = _mm256_set1_ps(scalar);
    if (ab_aligned) {
        for (; i + 32 <= end; i += 32) {
            const __m256 a0 = _mm256_load_ps(a + i + 0);
            const __m256 b0 = _mm256_load_ps(b + i + 0);
            const __m256 a1 = _mm256_load_ps(a + i + 8);
            const __m256 b1 = _mm256_load_ps(b + i + 8);
            const __m256 a2 = _mm256_load_ps(a + i + 16);
            const __m256 b2 = _mm256_load_ps(b + i + 16);
            const __m256 a3 = _mm256_load_ps(a + i + 24);
            const __m256 b3 = _mm256_load_ps(b + i + 24);
            _mm256_stream_ps(c + i + 0, _mm256_fmadd_ps(v_sc, b0, a0));
            _mm256_stream_ps(c + i + 8, _mm256_fmadd_ps(v_sc, b1, a1));
            _mm256_stream_ps(c + i + 16, _mm256_fmadd_ps(v_sc, b2, a2));
            _mm256_stream_ps(c + i + 24, _mm256_fmadd_ps(v_sc, b3, a3));
        }
        for (; i + 8 <= end; i += 8) {
            _mm256_stream_ps(c + i,
                             _mm256_fmadd_ps(v_sc, _mm256_load_ps(b + i), _mm256_load_ps(a + i)));
        }
    } else {
        for (; i + 8 <= end; i += 8) {
            _mm256_stream_ps(c + i,
                             _mm256_fmadd_ps(v_sc, _mm256_loadu_ps(b + i), _mm256_loadu_ps(a + i)));
        }
    }
    for (; i < end; ++i) {
        c[i] = a[i] + scalar * b[i];
    }
    _mm_sfence();
}
#endif

    core::Result<double> benchmark_host_stream_bw_gbps(const core::CpuTopology& topo,
                                                       std::size_t working_set_bytes) override {
        const std::size_t min_ws = std::max<std::size_t>(
            256ULL * 1024ULL * 1024ULL,
            std::max(topo.l3_cache_bytes * 8ULL, topo.l2_cache_bytes * 8ULL));
        const std::size_t total_bytes = (working_set_bytes > 0) ? working_set_bytes : min_ws;
        const std::size_t num_floats = std::max<std::size_t>(1024, total_bytes / sizeof(float));

        auto a = make_aligned_array<float>(num_floats, 128);
        auto b = make_aligned_array<float>(num_floats, 128);
        auto c = make_aligned_array<float>(num_floats, 128);
        if (!a || !b || !c) {
            return core::Status::InternalError("Failed to allocate aligned stream benchmark buffers");
        }

        const std::uint32_t phys =
            (topo.physical_cores > 0U) ? topo.physical_cores : topo.logical_cores;
        const std::uint32_t threads = std::max<std::uint32_t>(
            1U, (topo.performance_cores > 0U && topo.performance_cores < phys)
                    ? topo.performance_cores
                    : phys);
        const std::size_t chunk_floats =
            std::max<std::size_t>(8, ((num_floats / threads) / 8U) * 8U);

        auto sys_probe = pal::create_sys_probe();
        detail::PersistentTeam team(threads, sys_probe.get(), true);
        team.parallel_for(num_floats, [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                a[i] = 1.0f;
                b[i] = 2.0f;
                c[i] = 0.0f;
            }
        }, chunk_floats);

#if defined(__x86_64__) || defined(_M_X64)
        const bool use_avx2_stream = topo.isa.avx2 && __builtin_cpu_supports("fma");
#endif
        auto run_triad = [&](float scalar) {
            team.parallel_for(num_floats, [&](std::size_t begin, std::size_t end) {
#if defined(__x86_64__) || defined(_M_X64)
                if (use_avx2_stream) {
                    stream_triad_avx2_range(a.get(), b.get(), c.get(), begin, end, scalar);
                    return;
                }
#endif
                for (std::size_t i = begin; i < end; ++i) {
                    c[i] = a[i] + scalar * b[i];
                }
            }, chunk_floats);
        };

        run_triad(1.5f);

        std::vector<double> samples_gbps;
        constexpr int kIters = 5;
        volatile float sink = 0.0f;
        for (int iter = 0; iter < kIters; ++iter) {
            const auto t0 = std::chrono::steady_clock::now();
            run_triad(1.5f);
            const auto t1 = std::chrono::steady_clock::now();
            sink = c[iter % num_floats];
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            const double bytes_moved = static_cast<double>(num_floats) * 3.0 * sizeof(float);
            if (sec > 0.0) {
                samples_gbps.push_back((bytes_moved / sec) / 1e9);
            }
        }
        (void)sink;
        if (samples_gbps.empty()) {
            return 0.0;
        }
        std::sort(samples_gbps.begin(), samples_gbps.end());
        return samples_gbps[samples_gbps.size() / 2];
    }

    core::Result<core::CpuComputeBench> benchmark_cpu_group_int4(
        const core::CpuTopology& topo,
        const ExpertMatrixSpec& spec,
        const CpuBenchOptions& opts) override {
        core::CpuComputeBench out;
        out.probe_status = core::ProbeStatus::Measured;
        out.group_size = spec.group_size;

        const std::uint32_t p_threads =
            (topo.performance_cores > 0) ? topo.performance_cores : topo.logical_cores;
        const std::uint32_t all_threads = std::max<std::uint32_t>(1, topo.logical_cores);

        std::string active_kernel;
        out.p_core_only_gemv_bw_gbps = run_gemv_bw_trial(
            topo, spec, p_threads, true, opts.working_set_bytes, opts.iterations, active_kernel);
        out.active_isa_kernel = active_kernel;

        if (opts.benchmark_both_core_modes && all_threads > p_threads) {
            out.all_core_gemv_bw_gbps = run_gemv_bw_trial(
                topo, spec, all_threads, false, opts.working_set_bytes, opts.iterations, active_kernel);
        } else {
            out.all_core_gemv_bw_gbps = out.p_core_only_gemv_bw_gbps;
        }

        if (out.all_core_gemv_bw_gbps > out.p_core_only_gemv_bw_gbps * 1.05 &&
            all_threads > p_threads) {
            out.recommended_p_core_only = false;
            out.recommended_threads = all_threads;
        } else {
            out.recommended_p_core_only = true;
            out.recommended_threads = p_threads;
        }
        return out;
    }

    core::Result<double> benchmark_expert_latency_ms(std::uint32_t /*device_index*/,
                                                     const ExpertMatrixSpec& spec,
                                                     std::uint32_t batch_size,
                                                     bool /*include_h2d_weight_stream*/) override {
        auto sys_probe = pal::create_sys_probe();
        auto topo_res = sys_probe ? sys_probe->probe_cpu_topology()
                                  : core::Result<core::CpuTopology>(core::CpuTopology{});
        const core::CpuTopology topo = topo_res.ok() ? topo_res.value() : core::CpuTopology{};
        const std::uint32_t threads = std::max<std::uint32_t>(
            1, topo.performance_cores > 0 ? topo.performance_cores : topo.logical_cores);

        const std::uint32_t rows = spec.intermediate_dim;
        const std::uint32_t cols = spec.hidden_dim;
        const std::uint32_t gs = spec.group_size;
        const std::size_t packed_bytes = static_cast<std::size_t>(rows) * (cols / 2);
        const std::size_t scale_elems = static_cast<std::size_t>(rows) * (cols / gs);

        std::vector<AlignedBuf<std::uint8_t>> weights;
        std::vector<AlignedBuf<std::uint16_t>> scales;
        for (std::uint32_t m = 0; m < spec.num_matrices; ++m) {
            auto w = make_aligned_array<std::uint8_t>(packed_bytes, 128);
            auto s = make_aligned_array<std::uint16_t>(scale_elems, 128);
            std::memset(w.get(), 0x87, packed_bytes);
            std::fill(s.get(), s.get() + scale_elems, static_cast<std::uint16_t>(0x3C00));
            weights.push_back(std::move(w));
            scales.push_back(std::move(s));
        }
        auto x = make_aligned_array<float>(static_cast<std::size_t>(batch_size) * cols, 128);
        auto y = make_aligned_array<float>(static_cast<std::size_t>(batch_size) * rows, 128);
        std::fill(x.get(), x.get() + static_cast<std::size_t>(batch_size) * cols, 0.25f);

        PreparedW4A8Input qx;
        detail::PersistentTeam team(threads, sys_probe.get(), true);
        prepare_w4a8_activations(x.get(), batch_size, cols, gs, qx);
        for (std::uint32_t m = 0; m < spec.num_matrices; ++m) {
            team.parallel_for(rows, [&](std::size_t r0, std::size_t r1) {
                group_int4_w4a8_gemm_dispatch(
                    topo.isa, weights[m].get(), scales[m].get(), nullptr,
                    core::QuantZeroMode::Symmetric8, nullptr, qx, y.get(), rows,
                    static_cast<std::uint32_t>(r0), static_cast<std::uint32_t>(r1));
            });
        }

        std::vector<double> samples_ms;
        constexpr int kRuns = 5;
        for (int run = 0; run < kRuns; ++run) {
            const auto t0 = std::chrono::steady_clock::now();
            prepare_w4a8_activations(x.get(), batch_size, cols, gs, qx);
            team.parallel_for(rows, [&](std::size_t r0, std::size_t r1) {
                const std::uint32_t rb = static_cast<std::uint32_t>(r0);
                const std::uint32_t re = static_cast<std::uint32_t>(r1);
                for (std::uint32_t m = 0; m < spec.num_matrices; ++m) {
                    group_int4_w4a8_gemm_dispatch(
                        topo.isa, weights[m].get(), scales[m].get(), nullptr,
                        core::QuantZeroMode::Symmetric8, nullptr, qx, y.get(), rows, rb, re);
                }
            });
            const auto t1 = std::chrono::steady_clock::now();
            samples_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(samples_ms.begin(), samples_ms.end());
        return samples_ms[samples_ms.size() / 2];
    }

private:
    static double run_gemv_bw_trial(const core::CpuTopology& topo,
                                    const ExpertMatrixSpec& spec,
                                    std::uint32_t threads,
                                    bool p_core_only,
                                    std::size_t override_ws_bytes,
                                    std::uint32_t iterations,
                                    std::string& out_kernel_name) {
        const std::uint32_t cols = std::max<std::uint32_t>(128, spec.hidden_dim);
        const std::uint32_t rows = std::max<std::uint32_t>(256, spec.intermediate_dim);
        const std::uint32_t gs = spec.group_size;

        const std::size_t bytes_per_matrix =
            static_cast<std::size_t>(rows) * (cols / 2) +
            static_cast<std::size_t>(rows) * (cols / gs) * sizeof(std::uint16_t);
        const std::size_t min_ws = (override_ws_bytes > 0)
                                       ? override_ws_bytes
                                       : std::max<std::size_t>(
                                             64ULL * 1024ULL * 1024ULL,
                                             std::max(topo.l3_cache_bytes * 4ULL,
                                                      topo.l2_cache_bytes * 4ULL));
        const std::size_t num_slots =
            std::clamp<std::size_t>((min_ws + bytes_per_matrix - 1) / bytes_per_matrix, 2, 16);

        std::vector<AlignedBuf<std::uint8_t>> w_pool;
        std::vector<AlignedBuf<std::uint16_t>> s_pool;
        for (std::size_t i = 0; i < num_slots; ++i) {
            auto w = make_aligned_array<std::uint8_t>(static_cast<std::size_t>(rows) * (cols / 2), 128);
            auto s = make_aligned_array<std::uint16_t>(static_cast<std::size_t>(rows) * (cols / gs), 128);
            std::memset(w.get(), 0x79, static_cast<std::size_t>(rows) * (cols / 2));
            std::fill(s.get(), s.get() + static_cast<std::size_t>(rows) * (cols / gs),
                      static_cast<std::uint16_t>(0x3C00));
            w_pool.push_back(std::move(w));
            s_pool.push_back(std::move(s));
        }

        auto x = make_aligned_array<float>(cols, 128);
        auto y = make_aligned_array<float>(rows, 128);
        std::fill(x.get(), x.get() + cols, 0.5f);

        PreparedW4A8Input qx;
        prepare_w4a8_activations(x.get(), 1, cols, gs, qx);

        auto sys_probe = pal::create_sys_probe();
        detail::PersistentTeam team(threads, sys_probe.get(), p_core_only);

        team.parallel_for(rows, [&](std::size_t r0, std::size_t r1) {
            const std::uint32_t rb = static_cast<std::uint32_t>(r0);
            const std::uint32_t re = static_cast<std::uint32_t>(r1);
            for (std::size_t slot = 0; slot < num_slots; ++slot) {
                const char* k = group_int4_w4a8_gemm_dispatch(
                    topo.isa, w_pool[slot].get(), s_pool[slot].get(), nullptr,
                    core::QuantZeroMode::Symmetric8, nullptr, qx, y.get(), rows, rb, re);
                if (r0 == 0 && slot == 0) {
                    out_kernel_name = k;
                }
            }
        }, 64);

        std::vector<double> samples_gbps;
        const std::uint32_t iters = std::max<std::uint32_t>(3, iterations);
        volatile float sink = 0.0f;
        for (std::uint32_t it = 0; it < iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            prepare_w4a8_activations(x.get(), 1, cols, gs, qx);
            team.parallel_for(rows, [&](std::size_t r0, std::size_t r1) {
                const std::uint32_t rb = static_cast<std::uint32_t>(r0);
                const std::uint32_t re = static_cast<std::uint32_t>(r1);
                for (std::size_t slot = 0; slot < num_slots; ++slot) {
                    group_int4_w4a8_gemm_dispatch(
                        topo.isa, w_pool[slot].get(), s_pool[slot].get(), nullptr,
                        core::QuantZeroMode::Symmetric8, nullptr, qx, y.get(), rows, rb, re);
                }
            }, 64);
            const auto t1 = std::chrono::steady_clock::now();
            sink = y[it % rows];
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            const double bytes_moved = static_cast<double>(bytes_per_matrix) * num_slots;
            if (sec > 0.0) {
                samples_gbps.push_back((bytes_moved / sec) / 1e9);
            }
        }
        (void)sink;
        if (samples_gbps.empty()) {
            return 0.0;
        }
        std::sort(samples_gbps.begin(), samples_gbps.end());
        return samples_gbps[samples_gbps.size() / 2];
    }
};

} // namespace

std::unique_ptr<IComputeBackend> create_cpu_backend() {
    return std::make_unique<CpuComputeBackend>();
}

} // namespace udf::backends
