#include "cuda_kernels.cuh"

#include <cuda_fp16.h>

#include <type_traits>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/device/device_radix_sort.cuh>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
#  include <mma.h>
#endif

#include <cstdint>
#include <cstring>

namespace udf::backends::cuda_kernels {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFU, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, offset));
    }
    return val;
}

__device__ __forceinline__ void pick_better_max(float v,
                                                std::int32_t i,
                                                float& best_v,
                                                std::int32_t& best_i) {
    if (v > best_v || (v == best_v && (best_i < 0 || i < best_i))) {
        best_v = v;
        best_i = i;
    }
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float warp_sums[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        warp_sums[wid] = val;
    }
    __syncthreads();
    if (wid == 0) {
        const int num_warps = (blockDim.x + 31) >> 5;
        float v = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            warp_sums[0] = v;
        }
    }
    __syncthreads();
    return warp_sums[0];
}

__device__ __forceinline__ void store_multi_y(std::uint32_t row,
                                              std::uint32_t b,
                                              std::uint32_t q_out,
                                              std::uint32_t k_out,
                                              std::uint32_t total_out,
                                              half* y0,
                                              half* y1,
                                              half* y2,
                                              half val) {
    if (y1 == nullptr && y2 == nullptr) {
        y0[static_cast<std::size_t>(b) * total_out + row] = val;
    } else if (row < q_out) {
        y0[static_cast<std::size_t>(b) * q_out + row] = val;
    } else if (row < q_out + k_out) {
        y1[static_cast<std::size_t>(b) * k_out + (row - q_out)] = val;
    } else {
        const std::uint32_t v_out = total_out - q_out - k_out;
        y2[static_cast<std::size_t>(b) * v_out + (row - q_out - k_out)] = val;
    }
}

// -----------------------------------------------------------------------------
// 1. Token Embedding Lookup (FP16)
// -----------------------------------------------------------------------------
__global__ void embed_tokens_f16_kernel(const half* __restrict__ embed_table,
                                        const std::int32_t* __restrict__ token_ids,
                                        half* __restrict__ hidden_out,
                                        std::uint32_t num_tokens,
                                        std::uint32_t hidden_size,
                                        std::uint32_t vocab_size) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (c >= hidden_size || t >= num_tokens) {
        return;
    }
    const std::int32_t tid = token_ids[t];
    half v = __float2half(0.0f);
    if (tid >= 0 && static_cast<std::uint32_t>(tid) < vocab_size) {
        v = embed_table[static_cast<std::size_t>(tid) * hidden_size + c];
    }
    hidden_out[static_cast<std::size_t>(t) * hidden_size + c] = v;
}

// -----------------------------------------------------------------------------
// 2. Fused RMSNorm + Residual Add (FP16 IO, FP32 Accum)
// -----------------------------------------------------------------------------
__global__ void rmsnorm_residual_f16_kernel(const half* __restrict__ x,
                                            half* __restrict__ residual,
                                            const float* __restrict__ norm_w,
                                            half* __restrict__ out,
                                            std::uint32_t rows,
                                            std::uint32_t hidden_size,
                                            float eps,
                                            std::uint32_t mode) {
    const std::uint32_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const std::size_t base = static_cast<std::size_t>(row) * hidden_size;
    float local_ss = 0.0f;

    const bool can_vec8 =
        ((hidden_size & 7U) == 0U) && (hidden_size <= 4096U) &&
        ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(out) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(norm_w) & 15U) == 0U) &&
        (mode == 0U || (reinterpret_cast<std::uintptr_t>(residual) & 15U) == 0U);
    if (can_vec8) {
        const std::uint32_t vec8 = hidden_size >> 3;
        const uint4* __restrict__ xv4 = reinterpret_cast<const uint4*>(x + base);
        uint4* __restrict__ rv4 =
            (mode != 0U) ? reinterpret_cast<uint4*>(residual + base) : nullptr;
        uint4* __restrict__ ov4 = reinterpret_cast<uint4*>(out + base);
        const float4* __restrict__ nw4 = reinterpret_cast<const float4*>(norm_w);

        // Up to 4096 / (8 * 256) = 2 chunks of 8 floats per thread held cleanly in registers.
        float cached[16];
        int chunk = 0;
        for (std::uint32_t v = threadIdx.x; v < vec8; v += blockDim.x) {
            const uint4 x4 = xv4[v];
            const half2* xh = reinterpret_cast<const half2*>(&x4);
            float tmp[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(xh[j]);
                tmp[j * 2 + 0] = f.x;
                tmp[j * 2 + 1] = f.y;
            }
            if (mode == 1U) {
                const uint4 r4 = rv4[v];
                const half2* rh = reinterpret_cast<const half2*>(&r4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 rf = __half22float2(rh[j]);
                    tmp[j * 2 + 0] += rf.x;
                    tmp[j * 2 + 1] += rf.y;
                }
            }
            if (mode != 0U) {
                uint4 r_out;
                half2* roh = reinterpret_cast<half2*>(&r_out);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    roh[j] = __floats2half2_rn(tmp[j * 2 + 0], tmp[j * 2 + 1]);
                }
                rv4[v] = r_out;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                local_ss += tmp[j] * tmp[j];
                cached[chunk * 8 + j] = tmp[j];
            }
            ++chunk;
        }

        const float total_ss = block_reduce_sum(local_ss);
        const float inv_rms = rsqrtf(total_ss / static_cast<float>(hidden_size) + eps);
        chunk = 0;
        for (std::uint32_t v = threadIdx.x; v < vec8; v += blockDim.x) {
            const float4 w0 = nw4[v * 2U + 0U];
            const float4 w1 = nw4[v * 2U + 1U];
            uint4 y_out;
            half2* yh = reinterpret_cast<half2*>(&y_out);
            const int b0 = chunk * 8;
            yh[0] = __floats2half2_rn(cached[b0 + 0] * inv_rms * w0.x,
                                      cached[b0 + 1] * inv_rms * w0.y);
            yh[1] = __floats2half2_rn(cached[b0 + 2] * inv_rms * w0.z,
                                      cached[b0 + 3] * inv_rms * w0.w);
            yh[2] = __floats2half2_rn(cached[b0 + 4] * inv_rms * w1.x,
                                      cached[b0 + 5] * inv_rms * w1.y);
            yh[3] = __floats2half2_rn(cached[b0 + 6] * inv_rms * w1.z,
                                      cached[b0 + 7] * inv_rms * w1.w);
            ov4[v] = y_out;
            ++chunk;
        }
        return;
    }

    for (std::uint32_t c = threadIdx.x; c < hidden_size; c += blockDim.x) {
        float v = __half2float(x[base + c]);
        if (mode == 1U) {
            v += __half2float(residual[base + c]);
            residual[base + c] = __float2half_rn(v);
        } else if (mode == 2U) {
            residual[base + c] = __float2half_rn(v);
        }
        local_ss += v * v;
    }

    const float total_ss = block_reduce_sum(local_ss);
    const float inv_rms = rsqrtf(total_ss / static_cast<float>(hidden_size) + eps);
    const half* src = (mode == 0U) ? x : residual;
    for (std::uint32_t c = threadIdx.x; c < hidden_size; c += blockDim.x) {
        const float v = __half2float(src[base + c]);
        out[base + c] = __float2half_rn(v * inv_rms * norm_w[c]);
    }
}

// -----------------------------------------------------------------------------
// 3. W4A16 Quantized Linear (Decode M <= 8 Warp GEMV & Prefill WMMA GEMM)
//    Supports single output OR fused QKV / Gate+Up multi-output cleanly.
// -----------------------------------------------------------------------------
__device__ __forceinline__ half2 u32_to_half2(std::uint32_t u) {
    half2 h;
    std::memcpy(&h, &u, sizeof(h));
    return h;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
// Accumulate 8 INT4 weights (packed in 1 uint32_t word) * 8 FP16 activations (packed in x_v4)
// using IEEE-754 FP16 magic bias 0x6400 (exact 1024 + n - (1024 + zp)) and __byte_perm.
__device__ __forceinline__ void accumulate_w4_word_half2(std::uint32_t word,
                                                         uint4 x_v4,
                                                         half2 h2_1024_zp,
                                                         half2& hsum) {
    const half2 w04 = u32_to_half2((word & 0x000F000FU) | 0x64006400U);
    const half2 w15 = u32_to_half2(((word >> 4) & 0x000F000FU) | 0x64006400U);
    const half2 w26 = u32_to_half2(((word >> 8) & 0x000F000FU) | 0x64006400U);
    const half2 w37 = u32_to_half2(((word >> 12) & 0x000F000FU) | 0x64006400U);

    const half2 x04 = u32_to_half2(__byte_perm(x_v4.x, x_v4.z, 0x5410U));
    const half2 x15 = u32_to_half2(__byte_perm(x_v4.x, x_v4.z, 0x7632U));
    const half2 x26 = u32_to_half2(__byte_perm(x_v4.y, x_v4.w, 0x5410U));
    const half2 x37 = u32_to_half2(__byte_perm(x_v4.y, x_v4.w, 0x7632U));

    hsum = __hfma2(__hsub2(w04, h2_1024_zp), x04, hsum);
    hsum = __hfma2(__hsub2(w15, h2_1024_zp), x15, hsum);
    hsum = __hfma2(__hsub2(w26, h2_1024_zp), x26, hsum);
    hsum = __hfma2(__hsub2(w37, h2_1024_zp), x37, hsum);
}

__device__ __forceinline__ void unpack_w4_word_half2(std::uint32_t word,
                                                     half2 h2_1024_zp,
                                                     half2* dst4) {
    dst4[0] = __hsub2(u32_to_half2((word & 0x000F000FU) | 0x64006400U), h2_1024_zp);
    dst4[1] = __hsub2(u32_to_half2(((word >> 4) & 0x000F000FU) | 0x64006400U), h2_1024_zp);
    dst4[2] = __hsub2(u32_to_half2(((word >> 8) & 0x000F000FU) | 0x64006400U), h2_1024_zp);
    dst4[3] = __hsub2(u32_to_half2(((word >> 12) & 0x000F000FU) | 0x64006400U), h2_1024_zp);
}
#endif

template <bool IsMulti, std::uint32_t ThreadsPerRow, std::uint32_t RowsPerBlock, bool SingleBatch>
__global__ void linear_w4a16_decode_v4_kernel(const std::uint32_t* __restrict__ w_u32,
                                              const half* __restrict__ scales_f16,
                                              const std::uint8_t* __restrict__ qzeros_u8,
                                              const float* __restrict__ bias_f32,
                                              const half* __restrict__ x,
                                              half* __restrict__ y0,
                                              half* __restrict__ y1,
                                              half* __restrict__ y2,
                                              CudaFusedMultiLinearParams p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    const std::uint32_t local_row = threadIdx.x / ThreadsPerRow;
    const std::uint32_t lane_in_row = threadIdx.x & (ThreadsPerRow - 1U);
    const std::uint32_t row = blockIdx.x * RowsPerBlock + local_row;
    const bool valid = (row < p.total_out_features);

    const std::uint32_t k_vec4 = p.k_packs >> 2;
    const std::uint32_t vec_per_group = p.group_size >> 5;

    if constexpr (SingleBatch) {
        float acc = 0.0f;
        if (valid) {
            const uint4* __restrict__ w_row4 =
                reinterpret_cast<const uint4*>(w_u32 + static_cast<std::size_t>(row) * p.k_packs);
            const half* __restrict__ s_row =
                scales_f16 + static_cast<std::size_t>(row) * p.num_groups;
            const std::uint8_t* __restrict__ z_row =
                p.asymmetric ? (qzeros_u8 + static_cast<std::size_t>(row) * p.num_groups) : nullptr;
            const uint4* __restrict__ x_v4 = reinterpret_cast<const uint4*>(x);

            for (std::uint32_t kv = lane_in_row; kv < k_vec4; kv += ThreadsPerRow) {
                const uint4 w4 = __ldg(&w_row4[kv]);
                const std::uint32_t g = kv / vec_per_group;
                const float sc = __half2float(__ldg(&s_row[g]));
                const std::uint32_t zp_u =
                    z_row ? static_cast<std::uint32_t>(__ldg(&z_row[g])) : 8U;
                const half2 h2_1024_zp = u32_to_half2((0x6400U + zp_u) * 0x00010001U);

                const std::size_t x_base = static_cast<std::size_t>(kv) * 4U;
                const uint4 x0 = __ldg(&x_v4[x_base + 0U]);
                const uint4 x1 = __ldg(&x_v4[x_base + 1U]);
                const uint4 x2 = __ldg(&x_v4[x_base + 2U]);
                const uint4 x3 = __ldg(&x_v4[x_base + 3U]);

                half2 hsum0 = __float2half2_rn(0.0f);
                half2 hsum1 = __float2half2_rn(0.0f);
                accumulate_w4_word_half2(w4.x, x0, h2_1024_zp, hsum0);
                accumulate_w4_word_half2(w4.y, x1, h2_1024_zp, hsum1);
                accumulate_w4_word_half2(w4.z, x2, h2_1024_zp, hsum0);
                accumulate_w4_word_half2(w4.w, x3, h2_1024_zp, hsum1);

                const float2 hs = __half22float2(__hadd2(hsum0, hsum1));
                acc += sc * (hs.x + hs.y);
            }
        }

        // Keep all 32 warp lanes converged across __shfl_down_sync.
        for (int offset = static_cast<int>(ThreadsPerRow >> 1); offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset, ThreadsPerRow);
        }
        if (valid && lane_in_row == 0U) {
            const float bias_val = p.has_bias ? bias_f32[row] : 0.0f;
            const half out_h = __float2half_rn(acc + bias_val);
            if constexpr (!IsMulti) {
                y0[row] = out_h;
            } else {
                store_multi_y(row, 0U, p.q_out_features, p.k_out_features, p.total_out_features, y0,
                              y1, y2, out_h);
            }
        }
    } else {
        float acc[8];
#  pragma unroll
        for (int b = 0; b < 8; ++b) {
            acc[b] = 0.0f;
        }
        if (valid) {
            const uint4* __restrict__ w_row4 =
                reinterpret_cast<const uint4*>(w_u32 + static_cast<std::size_t>(row) * p.k_packs);
            const half* __restrict__ s_row =
                scales_f16 + static_cast<std::size_t>(row) * p.num_groups;
            const std::uint8_t* __restrict__ z_row =
                p.asymmetric ? (qzeros_u8 + static_cast<std::size_t>(row) * p.num_groups) : nullptr;
            const std::size_t x_row_v4 = static_cast<std::size_t>(p.in_features) >> 3;
            const uint4* __restrict__ x_v4 = reinterpret_cast<const uint4*>(x);

            for (std::uint32_t kv = lane_in_row; kv < k_vec4; kv += ThreadsPerRow) {
                const uint4 w4 = __ldg(&w_row4[kv]);
                const std::uint32_t g = kv / vec_per_group;
                const float sc = __half2float(__ldg(&s_row[g]));
                const std::uint32_t zp_u =
                    z_row ? static_cast<std::uint32_t>(__ldg(&z_row[g])) : 8U;
                const half2 h2_1024_zp = u32_to_half2((0x6400U + zp_u) * 0x00010001U);

                half2 wd[16];
                unpack_w4_word_half2(w4.x, h2_1024_zp, wd + 0);
                unpack_w4_word_half2(w4.y, h2_1024_zp, wd + 4);
                unpack_w4_word_half2(w4.z, h2_1024_zp, wd + 8);
                unpack_w4_word_half2(w4.w, h2_1024_zp, wd + 12);

                const std::size_t x_base = static_cast<std::size_t>(kv) * 4U;
                for (std::uint32_t b = 0; b < p.batch_rows; ++b) {
                    const uint4* __restrict__ xb4 = x_v4 + static_cast<std::size_t>(b) * x_row_v4 + x_base;
                    const uint4 x0 = __ldg(&xb4[0]);
                    const uint4 x1 = __ldg(&xb4[1]);
                    const uint4 x2 = __ldg(&xb4[2]);
                    const uint4 x3 = __ldg(&xb4[3]);

                    half2 hsum0 = __float2half2_rn(0.0f);
                    half2 hsum1 = __float2half2_rn(0.0f);
                    hsum0 = __hfma2(wd[0], u32_to_half2(__byte_perm(x0.x, x0.z, 0x5410U)), hsum0);
                    hsum1 = __hfma2(wd[1], u32_to_half2(__byte_perm(x0.x, x0.z, 0x7632U)), hsum1);
                    hsum0 = __hfma2(wd[2], u32_to_half2(__byte_perm(x0.y, x0.w, 0x5410U)), hsum0);
                    hsum1 = __hfma2(wd[3], u32_to_half2(__byte_perm(x0.y, x0.w, 0x7632U)), hsum1);
                    hsum0 = __hfma2(wd[4], u32_to_half2(__byte_perm(x1.x, x1.z, 0x5410U)), hsum0);
                    hsum1 = __hfma2(wd[5], u32_to_half2(__byte_perm(x1.x, x1.z, 0x7632U)), hsum1);
                    hsum0 = __hfma2(wd[6], u32_to_half2(__byte_perm(x1.y, x1.w, 0x5410U)), hsum0);
                    hsum1 = __hfma2(wd[7], u32_to_half2(__byte_perm(x1.y, x1.w, 0x7632U)), hsum1);
                    hsum0 = __hfma2(wd[8], u32_to_half2(__byte_perm(x2.x, x2.z, 0x5410U)), hsum0);
                    hsum1 = __hfma2(wd[9], u32_to_half2(__byte_perm(x2.x, x2.z, 0x7632U)), hsum1);
                    hsum0 = __hfma2(wd[10], u32_to_half2(__byte_perm(x2.y, x2.w, 0x5410U)), hsum0);
                    hsum1 = __hfma2(wd[11], u32_to_half2(__byte_perm(x2.y, x2.w, 0x7632U)), hsum1);
                    hsum0 = __hfma2(wd[12], u32_to_half2(__byte_perm(x3.x, x3.z, 0x5410U)), hsum0);
                    hsum1 = __hfma2(wd[13], u32_to_half2(__byte_perm(x3.x, x3.z, 0x7632U)), hsum1);
                    hsum0 = __hfma2(wd[14], u32_to_half2(__byte_perm(x3.y, x3.w, 0x5410U)), hsum0);
                    hsum1 = __hfma2(wd[15], u32_to_half2(__byte_perm(x3.y, x3.w, 0x7632U)), hsum1);

                    const float2 hs = __half22float2(__hadd2(hsum0, hsum1));
                    acc[b] += sc * (hs.x + hs.y);
                }
            }
        }

        const float bias_val = (valid && p.has_bias && lane_in_row == 0U) ? bias_f32[row] : 0.0f;
        for (std::uint32_t b = 0; b < p.batch_rows; ++b) {
            float v = acc[b];
            for (int offset = static_cast<int>(ThreadsPerRow >> 1); offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFU, v, offset, ThreadsPerRow);
            }
            if (valid && lane_in_row == 0U) {
                const half out_h = __float2half_rn(v + bias_val);
                if constexpr (!IsMulti) {
                    y0[static_cast<std::size_t>(b) * p.total_out_features + row] = out_h;
                } else {
                    store_multi_y(row, b, p.q_out_features, p.k_out_features, p.total_out_features,
                                  y0, y1, y2, out_h);
                }
            }
        }
    }
#endif
}

template <bool IsMulti>
__global__ void linear_w4a16_decode_kernel(const std::uint32_t* __restrict__ w_u32,
                                           const half* __restrict__ scales_f16,
                                           const std::uint8_t* __restrict__ qzeros_u8,
                                           const float* __restrict__ bias_f32,
                                           const half* __restrict__ x,
                                           half* __restrict__ y0,
                                           half* __restrict__ y1,
                                           half* __restrict__ y2,
                                           CudaFusedMultiLinearParams p) {
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31;
    const std::uint32_t row = blockIdx.x * 8U + wid;
    if (row >= p.total_out_features) {
        return;
    }

    const std::uint32_t* w_row = w_u32 + static_cast<std::size_t>(row) * p.k_packs;
    const half* s_row = scales_f16 + static_cast<std::size_t>(row) * p.num_groups;
    const std::uint8_t* z_row =
        p.asymmetric ? (qzeros_u8 + static_cast<std::size_t>(row) * p.num_groups) : nullptr;

    float acc[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        acc[b] = 0.0f;
    }

    // 1 warp (32 lanes) reads 32 uint32 words = 128B strictly contiguous per loop step.
    for (std::uint32_t k_pk = lane; k_pk < p.k_packs; k_pk += 32U) {
        const std::uint32_t k0 = k_pk * 8U;
        const std::uint32_t g = k0 / p.group_size;
        const std::uint32_t word = w_row[k_pk];
        const float sc = __half2float(s_row[g]);
        const float zp = z_row ? static_cast<float>(z_row[g]) : 8.0f;

        const float w0 = sc * (static_cast<float>((word >> 0) & 0xFU) - zp);
        const float w1 = sc * (static_cast<float>((word >> 4) & 0xFU) - zp);
        const float w2 = sc * (static_cast<float>((word >> 8) & 0xFU) - zp);
        const float w3 = sc * (static_cast<float>((word >> 12) & 0xFU) - zp);
        const float w4 = sc * (static_cast<float>((word >> 16) & 0xFU) - zp);
        const float w5 = sc * (static_cast<float>((word >> 20) & 0xFU) - zp);
        const float w6 = sc * (static_cast<float>((word >> 24) & 0xFU) - zp);
        const float w7 = sc * (static_cast<float>((word >> 28) & 0xFU) - zp);

        for (std::uint32_t b = 0; b < p.batch_rows; ++b) {
            const half* xb = x + static_cast<std::size_t>(b) * p.in_features + k0;
            const half2 x01 = *reinterpret_cast<const half2*>(xb + 0);
            const half2 x23 = *reinterpret_cast<const half2*>(xb + 2);
            const half2 x45 = *reinterpret_cast<const half2*>(xb + 4);
            const half2 x67 = *reinterpret_cast<const half2*>(xb + 6);
            const float2 fx01 = __half22float2(x01);
            const float2 fx23 = __half22float2(x23);
            const float2 fx45 = __half22float2(x45);
            const float2 fx67 = __half22float2(x67);
            acc[b] += w0 * fx01.x + w1 * fx01.y + w2 * fx23.x + w3 * fx23.y +
                      w4 * fx45.x + w5 * fx45.y + w6 * fx67.x + w7 * fx67.y;
        }
    }

    const float bias_val = (p.has_bias && lane == 0U) ? bias_f32[row] : 0.0f;
    for (std::uint32_t b = 0; b < p.batch_rows; ++b) {
        const float sum = warp_reduce_sum(acc[b]);
        if (lane == 0U) {
            const half out_h = __float2half_rn(sum + bias_val);
            if constexpr (!IsMulti) {
                y0[static_cast<std::size_t>(b) * p.total_out_features + row] = out_h;
            } else {
                store_multi_y(row, b, p.q_out_features, p.k_out_features, p.total_out_features,
                              y0, y1, y2, out_h);
            }
        }
    }
}

template <bool IsMulti>
__global__ void linear_w4a16_prefill_kernel(const std::uint32_t* __restrict__ w_u32,
                                            const half* __restrict__ scales_f16,
                                            const std::uint8_t* __restrict__ qzeros_u8,
                                            const float* __restrict__ bias_f32,
                                            const half* __restrict__ x,
                                            half* __restrict__ y0,
                                            half* __restrict__ y1,
                                            half* __restrict__ y2,
                                            CudaFusedMultiLinearParams p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    // BM=64 (rows of batch), BN=64 (rows of weight), BK=32, 8 warps = 256 threads.
    // Warp layout: 4 warps along M (each 16 M rows) x 2 warps along N (each 32 N cols = 2 x 16).
    constexpr int kTileM = 64;
    constexpr int kTileN = 64;
    constexpr int kTileK = 32;
    constexpr int kPadK = 40; // 32 + 8 halves to avoid shared bank conflicts

    __shared__ union {
        struct {
            half A[kTileM][kPadK];
            half B[kTileN][kPadK];
        } ab;
        float C[kTileM][kTileN + 4];
    } smem;

    const std::uint32_t m_base = blockIdx.y * kTileM;
    const std::uint32_t n_base = blockIdx.x * kTileN;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t wm = wid >> 1; // 0..3 -> 16*wm
    const std::uint32_t wn = wid & 1;  // 0..1 -> 32*wn

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[2];
    nvcuda::wmma::fill_fragment(acc[0], 0.0f);
    nvcuda::wmma::fill_fragment(acc[1], 0.0f);

    for (std::uint32_t k_base = 0; k_base < p.in_features; k_base += kTileK) {
        // 1. Cooperatively load A[64][32] FP16 (2048 halves -> 8 halves/thread across 256 threads).
        for (std::uint32_t idx = threadIdx.x; idx < (kTileM * kTileK) / 2; idx += blockDim.x) {
            const std::uint32_t lin = idx * 2U;
            const std::uint32_t lm = lin / kTileK;
            const std::uint32_t lk = lin % kTileK;
            const std::uint32_t gm = m_base + lm;
            const std::uint32_t gk = k_base + lk;
            half2 h2 = __float2half2_rn(0.0f);
            if (gm < p.batch_rows && gk + 1U < p.in_features) {
                h2 = *reinterpret_cast<const half2*>(
                    x + static_cast<std::size_t>(gm) * p.in_features + gk);
            } else if (gm < p.batch_rows) {
                const half h0 = (gk < p.in_features)
                                    ? x[static_cast<std::size_t>(gm) * p.in_features + gk]
                                    : __float2half(0.0f);
                h2 = __halves2half2(h0, __float2half(0.0f));
            }
            *reinterpret_cast<half2*>(&smem.ab.A[lm][lk]) = h2;
        }

        // 2. Cooperatively dequantize B[64][32] (64 rows * 4 uint32 packs = 256 packs -> 1 pack/thread!).
        {
            const std::uint32_t ln = threadIdx.x >> 2;        // 0..63
            const std::uint32_t pk_in_tile = threadIdx.x & 3; // 0..3 -> 8 weights each
            const std::uint32_t gn = n_base + ln;
            const std::uint32_t gk_pk = (k_base >> 3) + pk_in_tile;
            const std::uint32_t lk = pk_in_tile * 8U;
            if (gn < p.total_out_features && gk_pk < p.k_packs) {
                const std::uint32_t g = (gk_pk * 8U) / p.group_size;
                const std::uint32_t word =
                    w_u32[static_cast<std::size_t>(gn) * p.k_packs + gk_pk];
                const float sc =
                    __half2float(scales_f16[static_cast<std::size_t>(gn) * p.num_groups + g]);
                const float zp =
                    p.asymmetric
                        ? static_cast<float>(
                              qzeros_u8[static_cast<std::size_t>(gn) * p.num_groups + g])
                        : 8.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float qv = static_cast<float>((word >> (4 * j)) & 0xFU);
                    smem.ab.B[ln][lk + j] = __float2half_rn(sc * (qv - zp));
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    smem.ab.B[ln][lk + j] = __float2half(0.0f);
                }
            }
        }
        __syncthreads();

        // 3. Tensor Core WMMA over the two K=16 slices in kTileK=32.
        for (int ks = 0; ks < kTileK; ks += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                                   nvcuda::wmma::row_major>
                frag_a;
            nvcuda::wmma::load_matrix_sync(frag_a, &smem.ab.A[wm * 16][ks], kPadK);
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                // Row-major B[N][K] with ldm=kPadK is identical to col_major [K][N] with ldm=kPadK.
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                                       nvcuda::wmma::col_major>
                    frag_b;
                nvcuda::wmma::load_matrix_sync(frag_b, &smem.ab.B[wn * 32 + nj * 16][ks], kPadK);
                nvcuda::wmma::mma_sync(acc[nj], frag_a, frag_b, acc[nj]);
            }
        }
        __syncthreads();
    }

    // 4. Store C tile into smem.C and write back boundary-safe FP16 with optional bias.
    nvcuda::wmma::store_matrix_sync(&smem.C[wm * 16][wn * 32], acc[0], kTileN + 4,
                                    nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&smem.C[wm * 16][wn * 32 + 16], acc[1], kTileN + 4,
                                    nvcuda::wmma::mem_row_major);
    __syncthreads();

    for (std::uint32_t idx = threadIdx.x; idx < kTileM * kTileN; idx += blockDim.x) {
        const std::uint32_t lm = idx / kTileN;
        const std::uint32_t ln = idx % kTileN;
        const std::uint32_t gm = m_base + lm;
        const std::uint32_t gn = n_base + ln;
        if (gm < p.batch_rows && gn < p.total_out_features) {
            float v = smem.C[lm][ln];
            if (p.has_bias) {
                v += bias_f32[gn];
            }
            const half out_h = __float2half_rn(v);
            if constexpr (!IsMulti) {
                y0[static_cast<std::size_t>(gm) * p.total_out_features + gn] = out_h;
            } else {
                store_multi_y(gn, gm, p.q_out_features, p.k_out_features, p.total_out_features,
                              y0, y1, y2, out_h);
            }
        }
    }
#else
    // Fallback SIMT tile for pre-Volta CUDA architectures (< sm_70).
    const std::uint32_t n = blockIdx.x * 16U + threadIdx.x;
    const std::uint32_t m = blockIdx.y * 16U + threadIdx.y;
    if (m >= p.batch_rows || n >= p.total_out_features) {
        return;
    }
    const std::uint32_t* w_row = w_u32 + static_cast<std::size_t>(n) * p.k_packs;
    const half* s_row = scales_f16 + static_cast<std::size_t>(n) * p.num_groups;
    const std::uint8_t* z_row =
        p.asymmetric ? (qzeros_u8 + static_cast<std::size_t>(n) * p.num_groups) : nullptr;
    const half* x_row = x + static_cast<std::size_t>(m) * p.in_features;

    float acc = p.has_bias ? bias_f32[n] : 0.0f;
    for (std::uint32_t k_pk = 0; k_pk < p.k_packs; ++k_pk) {
        const std::uint32_t k0 = k_pk * 8U;
        const std::uint32_t g = k0 / p.group_size;
        const std::uint32_t word = w_row[k_pk];
        const float sc = __half2float(s_row[g]);
        const float zp = z_row ? static_cast<float>(z_row[g]) : 8.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w = sc * (static_cast<float>((word >> (4 * j)) & 0xFU) - zp);
            acc += w * __half2float(x_row[k0 + j]);
        }
    }
    const half out_h = __float2half_rn(acc);
    if constexpr (!IsMulti) {
        y0[static_cast<std::size_t>(m) * p.total_out_features + n] = out_h;
    } else {
        store_multi_y(n, m, p.q_out_features, p.k_out_features, p.total_out_features,
                      y0, y1, y2, out_h);
    }
#endif
}

// -----------------------------------------------------------------------------
// 4. Fused QK-Norm + RoPE + Paged KV Append (FP16)
// -----------------------------------------------------------------------------
__global__ void qk_norm_rope_append_kv_kernel(half* __restrict__ q_buf,
                                              half* __restrict__ k_buf,
                                              const half* __restrict__ v_buf,
                                              const float* __restrict__ q_norm_w,
                                              const float* __restrict__ k_norm_w,
                                              half* __restrict__ kv_k,
                                              half* __restrict__ kv_v,
                                              const std::int32_t* __restrict__ positions,
                                              const std::int32_t* __restrict__ token_seq_slots,
                                              const std::int32_t* __restrict__ block_table,
                                              const std::uint32_t* __restrict__ arena_kv_off256,
                                              std::uint32_t arena_v_half_elems,
                                              std::uint32_t num_tokens,
                                              std::uint32_t num_q_heads,
                                              std::uint32_t num_kv_heads,
                                              std::uint32_t head_dim,
                                              std::uint32_t block_size,
                                              std::uint32_t max_blocks_per_seq,
                                              bool has_q_norm,
                                              bool has_k_norm,
                                              float rope_theta,
                                              float rms_eps,
                                              const float* __restrict__ inv_freq) {
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t total_heads = num_q_heads + num_kv_heads;
    if (h >= total_heads || t >= num_tokens) {
        return;
    }

    const bool is_q = (h < num_q_heads);
    const std::uint32_t local_h = is_q ? h : (h - num_q_heads);
    const std::uint32_t row_heads = is_q ? num_q_heads : num_kv_heads;
    half* vec = (is_q ? q_buf : k_buf) +
                static_cast<std::size_t>(t) * row_heads * head_dim +
                static_cast<std::size_t>(local_h) * head_dim;

    const bool do_norm = is_q ? has_q_norm : has_k_norm;
    const float* nw = is_q ? q_norm_w : k_norm_w;

    if (do_norm) {
        float local_ss = 0.0f;
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const float x = __half2float(vec[d]);
            local_ss += x * x;
        }
        const float total_ss = block_reduce_sum(local_ss);
        const float inv_rms = rsqrtf(total_ss / static_cast<float>(head_dim) + rms_eps);
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            vec[d] = __float2half_rn(__half2float(vec[d]) * inv_rms * nw[d]);
        }
        __syncthreads();
    }

    const std::uint32_t half_dim = head_dim >> 1;
    const float pos_f = static_cast<float>(positions[t]);
    for (std::uint32_t d = threadIdx.x; d < half_dim; d += blockDim.x) {
        const float freq =
            inv_freq ? inv_freq[d]
                     : 1.0f / powf(rope_theta, static_cast<float>(2U * d) / head_dim);
        float s = 0.0f, c = 0.0f;
        sincosf(pos_f * freq, &s, &c);
        const float x0 = __half2float(vec[d]);
        const float x1 = __half2float(vec[d + half_dim]);
        vec[d] = __float2half_rn(x0 * c - x1 * s);
        vec[d + half_dim] = __float2half_rn(x1 * c + x0 * s);
    }
    __syncthreads();

    if (!is_q) {
        const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
        const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
        const std::uint32_t lb = pos / block_size;
        const std::uint32_t off = pos % block_size;
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(slot) * max_blocks_per_seq + lb];
        if (phys_blk >= 0) {
            const std::size_t kv_blk_base =
                arena_kv_off256
                    ? (static_cast<std::size_t>(arena_kv_off256[phys_blk]) << 7)
                    : (static_cast<std::size_t>(phys_blk) * num_kv_heads * block_size * head_dim);
            const std::size_t head_slot_off =
                (static_cast<std::size_t>(local_h) * block_size + off) * head_dim;
            half* k_dst = kv_k + kv_blk_base + head_slot_off;
            half* v_dst = (arena_kv_off256 ? kv_k : kv_v) + kv_blk_base +
                          (arena_kv_off256 ? static_cast<std::size_t>(arena_v_half_elems) : 0ULL) +
                          head_slot_off;
            const half* v_src = v_buf +
                                static_cast<std::size_t>(t) * num_kv_heads * head_dim +
                                static_cast<std::size_t>(local_h) * head_dim;
            for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
                k_dst[d] = vec[d];
                v_dst[d] = v_src[d];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Split-KV FlashDecoding Paged Attention (8 warps / head)
// -----------------------------------------------------------------------------
template <std::uint32_t HeadDim, std::uint32_t ThreadsPerTok>
__global__ void paged_attention_f16_vec_kernel(const half* __restrict__ q_buf,
                                               const half* __restrict__ kv_k,
                                               const half* __restrict__ kv_v,
                                               const std::int32_t* __restrict__ block_table,
                                               const std::int32_t* __restrict__ seq_lens,
                                               const std::int32_t* __restrict__ true_seq_lens,
                                               const std::int32_t* __restrict__ positions,
                                               const std::int32_t* __restrict__ token_seq_slots,
                                               const std::uint32_t* __restrict__ arena_kv_off256,
                                               std::uint32_t arena_v_half_elems,
                                               half* __restrict__ out_buf,
                                               std::uint32_t num_tokens,
                                               std::uint32_t num_q_heads,
                                               std::uint32_t num_kv_heads,
                                               std::uint32_t block_size,
                                               std::uint32_t max_blocks_per_seq,
                                               float inv_sqrt_d) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (qh >= num_q_heads || t >= num_tokens) {
        return;
    }

    constexpr std::uint32_t TokensPerWarp = 32U / ThreadsPerTok;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t sub = lane / ThreadsPerTok;
    const std::uint32_t d_lane = lane & (ThreadsPerTok - 1U);
    const std::uint32_t d_base = d_lane * 8U;

    const std::uint32_t gqa_ratio = num_q_heads / num_kv_heads;
    const std::uint32_t kvh = qh / gqa_ratio;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
    const std::int32_t seq_len = seq_lens[seq_slot];
    const std::size_t out_base = (static_cast<std::size_t>(t) * num_q_heads + qh) * HeadDim;

    if (seq_len <= 0) {
        if (threadIdx.x < HeadDim) {
            out_buf[out_base + threadIdx.x] = __float2half(0.0f);
        }
        return;
    }

    // Sparse tables compact old blocks but retain the complete recent suffix.
    // Remove future suffix tokens in compact coordinates for each query row.
    const std::uint32_t future = true_seq_lens
        ? static_cast<std::uint32_t>(max(0, true_seq_lens[seq_slot] - static_cast<std::int32_t>(pos + 1U))) : 0U;
    const std::uint32_t max_attend_pos = true_seq_lens
        ? static_cast<std::uint32_t>(max(0, seq_len - 1 - static_cast<std::int32_t>(future)))
        : min(static_cast<std::uint32_t>(seq_len - 1), pos);
    const std::uint32_t num_blocks = max_attend_pos / block_size + 1U;

    const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(q_buf + out_base + d_base));
    const half2* qh2 = reinterpret_cast<const half2*>(&q4);
    float2 q_f2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q_f2[j] = __half22float2(qh2[j]);
    }

    float m_sub = -1e38f;
    float l_sub = 0.0f;
    float o_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        o_reg[i] = 0.0f;
    }

    for (std::uint32_t lb = wid; lb < num_blocks; lb += 8U) {
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + lb];
        if (phys_blk < 0) {
            continue;
        }
        const std::uint32_t blk_start_pos = lb * block_size;
        const std::size_t k_blk_base =
            arena_kv_off256
                ? ((static_cast<std::size_t>(arena_kv_off256[phys_blk]) << 7) +
                   static_cast<std::size_t>(kvh) * block_size * HeadDim)
                : ((static_cast<std::size_t>(phys_blk) * num_kv_heads + kvh) * block_size * HeadDim);
        const std::size_t v_blk_base =
            arena_kv_off256 ? (k_blk_base + arena_v_half_elems) : k_blk_base;

        for (std::uint32_t off_base = 0; off_base < block_size; off_base += TokensPerWarp) {
            const std::uint32_t off = off_base + sub;
            const std::uint32_t gpos = blk_start_pos + off;
            const bool tok_ok = (off < block_size) && (gpos <= max_attend_pos);
            float dot = 0.0f;
            std::size_t kv_in_blk_off = 0;
            if (tok_ok) {
                kv_in_blk_off = static_cast<std::size_t>(off) * HeadDim + d_base;
                const uint4 k4 = __ldg(reinterpret_cast<const uint4*>(kv_k + k_blk_base + kv_in_blk_off));
                const half2* kh2 = reinterpret_cast<const half2*>(&k4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 kf = __half22float2(kh2[j]);
                    dot += q_f2[j].x * kf.x + q_f2[j].y * kf.y;
                }
            }
            for (int offset = static_cast<int>(ThreadsPerTok >> 1); offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset, ThreadsPerTok);
            }
            if (tok_ok) {
                const float score = dot * inv_sqrt_d;
                const float new_m = (l_sub > 0.0f) ? fmaxf(m_sub, score) : score;
                const float alpha = (l_sub > 0.0f) ? __expf(m_sub - new_m) : 0.0f;
                const float beta = __expf(score - new_m);
                const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(kv_v + v_blk_base + kv_in_blk_off));
                const half2* vh2 = reinterpret_cast<const half2*>(&v4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 vf = __half22float2(vh2[j]);
                    o_reg[j * 2 + 0] = o_reg[j * 2 + 0] * alpha + beta * vf.x;
                    o_reg[j * 2 + 1] = o_reg[j * 2 + 1] * alpha + beta * vf.y;
                }
                m_sub = new_m;
                l_sub = l_sub * alpha + beta;
            }
        }
    }

    auto merge_sub = [&](int xor_mask) {
        const float m_o = __shfl_xor_sync(0xFFFFFFFFU, m_sub, xor_mask);
        const float l_o = __shfl_xor_sync(0xFFFFFFFFU, l_sub, xor_mask);
        float o_o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o_o[i] = __shfl_xor_sync(0xFFFFFFFFU, o_reg[i], xor_mask);
        }
        if (l_sub > 0.0f || l_o > 0.0f) {
            const float m_new = (l_sub > 0.0f && l_o > 0.0f) ? fmaxf(m_sub, m_o)
                                                             : ((l_sub > 0.0f) ? m_sub : m_o);
            const float a = (l_sub > 0.0f) ? __expf(m_sub - m_new) : 0.0f;
            const float b = (l_o > 0.0f) ? __expf(m_o - m_new) : 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_reg[i] = o_reg[i] * a + o_o[i] * b;
            }
            m_sub = m_new;
            l_sub = l_sub * a + l_o * b;
        }
    };
    if constexpr (ThreadsPerTok <= 16U) merge_sub(16);
    if constexpr (ThreadsPerTok == 8U) {
        merge_sub(8);
    }

    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][HeadDim];
    if (lane == 0U) {
        sh_m[wid] = m_sub;
        sh_l[wid] = l_sub;
    }
    if (sub == 0U) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sh_o[wid][d_base + static_cast<std::uint32_t>(i)] = o_reg[i];
        }
    }
    __syncthreads();

    if (threadIdx.x < HeadDim) {
        float m_all = -1e38f;
        for (int k = 0; k < 8; ++k) {
            if (sh_l[k] > 0.0f) {
                m_all = fmaxf(m_all, sh_m[k]);
            }
        }
        float l_all = 0.0f;
        float acc = 0.0f;
        for (int k = 0; k < 8; ++k) {
            if (sh_l[k] > 0.0f) {
                const float wk = __expf(sh_m[k] - m_all);
                l_all += wk * sh_l[k];
                acc += wk * sh_o[k][threadIdx.x];
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        out_buf[out_base + threadIdx.x] = __float2half_rn(acc * inv_l);
    }
}

__global__ void paged_attention_f16_kernel(const half* __restrict__ q_buf,
                                           const half* __restrict__ kv_k,
                                           const half* __restrict__ kv_v,
                                           const std::int32_t* __restrict__ block_table,
                                           const std::int32_t* __restrict__ seq_lens,
                                           const std::int32_t* __restrict__ true_seq_lens,
                                           const std::int32_t* __restrict__ positions,
                                           const std::int32_t* __restrict__ token_seq_slots,
                                           const std::uint32_t* __restrict__ arena_kv_off256,
                                           std::uint32_t arena_v_half_elems,
                                           half* __restrict__ out_buf,
                                           std::uint32_t num_tokens,
                                           std::uint32_t num_q_heads,
                                           std::uint32_t num_kv_heads,
                                           std::uint32_t head_dim,
                                           std::uint32_t block_size,
                                           std::uint32_t max_blocks_per_seq,
                                           float inv_sqrt_d) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (qh >= num_q_heads || t >= num_tokens) {
        return;
    }

    const std::uint32_t wid = threadIdx.x >> 5;  // 0..7
    const std::uint32_t lane = threadIdx.x & 31; // 0..31
    const std::uint32_t gqa_ratio = num_q_heads / num_kv_heads;
    const std::uint32_t kvh = qh / gqa_ratio;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
    const std::int32_t seq_len = seq_lens[seq_slot];
    const std::size_t out_base = (static_cast<std::size_t>(t) * num_q_heads + qh) * head_dim;

    if (seq_len <= 0) {
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            out_buf[out_base + d] = __float2half(0.0f);
        }
        return;
    }

    // Sparse tables compact old blocks but retain the complete recent suffix.
    // Remove future suffix tokens in compact coordinates for each query row.
    const std::uint32_t future = true_seq_lens
        ? static_cast<std::uint32_t>(max(0, true_seq_lens[seq_slot] - static_cast<std::int32_t>(pos + 1U))) : 0U;
    const std::uint32_t max_attend_pos = true_seq_lens
        ? static_cast<std::uint32_t>(max(0, seq_len - 1 - static_cast<std::int32_t>(future)))
        : min(static_cast<std::uint32_t>(seq_len - 1), pos);
    const std::uint32_t num_blocks = max_attend_pos / block_size + 1U;

    const half* q_ptr = q_buf + out_base;
    float q_reg[8];
    float o_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
        q_reg[i] = (d < head_dim) ? __half2float(q_ptr[d]) : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_w = -1e38f;
    float l_w = 0.0f;

    for (std::uint32_t lb = wid; lb < num_blocks; lb += 8U) {
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + lb];
        if (phys_blk < 0) {
            continue;
        }
        const std::uint32_t blk_start_pos = lb * block_size;
        const std::size_t k_blk_base =
            arena_kv_off256
                ? ((static_cast<std::size_t>(arena_kv_off256[phys_blk]) << 7) +
                   static_cast<std::size_t>(kvh) * block_size * head_dim)
                : ((static_cast<std::size_t>(phys_blk) * num_kv_heads + kvh) * block_size * head_dim);
        const std::size_t v_blk_base =
            arena_kv_off256 ? (k_blk_base + arena_v_half_elems) : k_blk_base;

        for (std::uint32_t off = 0; off < block_size; ++off) {
            const std::uint32_t gpos = blk_start_pos + off;
            if (gpos > max_attend_pos) {
                break;
            }
            const std::size_t kv_in_blk_off = static_cast<std::size_t>(off) * head_dim;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
                if (d < head_dim) {
                    dot += q_reg[i] * __half2float(kv_k[k_blk_base + kv_in_blk_off + d]);
                }
            }
            // All lanes in the warp need the reduced score.
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
            }
            const float score = dot * inv_sqrt_d;
            const float new_m = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? __expf(m_w - new_m) : 0.0f;
            const float beta = __expf(score - new_m);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
                if (d < head_dim) {
                    o_reg[i] =
                        o_reg[i] * alpha + beta * __half2float(kv_v[v_blk_base + kv_in_blk_off + d]);
                }
            }
            m_w = new_m;
            l_w = l_w * alpha + beta;
        }
    }

    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][256];
    if (lane == 0U) {
        sh_m[wid] = m_w;
        sh_l[wid] = l_w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
        if (d < head_dim) {
            sh_o[wid][d] = o_reg[i];
        }
    }
    __syncthreads();

    float m_all = -1e38f;
    for (int k = 0; k < 8; ++k) {
        if (sh_l[k] > 0.0f) {
            m_all = fmaxf(m_all, sh_m[k]);
        }
    }
    float l_all = 0.0f;
    float w_k[8];
    for (int k = 0; k < 8; ++k) {
        const float wk = (sh_l[k] > 0.0f) ? (__expf(sh_m[k] - m_all)) : 0.0f;
        w_k[k] = wk;
        l_all += wk * sh_l[k];
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < 8; ++k) {
            if (sh_l[k] > 0.0f) {
                acc += w_k[k] * sh_o[k][d];
            }
        }
        out_buf[out_base + d] = __float2half_rn(acc * inv_l);
    }
}


// -----------------------------------------------------------------------------
// 5b. Split-KV FlashDecoding decode kernel + final reduction (Sprint 6F)
// -----------------------------------------------------------------------------
template <std::uint32_t HeadDim, std::uint32_t ThreadsPerTok>
__global__ void paged_attention_f16_split_kernel(const half* __restrict__ q_buf,
                                                 const half* __restrict__ kv_k,
                                                 const half* __restrict__ kv_v,
                                                 const std::int32_t* __restrict__ block_table,
                                                 const std::int32_t* __restrict__ seq_lens,
                                                 const std::int32_t* __restrict__ true_seq_lens,
                                                 const std::int32_t* __restrict__ positions,
                                                 const std::int32_t* __restrict__ token_seq_slots,
                                                 const std::uint32_t* __restrict__ arena_kv_off256,
                                                 std::uint32_t arena_v_half_elems,
                                                 float* __restrict__ partial,
                                                 std::uint32_t num_splits,
                                                 std::uint32_t num_tokens,
                                                 std::uint32_t num_q_heads,
                                                 std::uint32_t num_kv_heads,
                                                 std::uint32_t block_size,
                                                 std::uint32_t max_blocks_per_seq,
                                                 float inv_sqrt_d) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t split = blockIdx.y;
    const std::uint32_t t = blockIdx.z;
    if (qh >= num_q_heads || t >= num_tokens || split >= num_splits) return;
    constexpr std::uint32_t TokensPerWarp = 32U / ThreadsPerTok;
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t sub = lane / ThreadsPerTok;
    const std::uint32_t d_lane = lane & (ThreadsPerTok - 1U);
    const std::uint32_t d_base = d_lane * 8U;
    const std::uint32_t stride = HeadDim + 2U;
    float* dst = partial + ((static_cast<std::size_t>(t) * num_q_heads + qh) * num_splits +
                            split) * stride;
    const std::uint32_t gqa_ratio = num_q_heads / num_kv_heads;
    const std::uint32_t kvh = qh / gqa_ratio;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
    const std::int32_t seq_len = seq_lens[seq_slot];
    const std::size_t out_base = (static_cast<std::size_t>(t) * num_q_heads + qh) * HeadDim;
    if (seq_len <= 0) {
        if (threadIdx.x < HeadDim) dst[2U + threadIdx.x] = 0.0f;
        if (threadIdx.x == 0U) { dst[0] = -1e38f; dst[1] = 0.0f; }
        return;
    }
    const std::uint32_t future = true_seq_lens
        ? static_cast<std::uint32_t>(max(0, true_seq_lens[seq_slot] -
                                             static_cast<std::int32_t>(pos + 1U))) : 0U;
    const std::uint32_t max_attend_pos = true_seq_lens
        ? static_cast<std::uint32_t>(max(0, seq_len - 1 - static_cast<std::int32_t>(future)))
        : min(static_cast<std::uint32_t>(seq_len - 1), pos);
    const std::uint32_t num_blocks = max_attend_pos / block_size + 1U;
    const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(q_buf + out_base + d_base));
    const half2* qh2 = reinterpret_cast<const half2*>(&q4);
    float2 q_f2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) q_f2[j] = __half22float2(qh2[j]);
    float m_sub = -1e38f;
    float l_sub = 0.0f;
    float o_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o_reg[i] = 0.0f;
    const std::uint32_t num_workers = num_splits * 8U;
    for (std::uint32_t lb = split * 8U + wid; lb < num_blocks; lb += num_workers) {
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + lb];
        if (phys_blk < 0) continue;
        const std::uint32_t blk_start_pos = lb * block_size;
        const std::size_t k_blk_base =
            arena_kv_off256
                ? ((static_cast<std::size_t>(arena_kv_off256[phys_blk]) << 7) +
                   static_cast<std::size_t>(kvh) * block_size * HeadDim)
                : ((static_cast<std::size_t>(phys_blk) * num_kv_heads + kvh) * block_size *
                   HeadDim);
        const std::size_t v_blk_base =
            arena_kv_off256 ? (k_blk_base + arena_v_half_elems) : k_blk_base;
        for (std::uint32_t off_base = 0; off_base < block_size; off_base += TokensPerWarp) {
            const std::uint32_t off = off_base + sub;
            const std::uint32_t gpos = blk_start_pos + off;
            const bool tok_ok = (off < block_size) && (gpos <= max_attend_pos);
            float dot = 0.0f;
            std::size_t kv_in_blk_off = 0;
            if (tok_ok) {
                kv_in_blk_off = static_cast<std::size_t>(off) * HeadDim + d_base;
                const uint4 k4 = __ldg(reinterpret_cast<const uint4*>(kv_k + k_blk_base + kv_in_blk_off));
                const half2* kh2 = reinterpret_cast<const half2*>(&k4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 kf = __half22float2(kh2[j]);
                    dot += q_f2[j].x * kf.x + q_f2[j].y * kf.y;
                }
            }
            for (int offset = static_cast<int>(ThreadsPerTok >> 1); offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset, ThreadsPerTok);
            }
            if (tok_ok) {
                const float score = dot * inv_sqrt_d;
                const float new_m = (l_sub > 0.0f) ? fmaxf(m_sub, score) : score;
                const float alpha = (l_sub > 0.0f) ? __expf(m_sub - new_m) : 0.0f;
                const float beta = __expf(score - new_m);
                const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(kv_v + v_blk_base + kv_in_blk_off));
                const half2* vh2 = reinterpret_cast<const half2*>(&v4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 vf = __half22float2(vh2[j]);
                    o_reg[j * 2 + 0] = o_reg[j * 2 + 0] * alpha + beta * vf.x;
                    o_reg[j * 2 + 1] = o_reg[j * 2 + 1] * alpha + beta * vf.y;
                }
                m_sub = new_m;
                l_sub = l_sub * alpha + beta;
            }
        }
    }
    auto merge_sub = [&](int xor_mask) {
        const float m_o = __shfl_xor_sync(0xFFFFFFFFU, m_sub, xor_mask);
        const float l_o = __shfl_xor_sync(0xFFFFFFFFU, l_sub, xor_mask);
        float o_o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o_o[i] = __shfl_xor_sync(0xFFFFFFFFU, o_reg[i], xor_mask);
        if (l_sub > 0.0f || l_o > 0.0f) {
            const float m_new = (l_sub > 0.0f && l_o > 0.0f) ? fmaxf(m_sub, m_o)
                                                             : ((l_sub > 0.0f) ? m_sub : m_o);
            const float a = (l_sub > 0.0f) ? __expf(m_sub - m_new) : 0.0f;
            const float b = (l_o > 0.0f) ? __expf(m_o - m_new) : 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = o_reg[i] * a + o_o[i] * b;
            m_sub = m_new;
            l_sub = l_sub * a + l_o * b;
        }
    };
    if constexpr (ThreadsPerTok <= 16U) merge_sub(16);
    if constexpr (ThreadsPerTok == 8U) merge_sub(8);
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][HeadDim];
    if (lane == 0U) { sh_m[wid] = m_sub; sh_l[wid] = l_sub; }
    if (sub == 0U) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sh_o[wid][d_base + static_cast<std::uint32_t>(i)] = o_reg[i];
    }
    __syncthreads();
    if (threadIdx.x < HeadDim) {
        float m_all = -1e38f;
        for (int k = 0; k < 8; ++k) if (sh_l[k] > 0.0f) m_all = fmaxf(m_all, sh_m[k]);
        float l_all = 0.0f;
        float acc = 0.0f;
        if (m_all > -1e37f) {
            for (int k = 0; k < 8; ++k) {
                if (sh_l[k] > 0.0f) {
                    const float wk = __expf(sh_m[k] - m_all);
                    l_all += wk * sh_l[k];
                    acc += wk * sh_o[k][threadIdx.x];
                }
            }
        }
        dst[0] = m_all;
        dst[1] = l_all;
        dst[2U + threadIdx.x] = acc;
    }
}

template <std::uint32_t HeadDim>
__global__ void paged_attention_f16_split_reduce_kernel(const float* __restrict__ partial,
                                                        half* __restrict__ out_buf,
                                                        std::uint32_t num_splits,
                                                        std::uint32_t num_tokens,
                                                        std::uint32_t num_q_heads) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t d = threadIdx.x;
    if (qh >= num_q_heads || t >= num_tokens || d >= HeadDim) return;
    const std::uint32_t stride = HeadDim + 2U;
    const float* base = partial + (static_cast<std::size_t>(t) * num_q_heads + qh) *
                                      num_splits * stride;
    float m_all = -1e38f;
    for (std::uint32_t s = 0; s < num_splits; ++s) {
        if (base[s * stride + 1U] > 0.0f) m_all = fmaxf(m_all, base[s * stride + 0U]);
    }
    float l_all = 0.0f;
    float acc = 0.0f;
    if (m_all > -1e37f) {
        for (std::uint32_t s = 0; s < num_splits; ++s) {
            const float ls = base[s * stride + 1U];
            if (ls > 0.0f) {
                const float wk = __expf(base[s * stride + 0U] - m_all);
                l_all += wk * ls;
                acc += wk * base[s * stride + 2U + d];
            }
        }
    }
    const std::size_t out_idx = (static_cast<std::size_t>(t) * num_q_heads + qh) * HeadDim + d;
    out_buf[out_idx] = (l_all > 0.0f) ? __float2half_rn(acc / l_all) : __float2half(0.0f);
}

// -----------------------------------------------------------------------------
// 5c. Tiled FlashAttention prefill kernel (one CTA per KV head and 8 queries;
//     KV is streamed once per query tile and shared across the GQA group).
// -----------------------------------------------------------------------------
template <std::uint32_t HeadDim, std::uint32_t Gqa>
__global__ void paged_attention_f16_prefill_kernel(const half* __restrict__ q_buf,
                                                   const half* __restrict__ kv_k,
                                                   const half* __restrict__ kv_v,
                                                   const std::int32_t* __restrict__ block_table,
                                                   const std::int32_t* __restrict__ seq_lens,
                                                   const std::int32_t* __restrict__ positions,
                                                   const std::int32_t* __restrict__ token_seq_slots,
                                                   const std::uint32_t* __restrict__ arena_kv_off256,
                                                   std::uint32_t arena_v_half_elems,
                                                   half* __restrict__ out_buf,
                                                   std::uint32_t num_tokens,
                                                   std::uint32_t num_q_heads,
                                                   std::uint32_t num_kv_heads,
                                                   std::uint32_t block_size,
                                                   std::uint32_t max_blocks_per_seq,
                                                   float inv_sqrt_d) {
    constexpr std::uint32_t BQ = (32U / Gqa) > 0U ? (32U / Gqa) : 1U;
    constexpr std::uint32_t BK = 16U;
    constexpr std::uint32_t DimsPerLane = HeadDim / 8U;
    constexpr std::uint32_t VecPerLane = DimsPerLane / 8U;
    constexpr std::uint32_t VecsPerToken = HeadDim / 8U;
    const std::uint32_t kvh = blockIdx.x;
    const std::uint32_t q_start = blockIdx.y * BQ;
    if (kvh >= num_kv_heads || q_start >= num_tokens) return;
    const std::uint32_t q_count = min(BQ, num_tokens - q_start);
    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t sub = lane >> 3u;
    const std::uint32_t lane8 = lane & 7u;
    const std::uint32_t pair = warp * 4U + sub;
    const bool pair_valid = pair < BQ * Gqa;
    const std::uint32_t q_local = pair_valid ? (pair / Gqa) : 0U;
    const std::uint32_t qh = pair_valid ? (pair % Gqa) : 0U;
    const bool active = pair_valid && q_local < q_count;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[q_start]);
    const std::int32_t seq_len = seq_lens[seq_slot];
    std::int32_t max_pos = positions[q_start];
    for (std::uint32_t i = 1U; i < q_count; ++i) {
        max_pos = max(max_pos, positions[q_start + i]);
    }
    const std::size_t out_base =
        (static_cast<std::size_t>(q_start + q_local) * num_q_heads + kvh * Gqa + qh) * HeadDim;
    if (seq_len <= 0 || max_pos < 0) {
        if (active) {
            const std::uint32_t d0 = lane8 * DimsPerLane;
#pragma unroll
            for (std::uint32_t i = 0; i < DimsPerLane; ++i) {
                out_buf[out_base + d0 + i] = __float2half(0.0f);
            }
        }
        return;
    }
    const std::int32_t* bt_row =
        block_table + static_cast<std::size_t>(seq_slot) * max_blocks_per_seq;
    __shared__ __align__(16) half sk[BK * HeadDim];
    __shared__ __align__(16) half sv[BK * HeadDim];
    float qreg[DimsPerLane];
    float oreg[DimsPerLane];
    const std::uint32_t d_off = lane8 * DimsPerLane;
    if (active) {
        const half* qptr = q_buf + out_base;
#pragma unroll
        for (std::uint32_t i = 0; i < DimsPerLane; ++i) qreg[i] = __half2float(qptr[d_off + i]);
    } else {
#pragma unroll
        for (std::uint32_t i = 0; i < DimsPerLane; ++i) qreg[i] = 0.0f;
    }
#pragma unroll
    for (std::uint32_t i = 0; i < DimsPerLane; ++i) oreg[i] = 0.0f;
    float mreg = -1e38f;
    float lreg = 0.0f;
    const int32_t qpos = active ? positions[q_start + q_local] : -1;
    const std::uint32_t max_pos_u = static_cast<std::uint32_t>(max_pos);
    const std::uint32_t seq_len_u = static_cast<std::uint32_t>(seq_len);
    for (std::uint32_t kv_base = 0; kv_base <= max_pos_u; kv_base += BK) {
        for (std::uint32_t vi = threadIdx.x; vi < BK * VecsPerToken; vi += blockDim.x) {
            const std::uint32_t ki = vi / VecsPerToken;
            const std::uint32_t vj = vi - ki * VecsPerToken;
            const std::uint32_t d0 = vj * 8U;
            const std::uint32_t kvp = kv_base + ki;
            uint4 kk = make_uint4(0U, 0U, 0U, 0U);
            uint4 vv = make_uint4(0U, 0U, 0U, 0U);
            if (kvp <= max_pos_u && kvp < seq_len_u) {
                const std::uint32_t lb = kvp / block_size;
                const std::uint32_t off = kvp % block_size;
                const std::int32_t phys = bt_row[lb];
                if (phys >= 0) {
                    const std::size_t base =
                        arena_kv_off256
                            ? ((static_cast<std::size_t>(arena_kv_off256[phys]) << 7) +
                               static_cast<std::size_t>(kvh) * block_size * HeadDim +
                               static_cast<std::size_t>(off) * HeadDim + d0)
                            : ((static_cast<std::size_t>(phys) * num_kv_heads + kvh) *
                                   block_size * HeadDim + static_cast<std::size_t>(off) * HeadDim + d0);
                    const std::size_t vbase = arena_kv_off256 ? (base + arena_v_half_elems) : base;
                    kk = *reinterpret_cast<const uint4*>(kv_k + base);
                    vv = *reinterpret_cast<const uint4*>(kv_v + vbase);
                }
            }
            *reinterpret_cast<uint4*>(&sk[ki * HeadDim + d0]) = kk;
            *reinterpret_cast<uint4*>(&sv[ki * HeadDim + d0]) = vv;
        }
        __syncthreads();
        for (std::uint32_t ki = 0; ki < BK; ++ki) {
            const std::uint32_t kvp = kv_base + ki;
            const bool valid = active && kvp <= static_cast<std::uint32_t>(qpos) && kvp < seq_len_u;
            float kf[DimsPerLane];
            const half* kp = &sk[ki * HeadDim + d_off];
#pragma unroll
            for (std::uint32_t v = 0; v < VecPerLane; ++v) {
                const uint4 raw = *reinterpret_cast<const uint4*>(kp + v * 8U);
                const half2* hp = reinterpret_cast<const half2*>(&raw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(hp[j]);
                    kf[v * 8U + static_cast<std::uint32_t>(j) * 2U] = f.x;
                    kf[v * 8U + static_cast<std::uint32_t>(j) * 2U + 1U] = f.y;
                }
            }
            float dot = 0.0f;
            if (valid) {
#pragma unroll
                for (std::uint32_t i = 0; i < DimsPerLane; ++i) dot += qreg[i] * kf[i];
            }
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 4, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 2, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 1, 8);
            if (valid) {
                float vf[DimsPerLane];
                const half* vp = &sv[ki * HeadDim + d_off];
#pragma unroll
                for (std::uint32_t v = 0; v < VecPerLane; ++v) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(vp + v * 8U);
                    const half2* hp = reinterpret_cast<const half2*>(&raw);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __half22float2(hp[j]);
                        vf[v * 8U + static_cast<std::uint32_t>(j) * 2U] = f.x;
                        vf[v * 8U + static_cast<std::uint32_t>(j) * 2U + 1U] = f.y;
                    }
                }
                const float score = dot * inv_sqrt_d;
                const float new_m = (lreg > 0.0f) ? fmaxf(mreg, score) : score;
                const float alpha = (lreg > 0.0f) ? __expf(mreg - new_m) : 0.0f;
                const float beta = __expf(score - new_m);
#pragma unroll
                for (std::uint32_t i = 0; i < DimsPerLane; ++i) {
                    oreg[i] = oreg[i] * alpha + beta * vf[i];
                }
                mreg = new_m;
                lreg = lreg * alpha + beta;
            }
        }
        __syncthreads();
    }
    if (active) {
        const float inv = (lreg > 0.0f) ? (1.0f / lreg) : 0.0f;
#pragma unroll
        for (std::uint32_t i = 0; i < DimsPerLane; ++i) {
            out_buf[out_base + d_off + i] = __float2half_rn(oreg[i] * inv);
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Elementwise Activation / Residual / Row Gather (FP16)
// -----------------------------------------------------------------------------
__global__ void swiglu_f16_kernel(const half* __restrict__ gate,
                                  const half* __restrict__ up,
                                  half* __restrict__ out,
                                  std::uint32_t count) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    const float g = __half2float(gate[i]);
    const float u = __half2float(up[i]);
    const float silu = g / (1.0f + expf(-g));
    out[i] = __float2half_rn(silu * u);
}

__global__ void swiglu_f16_v2_kernel(const half2* __restrict__ gate,
                                     const half2* __restrict__ up,
                                     half2* __restrict__ out,
                                     std::uint32_t pairs) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) {
        return;
    }
    const float2 gf = __half22float2(gate[i]);
    const float2 uf = __half22float2(up[i]);
    const float s0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
    const float s1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
    out[i] = __floats2half2_rn(s0, s1);
}

__global__ void add_residual_f16_kernel(const half* __restrict__ addend,
                                        half* __restrict__ accum_io,
                                        std::uint32_t count) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    accum_io[i] = __float2half_rn(__half2float(accum_io[i]) + __half2float(addend[i]));
}

__global__ void add_residual_f16_v2_kernel(const half2* __restrict__ addend,
                                           half2* __restrict__ accum_io,
                                           std::uint32_t pairs) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) {
        return;
    }
    const float2 af = __half22float2(addend[i]);
    const float2 bf = __half22float2(accum_io[i]);
    accum_io[i] = __floats2half2_rn(af.x + bf.x, af.y + bf.y);
}

__global__ void gather_rows_f16_kernel(const half* __restrict__ src,
                                       const std::int32_t* __restrict__ row_indices,
                                       half* __restrict__ dst,
                                       std::uint32_t num_rows,
                                       std::uint32_t row_elems) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t r = blockIdx.y;
    if (c >= row_elems || r >= num_rows) {
        return;
    }
    const std::int32_t src_row = row_indices[r];
    dst[static_cast<std::size_t>(r) * row_elems + c] =
        (src_row >= 0) ? src[static_cast<std::size_t>(src_row) * row_elems + c]
                       : __float2half(0.0f);
}

// -----------------------------------------------------------------------------
// 7. Sparse MoE Router Top-K + Device-Indirect Fixed-Grid Linear + Reduce
// -----------------------------------------------------------------------------
__global__ void moe_router_topk_f32_kernel(const half* __restrict__ hidden,
                                           const float* __restrict__ router_w,
                                           std::int32_t* __restrict__ topk_ids_out,
                                           float* __restrict__ topk_weights_out,
                                           std::uint32_t num_tokens,
                                           std::uint32_t hidden_size,
                                           std::uint32_t num_experts,
                                           std::uint32_t top_k,
                                           bool norm_topk_prob) {
    const std::uint32_t t = blockIdx.x;
    if (t >= num_tokens) {
        return;
    }
    __shared__ float logits[256];
    __shared__ float probs[256];

    const half* x = hidden + static_cast<std::size_t>(t) * hidden_size;
    // Assume num_experts <= 256; each thread computes 1 expert dot product cleanly,
    // or warp-strided when num_experts <= 256.
    if (threadIdx.x < num_experts) {
        const float* rw = router_w + static_cast<std::size_t>(threadIdx.x) * hidden_size;
        float acc = 0.0f;
        for (std::uint32_t c = 0; c < hidden_size; ++c) {
            acc += __half2float(x[c]) * rw[c];
        }
        logits[threadIdx.x] = acc;
    } else {
        logits[threadIdx.x] = -1e38f;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float mx = -1e38f;
        for (std::uint32_t e = 0; e < num_experts; ++e) {
            mx = fmaxf(mx, logits[e]);
        }
        float sum_exp = 0.0f;
        for (std::uint32_t e = 0; e < num_experts; ++e) {
            const float ex = expf(logits[e] - mx);
            probs[e] = ex;
            sum_exp += ex;
        }
        const float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 1.0f;
        for (std::uint32_t e = 0; e < num_experts; ++e) {
            probs[e] *= inv_s;
        }

        float sel_sum = 0.0f;
        for (std::uint32_t k = 0; k < top_k; ++k) {
            float best_p = -1.0f;
            std::int32_t best_e = 0;
            for (std::uint32_t e = 0; e < num_experts; ++e) {
                if (probs[e] > best_p) {
                    best_p = probs[e];
                    best_e = static_cast<std::int32_t>(e);
                }
            }
            topk_ids_out[static_cast<std::size_t>(t) * top_k + k] = best_e;
            topk_weights_out[static_cast<std::size_t>(t) * top_k + k] = best_p;
            sel_sum += best_p;
            probs[best_e] = -1.0f;
        }
        if (norm_topk_prob && sel_sum > 0.0f) {
            const float inv_sel = 1.0f / sel_sum;
            for (std::uint32_t k = 0; k < top_k; ++k) {
                topk_weights_out[static_cast<std::size_t>(t) * top_k + k] *= inv_sel;
            }
        }
    }
}

__global__ void moe_linear_indirect_w4a16_kernel(const std::uint32_t* __restrict__ w_u32,
                                                 const half* __restrict__ scales_f16,
                                                 const std::uint8_t* __restrict__ qzeros_u8,
                                                 const float* __restrict__ bias_f32,
                                                 const half* __restrict__ x,
                                                 const std::int32_t* __restrict__ topk_ids,
                                                 half* __restrict__ y,
                                                 CudaMoeQuantLinearParams p) {
    // Fixed Grid: blockIdx.y = slot (0..total_slots-1), reads expert_id directly on GPU.
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31;
    const std::uint32_t row = blockIdx.x * 8U + wid;
    if (slot >= p.total_slots || row >= p.out_features) {
        return;
    }

    const std::int32_t exp_id = topk_ids[slot];
    if (exp_id < 0) {
        if (lane == 0U) {
            y[static_cast<std::size_t>(slot) * p.out_features + row] = __float2half(0.0f);
        }
        return;
    }

    const std::uint32_t tok_idx = p.x_per_slot ? slot : (slot / p.top_k);
    const half* x_row = x + static_cast<std::size_t>(tok_idx) * p.in_features;

    const std::uint32_t* w_row =
        w_u32 + static_cast<std::size_t>(exp_id) * p.w_stride_words +
        static_cast<std::size_t>(row) * p.k_packs;
    const half* s_row =
        scales_f16 + static_cast<std::size_t>(exp_id) * p.sz_stride_elems +
        static_cast<std::size_t>(row) * p.num_groups;
    const std::uint8_t* z_row =
        p.asymmetric
            ? (qzeros_u8 + static_cast<std::size_t>(exp_id) * p.sz_stride_elems +
               static_cast<std::size_t>(row) * p.num_groups)
            : nullptr;

    float acc = 0.0f;
    for (std::uint32_t k_pk = lane; k_pk < p.k_packs; k_pk += 32U) {
        const std::uint32_t k0 = k_pk * 8U;
        const std::uint32_t g = k0 / p.group_size;
        const std::uint32_t word = w_row[k_pk];
        const float sc = __half2float(s_row[g]);
        const float zp = z_row ? static_cast<float>(z_row[g]) : 8.0f;
        const half* xb = x_row + k0;
        const float2 fx01 = __half22float2(*reinterpret_cast<const half2*>(xb + 0));
        const float2 fx23 = __half22float2(*reinterpret_cast<const half2*>(xb + 2));
        const float2 fx45 = __half22float2(*reinterpret_cast<const half2*>(xb + 4));
        const float2 fx67 = __half22float2(*reinterpret_cast<const half2*>(xb + 6));

        acc += sc * ((static_cast<float>((word >> 0) & 0xFU) - zp) * fx01.x +
                     (static_cast<float>((word >> 4) & 0xFU) - zp) * fx01.y +
                     (static_cast<float>((word >> 8) & 0xFU) - zp) * fx23.x +
                     (static_cast<float>((word >> 12) & 0xFU) - zp) * fx23.y +
                     (static_cast<float>((word >> 16) & 0xFU) - zp) * fx45.x +
                     (static_cast<float>((word >> 20) & 0xFU) - zp) * fx45.y +
                     (static_cast<float>((word >> 24) & 0xFU) - zp) * fx67.x +
                     (static_cast<float>((word >> 28) & 0xFU) - zp) * fx67.y);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0U) {
        if (p.has_bias) {
            acc += bias_f32[static_cast<std::size_t>(exp_id) * p.out_features + row];
        }
        y[static_cast<std::size_t>(slot) * p.out_features + row] = __float2half_rn(acc);
    }
}

__global__ void moe_arena_linear_w4a16_kernel(const std::uint8_t* __restrict__ arena_base,
                                               const std::uint32_t* __restrict__ slot_base_off256,
                                               std::size_t w_sub_off,
                                               std::size_t sc_sub_off,
                                               std::size_t qz_sub_off,
                                               const half* __restrict__ x,
                                               half* __restrict__ y,
                                               CudaMoeQuantLinearParams p) {
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row = blockIdx.x * 8U + wid;
    if (slot >= p.total_slots || row >= p.out_features) {
        return;
    }

    const std::uint32_t off256 = slot_base_off256[slot];
    if (off256 == 0xFFFFFFFFU) {
        return;
    }

    const std::uint8_t* exp_base = arena_base + (static_cast<std::size_t>(off256) << 8);
    const std::uint32_t* w_u32 = reinterpret_cast<const std::uint32_t*>(exp_base + w_sub_off);
    const half* scales_f16 = reinterpret_cast<const half*>(exp_base + sc_sub_off);
    const std::uint8_t* qzeros_u8 = p.asymmetric ? (exp_base + qz_sub_off) : nullptr;

    const std::uint32_t tok_idx = p.x_per_slot ? slot : (slot / p.top_k);
    const half* x_row = x + static_cast<std::size_t>(tok_idx) * p.in_features;

    const std::uint32_t* w_row = w_u32 + static_cast<std::size_t>(row) * p.k_packs;
    const half* s_row = scales_f16 + static_cast<std::size_t>(row) * p.num_groups;
    const std::uint8_t* z_row =
        qzeros_u8 ? (qzeros_u8 + static_cast<std::size_t>(row) * p.num_groups) : nullptr;

    float acc = 0.0f;
    for (std::uint32_t k_pk = lane; k_pk < p.k_packs; k_pk += 32U) {
        const std::uint32_t k0 = k_pk * 8U;
        const std::uint32_t g = k0 / p.group_size;
        const std::uint32_t word = __ldg(&w_row[k_pk]);
        const float sc = __half2float(__ldg(&s_row[g]));
        const float zp = z_row ? static_cast<float>(__ldg(&z_row[g])) : 8.0f;
        const half* xb = x_row + k0;
        const float2 fx01 = __half22float2(*reinterpret_cast<const half2*>(xb + 0));
        const float2 fx23 = __half22float2(*reinterpret_cast<const half2*>(xb + 2));
        const float2 fx45 = __half22float2(*reinterpret_cast<const half2*>(xb + 4));
        const float2 fx67 = __half22float2(*reinterpret_cast<const half2*>(xb + 6));

        acc += sc * ((static_cast<float>((word >> 0) & 0xFU) - zp) * fx01.x +
                     (static_cast<float>((word >> 4) & 0xFU) - zp) * fx01.y +
                     (static_cast<float>((word >> 8) & 0xFU) - zp) * fx23.x +
                     (static_cast<float>((word >> 12) & 0xFU) - zp) * fx23.y +
                     (static_cast<float>((word >> 16) & 0xFU) - zp) * fx45.x +
                     (static_cast<float>((word >> 20) & 0xFU) - zp) * fx45.y +
                     (static_cast<float>((word >> 24) & 0xFU) - zp) * fx67.x +
                     (static_cast<float>((word >> 28) & 0xFU) - zp) * fx67.y);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0U) {
        y[static_cast<std::size_t>(slot) * p.out_features + row] = __float2half_rn(acc);
    }
}

__global__ void moe_arena_linear_w4a16_v4_kernel(const std::uint8_t* __restrict__ arena_base,
                                                  const std::uint32_t* __restrict__ slot_base_off256,
                                                  std::size_t w_sub_off,
                                                  std::size_t sc_sub_off,
                                                  std::size_t qz_sub_off,
                                                  const half* __restrict__ x,
                                                  half* __restrict__ y,
                                                  CudaMoeQuantLinearParams p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row = blockIdx.x * 8U + wid;
    if (slot >= p.total_slots || row >= p.out_features) {
        return;
    }

    const std::uint32_t off256 = slot_base_off256[slot];
    if (off256 == 0xFFFFFFFFU) {
        return;
    }

    const std::uint8_t* exp_base = arena_base + (static_cast<std::size_t>(off256) << 8);
    const std::uint32_t* w_u32 = reinterpret_cast<const std::uint32_t*>(exp_base + w_sub_off);
    const half* scales_f16 = reinterpret_cast<const half*>(exp_base + sc_sub_off);
    const std::uint8_t* qzeros_u8 = p.asymmetric ? (exp_base + qz_sub_off) : nullptr;

    const std::uint32_t tok_idx = p.x_per_slot ? slot : (slot / p.top_k);
    const uint4* __restrict__ x_v4 =
        reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(tok_idx) * p.in_features);
    const uint4* __restrict__ w_row4 =
        reinterpret_cast<const uint4*>(w_u32 + static_cast<std::size_t>(row) * p.k_packs);
    const half* __restrict__ s_row = scales_f16 + static_cast<std::size_t>(row) * p.num_groups;
    const std::uint8_t* __restrict__ z_row =
        qzeros_u8 ? (qzeros_u8 + static_cast<std::size_t>(row) * p.num_groups) : nullptr;

    const std::uint32_t k_vec4 = p.k_packs >> 2;
    const std::uint32_t vec_per_group = p.group_size >> 5;

    float acc = 0.0f;
    for (std::uint32_t kv = lane; kv < k_vec4; kv += 32U) {
        const uint4 w4 = __ldg(&w_row4[kv]);
        const std::uint32_t g = kv / vec_per_group;
        const float sc = __half2float(__ldg(&s_row[g]));
        const std::uint32_t zp_u = z_row ? static_cast<std::uint32_t>(__ldg(&z_row[g])) : 8U;
        const half2 h2_1024_zp = u32_to_half2((0x6400U + zp_u) * 0x00010001U);

        const std::size_t x_base = static_cast<std::size_t>(kv) * 4U;
        const uint4 x0 = __ldg(&x_v4[x_base + 0U]);
        const uint4 x1 = __ldg(&x_v4[x_base + 1U]);
        const uint4 x2 = __ldg(&x_v4[x_base + 2U]);
        const uint4 x3 = __ldg(&x_v4[x_base + 3U]);

        half2 hsum0 = __float2half2_rn(0.0f);
        half2 hsum1 = __float2half2_rn(0.0f);
        accumulate_w4_word_half2(w4.x, x0, h2_1024_zp, hsum0);
        accumulate_w4_word_half2(w4.y, x1, h2_1024_zp, hsum1);
        accumulate_w4_word_half2(w4.z, x2, h2_1024_zp, hsum0);
        accumulate_w4_word_half2(w4.w, x3, h2_1024_zp, hsum1);

        const float2 hs = __half22float2(__hadd2(hsum0, hsum1));
        acc += sc * (hs.x + hs.y);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0U) {
        y[static_cast<std::size_t>(slot) * p.out_features + row] = __float2half_rn(acc);
    }
#else
    (void)arena_base;
    (void)slot_base_off256;
    (void)w_sub_off;
    (void)sc_sub_off;
    (void)qz_sub_off;
    (void)x;
    (void)y;
    (void)p;
#endif
}

__global__ void moe_weighted_reduce_f16_kernel(const half* __restrict__ expert_out,
                                               const float* __restrict__ topk_weights,
                                               const std::uint32_t* __restrict__ active_slot_off256,
                                               half* __restrict__ accum_out,
                                               std::uint32_t num_tokens,
                                               std::uint32_t hidden_size,
                                               std::uint32_t top_k) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (c >= hidden_size || t >= num_tokens) {
        return;
    }
    float acc = 0.0f;
    for (std::uint32_t k = 0; k < top_k; ++k) {
        const std::uint32_t slot = t * top_k + k;
        if (active_slot_off256 && active_slot_off256[slot] == 0xFFFFFFFFU) {
            continue;
        }
        acc += topk_weights[slot] *
               __half2float(expert_out[static_cast<std::size_t>(slot) * hidden_size + c]);
    }
    accum_out[static_cast<std::size_t>(t) * hidden_size + c] = __float2half_rn(acc);
}

__global__ void moe_scatter_weighted_add_f16_kernel(const half* __restrict__ expert_out,
                                                    const float* __restrict__ slot_weights,
                                                    const std::int32_t* __restrict__ dst_tok_indices,
                                                    half* __restrict__ accum_io,
                                                    std::uint32_t num_rows,
                                                    std::uint32_t hidden_size) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t r = blockIdx.y;
    if (c >= hidden_size || r >= num_rows) {
        return;
    }
    const std::int32_t dst_t = dst_tok_indices[r];
    if (dst_t < 0) {
        return;
    }
    const float w = slot_weights[r];
    const std::size_t dst_idx = static_cast<std::size_t>(dst_t) * hidden_size + c;
    const std::size_t src_idx = static_cast<std::size_t>(r) * hidden_size + c;
    const float cur = __half2float(accum_io[dst_idx]);
    const float add = w * __half2float(expert_out[src_idx]);
    accum_io[dst_idx] = __float2half_rn(cur + add);
}

__global__ void moe_shared_gate_combine_f16_kernel(const half* __restrict__ hidden,
                                                   const float* __restrict__ gate_w,
                                                   const half* __restrict__ shared_out,
                                                   half* __restrict__ accum_io,
                                                   std::uint32_t num_tokens,
                                                   std::uint32_t hidden_size,
                                                   bool has_gate) {
    const std::uint32_t t = blockIdx.x;
    if (t >= num_tokens) {
        return;
    }
    const std::size_t base = static_cast<std::size_t>(t) * hidden_size;
    float gate_val = 1.0f;
    if (has_gate) {
        float local_dot = 0.0f;
        for (std::uint32_t c = threadIdx.x; c < hidden_size; c += blockDim.x) {
            local_dot += __half2float(hidden[base + c]) * gate_w[c];
        }
        const float dot_all = block_reduce_sum(local_dot);
        gate_val = 1.0f / (1.0f + expf(-dot_all));
    }
    for (std::uint32_t c = threadIdx.x; c < hidden_size; c += blockDim.x) {
        const float combined =
            __half2float(accum_io[base + c]) + gate_val * __half2float(shared_out[base + c]);
        accum_io[base + c] = __float2half_rn(combined);
    }
}

// -----------------------------------------------------------------------------
// 8. Native FP16 LM Head Projection (1 warp / row, uint4 vectorized loads)
// -----------------------------------------------------------------------------
__global__ void lm_head_fp16_kernel(const half* __restrict__ lm_head_w,
                                    const half* __restrict__ hidden,
                                    float* __restrict__ logits_out,
                                    std::uint32_t vocab_size,
                                    std::uint32_t hidden_size,
                                    std::uint32_t num_seqs) {
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31;
    const std::uint32_t r = blockIdx.x * 8U + wid;
    const std::uint32_t s = blockIdx.y;
    if (r >= vocab_size || s >= num_seqs) {
        return;
    }

    const half* w_row = lm_head_w + static_cast<std::size_t>(r) * hidden_size;
    const half* x_row = hidden + static_cast<std::size_t>(s) * hidden_size;

    const std::uint32_t vec8 = hidden_size / 8U;
    const uint4* w_v4 = reinterpret_cast<const uint4*>(w_row);
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x_row);

    float acc = 0.0f;
    for (std::uint32_t v = lane; v < vec8; v += 32U) {
        const uint4 w4 = w_v4[v];
        const uint4 x4 = x_v4[v];
        const half2* wh = reinterpret_cast<const half2*>(&w4);
        const half2* xh = reinterpret_cast<const half2*>(&x4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __half22float2(wh[j]);
            const float2 xf = __half22float2(xh[j]);
            acc += wf.x * xf.x + wf.y * xf.y;
        }
    }
    const std::uint32_t tail_start = vec8 * 8U;
    for (std::uint32_t c = tail_start + lane; c < hidden_size; c += 32U) {
        acc += __half2float(w_row[c]) * __half2float(x_row[c]);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0U) {
        logits_out[static_cast<std::size_t>(s) * vocab_size + r] = acc;
    }
}

// Each warp loads one weight row once and reuses it across verification rows.
__global__ void lm_head_fp16_multirow_kernel(const half* __restrict__ weights,
                                            const half* __restrict__ hidden,
                                            float* __restrict__ logits,
                                            std::uint32_t vocab, std::uint32_t dim,
                                            std::uint32_t rows) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned output = blockIdx.x * 8U + (threadIdx.x >> 5);
    if (output >= vocab) return;
    float accum[8] = {};
    const half* w = weights + static_cast<std::size_t>(output) * dim;
    for (unsigned k = lane; k < dim / 2U; k += 32U) {
        const float2 weight = __half22float2(reinterpret_cast<const half2*>(w)[k]);
        for (unsigned r = 0; r < rows; ++r) {
            const float2 x = __half22float2(reinterpret_cast<const half2*>(
                hidden + static_cast<std::size_t>(r) * dim)[k]);
            accum[r] += weight.x * x.x + weight.y * x.y;
        }
    }
    if ((dim & 1U) && lane == 0U) {
        const float weight = __half2float(w[dim - 1U]);
        for (unsigned r = 0; r < rows; ++r)
            accum[r] += weight * __half2float(hidden[static_cast<std::size_t>(r) * dim + dim - 1U]);
    }
    for (unsigned r = 0; r < rows; ++r) {
        const float value = warp_reduce_sum(accum[r]);
        if (lane == 0U) logits[static_cast<std::size_t>(r) * vocab + output] = value;
    }
}

// -----------------------------------------------------------------------------
// 9. On-Device Unified Sampling (Graph-safe via CudaSampleDynamicMeta in device mem)
// -----------------------------------------------------------------------------
__global__ void apply_rep_penalty_unified_kernel(float* __restrict__ logits,
                                                 const CudaSampleDynamicMeta* __restrict__ dyn,
                                                 const std::int32_t* __restrict__ rep_histories,
                                                 const std::uint32_t* __restrict__ rep_lens,
                                                 std::uint32_t history_stride) {
    const std::uint32_t s = blockIdx.x;
    const float rp = dyn->rep_penalty;
    const std::uint32_t hlen = rep_lens[s];
    if (rp == 1.0f || hlen == 0U) {
        return;
    }
    float* row = logits + static_cast<std::size_t>(s) * dyn->vocab_size;
    const std::int32_t* hist = rep_histories + static_cast<std::size_t>(s) * history_stride;
    if (threadIdx.x == 0U) {
        for (std::uint32_t h = 0U; h < hlen; ++h) {
            const std::int32_t tok = hist[h];
            if (tok >= 0 && static_cast<std::uint32_t>(tok) < dyn->vocab_size) {
                const float val = row[tok];
                row[tok] = (val > 0.0f) ? (val / rp) : (val * rp);
            }
        }
    }
}

__global__ void sample_unified_stage1_kernel(const float* __restrict__ logits,
                                             const CudaSampleDynamicMeta* __restrict__ dyn,
                                             CudaSampleCandidate* __restrict__ partials,
                                             std::uint32_t max_stages) {
    const std::uint32_t stage_id = blockIdx.x;
    const std::uint32_t s = blockIdx.y;
    const std::uint32_t num_stages = dyn->num_stages;
    if (stage_id >= num_stages) {
        return;
    }

    const std::uint32_t vocab_size = dyn->vocab_size;
    const float* row = logits + static_cast<std::size_t>(s) * vocab_size;
    const std::uint32_t lane = threadIdx.x & 31;
    const std::uint32_t wid = threadIdx.x >> 5;

    __shared__ float sh_v[8];
    __shared__ std::int32_t sh_i[8];

    if (dyn->is_greedy) {
        float best_v = -1e38f;
        std::int32_t best_i = -1;
        const std::uint32_t stride = num_stages * 256U;
        for (std::uint32_t i = stage_id * 256U + threadIdx.x; i < vocab_size; i += stride) {
            pick_better_max(row[i], static_cast<std::int32_t>(i), best_v, best_i);
        }
        const float wmax = warp_reduce_max(best_v);
        const std::uint32_t mask = __ballot_sync(0xFFFFFFFFU, (best_i >= 0 && best_v == wmax));
        // Lowest index wins ties? Pick smallest idx among ties.
        std::int32_t win_idx = (best_i >= 0 && best_v == wmax) ? best_i : static_cast<std::int32_t>(vocab_size);
        for (int offset = 16; offset > 0; offset >>= 1) {
            win_idx = min(win_idx, __shfl_down_sync(0xFFFFFFFFU, win_idx, offset));
        }
        (void)mask;
        if (lane == 0U) {
            sh_v[wid] = wmax;
            sh_i[wid] = (win_idx < static_cast<std::int32_t>(vocab_size)) ? win_idx : -1;
        }
        __syncthreads();
        if (threadIdx.x == 0U) {
            float gv = -1e38f;
            std::int32_t gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (sh_i[w] >= 0) {
                    pick_better_max(sh_v[w], sh_i[w], gv, gi);
                }
            }
            const std::size_t out_off =
                static_cast<std::size_t>(s) * max_stages * 128U + stage_id;
            partials[out_off] = CudaSampleCandidate{gv, (gi >= 0) ? gi : 0};
        }
        return;
    }

    // Stochastic Top-K stage1: extract top-K per block chunk.
    __shared__ float prev_val;
    __shared__ std::int32_t prev_idx;
    if (threadIdx.x == 0U) {
        prev_val = 1e38f;
        prev_idx = -1;
    }
    __syncthreads();

    const std::uint32_t begin = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(stage_id) * vocab_size) / num_stages);
    const std::uint32_t end = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(stage_id + 1U) * vocab_size) / num_stages);
    const std::uint32_t k = dyn->top_k;
    const std::size_t stage_base =
        (static_cast<std::size_t>(s) * max_stages + stage_id) * 128U;

    for (std::uint32_t pass = 0U; pass < k; ++pass) {
        const float ceil_v = prev_val;
        const std::int32_t ceil_i = prev_idx;
        float best_v = -1e38f;
        std::int32_t best_i = -1;
        for (std::uint32_t i = begin + threadIdx.x; i < end; i += 256U) {
            const float v = row[i];
            const std::int32_t idx_i = static_cast<std::int32_t>(i);
            if ((ceil_i < 0) || (v < ceil_v) || (v == ceil_v && idx_i > ceil_i)) {
                pick_better_max(v, idx_i, best_v, best_i);
            }
        }

        float wmax = best_v;
        for (int offset = 16; offset > 0; offset >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFU, wmax, offset));
        }
        std::int32_t win_idx =
            (best_i >= 0 && best_v == wmax) ? best_i : static_cast<std::int32_t>(vocab_size);
        for (int offset = 16; offset > 0; offset >>= 1) {
            win_idx = min(win_idx, __shfl_down_sync(0xFFFFFFFFU, win_idx, offset));
        }
        if (lane == 0U) {
            sh_v[wid] = wmax;
            sh_i[wid] = (win_idx < static_cast<std::int32_t>(vocab_size)) ? win_idx : -1;
        }
        __syncthreads();
        if (threadIdx.x == 0U) {
            float gv = -1e38f;
            std::int32_t gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (sh_i[w] >= 0) {
                    pick_better_max(sh_v[w], sh_i[w], gv, gi);
                }
            }
            prev_val = gv;
            prev_idx = gi;
            partials[stage_base + pass] = CudaSampleCandidate{gv, gi};
        }
        __syncthreads();
    }
}

__global__ void sample_unified_stage2_kernel(const CudaSampleCandidate* __restrict__ partials,
                                             const CudaSampleDynamicMeta* __restrict__ dyn,
                                             std::int32_t* __restrict__ out_tokens,
                                             std::uint64_t* __restrict__ rng_states,
                                             std::uint32_t max_stages) {
    const std::uint32_t s = blockIdx.y;
    const std::uint32_t num_stages = dyn->num_stages;
    const std::uint32_t lane = threadIdx.x & 31;
    const std::uint32_t wid = threadIdx.x >> 5;

    __shared__ float sh_v[8];
    __shared__ std::int32_t sh_i[8];

    if (dyn->is_greedy) {
        const std::size_t base = static_cast<std::size_t>(s) * max_stages * 128U;
        float best_v = -1e38f;
        std::int32_t best_i = -1;
        for (std::uint32_t i = threadIdx.x; i < num_stages; i += 256U) {
            const CudaSampleCandidate c = partials[base + i];
            pick_better_max(c.val, c.idx, best_v, best_i);
        }
        float wmax = best_v;
        for (int offset = 16; offset > 0; offset >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFU, wmax, offset));
        }
        std::int32_t win_idx =
            (best_i >= 0 && best_v == wmax) ? best_i : static_cast<std::int32_t>(dyn->vocab_size);
        for (int offset = 16; offset > 0; offset >>= 1) {
            win_idx = min(win_idx, __shfl_down_sync(0xFFFFFFFFU, win_idx, offset));
        }
        if (lane == 0U) {
            sh_v[wid] = wmax;
            sh_i[wid] = (win_idx < static_cast<std::int32_t>(dyn->vocab_size)) ? win_idx : -1;
        }
        __syncthreads();
        if (threadIdx.x == 0U) {
            float gv = -1e38f;
            std::int32_t gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (sh_i[w] >= 0) {
                    pick_better_max(sh_v[w], sh_i[w], gv, gi);
                }
            }
            out_tokens[s] = (gi >= 0) ? gi : 0;
        }
        return;
    }

    __shared__ float top_vals[128];
    __shared__ std::int32_t top_ids[128];
    __shared__ float prev_val;
    __shared__ std::int32_t prev_idx;
    if (threadIdx.x == 0U) {
        prev_val = 1e38f;
        prev_idx = -1;
    }
    __syncthreads();

    const std::uint32_t k = dyn->top_k;
    const std::uint32_t vocab_size = dyn->vocab_size;
    const std::size_t base = static_cast<std::size_t>(s) * max_stages * 128U;

    for (std::uint32_t pass = 0U; pass < k; ++pass) {
        const float ceil_v = prev_val;
        const std::int32_t ceil_i = prev_idx;
        float best_v = -1e38f;
        std::int32_t best_i = -1;
        for (std::uint32_t st = 0U; st < num_stages; ++st) {
            for (std::uint32_t kk = threadIdx.x; kk < k; kk += 256U) {
                const CudaSampleCandidate c = partials[base + static_cast<std::size_t>(st) * 128U + kk];
                if (c.idx >= 0 &&
                    ((ceil_i < 0) || (c.val < ceil_v) || (c.val == ceil_v && c.idx > ceil_i))) {
                    pick_better_max(c.val, c.idx, best_v, best_i);
                }
            }
        }
        float wmax = best_v;
        for (int offset = 16; offset > 0; offset >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFU, wmax, offset));
        }
        std::int32_t win_idx =
            (best_i >= 0 && best_v == wmax) ? best_i : static_cast<std::int32_t>(vocab_size);
        for (int offset = 16; offset > 0; offset >>= 1) {
            win_idx = min(win_idx, __shfl_down_sync(0xFFFFFFFFU, win_idx, offset));
        }
        if (lane == 0U) {
            sh_v[wid] = wmax;
            sh_i[wid] = (win_idx < static_cast<std::int32_t>(vocab_size)) ? win_idx : -1;
        }
        __syncthreads();
        if (threadIdx.x == 0U) {
            float gv = -1e38f;
            std::int32_t gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (sh_i[w] >= 0) {
                    pick_better_max(sh_v[w], sh_i[w], gv, gi);
                }
            }
            prev_val = gv;
            prev_idx = gi;
            top_vals[pass] = gv;
            top_ids[pass] = gi;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0U) {
        std::uint32_t valid_k = 0U;
        while (valid_k < k && top_ids[valid_k] >= 0) {
            ++valid_k;
        }
        if (valid_k == 0U) {
            out_tokens[s] = 0;
            return;
        }
        const float mx = top_vals[0];
        float sum_exp = 0.0f;
        for (std::uint32_t i = 0U; i < valid_k; ++i) {
            const float prob = expf((top_vals[i] - mx) * dyn->inv_temp);
            top_vals[i] = prob;
            sum_exp += prob;
        }
        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 1.0f;
        const float top_p_clamped = fminf(1.0f, fmaxf(1e-6f, dyn->top_p));
        float cum = 0.0f;
        std::uint32_t cutoff = 0U;
        for (; cutoff < valid_k; ++cutoff) {
            cum += top_vals[cutoff] * inv_sum;
            if (cum >= top_p_clamped && cutoff > 0U) {
                ++cutoff;
                break;
            }
        }
        if (cutoff == 0U) {
            cutoff = 1U;
        }

        // SplitMix64 matching core/src/sampler.cpp.
        std::uint64_t state = rng_states[s] + 0x9E3779B97F4A7C15ULL;
        rng_states[s] = state;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f) * cum;

        float acc = 0.0f;
        std::int32_t chosen = top_ids[cutoff - 1U];
        for (std::uint32_t i = 0U; i < cutoff; ++i) {
            acc += top_vals[i] * inv_sum;
            if (u <= acc) {
                chosen = top_ids[i];
                break;
            }
        }
        out_tokens[s] = chosen;
    }
}

} // namespace

// =============================================================================
// Host-Callable Launch Wrappers
// =============================================================================

void launch_embed_tokens_f16(const void* embed_table_f16,
                             const std::int32_t* token_ids,
                             void* hidden_out_f16,
                             std::uint32_t num_tokens,
                             std::uint32_t hidden_size,
                             std::uint32_t vocab_size,
                             cudaStream_t stream) {
    dim3 block(256);
    dim3 grid((hidden_size + 255U) / 256U, num_tokens);
    embed_tokens_f16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const half*>(embed_table_f16), token_ids,
        static_cast<half*>(hidden_out_f16), num_tokens, hidden_size, vocab_size);
}

void launch_rmsnorm_residual_f16(const void* x_f16,
                                 void* residual_f16,
                                 const float* norm_w_f32,
                                 void* out_f16,
                                 std::uint32_t rows,
                                 std::uint32_t hidden_size,
                                 float eps,
                                 std::uint32_t mode,
                                 cudaStream_t stream) {
    rmsnorm_residual_f16_kernel<<<rows, 256, 0, stream>>>(
        static_cast<const half*>(x_f16), static_cast<half*>(residual_f16), norm_w_f32,
        static_cast<half*>(out_f16), rows, hidden_size, eps, mode);
}

void launch_linear_w4a16(const std::uint32_t* w_u32,
                         const void* scales_f16,
                         const std::uint8_t* qzeros_u8,
                         const float* bias_f32,
                         const void* x_f16,
                         void* y_f16,
                         const CudaQuantLinearParams& p,
                         cudaStream_t stream) {
    CudaFusedMultiLinearParams mp{
        p.in_features, p.out_features, p.out_features, 0U,
        p.group_size,  p.num_groups,   p.batch_rows,   p.asymmetric,
        p.has_bias,    p.k_packs,
    };
    if (p.batch_rows <= 8U) {
        const bool vec128 =
            ((p.k_packs & 3U) == 0U) && ((p.group_size & 31U) == 0U) && (p.group_size >= 32U) &&
            ((reinterpret_cast<std::uintptr_t>(w_u32) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(x_f16) & 15U) == 0U);
        if (vec128) {
            // Single unified multi-row decode kernel for 1..8 rows. A verification row
            // and a one-token autoregressive decode must be bit-identical, so both are
            // produced by the same template instantiation and reduction order.
            const std::uint32_t blocks = (p.out_features + 7U) / 8U;
            linear_w4a16_decode_v4_kernel<false, 16U, 8U, false><<<blocks, 128, 0, stream>>>(
                w_u32, static_cast<const half*>(scales_f16), qzeros_u8, bias_f32,
                static_cast<const half*>(x_f16), static_cast<half*>(y_f16), nullptr, nullptr,
                mp);
        } else {
            const std::uint32_t blocks = (p.out_features + 7U) / 8U;
            linear_w4a16_decode_kernel<false><<<blocks, 256, 0, stream>>>(
                w_u32, static_cast<const half*>(scales_f16), qzeros_u8, bias_f32,
                static_cast<const half*>(x_f16), static_cast<half*>(y_f16), nullptr, nullptr, mp);
        }
    } else {
        dim3 block(256);
        dim3 grid((p.out_features + 63U) / 64U, (p.batch_rows + 63U) / 64U);
        linear_w4a16_prefill_kernel<false><<<grid, block, 0, stream>>>(
            w_u32, static_cast<const half*>(scales_f16), qzeros_u8, bias_f32,
            static_cast<const half*>(x_f16), static_cast<half*>(y_f16), nullptr, nullptr, mp);
    }
}

void launch_linear_w4a16_fused_multi(const std::uint32_t* w_u32,
                                     const void* scales_f16,
                                     const std::uint8_t* qzeros_u8,
                                     const float* bias_f32,
                                     const void* x_f16,
                                     void* y0_f16,
                                     void* y1_f16,
                                     void* y2_f16,
                                     const CudaFusedMultiLinearParams& p,
                                     cudaStream_t stream) {
    if (p.batch_rows <= 8U) {
        const bool vec128 =
            ((p.k_packs & 3U) == 0U) && ((p.group_size & 31U) == 0U) && (p.group_size >= 32U) &&
            ((reinterpret_cast<std::uintptr_t>(w_u32) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(x_f16) & 15U) == 0U);
        if (vec128) {
            // Same unified multi-row decode kernel for 1..8 rows; verification rows and
            // single-token decode must be bit-identical (same template instantiation).
            const std::uint32_t blocks = (p.total_out_features + 7U) / 8U;
            linear_w4a16_decode_v4_kernel<true, 16U, 8U, false><<<blocks, 128, 0, stream>>>(
                w_u32, static_cast<const half*>(scales_f16), qzeros_u8, bias_f32,
                static_cast<const half*>(x_f16), static_cast<half*>(y0_f16),
                static_cast<half*>(y1_f16), static_cast<half*>(y2_f16), p);
        } else {
            const std::uint32_t blocks = (p.total_out_features + 7U) / 8U;
            linear_w4a16_decode_kernel<true><<<blocks, 256, 0, stream>>>(
                w_u32, static_cast<const half*>(scales_f16), qzeros_u8, bias_f32,
                static_cast<const half*>(x_f16), static_cast<half*>(y0_f16),
                static_cast<half*>(y1_f16), static_cast<half*>(y2_f16), p);
        }
    } else {
        dim3 block(256);
        dim3 grid((p.total_out_features + 63U) / 64U, (p.batch_rows + 63U) / 64U);
        linear_w4a16_prefill_kernel<true><<<grid, block, 0, stream>>>(
            w_u32, static_cast<const half*>(scales_f16), qzeros_u8, bias_f32,
            static_cast<const half*>(x_f16), static_cast<half*>(y0_f16),
            static_cast<half*>(y1_f16), static_cast<half*>(y2_f16), p);
    }
}


// =============================================================================
// Tensor-core W4A16 GEMM for a small query window (verification / batched decode)
// -----------------------------------------------------------------------------
// A = dequantized weights (16 output rows x 16 K), B = activations (16 K x 8
// tokens). One weight read/dequant feeds up to eight query rows. K may be split
// across blocks; partials go to a preallocated buffer and are merged by a tiny
// kernel in a fixed order, so results are bit-repeatable run to run.
// =============================================================================

__device__ __forceinline__ float tc_deq(std::uint32_t word, int shift, float sc, float zp) {
    return sc * (static_cast<float>((word >> shift) & 0xFU) - zp);
}

__device__ __forceinline__ void tc_mma(float c[4], const half2 a[4], const half2 b[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(*reinterpret_cast<const std::uint32_t*>(&a[0])),
          "r"(*reinterpret_cast<const std::uint32_t*>(&a[1])),
          "r"(*reinterpret_cast<const std::uint32_t*>(&a[2])),
          "r"(*reinterpret_cast<const std::uint32_t*>(&a[3])),
          "r"(*reinterpret_cast<const std::uint32_t*>(&b[0])),
          "r"(*reinterpret_cast<const std::uint32_t*>(&b[1])));
#endif
}

__global__ void linear_w4a16_tc_kernel(const std::uint32_t* __restrict__ w_u32,
                                       const half* __restrict__ scales_f16,
                                       const std::uint8_t* __restrict__ qzeros_u8,
                                       const float* __restrict__ bias_f32,
                                       const half* __restrict__ x,
                                       half* __restrict__ y,
                                       float* __restrict__ partial,
                                       CudaTcLinearParams p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;   // output row within the warp tile / token column
    const int tid = lane & 3;      // k pair inside a 16-wide k block

    constexpr int kTile = 64;      // four m16n8k16 steps per staged tile
    constexpr int kSteps = kTile / 16;

    const int n0 = static_cast<int>(blockIdx.x) * 128 + warp * 16;
    const int split = static_cast<int>(blockIdx.y);

    const int k_tiles = static_cast<int>(p.k) / kTile;
    const int per_split = (k_tiles + static_cast<int>(p.split_k) - 1) /
                          static_cast<int>(p.split_k);
    const int t_begin = split * per_split;
    const int t_end = min(k_tiles, t_begin + per_split);

    __shared__ half sb[8 * kTile];
    // Raw packed weight words for the 128 output rows this block owns (64 k each):
    // staged coalesced so per-lane fetches are shared-memory reads instead of
    // 8 scattered 8-byte global transactions.
    __shared__ std::uint32_t sw[128 * (kTile / 8)];
    const int row_base = static_cast<int>(blockIdx.x) * 128;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int r0 = n0 + group;
    const int r1 = n0 + group + 8;
    const bool ok0 = r0 < static_cast<int>(p.n);
    const bool ok1 = r1 < static_cast<int>(p.n);

    for (int t = t_begin; t < t_end; ++t) {
        const int k0 = t * kTile;
        // Stage eight token rows x 64 halves with uint4 copies (64 per tile).
        for (int idx = static_cast<int>(threadIdx.x); idx < 8 * (kTile / 8);
             idx += static_cast<int>(blockDim.x)) {
            const int tok = idx / (kTile / 8);
            const int seg = idx % (kTile / 8);
            uint4 v = make_uint4(0U, 0U, 0U, 0U);
            if (tok < static_cast<int>(p.rows)) {
                v = *reinterpret_cast<const uint4*>(
                    x + static_cast<std::size_t>(tok) * p.k + k0 + seg * 8);
            }
            *reinterpret_cast<uint4*>(&sb[tok * kTile + seg * 8]) = v;
        }
        for (int idx = static_cast<int>(threadIdx.x); idx < 128 * (kTile / 8);
             idx += static_cast<int>(blockDim.x)) {
            const int rrow = idx / (kTile / 8);
            const int wq = idx % (kTile / 8);
            const int gr = row_base + rrow;
            sw[idx] = (gr < static_cast<int>(p.n))
                          ? __ldg(&w_u32[static_cast<std::size_t>(gr) * p.k_packs +
                                        (k0 >> 3) + wq])
                          : 0U;
        }
        __syncthreads();

        for (int i = 0; i < kSteps; ++i) {
            const int kb = k0 + i * 16;
            const int g = kb / static_cast<int>(p.group_size);

            const int lw = i * 2;
            const std::uint32_t w00 = sw[group * (kTile / 8) + lw];
            const std::uint32_t w01 = sw[group * (kTile / 8) + lw + 1];
            const std::uint32_t w10 = sw[(group + 8) * (kTile / 8) + lw];
            const std::uint32_t w11 = sw[(group + 8) * (kTile / 8) + lw + 1];
            float sc0 = 0.0f, sc1 = 0.0f, zp0 = 8.0f, zp1 = 8.0f;
            if (ok0) {
                sc0 = __half2float(
                    __ldg(&scales_f16[static_cast<std::size_t>(r0) * p.num_groups + g]));
                if (p.asymmetric) {
                    zp0 = static_cast<float>(
                        __ldg(&qzeros_u8[static_cast<std::size_t>(r0) * p.num_groups + g]));
                }
            }
            if (ok1) {
                sc1 = __half2float(
                    __ldg(&scales_f16[static_cast<std::size_t>(r1) * p.num_groups + g]));
                if (p.asymmetric) {
                    zp1 = static_cast<float>(
                        __ldg(&qzeros_u8[static_cast<std::size_t>(r1) * p.num_groups + g]));
                }
            }

            const int sh0 = tid * 8;
            half2 a[4];
            a[0] = __floats2half2_rn(tc_deq(w00, sh0, sc0, zp0), tc_deq(w00, sh0 + 4, sc0, zp0));
            a[1] = __floats2half2_rn(tc_deq(w01, sh0, sc0, zp0), tc_deq(w01, sh0 + 4, sc0, zp0));
            a[2] = __floats2half2_rn(tc_deq(w10, sh0, sc1, zp1), tc_deq(w10, sh0 + 4, sc1, zp1));
            a[3] = __floats2half2_rn(tc_deq(w11, sh0, sc1, zp1), tc_deq(w11, sh0 + 4, sc1, zp1));

            const int bcol = i * 16 + tid * 2;
            half2 b[2];
            b[0] = *reinterpret_cast<const half2*>(&sb[group * kTile + bcol]);
            b[1] = *reinterpret_cast<const half2*>(&sb[group * kTile + bcol + 8]);

            tc_mma(c, a, b);
        }
        __syncthreads();
    }

    const int t0 = tid * 2;
    const int t1 = tid * 2 + 1;
    if (p.split_k == 1U) {
        const float b0 = (p.has_bias && ok0) ? bias_f32[r0] : 0.0f;
        const float b1 = (p.has_bias && ok1) ? bias_f32[r1] : 0.0f;
        if (ok0 && t0 < static_cast<int>(p.rows))
            y[static_cast<std::size_t>(t0) * p.n + r0] = __float2half_rn(c[0] + b0);
        if (ok0 && t1 < static_cast<int>(p.rows))
            y[static_cast<std::size_t>(t1) * p.n + r0] = __float2half_rn(c[1] + b0);
        if (ok1 && t0 < static_cast<int>(p.rows))
            y[static_cast<std::size_t>(t0) * p.n + r1] = __float2half_rn(c[2] + b1);
        if (ok1 && t1 < static_cast<int>(p.rows))
            y[static_cast<std::size_t>(t1) * p.n + r1] = __float2half_rn(c[3] + b1);
    } else {
        const std::size_t stride = static_cast<std::size_t>(p.rows) * p.n;
        float* base = partial + static_cast<std::size_t>(split) * stride;
        if (ok0 && t0 < static_cast<int>(p.rows)) base[static_cast<std::size_t>(t0) * p.n + r0] = c[0];
        if (ok0 && t1 < static_cast<int>(p.rows)) base[static_cast<std::size_t>(t1) * p.n + r0] = c[1];
        if (ok1 && t0 < static_cast<int>(p.rows)) base[static_cast<std::size_t>(t0) * p.n + r1] = c[2];
        if (ok1 && t1 < static_cast<int>(p.rows)) base[static_cast<std::size_t>(t1) * p.n + r1] = c[3];
    }
#endif
}

// Fixed-order merge of split-K partials (+ bias), always deterministic.
__global__ void linear_w4a16_tc_reduce_kernel(const float* __restrict__ partial,
                                              const float* __restrict__ bias_f32,
                                              half* __restrict__ y,
                                              std::uint32_t rows,
                                              std::uint32_t n,
                                              std::uint32_t split_k,
                                              std::uint32_t has_bias) {
    const std::size_t total = static_cast<std::size_t>(rows) * n;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        float acc = 0.0f;
        for (std::uint32_t s = 0; s < split_k; ++s) {
            acc += partial[static_cast<std::size_t>(s) * total + i];
        }
        if (has_bias) {
            const std::uint32_t row = static_cast<std::uint32_t>(i % n);
            acc += bias_f32[row];
        }
        y[i] = __float2half_rn(acc);
    }
}


void launch_linear_w4a16_tc(const std::uint32_t* w_u32,
                            const void* scales_f16,
                            const std::uint8_t* qzeros_u8,
                            const float* bias_f32,
                            const void* x_f16,
                            void* y_f16,
                            float* split_partial,
                            const CudaTcLinearParams& p,
                            cudaStream_t stream) {
    const std::uint32_t blocks_n = (p.n + 127U) / 128U;
    dim3 grid(blocks_n, p.split_k);
    linear_w4a16_tc_kernel<<<grid, 256, 0, stream>>>(
        w_u32, static_cast<const half*>(scales_f16), qzeros_u8, bias_f32,
        static_cast<const half*>(x_f16), static_cast<half*>(y_f16), split_partial, p);
    if (p.split_k > 1U) {
        const std::size_t total = static_cast<std::size_t>(p.rows) * p.n;
        const std::uint32_t threads = 256U;
        std::uint32_t blocks = static_cast<std::uint32_t>((total + threads - 1U) / threads);
        if (blocks > 2048U) blocks = 2048U;
        linear_w4a16_tc_reduce_kernel<<<blocks, threads, 0, stream>>>(
            split_partial, bias_f32, static_cast<half*>(y_f16), p.rows, p.n, p.split_k,
            p.has_bias);
    }
}

void launch_qk_norm_rope_and_append_kv_f16(void* q_f16,
                                           void* k_f16,
                                           const void* v_f16,
                                           const float* q_norm_w_f32,
                                           const float* k_norm_w_f32,
                                           void* kv_k_f16,
                                           void* kv_v_f16,
                                           const std::int32_t* positions,
                                           const std::int32_t* token_seq_slots,
                                           const std::int32_t* block_table,
                                           std::uint32_t num_tokens,
                                           std::uint32_t num_q_heads,
                                           std::uint32_t num_kv_heads,
                                           std::uint32_t head_dim,
                                           std::uint32_t block_size,
                                           std::uint32_t max_blocks_per_seq,
                                           bool has_q_norm,
                                           bool has_k_norm,
                                           float rope_theta,
                                           float rms_eps,
                                           cudaStream_t stream,
                                           const std::uint32_t* arena_kv_off256,
                                           std::uint32_t arena_v_half_elems,
                                           const float* inv_freq) {
    dim3 grid(num_q_heads + num_kv_heads, num_tokens);
    qk_norm_rope_append_kv_kernel<<<grid, 128, 0, stream>>>(
        static_cast<half*>(q_f16), static_cast<half*>(k_f16), static_cast<const half*>(v_f16),
        q_norm_w_f32, k_norm_w_f32, static_cast<half*>(kv_k_f16), static_cast<half*>(kv_v_f16),
        positions, token_seq_slots, block_table, arena_kv_off256, arena_v_half_elems, num_tokens,
        num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq, has_q_norm, has_k_norm,
        rope_theta, rms_eps, inv_freq);
}

void launch_paged_attention_f16(const void* q_f16,
                                const void* kv_k_f16,
                                const void* kv_v_f16,
                                const std::int32_t* block_table,
                                const std::int32_t* seq_lens,
                                const std::int32_t* positions,
                                const std::int32_t* token_seq_slots,
                                void* out_f16,
                                std::uint32_t num_tokens,
                                std::uint32_t num_q_heads,
                                std::uint32_t num_kv_heads,
                                std::uint32_t head_dim,
                                std::uint32_t block_size,
                                std::uint32_t max_blocks_per_seq,
                                float inv_sqrt_d,
                                cudaStream_t stream,
                                const std::uint32_t* arena_kv_off256,
                                std::uint32_t arena_v_half_elems,
                                const std::int32_t* true_seq_lens,
                                float* split_partial,
                                std::uint32_t split_count,
                                bool single_seq_batch) {
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(q_f16) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(kv_k_f16) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(kv_v_f16) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(out_f16) & 15U) == 0U);
    if (split_partial != nullptr && split_count > 0U && num_tokens <= 16U &&
        true_seq_lens == nullptr && aligned16 &&
        ((head_dim == 64U && block_size >= 4U && (block_size & 3U) == 0U) ||
         (head_dim == 128U && block_size >= 2U && (block_size & 1U) == 0U) ||
         (head_dim == 256U && block_size >= 1U))) {
        const dim3 sgrid(num_q_heads, split_count, num_tokens);
        if (head_dim == 64U) {
            paged_attention_f16_split_kernel<64U, 8U><<<sgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), static_cast<const half*>(kv_k_f16),
                static_cast<const half*>(kv_v_f16), block_table, seq_lens, true_seq_lens,
                positions, token_seq_slots, arena_kv_off256, arena_v_half_elems,
                split_partial, split_count, num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
            const dim3 rgrid(num_q_heads, num_tokens);
            paged_attention_f16_split_reduce_kernel<64U><<<rgrid, 64, 0, stream>>>(
                split_partial, static_cast<half*>(out_f16), split_count, num_tokens, num_q_heads);
        } else if (head_dim == 128U) {
            paged_attention_f16_split_kernel<128U, 16U><<<sgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), static_cast<const half*>(kv_k_f16),
                static_cast<const half*>(kv_v_f16), block_table, seq_lens, true_seq_lens,
                positions, token_seq_slots, arena_kv_off256, arena_v_half_elems,
                split_partial, split_count, num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
            const dim3 rgrid(num_q_heads, num_tokens);
            paged_attention_f16_split_reduce_kernel<128U><<<rgrid, 128, 0, stream>>>(
                split_partial, static_cast<half*>(out_f16), split_count, num_tokens, num_q_heads);
        } else {
            paged_attention_f16_split_kernel<256U, 32U><<<sgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), static_cast<const half*>(kv_k_f16),
                static_cast<const half*>(kv_v_f16), block_table, seq_lens, true_seq_lens,
                positions, token_seq_slots, arena_kv_off256, arena_v_half_elems,
                split_partial, split_count, num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
            const dim3 rgrid(num_q_heads, num_tokens);
            paged_attention_f16_split_reduce_kernel<256U><<<rgrid, 256, 0, stream>>>(
                split_partial, static_cast<half*>(out_f16), split_count, num_tokens, num_q_heads);
        }
        return;
    }
    const std::uint32_t gqa = num_kv_heads ? (num_q_heads / num_kv_heads) : 0U;
    if (single_seq_batch && num_tokens > 8U && true_seq_lens == nullptr && aligned16 &&
        (head_dim == 64U || head_dim == 128U) && (num_q_heads % num_kv_heads) == 0U &&
        gqa >= 1U && gqa <= 8U) {
        auto launch_gqa = [&](auto dim_tag, auto gqa_tag) {
            constexpr std::uint32_t Dim = decltype(dim_tag)::value;
            constexpr std::uint32_t G = decltype(gqa_tag)::value;
            constexpr std::uint32_t BQ = (32U / G) > 0U ? (32U / G) : 1U;
            const dim3 pgrid(num_kv_heads, (num_tokens + BQ - 1U) / BQ, 1U);
            paged_attention_f16_prefill_kernel<Dim, G><<<pgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), static_cast<const half*>(kv_k_f16),
                static_cast<const half*>(kv_v_f16), block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, arena_v_half_elems,
                static_cast<half*>(out_f16), num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
        };
        auto dispatch_gqa = [&](auto dim_tag) {
            switch (gqa) {
                case 1U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 1U>{}); break;
                case 2U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 2U>{}); break;
                case 3U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 3U>{}); break;
                case 4U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 4U>{}); break;
                case 5U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 5U>{}); break;
                case 6U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 6U>{}); break;
                case 7U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 7U>{}); break;
                case 8U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 8U>{}); break;
                default: break;
            }
        };
        if (head_dim == 64U) dispatch_gqa(std::integral_constant<std::uint32_t, 64U>{});
        else dispatch_gqa(std::integral_constant<std::uint32_t, 128U>{});
        return;
    }
    dim3 grid(num_q_heads, num_tokens);
    if (aligned16 && head_dim == 64U && block_size >= 4U && (block_size & 3U) == 0U) {
        paged_attention_f16_vec_kernel<64U, 8U><<<grid, 256, 0, stream>>>(
            static_cast<const half*>(q_f16), static_cast<const half*>(kv_k_f16),
            static_cast<const half*>(kv_v_f16), block_table, seq_lens, true_seq_lens, positions, token_seq_slots,
            arena_kv_off256, arena_v_half_elems, static_cast<half*>(out_f16), num_tokens,
            num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, inv_sqrt_d);
    } else if (aligned16 && head_dim == 128U && block_size >= 2U && (block_size & 1U) == 0U) {
        paged_attention_f16_vec_kernel<128U, 16U><<<grid, 256, 0, stream>>>(
            static_cast<const half*>(q_f16), static_cast<const half*>(kv_k_f16),
            static_cast<const half*>(kv_v_f16), block_table, seq_lens, true_seq_lens, positions, token_seq_slots,
            arena_kv_off256, arena_v_half_elems, static_cast<half*>(out_f16), num_tokens,
            num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, inv_sqrt_d);
    } else {
        paged_attention_f16_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const half*>(q_f16), static_cast<const half*>(kv_k_f16),
            static_cast<const half*>(kv_v_f16), block_table, seq_lens, true_seq_lens, positions, token_seq_slots,
            arena_kv_off256, arena_v_half_elems, static_cast<half*>(out_f16), num_tokens,
            num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq, inv_sqrt_d);
    }
}

// -----------------------------------------------------------------------------
// 5d. Native Q8_0 KV Cache: quantized append + fused dequant attention kernels
// Layout per K/V half-block:
//   [num_kv_heads * block_size fp16 scales, padded to 256 B]
//   [num_kv_heads * block_size * head_dim int8, padded to 256 B]
// -----------------------------------------------------------------------------
namespace {

__device__ __forceinline__ void q8_quant_store_head_warp(const half* __restrict__ vec,
                                                         half* __restrict__ scale_slot,
                                                         signed char* __restrict__ q_slot,
                                                         std::uint32_t head_dim,
                                                         std::uint32_t lane) {
    float local_max = 0.0f;
    for (std::uint32_t d = lane; d < head_dim; d += 32U) {
        local_max = fmaxf(local_max, fabsf(__half2float(vec[d])));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    const half sh = __float2half_rn(local_max > 0.0f ? (local_max / 127.0f) : 0.0f);
    const float scale = __half2float(sh);
    if (lane == 0U) *scale_slot = sh;
    for (std::uint32_t d = lane; d < head_dim; d += 32U) {
        int q = 0;
        if (scale > 0.0f) {
            q = __float2int_rn(__half2float(vec[d]) / scale);
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
        }
        q_slot[d] = static_cast<signed char>(q);
    }
}

__device__ __forceinline__ void q8_load8_f32(const unsigned char* __restrict__ p,
                                             half scale_h,
                                             float out[8]) {
    const uint2 pk = __ldg(reinterpret_cast<const uint2*>(p));
    const float s = __half2float(scale_h);
    out[0] = static_cast<float>(static_cast<std::int8_t>(pk.x)) * s;
    out[1] = static_cast<float>(static_cast<std::int8_t>(pk.x >> 8)) * s;
    out[2] = static_cast<float>(static_cast<std::int8_t>(pk.x >> 16)) * s;
    out[3] = static_cast<float>(static_cast<std::int8_t>(pk.x >> 24)) * s;
    out[4] = static_cast<float>(static_cast<std::int8_t>(pk.y)) * s;
    out[5] = static_cast<float>(static_cast<std::int8_t>(pk.y >> 8)) * s;
    out[6] = static_cast<float>(static_cast<std::int8_t>(pk.y >> 16)) * s;
    out[7] = static_cast<float>(static_cast<std::int8_t>(pk.y >> 24)) * s;
}

__device__ __forceinline__ std::size_t q8_kv_block_base(const std::uint32_t* arena_kv_off256,
                                                        std::int32_t phys_blk,
                                                        std::uint32_t kv_half_bytes) {
    return arena_kv_off256
               ? (static_cast<std::size_t>(arena_kv_off256[phys_blk]) << 8)
               : (static_cast<std::size_t>(phys_blk) * 2ULL * kv_half_bytes);
}

__global__ void qk_norm_rope_append_kv_q8_kernel(
    half* __restrict__ q_buf,
    half* __restrict__ k_buf,
    const half* __restrict__ v_buf,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    unsigned char* __restrict__ kv_base,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ token_seq_slots,
    const std::int32_t* __restrict__ block_table,
    const std::uint32_t* __restrict__ arena_kv_off256,
    std::uint32_t kv_half_bytes,
    std::uint32_t scale_region_bytes,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    bool has_q_norm,
    bool has_k_norm,
    float rope_theta,
    float rms_eps,
    const float* __restrict__ inv_freq,
    const std::int32_t* __restrict__ pos_t,
    const std::int32_t* __restrict__ pos_h,
    const std::int32_t* __restrict__ pos_w,
    std::uint32_t mrope_s0,
    std::uint32_t mrope_s1) {
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t total_heads = num_q_heads + num_kv_heads;
    if (h >= total_heads || t >= num_tokens) return;
    const bool is_q = (h < num_q_heads);
    const std::uint32_t local_h = is_q ? h : (h - num_q_heads);
    const std::uint32_t row_heads = is_q ? num_q_heads : num_kv_heads;
    half* vec = (is_q ? q_buf : k_buf) +
                static_cast<std::size_t>(t) * row_heads * head_dim +
                static_cast<std::size_t>(local_h) * head_dim;
    const bool do_norm = is_q ? has_q_norm : has_k_norm;
    const float* nw = is_q ? q_norm_w : k_norm_w;
    if (do_norm) {
        float local_ss = 0.0f;
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const float x = __half2float(vec[d]);
            local_ss += x * x;
        }
        const float total_ss = block_reduce_sum(local_ss);
        const float inv_rms = rsqrtf(total_ss / static_cast<float>(head_dim) + rms_eps);
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            vec[d] = __float2half_rn(__half2float(vec[d]) * inv_rms * nw[d]);
        }
        __syncthreads();
    }
    const std::uint32_t half_dim = head_dim >> 1;
    const bool mrope = pos_t != nullptr && pos_h != nullptr && pos_w != nullptr;
    const float pos_f = static_cast<float>(positions[t]);
    for (std::uint32_t d = threadIdx.x; d < half_dim; d += blockDim.x) {
        const float freq =
            inv_freq ? inv_freq[d]
                     : 1.0f / powf(rope_theta, static_cast<float>(2U * d) / static_cast<float>(head_dim));
        float pf = pos_f;
        if (mrope) {
            const int32_t rp = (d < mrope_s0) ? pos_t[t]
                                              : ((d < mrope_s0 + mrope_s1) ? pos_h[t] : pos_w[t]);
            pf = static_cast<float>(rp);
        }
        float s = 0.0f, c = 0.0f;
        sincosf(pf * freq, &s, &c);
        const float x0 = __half2float(vec[d]);
        const float x1 = __half2float(vec[d + half_dim]);
        vec[d] = __float2half_rn(x0 * c - x1 * s);
        vec[d + half_dim] = __float2half_rn(x1 * c + x0 * s);
    }
    __syncthreads();
    if (!is_q) {
        const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
        const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
        const std::uint32_t lb = pos / block_size;
        const std::uint32_t off = pos % block_size;
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(slot) * max_blocks_per_seq + lb];
        if (phys_blk >= 0) {
            const std::uint32_t wid = threadIdx.x >> 5u;
            const std::uint32_t lane = threadIdx.x & 31u;
            const std::size_t blk_base =
                q8_kv_block_base(arena_kv_off256, phys_blk, kv_half_bytes);
            const std::size_t k_half = blk_base;
            const std::size_t v_half = blk_base + kv_half_bytes;
            const std::size_t scale_idx =
                static_cast<std::size_t>(local_h) * block_size + off;
            const std::size_t data_off = scale_region_bytes + scale_idx * head_dim;
            if (wid == 0U) {
                half* k_scale = reinterpret_cast<half*>(kv_base + k_half) + scale_idx;
                signed char* k_q =
                    reinterpret_cast<signed char*>(kv_base + k_half + data_off);
                q8_quant_store_head_warp(vec, k_scale, k_q, head_dim, lane);
            } else if (wid == 1U) {
                const half* v_src = v_buf +
                                    static_cast<std::size_t>(t) * num_kv_heads * head_dim +
                                    static_cast<std::size_t>(local_h) * head_dim;
                half* v_scale = reinterpret_cast<half*>(kv_base + v_half) + scale_idx;
                signed char* v_q =
                    reinterpret_cast<signed char*>(kv_base + v_half + data_off);
                q8_quant_store_head_warp(v_src, v_scale, v_q, head_dim, lane);
            }
        }
    }
}

template <std::uint32_t HeadDim, std::uint32_t ThreadsPerTok>
__global__ void paged_attention_q8_split_kernel(const half* __restrict__ q_buf,
                                                const unsigned char* __restrict__ kv_base,
                                                const std::int32_t* __restrict__ block_table,
                                                const std::int32_t* __restrict__ seq_lens,
                                                const std::int32_t* __restrict__ positions,
                                                const std::int32_t* __restrict__ token_seq_slots,
                                                const std::uint32_t* __restrict__ arena_kv_off256,
                                                std::uint32_t kv_half_bytes,
                                                std::uint32_t scale_region_bytes,
                                                float* __restrict__ partial,
                                                std::uint32_t num_splits,
                                                std::uint32_t num_tokens,
                                                std::uint32_t num_q_heads,
                                                std::uint32_t num_kv_heads,
                                                std::uint32_t block_size,
                                                std::uint32_t max_blocks_per_seq,
                                                float inv_sqrt_d) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t split = blockIdx.y;
    const std::uint32_t t = blockIdx.z;
    if (qh >= num_q_heads || t >= num_tokens || split >= num_splits) return;
    constexpr std::uint32_t TokensPerWarp = 32U / ThreadsPerTok;
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t sub = lane / ThreadsPerTok;
    const std::uint32_t d_lane = lane & (ThreadsPerTok - 1U);
    const std::uint32_t d_base = d_lane * 8U;
    const std::uint32_t stride = HeadDim + 2U;
    float* dst = partial + ((static_cast<std::size_t>(t) * num_q_heads + qh) * num_splits +
                            split) * stride;
    const std::uint32_t gqa_ratio = num_q_heads / num_kv_heads;
    const std::uint32_t kvh = qh / gqa_ratio;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
    const std::int32_t seq_len = seq_lens[seq_slot];
    const std::size_t out_base = (static_cast<std::size_t>(t) * num_q_heads + qh) * HeadDim;
    if (seq_len <= 0) {
        if (threadIdx.x < HeadDim) dst[2U + threadIdx.x] = 0.0f;
        if (threadIdx.x == 0U) { dst[0] = -1e38f; dst[1] = 0.0f; }
        return;
    }
    const std::uint32_t max_attend_pos =
        min(static_cast<std::uint32_t>(seq_len - 1), pos);
    const std::uint32_t num_blocks = max_attend_pos / block_size + 1U;
    const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(q_buf + out_base + d_base));
    const half2* qh2 = reinterpret_cast<const half2*>(&q4);
    float2 q_f2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) q_f2[j] = __half22float2(qh2[j]);
    float m_sub = -1e38f;
    float l_sub = 0.0f;
    float o_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o_reg[i] = 0.0f;
    const std::uint32_t num_workers = num_splits * 8U;
    for (std::uint32_t lb = split * 8U + wid; lb < num_blocks; lb += num_workers) {
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + lb];
        if (phys_blk < 0) continue;
        const std::size_t blk_base =
            q8_kv_block_base(arena_kv_off256, phys_blk, kv_half_bytes);
        const std::uint32_t blk_start_pos = lb * block_size;
        for (std::uint32_t off_base = 0; off_base < block_size; off_base += TokensPerWarp) {
            const std::uint32_t off = off_base + sub;
            const std::uint32_t gpos = blk_start_pos + off;
            const bool tok_ok = (off < block_size) && (gpos <= max_attend_pos);
            float dot = 0.0f;
            if (tok_ok) {
                const std::size_t scale_idx =
                    static_cast<std::size_t>(kvh) * block_size + off;
                const std::size_t data_off =
                    scale_region_bytes + scale_idx * HeadDim + d_base;
                const half k_scale = __ldg(reinterpret_cast<const half*>(
                    kv_base + blk_base + scale_idx * sizeof(half)));
                float kf[8];
                q8_load8_f32(kv_base + blk_base + data_off, k_scale, kf);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dot += q_f2[j].x * kf[j * 2] + q_f2[j].y * kf[j * 2 + 1];
                }
            }
            for (int offset = static_cast<int>(ThreadsPerTok >> 1); offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset, ThreadsPerTok);
            }
            if (tok_ok) {
                const float score = dot * inv_sqrt_d;
                const float new_m = (l_sub > 0.0f) ? fmaxf(m_sub, score) : score;
                const float alpha = (l_sub > 0.0f) ? __expf(m_sub - new_m) : 0.0f;
                const float beta = __expf(score - new_m);
                const std::uint32_t off_s = blk_start_pos + off;  // relative to block
                (void)off_s;
                const std::size_t scale_idx =
                    static_cast<std::size_t>(kvh) * block_size + off;
                const std::size_t data_off =
                    scale_region_bytes + scale_idx * HeadDim + d_base;
                const half v_scale = __ldg(reinterpret_cast<const half*>(
                    kv_base + blk_base + kv_half_bytes + scale_idx * sizeof(half)));
                float vf[8];
                q8_load8_f32(kv_base + blk_base + kv_half_bytes + data_off, v_scale, vf);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o_reg[j] = o_reg[j] * alpha + beta * vf[j];
                }
                m_sub = new_m;
                l_sub = l_sub * alpha + beta;
            }
        }
    }
    auto merge_sub = [&](int xor_mask) {
        const float m_o = __shfl_xor_sync(0xFFFFFFFFU, m_sub, xor_mask);
        const float l_o = __shfl_xor_sync(0xFFFFFFFFU, l_sub, xor_mask);
        float o_o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o_o[i] = __shfl_xor_sync(0xFFFFFFFFU, o_reg[i], xor_mask);
        if (l_sub > 0.0f || l_o > 0.0f) {
            const float m_new = (l_sub > 0.0f && l_o > 0.0f) ? fmaxf(m_sub, m_o)
                                                             : ((l_sub > 0.0f) ? m_sub : m_o);
            const float a = (l_sub > 0.0f) ? __expf(m_sub - m_new) : 0.0f;
            const float b = (l_o > 0.0f) ? __expf(m_o - m_new) : 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = o_reg[i] * a + o_o[i] * b;
            m_sub = m_new;
            l_sub = l_sub * a + l_o * b;
        }
    };
    if constexpr (ThreadsPerTok <= 16U) merge_sub(16);
    if constexpr (ThreadsPerTok == 8U) merge_sub(8);
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][HeadDim];
    if (lane == 0U) { sh_m[wid] = m_sub; sh_l[wid] = l_sub; }
    if (sub == 0U) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sh_o[wid][d_base + static_cast<std::uint32_t>(i)] = o_reg[i];
    }
    __syncthreads();
    if (threadIdx.x < HeadDim) {
        float m_all = -1e38f;
        for (int k = 0; k < 8; ++k) if (sh_l[k] > 0.0f) m_all = fmaxf(m_all, sh_m[k]);
        float l_all = 0.0f;
        float acc = 0.0f;
        if (m_all > -1e37f) {
            for (int k = 0; k < 8; ++k) {
                if (sh_l[k] > 0.0f) {
                    const float wk = __expf(sh_m[k] - m_all);
                    l_all += wk * sh_l[k];
                    acc += wk * sh_o[k][threadIdx.x];
                }
            }
        }
        dst[0] = m_all;
        dst[1] = l_all;
        dst[2U + threadIdx.x] = acc;
    }
}

template <std::uint32_t HeadDim, std::uint32_t Gqa>
__global__ void paged_attention_q8_prefill_kernel(const half* __restrict__ q_buf,
                                                  const unsigned char* __restrict__ kv_base,
                                                  const std::int32_t* __restrict__ block_table,
                                                  const std::int32_t* __restrict__ seq_lens,
                                                  const std::int32_t* __restrict__ positions,
                                                  const std::int32_t* __restrict__ token_seq_slots,
                                                  const std::uint32_t* __restrict__ arena_kv_off256,
                                                  std::uint32_t kv_half_bytes,
                                                  std::uint32_t scale_region_bytes,
                                                  half* __restrict__ out_buf,
                                                  std::uint32_t num_tokens,
                                                  std::uint32_t num_q_heads,
                                                  std::uint32_t num_kv_heads,
                                                  std::uint32_t block_size,
                                                  std::uint32_t max_blocks_per_seq,
                                                  float inv_sqrt_d) {
    constexpr std::uint32_t BQ = (32U / Gqa) > 0U ? (32U / Gqa) : 1U;
    constexpr std::uint32_t BK = 16U;
    constexpr std::uint32_t DimsPerLane = HeadDim / 8U;
    constexpr std::uint32_t VecPerLane = DimsPerLane / 8U;
    constexpr std::uint32_t VecsPerToken = HeadDim / 8U;
    const std::uint32_t kvh = blockIdx.x;
    const std::uint32_t q_start = blockIdx.y * BQ;
    if (kvh >= num_kv_heads || q_start >= num_tokens) return;
    const std::uint32_t q_count = min(BQ, num_tokens - q_start);
    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t sub = lane >> 3u;
    const std::uint32_t lane8 = lane & 7u;
    const std::uint32_t pair = warp * 4U + sub;
    const bool pair_valid = pair < BQ * Gqa;
    const std::uint32_t q_local = pair_valid ? (pair / Gqa) : 0U;
    const std::uint32_t qh = pair_valid ? (pair % Gqa) : 0U;
    const bool active = pair_valid && q_local < q_count;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[q_start]);
    const std::int32_t seq_len = seq_lens[seq_slot];
    std::int32_t max_pos = positions[q_start];
    for (std::uint32_t i = 1U; i < q_count; ++i) {
        max_pos = max(max_pos, positions[q_start + i]);
    }
    const std::size_t out_base =
        (static_cast<std::size_t>(q_start + q_local) * num_q_heads + kvh * Gqa + qh) * HeadDim;
    if (seq_len <= 0 || max_pos < 0) {
        if (active) {
            const std::uint32_t d0 = lane8 * DimsPerLane;
#pragma unroll
            for (std::uint32_t i = 0; i < DimsPerLane; ++i) {
                out_buf[out_base + d0 + i] = __float2half(0.0f);
            }
        }
        return;
    }
    const std::int32_t* bt_row =
        block_table + static_cast<std::size_t>(seq_slot) * max_blocks_per_seq;
    __shared__ __align__(16) half sk[BK * HeadDim];
    __shared__ __align__(16) half sv[BK * HeadDim];
    float qreg[DimsPerLane];
    float oreg[DimsPerLane];
    const std::uint32_t d_off = lane8 * DimsPerLane;
    if (active) {
        const half* qptr = q_buf + out_base;
#pragma unroll
        for (std::uint32_t i = 0; i < DimsPerLane; ++i) qreg[i] = __half2float(qptr[d_off + i]);
    } else {
#pragma unroll
        for (std::uint32_t i = 0; i < DimsPerLane; ++i) qreg[i] = 0.0f;
    }
#pragma unroll
    for (std::uint32_t i = 0; i < DimsPerLane; ++i) oreg[i] = 0.0f;
    float mreg = -1e38f;
    float lreg = 0.0f;
    const int32_t qpos = active ? positions[q_start + q_local] : -1;
    const std::uint32_t max_pos_u = static_cast<std::uint32_t>(max_pos);
    const std::uint32_t seq_len_u = static_cast<std::uint32_t>(seq_len);
    for (std::uint32_t kv_base_pos = 0; kv_base_pos <= max_pos_u; kv_base_pos += BK) {
        for (std::uint32_t vi = threadIdx.x; vi < BK * VecsPerToken; vi += blockDim.x) {
            const std::uint32_t ki = vi / VecsPerToken;
            const std::uint32_t vj = vi - ki * VecsPerToken;
            const std::uint32_t d0 = vj * 8U;
            const std::uint32_t kvp = kv_base_pos + ki;
            half kh[8];
            half vh[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) { kh[j] = __float2half(0.0f); vh[j] = __float2half(0.0f); }
            if (kvp <= max_pos_u && kvp < seq_len_u) {
                const std::uint32_t lb = kvp / block_size;
                const std::uint32_t off = kvp % block_size;
                const std::int32_t phys = bt_row[lb];
                if (phys >= 0) {
                    const std::size_t blk_base =
                        q8_kv_block_base(arena_kv_off256, phys, kv_half_bytes);
                    const std::size_t scale_idx =
                        static_cast<std::size_t>(kvh) * block_size + off;
                    const std::size_t data_off =
                        scale_region_bytes + scale_idx * HeadDim + d0;
                    const half ks = __ldg(reinterpret_cast<const half*>(
                        kv_base + blk_base + scale_idx * sizeof(half)));
                    const half vs = __ldg(reinterpret_cast<const half*>(
                        kv_base + blk_base + kv_half_bytes + scale_idx * sizeof(half)));
                    float kf[8];
                    float vf[8];
                    q8_load8_f32(kv_base + blk_base + data_off, ks, kf);
                    q8_load8_f32(kv_base + blk_base + kv_half_bytes + data_off, vs, vf);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        kh[j] = __float2half_rn(kf[j]);
                        vh[j] = __float2half_rn(vf[j]);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                reinterpret_cast<half2*>(&sk[ki * HeadDim + d0])[j] =
                    __halves2half2(kh[j * 2], kh[j * 2 + 1]);
                reinterpret_cast<half2*>(&sv[ki * HeadDim + d0])[j] =
                    __halves2half2(vh[j * 2], vh[j * 2 + 1]);
            }
        }
        __syncthreads();
        for (std::uint32_t ki = 0; ki < BK; ++ki) {
            const std::uint32_t kvp = kv_base_pos + ki;
            const bool valid = active && kvp <= static_cast<std::uint32_t>(qpos) && kvp < seq_len_u;
            float kf[DimsPerLane];
            const half* kp = &sk[ki * HeadDim + d_off];
#pragma unroll
            for (std::uint32_t v = 0; v < VecPerLane; ++v) {
                const uint4 raw = *reinterpret_cast<const uint4*>(kp + v * 8U);
                const half2* hp = reinterpret_cast<const half2*>(&raw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(hp[j]);
                    kf[v * 8U + static_cast<std::uint32_t>(j) * 2U] = f.x;
                    kf[v * 8U + static_cast<std::uint32_t>(j) * 2U + 1U] = f.y;
                }
            }
            float dot = 0.0f;
            if (valid) {
#pragma unroll
                for (std::uint32_t i = 0; i < DimsPerLane; ++i) dot += qreg[i] * kf[i];
            }
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 4, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 2, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 1, 8);
            if (valid) {
                float vf[DimsPerLane];
                const half* vp = &sv[ki * HeadDim + d_off];
#pragma unroll
                for (std::uint32_t v = 0; v < VecPerLane; ++v) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(vp + v * 8U);
                    const half2* hp = reinterpret_cast<const half2*>(&raw);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __half22float2(hp[j]);
                        vf[v * 8U + static_cast<std::uint32_t>(j) * 2U] = f.x;
                        vf[v * 8U + static_cast<std::uint32_t>(j) * 2U + 1U] = f.y;
                    }
                }
                const float score = dot * inv_sqrt_d;
                const float new_m = (lreg > 0.0f) ? fmaxf(mreg, score) : score;
                const float alpha = (lreg > 0.0f) ? __expf(mreg - new_m) : 0.0f;
                const float beta = __expf(score - new_m);
#pragma unroll
                for (std::uint32_t i = 0; i < DimsPerLane; ++i) {
                    oreg[i] = oreg[i] * alpha + beta * vf[i];
                }
                mreg = new_m;
                lreg = lreg * alpha + beta;
            }
        }
        __syncthreads();
    }
    if (active) {
        const float inv = (lreg > 0.0f) ? (1.0f / lreg) : 0.0f;
#pragma unroll
        for (std::uint32_t i = 0; i < DimsPerLane; ++i) {
            out_buf[out_base + d_off + i] = __float2half_rn(oreg[i] * inv);
        }
    }
}

__global__ void paged_attention_q8_generic_kernel(const half* __restrict__ q_buf,
                                                  const unsigned char* __restrict__ kv_base,
                                                  const std::int32_t* __restrict__ block_table,
                                                  const std::int32_t* __restrict__ seq_lens,
                                                  const std::int32_t* __restrict__ positions,
                                                  const std::int32_t* __restrict__ token_seq_slots,
                                                  const std::uint32_t* __restrict__ arena_kv_off256,
                                                  std::uint32_t kv_half_bytes,
                                                  std::uint32_t scale_region_bytes,
                                                  half* __restrict__ out_buf,
                                                  std::uint32_t num_tokens,
                                                  std::uint32_t num_q_heads,
                                                  std::uint32_t num_kv_heads,
                                                  std::uint32_t head_dim,
                                                  std::uint32_t block_size,
                                                  std::uint32_t max_blocks_per_seq,
                                                  float inv_sqrt_d) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (qh >= num_q_heads || t >= num_tokens) return;
    const std::uint32_t wid = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31;
    const std::uint32_t gqa_ratio = num_q_heads / num_kv_heads;
    const std::uint32_t kvh = qh / gqa_ratio;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
    const std::int32_t seq_len = seq_lens[seq_slot];
    const std::size_t out_base = (static_cast<std::size_t>(t) * num_q_heads + qh) * head_dim;
    if (seq_len <= 0) {
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            out_buf[out_base + d] = __float2half(0.0f);
        }
        return;
    }
    const std::uint32_t max_attend_pos =
        min(static_cast<std::uint32_t>(seq_len - 1), pos);
    const std::uint32_t num_blocks = max_attend_pos / block_size + 1U;
    const half* q_ptr = q_buf + out_base;
    float q_reg[8];
    float o_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
        q_reg[i] = (d < head_dim) ? __half2float(q_ptr[d]) : 0.0f;
        o_reg[i] = 0.0f;
    }
    float m_w = -1e38f;
    float l_w = 0.0f;
    for (std::uint32_t lb = wid; lb < num_blocks; lb += 8U) {
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + lb];
        if (phys_blk < 0) continue;
        const std::uint32_t blk_start_pos = lb * block_size;
        const std::size_t blk_base =
            q8_kv_block_base(arena_kv_off256, phys_blk, kv_half_bytes);
        for (std::uint32_t off = 0; off < block_size; ++off) {
            const std::uint32_t gpos = blk_start_pos + off;
            if (gpos > max_attend_pos) break;
            const std::size_t scale_idx = static_cast<std::size_t>(kvh) * block_size + off;
            const std::size_t data_off = scale_region_bytes + scale_idx * head_dim;
            const float ks = __half2float(__ldg(reinterpret_cast<const half*>(
                kv_base + blk_base + scale_idx * sizeof(half))));
            const auto* kq = reinterpret_cast<const signed char*>(kv_base + blk_base + data_off);
            const float vs = __half2float(__ldg(reinterpret_cast<const half*>(
                kv_base + blk_base + kv_half_bytes + scale_idx * sizeof(half))));
            const auto* vq = reinterpret_cast<const signed char*>(
                kv_base + blk_base + kv_half_bytes + data_off);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
                if (d < head_dim) dot += q_reg[i] * (static_cast<float>(kq[d]) * ks);
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
            }
            const float score = dot * inv_sqrt_d;
            const float new_m = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? __expf(m_w - new_m) : 0.0f;
            const float beta = __expf(score - new_m);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
                if (d < head_dim) {
                    o_reg[i] = o_reg[i] * alpha + beta * (static_cast<float>(vq[d]) * vs);
                }
            }
            m_w = new_m;
            l_w = l_w * alpha + beta;
        }
    }
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][256];
    if (lane == 0U) { sh_m[wid] = m_w; sh_l[wid] = l_w; }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
        if (d < head_dim) sh_o[wid][d] = o_reg[i];
    }
    __syncthreads();
    float m_all = -1e38f;
    for (int k = 0; k < 8; ++k) if (sh_l[k] > 0.0f) m_all = fmaxf(m_all, sh_m[k]);
    float l_all = 0.0f;
    float w_k[8];
    for (int k = 0; k < 8; ++k) {
        const float wk = (sh_l[k] > 0.0f) ? __expf(sh_m[k] - m_all) : 0.0f;
        w_k[k] = wk;
        l_all += wk * sh_l[k];
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < 8; ++k) {
            if (sh_l[k] > 0.0f) acc += w_k[k] * sh_o[k][d];
        }
        out_buf[out_base + d] = __float2half_rn(acc * inv_l);
    }
}

__device__ __forceinline__ void q4_quant_store_head_warp(const half* __restrict__ src,
                                                         unsigned char* __restrict__ dst_blocks,
                                                         std::uint32_t head_dim,
                                                         std::uint32_t lane) {
    // 1 thread per 32-element Q4_0 block (18 bytes: 2 B fp16 scale + 16 B packed nibbles, ZP -8).
    const std::uint32_t n_blocks = head_dim >> 5u;
    for (std::uint32_t b = lane; b < n_blocks; b += 32u) {
        const half* x = src + b * 32u;
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            amax = fmaxf(amax, fabsf(__half2float(x[i])));
        }
        const float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
        const half scale_h = __float2half_rn(scale);
        const float d_eff = __half2float(scale_h);
        const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        const std::uint16_t bits = __half_as_ushort(scale_h);
        unsigned char* blk = dst_blocks + static_cast<std::size_t>(b) * 18u;
        blk[0] = static_cast<unsigned char>(bits & 0xFFu);
        blk[1] = static_cast<unsigned char>((bits >> 8u) & 0xFFu);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int q0 = __float2int_rn(__half2float(x[j]) * inv_d) + 8;
            int q1 = __float2int_rn(__half2float(x[j + 16]) * inv_d) + 8;
            q0 = max(0, min(15, q0));
            q1 = max(0, min(15, q1));
            blk[2 + j] = static_cast<unsigned char>(q0 | (q1 << 4));
        }
    }
}

__global__ void qk_norm_rope_append_kv_k8v4_kernel(
    half* __restrict__ q_buf,
    half* __restrict__ k_buf,
    const half* __restrict__ v_buf,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    unsigned char* __restrict__ kv_base,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ token_seq_slots,
    const std::int32_t* __restrict__ block_table,
    const std::uint32_t* __restrict__ arena_kv_off256,
    std::uint32_t kv_k_bytes,
    std::uint32_t kv_v_bytes,
    std::uint32_t scale_region_bytes,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    bool has_q_norm,
    bool has_k_norm,
    float rope_theta,
    float rms_eps,
    const float* __restrict__ inv_freq,
    const std::int32_t* __restrict__ pos_t,
    const std::int32_t* __restrict__ pos_h,
    const std::int32_t* __restrict__ pos_w,
    std::uint32_t mrope_s0,
    std::uint32_t mrope_s1) {
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t total_heads = num_q_heads + num_kv_heads;
    if (h >= total_heads || t >= num_tokens) return;
    const bool is_q = (h < num_q_heads);
    const std::uint32_t local_h = is_q ? h : (h - num_q_heads);
    const std::uint32_t row_heads = is_q ? num_q_heads : num_kv_heads;
    half* vec = (is_q ? q_buf : k_buf) +
                static_cast<std::size_t>(t) * row_heads * head_dim +
                static_cast<std::size_t>(local_h) * head_dim;
    const bool do_norm = is_q ? has_q_norm : has_k_norm;
    const float* nw = is_q ? q_norm_w : k_norm_w;
    if (do_norm) {
        float local_ss = 0.0f;
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const float x = __half2float(vec[d]);
            local_ss += x * x;
        }
        const float total_ss = block_reduce_sum(local_ss);
        const float inv_rms = rsqrtf(total_ss / static_cast<float>(head_dim) + rms_eps);
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            vec[d] = __float2half_rn(__half2float(vec[d]) * inv_rms * nw[d]);
        }
        __syncthreads();
    }
    const std::uint32_t half_dim = head_dim >> 1;
    const bool mrope = pos_t != nullptr && pos_h != nullptr && pos_w != nullptr;
    const float pos_f = static_cast<float>(positions[t]);
    for (std::uint32_t d = threadIdx.x; d < half_dim; d += blockDim.x) {
        const float freq =
            inv_freq ? inv_freq[d]
                     : 1.0f / powf(rope_theta,
                                   static_cast<float>(2U * d) / static_cast<float>(head_dim));
        float pf = pos_f;
        if (mrope) {
            const int32_t rp = (d < mrope_s0) ? pos_t[t]
                                              : ((d < mrope_s0 + mrope_s1) ? pos_h[t] : pos_w[t]);
            pf = static_cast<float>(rp);
        }
        float s = 0.0f, c = 0.0f;
        sincosf(pf * freq, &s, &c);
        const float x0 = __half2float(vec[d]);
        const float x1 = __half2float(vec[d + half_dim]);
        vec[d] = __float2half_rn(x0 * c - x1 * s);
        vec[d + half_dim] = __float2half_rn(x1 * c + x0 * s);
    }
    __syncthreads();
    if (!is_q) {
        const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
        const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
        const std::uint32_t lb = pos / block_size;
        const std::uint32_t off = pos % block_size;
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(slot) * max_blocks_per_seq + lb];
        if (phys_blk >= 0) {
            const std::uint32_t wid = threadIdx.x >> 5u;
            const std::uint32_t lane = threadIdx.x & 31u;
            const std::size_t blk_base =
                arena_kv_off256
                    ? (static_cast<std::size_t>(arena_kv_off256[phys_blk]) << 8)
                    : (static_cast<std::size_t>(phys_blk) * (kv_k_bytes + kv_v_bytes));
            const std::size_t k_half = blk_base;
            const std::size_t v_half = blk_base + kv_k_bytes;
            if (wid == 0U) {
                const std::size_t scale_idx =
                    static_cast<std::size_t>(local_h) * block_size + off;
                const std::size_t data_off = scale_region_bytes + scale_idx * head_dim;
                half* k_scale = reinterpret_cast<half*>(kv_base + k_half) + scale_idx;
                signed char* k_q = reinterpret_cast<signed char*>(kv_base + k_half + data_off);
                q8_quant_store_head_warp(vec, k_scale, k_q, head_dim, lane);
            } else if (wid == 1U) {
                const half* v_src = v_buf +
                                    static_cast<std::size_t>(t) * num_kv_heads * head_dim +
                                    static_cast<std::size_t>(local_h) * head_dim;
                const std::size_t vec_idx =
                    static_cast<std::size_t>(off) * num_kv_heads + local_h;
                const std::size_t blocks_per_head = static_cast<std::size_t>(head_dim >> 5u);
                unsigned char* v_dst =
                    kv_base + v_half + vec_idx * blocks_per_head * 18u;
                q4_quant_store_head_warp(v_src, v_dst, head_dim, lane);
            }
        }
    }
}

__global__ void paged_attention_k8v4_kernel(
    const half* __restrict__ q_buf,
    const unsigned char* __restrict__ kv_base,
    const std::int32_t* __restrict__ block_table,
    const std::int32_t* __restrict__ seq_lens,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ token_seq_slots,
    const std::uint32_t* __restrict__ arena_kv_off256,
    std::uint32_t kv_k_bytes,
    std::uint32_t kv_v_bytes,
    std::uint32_t scale_region_bytes,
    half* __restrict__ out_buf,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    float inv_sqrt_d) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (qh >= num_q_heads || t >= num_tokens) return;
    const std::uint32_t gqa = num_q_heads / num_kv_heads;
    const std::uint32_t kvh = qh / gqa;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::int32_t q_pos = positions[t];
    const std::int32_t s_len = seq_lens[seq_slot];
    const std::uint32_t max_attend_pos =
        static_cast<std::uint32_t>((q_pos < s_len) ? q_pos : (s_len - 1));
    if (s_len <= 0) return;
    const std::uint32_t num_blocks = (max_attend_pos + block_size) / block_size;
    const std::size_t out_base =
        (static_cast<std::size_t>(t) * num_q_heads + qh) * head_dim;
    const half* q_ptr = q_buf + out_base;
    const std::uint32_t wid = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::size_t blocks_per_head = static_cast<std::size_t>(head_dim >> 5u);

    float q_reg[8];
    float o_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
        q_reg[i] = (d < head_dim) ? __half2float(q_ptr[d]) : 0.0f;
        o_reg[i] = 0.0f;
    }
    float m_w = -1e38f;
    float l_w = 0.0f;
    for (std::uint32_t lb = wid; lb < num_blocks; lb += 8U) {
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + lb];
        if (phys_blk < 0) continue;
        const std::uint32_t blk_start_pos = lb * block_size;
        const std::size_t blk_base =
            arena_kv_off256
                ? (static_cast<std::size_t>(arena_kv_off256[phys_blk]) << 8)
                : (static_cast<std::size_t>(phys_blk) * (kv_k_bytes + kv_v_bytes));
        for (std::uint32_t off = 0; off < block_size; ++off) {
            const std::uint32_t gpos = blk_start_pos + off;
            if (gpos > max_attend_pos) break;
            const std::size_t k_scale_idx = static_cast<std::size_t>(kvh) * block_size + off;
            const std::size_t k_data_off = scale_region_bytes + k_scale_idx * head_dim;
            const float ks = __half2float(__ldg(reinterpret_cast<const half*>(
                kv_base + blk_base + k_scale_idx * sizeof(half))));
            const auto* kq =
                reinterpret_cast<const signed char*>(kv_base + blk_base + k_data_off);
            const std::size_t v_vec_idx = static_cast<std::size_t>(off) * num_kv_heads + kvh;
            const unsigned char* v_head =
                kv_base + blk_base + kv_k_bytes + v_vec_idx * blocks_per_head * 18u;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
                if (d < head_dim) dot += q_reg[i] * (static_cast<float>(kq[d]) * ks);
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
            }
            const float score = dot * inv_sqrt_d;
            const float new_m = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? __expf(m_w - new_m) : 0.0f;
            const float beta = __expf(score - new_m);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
                if (d < head_dim) {
                    const std::uint32_t b = d >> 5u;
                    const std::uint32_t r = d & 31u;
                    const unsigned char* blk = v_head + b * 18u;
                    const std::uint16_t vh =
                        static_cast<std::uint16_t>(blk[0]) |
                        (static_cast<std::uint16_t>(blk[1]) << 8u);
                    const float vs = __half2float(__ushort_as_half(vh));
                    const unsigned char byte_val = blk[2u + (r & 15u)];
                    const int nib = (r < 16u) ? static_cast<int>(byte_val & 0x0Fu)
                                              : static_cast<int>((byte_val >> 4u) & 0x0Fu);
                    const float v_val = vs * static_cast<float>(nib - 8);
                    o_reg[i] = o_reg[i] * alpha + beta * v_val;
                }
            }
            m_w = new_m;
            l_w = l_w * alpha + beta;
        }
    }
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][256];
    if (lane == 0U) { sh_m[wid] = m_w; sh_l[wid] = l_w; }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
        if (d < head_dim) sh_o[wid][d] = o_reg[i];
    }
    __syncthreads();
    float m_all = -1e38f;
    for (int k = 0; k < 8; ++k) if (sh_l[k] > 0.0f) m_all = fmaxf(m_all, sh_m[k]);
    float l_all = 0.0f;
    float w_k[8];
    for (int k = 0; k < 8; ++k) {
        const float wk = (sh_l[k] > 0.0f) ? __expf(sh_m[k] - m_all) : 0.0f;
        w_k[k] = wk;
        l_all += wk * sh_l[k];
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < 8; ++k) {
            if (sh_l[k] > 0.0f) acc += w_k[k] * sh_o[k][d];
        }
        out_buf[out_base + d] = __float2half_rn(acc * inv_l);
    }
}

__device__ __forceinline__ float q4_rademacher_sign(std::uint32_t i) {
    std::uint64_t z = (static_cast<std::uint64_t>(i) + 1ULL) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31U);
    return (z & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void q4_fwht_pow2_sh(float* x, std::uint32_t n) {
    for (std::uint32_t len = 1U; len < n; len <<= 1U) {
        const std::uint32_t half_total = n >> 1U;
        for (std::uint32_t idx = threadIdx.x; idx < half_total; idx += blockDim.x) {
            const std::uint32_t block = idx / len;
            const std::uint32_t off = idx & (len - 1U);
            const std::uint32_t i0 = block * (len << 1U) + off;
            const std::uint32_t i1 = i0 + len;
            const float u = x[i0];
            const float v = x[i1];
            x[i0] = u + v;
            x[i1] = u - v;
        }
        __syncthreads();
    }
    const float scale = rsqrtf(static_cast<float>(n));
    for (std::uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        x[i] *= scale;
    }
    __syncthreads();
}

__device__ __forceinline__ void q4_fwht_sh(float* x, std::uint32_t head_dim) {
    if (head_dim > 0U && (head_dim & (head_dim - 1U)) == 0U) {
        q4_fwht_pow2_sh(x, head_dim);
    } else {
        for (std::uint32_t off = 0U; off + 32U <= head_dim; off += 32U) {
            q4_fwht_pow2_sh(x + off, 32U);
        }
    }
}

__device__ __forceinline__ void q4_apply_r_sh(float* x, std::uint32_t head_dim) {
    for (std::uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        x[i] *= q4_rademacher_sign(i);
    }
    __syncthreads();
    q4_fwht_sh(x, head_dim);
}

__device__ __forceinline__ void q4_apply_rt_sh(float* x, std::uint32_t head_dim) {
    q4_fwht_sh(x, head_dim);
    for (std::uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        x[i] *= q4_rademacher_sign(i);
    }
    __syncthreads();
}

__device__ __forceinline__ void q4_pack_f32_block(const float* __restrict__ x,
                                                  unsigned char* __restrict__ blk) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        amax = fmaxf(amax, fabsf(x[i]));
    }
    const float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
    const half scale_h = __float2half_rn(scale);
    const float d_eff = __half2float(scale_h);
    const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
    const std::uint16_t bits = __half_as_ushort(scale_h);
    blk[0] = static_cast<unsigned char>(bits & 0xFFu);
    blk[1] = static_cast<unsigned char>((bits >> 8u) & 0xFFu);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        int q0 = __float2int_rn(x[j] * inv_d) + 8;
        int q1 = __float2int_rn(x[j + 16] * inv_d) + 8;
        q0 = max(0, min(15, q0));
        q1 = max(0, min(15, q1));
        blk[2 + j] = static_cast<unsigned char>(q0 | (q1 << 4));
    }
}

__global__ void qk_norm_rope_append_kv_q4_kernel(
    half* __restrict__ q_buf,
    half* __restrict__ k_buf,
    const half* __restrict__ v_buf,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    unsigned char* __restrict__ kv_base,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ token_seq_slots,
    const std::int32_t* __restrict__ block_table,
    const std::uint32_t* __restrict__ arena_kv_off256,
    std::uint32_t kv_k_bytes,
    std::uint32_t kv_v_bytes,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    bool has_q_norm,
    bool has_k_norm,
    float rope_theta,
    float rms_eps,
    const float* __restrict__ inv_freq,
    const std::int32_t* __restrict__ pos_t,
    const std::int32_t* __restrict__ pos_h,
    const std::int32_t* __restrict__ pos_w,
    std::uint32_t mrope_s0,
    std::uint32_t mrope_s1) {
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t total_heads = num_q_heads + num_kv_heads;
    if (h >= total_heads || t >= num_tokens) return;
    const bool is_q = (h < num_q_heads);
    const std::uint32_t local_h = is_q ? h : (h - num_q_heads);
    const std::uint32_t row_heads = is_q ? num_q_heads : num_kv_heads;
    half* vec = (is_q ? q_buf : k_buf) +
                static_cast<std::size_t>(t) * row_heads * head_dim +
                static_cast<std::size_t>(local_h) * head_dim;
    const bool do_norm = is_q ? has_q_norm : has_k_norm;
    const float* nw = is_q ? q_norm_w : k_norm_w;
    if (do_norm) {
        float local_ss = 0.0f;
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const float x = __half2float(vec[d]);
            local_ss += x * x;
        }
        const float total_ss = block_reduce_sum(local_ss);
        const float inv_rms = rsqrtf(total_ss / static_cast<float>(head_dim) + rms_eps);
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            vec[d] = __float2half_rn(__half2float(vec[d]) * inv_rms * nw[d]);
        }
        __syncthreads();
    }
    const std::uint32_t half_dim = head_dim >> 1;
    const bool mrope = pos_t != nullptr && pos_h != nullptr && pos_w != nullptr;
    const float pos_f = static_cast<float>(positions[t]);
    __shared__ float rot_sh[256];
    for (std::uint32_t d = threadIdx.x; d < half_dim; d += blockDim.x) {
        const float freq =
            inv_freq ? inv_freq[d]
                     : 1.0f / powf(rope_theta,
                                   static_cast<float>(2U * d) / static_cast<float>(head_dim));
        float pf = pos_f;
        if (mrope) {
            const int32_t rp = (d < mrope_s0) ? pos_t[t]
                                              : ((d < mrope_s0 + mrope_s1) ? pos_h[t] : pos_w[t]);
            pf = static_cast<float>(rp);
        }
        float s = 0.0f, c = 0.0f;
        sincosf(pf * freq, &s, &c);
        const float x0 = __half2float(vec[d]);
        const float x1 = __half2float(vec[d + half_dim]);
        const float r0 = x0 * c - x1 * s;
        const float r1 = x1 * c + x0 * s;
        vec[d] = __float2half_rn(r0);
        vec[d + half_dim] = __float2half_rn(r1);
        if (!is_q) {
            rot_sh[d] = r0;
            rot_sh[d + half_dim] = r1;
        }
    }
    if (is_q) return;
    __syncthreads();

    const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
    const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::uint32_t lb = pos / block_size;
    const std::uint32_t off = pos % block_size;
    const std::int32_t phys_blk =
        block_table[static_cast<std::size_t>(slot) * max_blocks_per_seq + lb];
    if (phys_blk < 0) return;

    const std::size_t blk_base =
        arena_kv_off256
            ? (static_cast<std::size_t>(arena_kv_off256[phys_blk]) << 8)
            : (static_cast<std::size_t>(phys_blk) * (kv_k_bytes + kv_v_bytes));
    const std::size_t vec_idx = static_cast<std::size_t>(off) * num_kv_heads + local_h;
    const std::uint32_t blocks_per_head = head_dim >> 5u;

    q4_apply_r_sh(rot_sh, head_dim);
    unsigned char* k_dst = kv_base + blk_base + vec_idx * blocks_per_head * 18u;
    for (std::uint32_t b = threadIdx.x; b < blocks_per_head; b += blockDim.x) {
        q4_pack_f32_block(rot_sh + b * 32u, k_dst + b * 18u);
    }
    __syncthreads();

    const half* v_src = v_buf +
                        static_cast<std::size_t>(t) * num_kv_heads * head_dim +
                        static_cast<std::size_t>(local_h) * head_dim;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        rot_sh[d] = __half2float(v_src[d]);
    }
    __syncthreads();
    q4_apply_r_sh(rot_sh, head_dim);
    unsigned char* v_dst = kv_base + blk_base + kv_k_bytes + vec_idx * blocks_per_head * 18u;
    for (std::uint32_t b = threadIdx.x; b < blocks_per_head; b += blockDim.x) {
        q4_pack_f32_block(rot_sh + b * 32u, v_dst + b * 18u);
    }
}

__global__ void paged_attention_q4_kernel(
    const half* __restrict__ q_buf,
    const unsigned char* __restrict__ kv_base,
    const std::int32_t* __restrict__ block_table,
    const std::int32_t* __restrict__ seq_lens,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ token_seq_slots,
    const std::uint32_t* __restrict__ arena_kv_off256,
    std::uint32_t kv_k_bytes,
    std::uint32_t kv_v_bytes,
    half* __restrict__ out_buf,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    float inv_sqrt_d) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (qh >= num_q_heads || t >= num_tokens) return;
    const std::uint32_t gqa = num_q_heads / num_kv_heads;
    const std::uint32_t kvh = qh / gqa;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::int32_t q_pos = positions[t];
    const std::int32_t s_len = seq_lens[seq_slot];
    const std::uint32_t max_attend_pos =
        static_cast<std::uint32_t>((q_pos < s_len) ? q_pos : (s_len - 1));
    if (s_len <= 0) return;
    const std::uint32_t num_blocks = (max_attend_pos + block_size) / block_size;
    const std::size_t out_base =
        (static_cast<std::size_t>(t) * num_q_heads + qh) * head_dim;
    const half* q_ptr = q_buf + out_base;
    const std::uint32_t wid = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::size_t blocks_per_head = static_cast<std::size_t>(head_dim >> 5u);

    __shared__ float q_sh[256];
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_sh[d] = __half2float(q_ptr[d]);
    }
    __syncthreads();
    q4_apply_r_sh(q_sh, head_dim);

    float q_reg[8];
    float o_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
        q_reg[i] = (d < head_dim) ? q_sh[d] : 0.0f;
        o_reg[i] = 0.0f;
    }
    float m_w = -1e38f;
    float l_w = 0.0f;
    for (std::uint32_t lb = wid; lb < num_blocks; lb += 8U) {
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + lb];
        if (phys_blk < 0) continue;
        const std::uint32_t blk_start_pos = lb * block_size;
        const std::size_t blk_base =
            arena_kv_off256
                ? (static_cast<std::size_t>(arena_kv_off256[phys_blk]) << 8)
                : (static_cast<std::size_t>(phys_blk) * (kv_k_bytes + kv_v_bytes));
        for (std::uint32_t off = 0; off < block_size; ++off) {
            const std::uint32_t gpos = blk_start_pos + off;
            if (gpos > max_attend_pos) break;
            const std::size_t vec_idx = static_cast<std::size_t>(off) * num_kv_heads + kvh;
            const unsigned char* k_head =
                kv_base + blk_base + vec_idx * blocks_per_head * 18u;
            const unsigned char* v_head =
                kv_base + blk_base + kv_k_bytes + vec_idx * blocks_per_head * 18u;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
                if (d < head_dim) {
                    const std::uint32_t b = d >> 5u;
                    const std::uint32_t r = d & 31u;
                    const unsigned char* blk = k_head + b * 18u;
                    const std::uint16_t kh =
                        static_cast<std::uint16_t>(blk[0]) |
                        (static_cast<std::uint16_t>(blk[1]) << 8u);
                    const float ks = __half2float(__ushort_as_half(kh));
                    const unsigned char byte_val = blk[2u + (r & 15u)];
                    const int nib = (r < 16u) ? static_cast<int>(byte_val & 0x0Fu)
                                              : static_cast<int>((byte_val >> 4u) & 0x0Fu);
                    dot += q_reg[i] * (ks * static_cast<float>(nib - 8));
                }
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
            }
            const float score = dot * inv_sqrt_d;
            const float new_m = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? __expf(m_w - new_m) : 0.0f;
            const float beta = __expf(score - new_m);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
                if (d < head_dim) {
                    const std::uint32_t b = d >> 5u;
                    const std::uint32_t r = d & 31u;
                    const unsigned char* blk = v_head + b * 18u;
                    const std::uint16_t vh =
                        static_cast<std::uint16_t>(blk[0]) |
                        (static_cast<std::uint16_t>(blk[1]) << 8u);
                    const float vs = __half2float(__ushort_as_half(vh));
                    const unsigned char byte_val = blk[2u + (r & 15u)];
                    const int nib = (r < 16u) ? static_cast<int>(byte_val & 0x0Fu)
                                              : static_cast<int>((byte_val >> 4u) & 0x0Fu);
                    o_reg[i] = o_reg[i] * alpha + beta * (vs * static_cast<float>(nib - 8));
                }
            }
            m_w = new_m;
            l_w = l_w * alpha + beta;
        }
    }
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][256];
    if (lane == 0U) { sh_m[wid] = m_w; sh_l[wid] = l_w; }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
        if (d < head_dim) sh_o[wid][d] = o_reg[i];
    }
    __syncthreads();
    float m_all = -1e38f;
    for (int k = 0; k < 8; ++k) if (sh_l[k] > 0.0f) m_all = fmaxf(m_all, sh_m[k]);
    float l_all = 0.0f;
    float w_k[8];
    for (int k = 0; k < 8; ++k) {
        const float wk = (sh_l[k] > 0.0f) ? __expf(sh_m[k] - m_all) : 0.0f;
        w_k[k] = wk;
        l_all += wk * sh_l[k];
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < 8; ++k) {
            if (sh_l[k] > 0.0f) acc += w_k[k] * sh_o[k][d];
        }
        q_sh[d] = acc * inv_l;
    }
    __syncthreads();
    q4_apply_rt_sh(q_sh, head_dim);
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        out_buf[out_base + d] = __float2half_rn(q_sh[d]);
    }
}

} // namespace

void launch_qk_norm_rope_and_append_kv_q4(
    void* q_f16, void* k_f16, const void* v_f16,
    const float* q_norm_w_f32, const float* k_norm_w_f32, void* kv_base,
    const std::int32_t* positions, const std::int32_t* token_seq_slots,
    const std::int32_t* block_table, std::uint32_t num_tokens, std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq, bool has_q_norm, bool has_k_norm, float rope_theta,
    float rms_eps, cudaStream_t stream, const std::uint32_t* arena_kv_off256,
    std::uint32_t kv_k_bytes, std::uint32_t kv_v_bytes, const float* inv_freq,
    const std::int32_t* positions_t, const std::int32_t* positions_h,
    const std::int32_t* positions_w, std::uint32_t mrope_s0, std::uint32_t mrope_s1) {
    const dim3 grid(num_q_heads + num_kv_heads, num_tokens);
    qk_norm_rope_append_kv_q4_kernel<<<grid, 128, 0, stream>>>(
        static_cast<half*>(q_f16), static_cast<half*>(k_f16), static_cast<const half*>(v_f16),
        q_norm_w_f32, k_norm_w_f32, static_cast<unsigned char*>(kv_base), positions,
        token_seq_slots, block_table, arena_kv_off256, kv_k_bytes, kv_v_bytes, num_tokens,
        num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq, has_q_norm,
        has_k_norm, rope_theta, rms_eps, inv_freq, positions_t, positions_h, positions_w,
        mrope_s0, mrope_s1);
}

__device__ __forceinline__ void q4_load8_f32(const unsigned char* head_ptr,
                                             std::uint32_t d_base,
                                             float out[8]) {
    // d_base is always a multiple of 8; all 8 elements share one 18-byte Q4_0 block.
    const unsigned char* blk = head_ptr + (d_base >> 5u) * 18u;
    const std::uint16_t bits =
        static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8u);
    const float sc = __half2float(__ushort_as_half(bits));
    const std::uint32_t r0 = d_base & 31u;
    const std::uint32_t byte_off = 2u + (r0 & 15u);
    const bool high = (r0 >= 16u);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned char b = __ldg(&blk[byte_off + static_cast<std::uint32_t>(i)]);
        const int nib = high ? static_cast<int>((b >> 4u) & 0x0Fu)
                             : static_cast<int>(b & 0x0Fu);
        out[i] = sc * static_cast<float>(nib - 8);
    }
}

template <std::uint32_t HeadDim, std::uint32_t ThreadsPerTok>
__global__ void paged_attention_k8v4_split_kernel(
    const half* __restrict__ q_buf,
    const unsigned char* __restrict__ kv_base,
    const std::int32_t* __restrict__ block_table,
    const std::int32_t* __restrict__ seq_lens,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ token_seq_slots,
    const std::uint32_t* __restrict__ arena_kv_off256,
    std::uint32_t kv_k_bytes,
    std::uint32_t kv_v_bytes,
    std::uint32_t scale_region_bytes,
    float* __restrict__ partial,
    std::uint32_t num_splits,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    float inv_sqrt_d) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t split = blockIdx.y;
    const std::uint32_t t = blockIdx.z;
    if (qh >= num_q_heads || t >= num_tokens || split >= num_splits) return;
    constexpr std::uint32_t TokensPerWarp = 32U / ThreadsPerTok;
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t sub = lane / ThreadsPerTok;
    const std::uint32_t d_lane = lane & (ThreadsPerTok - 1U);
    const std::uint32_t d_base = d_lane * 8U;
    const std::uint32_t stride = HeadDim + 2U;
    float* dst = partial + ((static_cast<std::size_t>(t) * num_q_heads + qh) * num_splits +
                            split) * stride;
    const std::uint32_t gqa_ratio = num_q_heads / num_kv_heads;
    const std::uint32_t kvh = qh / gqa_ratio;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
    const std::int32_t seq_len = seq_lens[seq_slot];
    const std::size_t out_base = (static_cast<std::size_t>(t) * num_q_heads + qh) * HeadDim;
    if (seq_len <= 0) {
        if (threadIdx.x < HeadDim) dst[2U + threadIdx.x] = 0.0f;
        if (threadIdx.x == 0U) { dst[0] = -1e38f; dst[1] = 0.0f; }
        return;
    }
    const std::uint32_t max_attend_pos = min(static_cast<std::uint32_t>(seq_len - 1), pos);
    const std::uint32_t num_blocks = max_attend_pos / block_size + 1U;
    const std::size_t blocks_per_head = static_cast<std::size_t>(HeadDim >> 5u);
    const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(q_buf + out_base + d_base));
    const half2* qh2 = reinterpret_cast<const half2*>(&q4);
    float2 q_f2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) q_f2[j] = __half22float2(qh2[j]);
    float m_sub = -1e38f;
    float l_sub = 0.0f;
    float o_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o_reg[i] = 0.0f;
    const std::uint32_t num_workers = num_splits * 8U;
    for (std::uint32_t lb = split * 8U + wid; lb < num_blocks; lb += num_workers) {
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + lb];
        if (phys_blk < 0) continue;
        const std::size_t blk_base =
            arena_kv_off256
                ? (static_cast<std::size_t>(arena_kv_off256[phys_blk]) << 8)
                : (static_cast<std::size_t>(phys_blk) * (kv_k_bytes + kv_v_bytes));
        const std::uint32_t blk_start_pos = lb * block_size;
        for (std::uint32_t off_base = 0; off_base < block_size; off_base += TokensPerWarp) {
            const std::uint32_t off = off_base + sub;
            const std::uint32_t gpos = blk_start_pos + off;
            const bool tok_ok = (off < block_size) && (gpos <= max_attend_pos);
            float dot = 0.0f;
            if (tok_ok) {
                const std::size_t scale_idx = static_cast<std::size_t>(kvh) * block_size + off;
                const std::size_t data_off = scale_region_bytes + scale_idx * HeadDim + d_base;
                const half k_scale = __ldg(reinterpret_cast<const half*>(
                    kv_base + blk_base + scale_idx * sizeof(half)));
                float kf[8];
                q8_load8_f32(kv_base + blk_base + data_off, k_scale, kf);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dot += q_f2[j].x * kf[j * 2] + q_f2[j].y * kf[j * 2 + 1];
                }
            }
            for (int offset = static_cast<int>(ThreadsPerTok >> 1); offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset, ThreadsPerTok);
            }
            if (tok_ok) {
                const float score = dot * inv_sqrt_d;
                const float new_m = (l_sub > 0.0f) ? fmaxf(m_sub, score) : score;
                const float alpha = (l_sub > 0.0f) ? __expf(m_sub - new_m) : 0.0f;
                const float beta = __expf(score - new_m);
                const std::size_t v_vec_idx = static_cast<std::size_t>(off) * num_kv_heads + kvh;
                const unsigned char* v_head =
                    kv_base + blk_base + kv_k_bytes + v_vec_idx * blocks_per_head * 18u;
                float vf[8];
                q4_load8_f32(v_head, d_base, vf);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o_reg[j] = o_reg[j] * alpha + beta * vf[j];
                }
                m_sub = new_m;
                l_sub = l_sub * alpha + beta;
            }
        }
    }
    auto merge_sub = [&](int xor_mask) {
        const float m_o = __shfl_xor_sync(0xFFFFFFFFU, m_sub, xor_mask);
        const float l_o = __shfl_xor_sync(0xFFFFFFFFU, l_sub, xor_mask);
        float o_o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o_o[i] = __shfl_xor_sync(0xFFFFFFFFU, o_reg[i], xor_mask);
        if (l_sub > 0.0f || l_o > 0.0f) {
            const float m_new = (l_sub > 0.0f && l_o > 0.0f) ? fmaxf(m_sub, m_o)
                                                             : ((l_sub > 0.0f) ? m_sub : m_o);
            const float a = (l_sub > 0.0f) ? __expf(m_sub - m_new) : 0.0f;
            const float b = (l_o > 0.0f) ? __expf(m_o - m_new) : 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = o_reg[i] * a + o_o[i] * b;
            m_sub = m_new;
            l_sub = l_sub * a + l_o * b;
        }
    };
    if constexpr (ThreadsPerTok <= 16U) merge_sub(16);
    if constexpr (ThreadsPerTok == 8U) merge_sub(8);
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][HeadDim];
    if (lane == 0U) { sh_m[wid] = m_sub; sh_l[wid] = l_sub; }
    if (sub == 0U) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sh_o[wid][d_base + static_cast<std::uint32_t>(i)] = o_reg[i];
    }
    __syncthreads();
    if (threadIdx.x < HeadDim) {
        float m_all = -1e38f;
        for (int k = 0; k < 8; ++k) if (sh_l[k] > 0.0f) m_all = fmaxf(m_all, sh_m[k]);
        float l_all = 0.0f;
        float acc = 0.0f;
        if (m_all > -1e37f) {
            for (int k = 0; k < 8; ++k) {
                if (sh_l[k] > 0.0f) {
                    const float wk = __expf(sh_m[k] - m_all);
                    l_all += wk * sh_l[k];
                    acc += wk * sh_o[k][threadIdx.x];
                }
            }
        }
        dst[0] = m_all;
        dst[1] = l_all;
        dst[2U + threadIdx.x] = acc;
    }
}

template <std::uint32_t HeadDim, std::uint32_t Gqa>
__global__ void paged_attention_k8v4_prefill_kernel(
    const half* __restrict__ q_buf,
    const unsigned char* __restrict__ kv_base,
    const std::int32_t* __restrict__ block_table,
    const std::int32_t* __restrict__ seq_lens,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ token_seq_slots,
    const std::uint32_t* __restrict__ arena_kv_off256,
    std::uint32_t kv_k_bytes,
    std::uint32_t kv_v_bytes,
    std::uint32_t scale_region_bytes,
    half* __restrict__ out_buf,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    float inv_sqrt_d) {
    constexpr std::uint32_t BQ = (32U / Gqa) > 0U ? (32U / Gqa) : 1U;
    constexpr std::uint32_t BK = 16U;
    constexpr std::uint32_t DimsPerLane = HeadDim / 8U;
    constexpr std::uint32_t VecPerLane = DimsPerLane / 8U;
    constexpr std::uint32_t VecsPerToken = HeadDim / 8U;
    const std::uint32_t kvh = blockIdx.x;
    const std::uint32_t q_start = blockIdx.y * BQ;
    if (kvh >= num_kv_heads || q_start >= num_tokens) return;
    const std::uint32_t q_count = min(BQ, num_tokens - q_start);
    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t sub = lane >> 3u;
    const std::uint32_t lane8 = lane & 7u;
    const std::uint32_t pair = warp * 4U + sub;
    const bool pair_valid = pair < BQ * Gqa;
    const std::uint32_t q_local = pair_valid ? (pair / Gqa) : 0U;
    const std::uint32_t qh = pair_valid ? (pair % Gqa) : 0U;
    const bool active = pair_valid && q_local < q_count;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[q_start]);
    const std::int32_t seq_len = seq_lens[seq_slot];
    std::int32_t max_pos = positions[q_start];
    for (std::uint32_t i = 1U; i < q_count; ++i) max_pos = max(max_pos, positions[q_start + i]);
    const std::size_t out_base =
        (static_cast<std::size_t>(q_start + q_local) * num_q_heads + kvh * Gqa + qh) * HeadDim;
    if (seq_len <= 0 || max_pos < 0) {
        if (active) {
            const std::uint32_t d0 = lane8 * DimsPerLane;
#pragma unroll
            for (std::uint32_t i = 0; i < DimsPerLane; ++i) out_buf[out_base + d0 + i] = __float2half(0.0f);
        }
        return;
    }
    const std::int32_t* bt_row =
        block_table + static_cast<std::size_t>(seq_slot) * max_blocks_per_seq;
    const std::size_t blocks_per_head = static_cast<std::size_t>(HeadDim >> 5u);
    __shared__ __align__(16) half sk[BK * HeadDim];
    __shared__ __align__(16) half sv[BK * HeadDim];
    float qreg[DimsPerLane];
    float oreg[DimsPerLane];
    const std::uint32_t d_off = lane8 * DimsPerLane;
    if (active) {
        const half* qptr = q_buf + out_base;
#pragma unroll
        for (std::uint32_t i = 0; i < DimsPerLane; ++i) qreg[i] = __half2float(qptr[d_off + i]);
    } else {
#pragma unroll
        for (std::uint32_t i = 0; i < DimsPerLane; ++i) qreg[i] = 0.0f;
    }
#pragma unroll
    for (std::uint32_t i = 0; i < DimsPerLane; ++i) oreg[i] = 0.0f;
    float mreg = -1e38f;
    float lreg = 0.0f;
    const int32_t qpos = active ? positions[q_start + q_local] : -1;
    const std::uint32_t max_pos_u = static_cast<std::uint32_t>(max_pos);
    const std::uint32_t seq_len_u = static_cast<std::uint32_t>(seq_len);
    for (std::uint32_t kv_base_pos = 0; kv_base_pos <= max_pos_u; kv_base_pos += BK) {
        for (std::uint32_t vi = threadIdx.x; vi < BK * VecsPerToken; vi += blockDim.x) {
            const std::uint32_t ki = vi / VecsPerToken;
            const std::uint32_t vj = vi - ki * VecsPerToken;
            const std::uint32_t d0 = vj * 8U;
            const std::uint32_t kvp = kv_base_pos + ki;
            half kh[8];
            half vh[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) { kh[j] = __float2half(0.0f); vh[j] = __float2half(0.0f); }
            if (kvp <= max_pos_u && kvp < seq_len_u) {
                const std::uint32_t lb = kvp / block_size;
                const std::uint32_t off = kvp % block_size;
                const std::int32_t phys = bt_row[lb];
                if (phys >= 0) {
                    const std::size_t blk_base =
                        arena_kv_off256
                            ? (static_cast<std::size_t>(arena_kv_off256[phys]) << 8)
                            : (static_cast<std::size_t>(phys) * (kv_k_bytes + kv_v_bytes));
                    const std::size_t k_scale_idx = static_cast<std::size_t>(kvh) * block_size + off;
                    const std::size_t k_data_off = scale_region_bytes + k_scale_idx * HeadDim + d0;
                    const half ks = __ldg(reinterpret_cast<const half*>(
                        kv_base + blk_base + k_scale_idx * sizeof(half)));
                    const std::size_t v_vec_idx = static_cast<std::size_t>(off) * num_kv_heads + kvh;
                    const unsigned char* v_head =
                        kv_base + blk_base + kv_k_bytes + v_vec_idx * blocks_per_head * 18u;
                    float kf[8];
                    float vf[8];
                    q8_load8_f32(kv_base + blk_base + k_data_off, ks, kf);
                    q4_load8_f32(v_head, d0, vf);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        kh[j] = __float2half_rn(kf[j]);
                        vh[j] = __float2half_rn(vf[j]);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                reinterpret_cast<half2*>(&sk[ki * HeadDim + d0])[j] =
                    __halves2half2(kh[j * 2], kh[j * 2 + 1]);
                reinterpret_cast<half2*>(&sv[ki * HeadDim + d0])[j] =
                    __halves2half2(vh[j * 2], vh[j * 2 + 1]);
            }
        }
        __syncthreads();
        for (std::uint32_t ki = 0; ki < BK; ++ki) {
            const std::uint32_t kvp = kv_base_pos + ki;
            const bool valid = active && kvp <= static_cast<std::uint32_t>(qpos) && kvp < seq_len_u;
            float kf[DimsPerLane];
            const half* kp = &sk[ki * HeadDim + d_off];
#pragma unroll
            for (std::uint32_t v = 0; v < VecPerLane; ++v) {
                const uint4 raw = *reinterpret_cast<const uint4*>(kp + v * 8U);
                const half2* hp = reinterpret_cast<const half2*>(&raw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(hp[j]);
                    kf[v * 8U + static_cast<std::uint32_t>(j) * 2U] = f.x;
                    kf[v * 8U + static_cast<std::uint32_t>(j) * 2U + 1U] = f.y;
                }
            }
            float dot = 0.0f;
            if (valid) {
#pragma unroll
                for (std::uint32_t i = 0; i < DimsPerLane; ++i) dot += qreg[i] * kf[i];
            }
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 4, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 2, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 1, 8);
            if (valid) {
                float vf[DimsPerLane];
                const half* vp = &sv[ki * HeadDim + d_off];
#pragma unroll
                for (std::uint32_t v = 0; v < VecPerLane; ++v) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(vp + v * 8U);
                    const half2* hp = reinterpret_cast<const half2*>(&raw);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __half22float2(hp[j]);
                        vf[v * 8U + static_cast<std::uint32_t>(j) * 2U] = f.x;
                        vf[v * 8U + static_cast<std::uint32_t>(j) * 2U + 1U] = f.y;
                    }
                }
                const float score = dot * inv_sqrt_d;
                const float new_m = (lreg > 0.0f) ? fmaxf(mreg, score) : score;
                const float alpha = (lreg > 0.0f) ? __expf(mreg - new_m) : 0.0f;
                const float beta = __expf(score - new_m);
#pragma unroll
                for (std::uint32_t i = 0; i < DimsPerLane; ++i) oreg[i] = oreg[i] * alpha + beta * vf[i];
                mreg = new_m;
                lreg = lreg * alpha + beta;
            }
        }
        __syncthreads();
    }
    if (active) {
        const float inv = (lreg > 0.0f) ? (1.0f / lreg) : 0.0f;
#pragma unroll
        for (std::uint32_t i = 0; i < DimsPerLane; ++i) {
            out_buf[out_base + d_off + i] = __float2half_rn(oreg[i] * inv);
        }
    }
}

template <std::uint32_t HeadDim, std::uint32_t ThreadsPerTok>
__global__ void paged_attention_q4_split_kernel(
    const half* __restrict__ q_buf,
    const unsigned char* __restrict__ kv_base,
    const std::int32_t* __restrict__ block_table,
    const std::int32_t* __restrict__ seq_lens,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ token_seq_slots,
    const std::uint32_t* __restrict__ arena_kv_off256,
    std::uint32_t kv_k_bytes,
    std::uint32_t kv_v_bytes,
    float* __restrict__ partial,
    std::uint32_t num_splits,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    float inv_sqrt_d) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t split = blockIdx.y;
    const std::uint32_t t = blockIdx.z;
    if (qh >= num_q_heads || t >= num_tokens || split >= num_splits) return;
    constexpr std::uint32_t TokensPerWarp = 32U / ThreadsPerTok;
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t sub = lane / ThreadsPerTok;
    const std::uint32_t d_lane = lane & (ThreadsPerTok - 1U);
    const std::uint32_t d_base = d_lane * 8U;
    const std::uint32_t stride = HeadDim + 2U;
    float* dst = partial + ((static_cast<std::size_t>(t) * num_q_heads + qh) * num_splits +
                            split) * stride;
    const std::uint32_t gqa_ratio = num_q_heads / num_kv_heads;
    const std::uint32_t kvh = qh / gqa_ratio;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
    const std::int32_t seq_len = seq_lens[seq_slot];
    const std::size_t out_base = (static_cast<std::size_t>(t) * num_q_heads + qh) * HeadDim;
    if (seq_len <= 0) {
        if (threadIdx.x < HeadDim) dst[2U + threadIdx.x] = 0.0f;
        if (threadIdx.x == 0U) { dst[0] = -1e38f; dst[1] = 0.0f; }
        return;
    }
    __shared__ float q_sh[HeadDim];
    for (std::uint32_t d = threadIdx.x; d < HeadDim; d += blockDim.x) {
        q_sh[d] = __half2float(q_buf[out_base + d]);
    }
    __syncthreads();
    q4_apply_r_sh(q_sh, HeadDim);

    const std::uint32_t max_attend_pos = min(static_cast<std::uint32_t>(seq_len - 1), pos);
    const std::uint32_t num_blocks = max_attend_pos / block_size + 1U;
    const std::size_t blocks_per_head = static_cast<std::size_t>(HeadDim >> 5u);
    float q_reg[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = q_sh[d_base + static_cast<std::uint32_t>(j)];
    float m_sub = -1e38f;
    float l_sub = 0.0f;
    float o_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o_reg[i] = 0.0f;
    const std::uint32_t num_workers = num_splits * 8U;
    for (std::uint32_t lb = split * 8U + wid; lb < num_blocks; lb += num_workers) {
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + lb];
        if (phys_blk < 0) continue;
        const std::size_t blk_base =
            arena_kv_off256
                ? (static_cast<std::size_t>(arena_kv_off256[phys_blk]) << 8)
                : (static_cast<std::size_t>(phys_blk) * (kv_k_bytes + kv_v_bytes));
        const std::uint32_t blk_start_pos = lb * block_size;
        for (std::uint32_t off_base = 0; off_base < block_size; off_base += TokensPerWarp) {
            const std::uint32_t off = off_base + sub;
            const std::uint32_t gpos = blk_start_pos + off;
            const bool tok_ok = (off < block_size) && (gpos <= max_attend_pos);
            float dot = 0.0f;
            if (tok_ok) {
                const std::size_t vec_idx = static_cast<std::size_t>(off) * num_kv_heads + kvh;
                const unsigned char* k_head =
                    kv_base + blk_base + vec_idx * blocks_per_head * 18u;
                float kf[8];
                q4_load8_f32(k_head, d_base, kf);
#pragma unroll
                for (int j = 0; j < 8; ++j) dot += q_reg[j] * kf[j];
            }
            for (int offset = static_cast<int>(ThreadsPerTok >> 1); offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset, ThreadsPerTok);
            }
            if (tok_ok) {
                const float score = dot * inv_sqrt_d;
                const float new_m = (l_sub > 0.0f) ? fmaxf(m_sub, score) : score;
                const float alpha = (l_sub > 0.0f) ? __expf(m_sub - new_m) : 0.0f;
                const float beta = __expf(score - new_m);
                const std::size_t vec_idx = static_cast<std::size_t>(off) * num_kv_heads + kvh;
                const unsigned char* v_head =
                    kv_base + blk_base + kv_k_bytes + vec_idx * blocks_per_head * 18u;
                float vf[8];
                q4_load8_f32(v_head, d_base, vf);
#pragma unroll
                for (int j = 0; j < 8; ++j) o_reg[j] = o_reg[j] * alpha + beta * vf[j];
                m_sub = new_m;
                l_sub = l_sub * alpha + beta;
            }
        }
    }
    auto merge_sub = [&](int xor_mask) {
        const float m_o = __shfl_xor_sync(0xFFFFFFFFU, m_sub, xor_mask);
        const float l_o = __shfl_xor_sync(0xFFFFFFFFU, l_sub, xor_mask);
        float o_o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o_o[i] = __shfl_xor_sync(0xFFFFFFFFU, o_reg[i], xor_mask);
        if (l_sub > 0.0f || l_o > 0.0f) {
            const float m_new = (l_sub > 0.0f && l_o > 0.0f) ? fmaxf(m_sub, m_o)
                                                             : ((l_sub > 0.0f) ? m_sub : m_o);
            const float a = (l_sub > 0.0f) ? __expf(m_sub - m_new) : 0.0f;
            const float b = (l_o > 0.0f) ? __expf(m_o - m_new) : 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = o_reg[i] * a + o_o[i] * b;
            m_sub = m_new;
            l_sub = l_sub * a + l_o * b;
        }
    };
    if constexpr (ThreadsPerTok <= 16U) merge_sub(16);
    if constexpr (ThreadsPerTok == 8U) merge_sub(8);
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][HeadDim];
    if (lane == 0U) { sh_m[wid] = m_sub; sh_l[wid] = l_sub; }
    if (sub == 0U) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sh_o[wid][d_base + static_cast<std::uint32_t>(i)] = o_reg[i];
    }
    __syncthreads();
    if (threadIdx.x < HeadDim) {
        float m_all = -1e38f;
        for (int k = 0; k < 8; ++k) if (sh_l[k] > 0.0f) m_all = fmaxf(m_all, sh_m[k]);
        float l_all = 0.0f;
        float acc = 0.0f;
        if (m_all > -1e37f) {
            for (int k = 0; k < 8; ++k) {
                if (sh_l[k] > 0.0f) {
                    const float wk = __expf(sh_m[k] - m_all);
                    l_all += wk * sh_l[k];
                    acc += wk * sh_o[k][threadIdx.x];
                }
            }
        }
        dst[0] = m_all;
        dst[1] = l_all;
        dst[2U + threadIdx.x] = acc;
    }
}

template <std::uint32_t HeadDim>
__global__ void paged_attention_q4_split_reduce_kernel(
    const float* __restrict__ partial,
    half* __restrict__ out_buf,
    std::uint32_t num_splits,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads) {
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t d = threadIdx.x;
    if (qh >= num_q_heads || t >= num_tokens || d >= HeadDim) return;
    const std::uint32_t stride = HeadDim + 2U;
    const float* base = partial + (static_cast<std::size_t>(t) * num_q_heads + qh) * num_splits * stride;
    float m_all = -1e38f;
    for (std::uint32_t s = 0; s < num_splits; ++s) {
        const float ls = base[s * stride + 1U];
        if (ls > 0.0f) m_all = fmaxf(m_all, base[s * stride]);
    }
    float l_all = 0.0f;
    float acc = 0.0f;
    if (m_all > -1e37f) {
        for (std::uint32_t s = 0; s < num_splits; ++s) {
            const float ls = base[s * stride + 1U];
            if (ls > 0.0f) {
                const float ws = __expf(base[s * stride] - m_all);
                l_all += ws * ls;
                acc += ws * base[s * stride + 2U + d];
            }
        }
    }
    __shared__ float o_sh[HeadDim];
    o_sh[d] = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
    __syncthreads();
    q4_apply_rt_sh(o_sh, HeadDim);
    out_buf[(static_cast<std::size_t>(t) * num_q_heads + qh) * HeadDim + d] =
        __float2half_rn(o_sh[d]);
}

template <std::uint32_t HeadDim, std::uint32_t Gqa>
__global__ void paged_attention_q4_prefill_kernel(
    const half* __restrict__ q_buf,
    const unsigned char* __restrict__ kv_base,
    const std::int32_t* __restrict__ block_table,
    const std::int32_t* __restrict__ seq_lens,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ token_seq_slots,
    const std::uint32_t* __restrict__ arena_kv_off256,
    std::uint32_t kv_k_bytes,
    std::uint32_t kv_v_bytes,
    half* __restrict__ out_buf,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    float inv_sqrt_d) {
    constexpr std::uint32_t BQ = (32U / Gqa) > 0U ? (32U / Gqa) : 1U;
    constexpr std::uint32_t BK = 16U;
    constexpr std::uint32_t DimsPerLane = HeadDim / 8U;
    constexpr std::uint32_t VecPerLane = DimsPerLane / 8U;
    constexpr std::uint32_t VecsPerToken = HeadDim / 8U;
    constexpr std::uint32_t TotalPairs = BQ * Gqa;
    const std::uint32_t kvh = blockIdx.x;
    const std::uint32_t q_start = blockIdx.y * BQ;
    if (kvh >= num_kv_heads || q_start >= num_tokens) return;
    const std::uint32_t q_count = min(BQ, num_tokens - q_start);
    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t sub = lane >> 3u;
    const std::uint32_t lane8 = lane & 7u;
    const std::uint32_t pair = warp * 4U + sub;
    const bool pair_valid = pair < TotalPairs;
    const std::uint32_t q_local = pair_valid ? (pair / Gqa) : 0U;
    const std::uint32_t qh = pair_valid ? (pair % Gqa) : 0U;
    const bool active = pair_valid && q_local < q_count;
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[q_start]);
    const std::int32_t seq_len = seq_lens[seq_slot];
    std::int32_t max_pos = positions[q_start];
    for (std::uint32_t i = 1U; i < q_count; ++i) max_pos = max(max_pos, positions[q_start + i]);
    const std::size_t out_base =
        (static_cast<std::size_t>(q_start + q_local) * num_q_heads + kvh * Gqa + qh) * HeadDim;
    if (seq_len <= 0 || max_pos < 0) {
        if (active) {
            const std::uint32_t d0 = lane8 * DimsPerLane;
#pragma unroll
            for (std::uint32_t i = 0; i < DimsPerLane; ++i) out_buf[out_base + d0 + i] = __float2half(0.0f);
        }
        return;
    }
    const std::int32_t* bt_row =
        block_table + static_cast<std::size_t>(seq_slot) * max_blocks_per_seq;
    const std::size_t blocks_per_head = static_cast<std::size_t>(HeadDim >> 5u);
    __shared__ __align__(16) half sk[BK * HeadDim];
    __shared__ __align__(16) half sv[BK * HeadDim];
    __shared__ float rot_sh[HeadDim];

    // Pre-rotate each active Q row once into Hadamard domain (zero inner-loop inverse cost).
    float qreg[DimsPerLane];
    float oreg[DimsPerLane];
    const std::uint32_t d_off = lane8 * DimsPerLane;
    for (std::uint32_t p_i = 0; p_i < TotalPairs; ++p_i) {
        const std::uint32_t ql = p_i / Gqa;
        const std::uint32_t qh_i = p_i % Gqa;
        if (ql >= q_count) continue;
        const std::size_t q_row_base =
            (static_cast<std::size_t>(q_start + ql) * num_q_heads + kvh * Gqa + qh_i) * HeadDim;
        for (std::uint32_t d = threadIdx.x; d < HeadDim; d += blockDim.x) {
            rot_sh[d] = __half2float(q_buf[q_row_base + d]);
        }
        __syncthreads();
        q4_apply_r_sh(rot_sh, HeadDim);
        if (pair == p_i) {
#pragma unroll
            for (std::uint32_t i = 0; i < DimsPerLane; ++i) qreg[i] = rot_sh[d_off + i];
        }
        __syncthreads();
    }
    if (!active) {
#pragma unroll
        for (std::uint32_t i = 0; i < DimsPerLane; ++i) qreg[i] = 0.0f;
    }
#pragma unroll
    for (std::uint32_t i = 0; i < DimsPerLane; ++i) oreg[i] = 0.0f;
    float mreg = -1e38f;
    float lreg = 0.0f;
    const int32_t qpos = active ? positions[q_start + q_local] : -1;
    const std::uint32_t max_pos_u = static_cast<std::uint32_t>(max_pos);
    const std::uint32_t seq_len_u = static_cast<std::uint32_t>(seq_len);
    for (std::uint32_t kv_base_pos = 0; kv_base_pos <= max_pos_u; kv_base_pos += BK) {
        for (std::uint32_t vi = threadIdx.x; vi < BK * VecsPerToken; vi += blockDim.x) {
            const std::uint32_t ki = vi / VecsPerToken;
            const std::uint32_t vj = vi - ki * VecsPerToken;
            const std::uint32_t d0 = vj * 8U;
            const std::uint32_t kvp = kv_base_pos + ki;
            half kh[8];
            half vh[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) { kh[j] = __float2half(0.0f); vh[j] = __float2half(0.0f); }
            if (kvp <= max_pos_u && kvp < seq_len_u) {
                const std::uint32_t lb = kvp / block_size;
                const std::uint32_t off = kvp % block_size;
                const std::int32_t phys = bt_row[lb];
                if (phys >= 0) {
                    const std::size_t blk_base =
                        arena_kv_off256
                            ? (static_cast<std::size_t>(arena_kv_off256[phys]) << 8)
                            : (static_cast<std::size_t>(phys) * (kv_k_bytes + kv_v_bytes));
                    const std::size_t vec_idx = static_cast<std::size_t>(off) * num_kv_heads + kvh;
                    const unsigned char* k_head =
                        kv_base + blk_base + vec_idx * blocks_per_head * 18u;
                    const unsigned char* v_head =
                        kv_base + blk_base + kv_k_bytes + vec_idx * blocks_per_head * 18u;
                    float kf[8];
                    float vf[8];
                    q4_load8_f32(k_head, d0, kf);
                    q4_load8_f32(v_head, d0, vf);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        kh[j] = __float2half_rn(kf[j]);
                        vh[j] = __float2half_rn(vf[j]);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                reinterpret_cast<half2*>(&sk[ki * HeadDim + d0])[j] =
                    __halves2half2(kh[j * 2], kh[j * 2 + 1]);
                reinterpret_cast<half2*>(&sv[ki * HeadDim + d0])[j] =
                    __halves2half2(vh[j * 2], vh[j * 2 + 1]);
            }
        }
        __syncthreads();
        for (std::uint32_t ki = 0; ki < BK; ++ki) {
            const std::uint32_t kvp = kv_base_pos + ki;
            const bool valid = active && kvp <= static_cast<std::uint32_t>(qpos) && kvp < seq_len_u;
            float kf[DimsPerLane];
            const half* kp = &sk[ki * HeadDim + d_off];
#pragma unroll
            for (std::uint32_t v = 0; v < VecPerLane; ++v) {
                const uint4 raw = *reinterpret_cast<const uint4*>(kp + v * 8U);
                const half2* hp = reinterpret_cast<const half2*>(&raw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(hp[j]);
                    kf[v * 8U + static_cast<std::uint32_t>(j) * 2U] = f.x;
                    kf[v * 8U + static_cast<std::uint32_t>(j) * 2U + 1U] = f.y;
                }
            }
            float dot = 0.0f;
            if (valid) {
#pragma unroll
                for (std::uint32_t i = 0; i < DimsPerLane; ++i) dot += qreg[i] * kf[i];
            }
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 4, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 2, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 1, 8);
            if (valid) {
                float vf[DimsPerLane];
                const half* vp = &sv[ki * HeadDim + d_off];
#pragma unroll
                for (std::uint32_t v = 0; v < VecPerLane; ++v) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(vp + v * 8U);
                    const half2* hp = reinterpret_cast<const half2*>(&raw);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __half22float2(hp[j]);
                        vf[v * 8U + static_cast<std::uint32_t>(j) * 2U] = f.x;
                        vf[v * 8U + static_cast<std::uint32_t>(j) * 2U + 1U] = f.y;
                    }
                }
                const float score = dot * inv_sqrt_d;
                const float new_m = (lreg > 0.0f) ? fmaxf(mreg, score) : score;
                const float alpha = (lreg > 0.0f) ? __expf(mreg - new_m) : 0.0f;
                const float beta = __expf(score - new_m);
#pragma unroll
                for (std::uint32_t i = 0; i < DimsPerLane; ++i) oreg[i] = oreg[i] * alpha + beta * vf[i];
                mreg = new_m;
                lreg = lreg * alpha + beta;
            }
        }
        __syncthreads();
    }
    // Single inverse Hadamard transform per output row after accumulating V_rot.
    const float inv = (lreg > 0.0f) ? (1.0f / lreg) : 0.0f;
    for (std::uint32_t p_i = 0; p_i < TotalPairs; ++p_i) {
        const std::uint32_t ql = p_i / Gqa;
        const std::uint32_t qh_i = p_i % Gqa;
        if (ql >= q_count) continue;
        if (pair == p_i) {
#pragma unroll
            for (std::uint32_t i = 0; i < DimsPerLane; ++i) rot_sh[d_off + i] = oreg[i] * inv;
        }
        __syncthreads();
        q4_apply_rt_sh(rot_sh, HeadDim);
        const std::size_t o_row_base =
            (static_cast<std::size_t>(q_start + ql) * num_q_heads + kvh * Gqa + qh_i) * HeadDim;
        for (std::uint32_t d = threadIdx.x; d < HeadDim; d += blockDim.x) {
            out_buf[o_row_base + d] = __float2half_rn(rot_sh[d]);
        }
        __syncthreads();
    }
}

void launch_paged_attention_q4(const void* q_f16,
                               const void* kv_base,
                               const std::int32_t* block_table,
                               const std::int32_t* seq_lens,
                               const std::int32_t* positions,
                               const std::int32_t* token_seq_slots,
                               void* out_f16,
                               std::uint32_t num_tokens,
                               std::uint32_t num_q_heads,
                               std::uint32_t num_kv_heads,
                               std::uint32_t head_dim,
                               std::uint32_t block_size,
                               std::uint32_t max_blocks_per_seq,
                               float inv_sqrt_d,
                               cudaStream_t stream,
                               const std::uint32_t* arena_kv_off256,
                               std::uint32_t kv_k_bytes,
                               std::uint32_t kv_v_bytes,
                               float* split_partial,
                               std::uint32_t split_count,
                               bool single_seq_batch) {
    const auto* kv_u8 = static_cast<const unsigned char*>(kv_base);
    const std::uint32_t gqa = num_kv_heads ? (num_q_heads / num_kv_heads) : 0U;
    if (single_seq_batch && num_tokens > 8U &&
        (head_dim == 64U || head_dim == 128U) && (num_q_heads % num_kv_heads) == 0U &&
        gqa >= 1U && gqa <= 8U) {
        auto launch_gqa = [&](auto dim_tag, auto gqa_tag) {
            constexpr std::uint32_t Dim = decltype(dim_tag)::value;
            constexpr std::uint32_t G = decltype(gqa_tag)::value;
            constexpr std::uint32_t BQ = (32U / G) > 0U ? (32U / G) : 1U;
            const dim3 pgrid(num_kv_heads, (num_tokens + BQ - 1U) / BQ, 1U);
            paged_attention_q4_prefill_kernel<Dim, G><<<pgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, kv_k_bytes, kv_v_bytes,
                static_cast<half*>(out_f16), num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
        };
        auto dispatch_gqa = [&](auto dim_tag) {
            switch (gqa) {
                case 1U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 1U>{}); break;
                case 2U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 2U>{}); break;
                case 3U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 3U>{}); break;
                case 4U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 4U>{}); break;
                case 5U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 5U>{}); break;
                case 6U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 6U>{}); break;
                case 7U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 7U>{}); break;
                case 8U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 8U>{}); break;
                default: break;
            }
        };
        if (head_dim == 64U) dispatch_gqa(std::integral_constant<std::uint32_t, 64U>{});
        else dispatch_gqa(std::integral_constant<std::uint32_t, 128U>{});
        return;
    }
    if (split_partial != nullptr && split_count > 0U && num_tokens <= 16U &&
        ((head_dim == 64U && block_size >= 4U && (block_size & 3U) == 0U) ||
         (head_dim == 128U && block_size >= 2U && (block_size & 1U) == 0U) ||
         (head_dim == 256U && block_size >= 1U))) {
        const dim3 sgrid(num_q_heads, split_count, num_tokens);
        if (head_dim == 64U) {
            paged_attention_q4_split_kernel<64U, 8U><<<sgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, kv_k_bytes, kv_v_bytes,
                split_partial, split_count, num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
            const dim3 rgrid(num_q_heads, num_tokens);
            paged_attention_q4_split_reduce_kernel<64U><<<rgrid, 64, 0, stream>>>(
                split_partial, static_cast<half*>(out_f16), split_count, num_tokens, num_q_heads);
        } else if (head_dim == 128U) {
            paged_attention_q4_split_kernel<128U, 16U><<<sgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, kv_k_bytes, kv_v_bytes,
                split_partial, split_count, num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
            const dim3 rgrid(num_q_heads, num_tokens);
            paged_attention_q4_split_reduce_kernel<128U><<<rgrid, 128, 0, stream>>>(
                split_partial, static_cast<half*>(out_f16), split_count, num_tokens, num_q_heads);
        } else {
            paged_attention_q4_split_kernel<256U, 32U><<<sgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, kv_k_bytes, kv_v_bytes,
                split_partial, split_count, num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
            const dim3 rgrid(num_q_heads, num_tokens);
            paged_attention_q4_split_reduce_kernel<256U><<<rgrid, 256, 0, stream>>>(
                split_partial, static_cast<half*>(out_f16), split_count, num_tokens, num_q_heads);
        }
        return;
    }
    const dim3 grid(num_q_heads, num_tokens);
    paged_attention_q4_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const half*>(q_f16), kv_u8,
        block_table, seq_lens, positions, token_seq_slots, arena_kv_off256, kv_k_bytes,
        kv_v_bytes, static_cast<half*>(out_f16), num_tokens, num_q_heads, num_kv_heads,
        head_dim, block_size, max_blocks_per_seq, inv_sqrt_d);
}

void launch_qk_norm_rope_and_append_kv_k8v4(
    void* q_f16, void* k_f16, const void* v_f16,
    const float* q_norm_w_f32, const float* k_norm_w_f32, void* kv_base,
    const std::int32_t* positions, const std::int32_t* token_seq_slots,
    const std::int32_t* block_table, std::uint32_t num_tokens, std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq, bool has_q_norm, bool has_k_norm, float rope_theta,
    float rms_eps, cudaStream_t stream, const std::uint32_t* arena_kv_off256,
    std::uint32_t kv_k_bytes, std::uint32_t kv_v_bytes, std::uint32_t scale_region_bytes,
    const float* inv_freq, const std::int32_t* positions_t, const std::int32_t* positions_h,
    const std::int32_t* positions_w, std::uint32_t mrope_s0, std::uint32_t mrope_s1) {
    const dim3 grid(num_q_heads + num_kv_heads, num_tokens);
    qk_norm_rope_append_kv_k8v4_kernel<<<grid, 128, 0, stream>>>(
        static_cast<half*>(q_f16), static_cast<half*>(k_f16), static_cast<const half*>(v_f16),
        q_norm_w_f32, k_norm_w_f32, static_cast<unsigned char*>(kv_base), positions,
        token_seq_slots, block_table, arena_kv_off256, kv_k_bytes, kv_v_bytes,
        scale_region_bytes, num_tokens, num_q_heads, num_kv_heads, head_dim, block_size,
        max_blocks_per_seq, has_q_norm, has_k_norm, rope_theta, rms_eps, inv_freq,
        positions_t, positions_h, positions_w, mrope_s0, mrope_s1);
}

void launch_paged_attention_k8v4(const void* q_f16,
                                 const void* kv_base,
                                 const std::int32_t* block_table,
                                 const std::int32_t* seq_lens,
                                 const std::int32_t* positions,
                                 const std::int32_t* token_seq_slots,
                                 void* out_f16,
                                 std::uint32_t num_tokens,
                                 std::uint32_t num_q_heads,
                                 std::uint32_t num_kv_heads,
                                 std::uint32_t head_dim,
                                 std::uint32_t block_size,
                                 std::uint32_t max_blocks_per_seq,
                                 float inv_sqrt_d,
                                 cudaStream_t stream,
                                 const std::uint32_t* arena_kv_off256,
                                 std::uint32_t kv_k_bytes,
                                 std::uint32_t kv_v_bytes,
                                 std::uint32_t scale_region_bytes,
                                 float* split_partial,
                                 std::uint32_t split_count,
                                 bool single_seq_batch) {
    const auto* kv_u8 = static_cast<const unsigned char*>(kv_base);
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(q_f16) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(kv_base) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(out_f16) & 15U) == 0U);
    const std::uint32_t gqa = num_kv_heads ? (num_q_heads / num_kv_heads) : 0U;
    if (single_seq_batch && num_tokens > 8U && aligned16 &&
        (head_dim == 64U || head_dim == 128U) && (num_q_heads % num_kv_heads) == 0U &&
        gqa >= 1U && gqa <= 8U) {
        auto launch_gqa = [&](auto dim_tag, auto gqa_tag) {
            constexpr std::uint32_t Dim = decltype(dim_tag)::value;
            constexpr std::uint32_t G = decltype(gqa_tag)::value;
            constexpr std::uint32_t BQ = (32U / G) > 0U ? (32U / G) : 1U;
            const dim3 pgrid(num_kv_heads, (num_tokens + BQ - 1U) / BQ, 1U);
            paged_attention_k8v4_prefill_kernel<Dim, G><<<pgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, kv_k_bytes, kv_v_bytes, scale_region_bytes,
                static_cast<half*>(out_f16), num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
        };
        auto dispatch_gqa = [&](auto dim_tag) {
            switch (gqa) {
                case 1U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 1U>{}); break;
                case 2U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 2U>{}); break;
                case 3U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 3U>{}); break;
                case 4U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 4U>{}); break;
                case 5U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 5U>{}); break;
                case 6U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 6U>{}); break;
                case 7U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 7U>{}); break;
                case 8U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 8U>{}); break;
                default: break;
            }
        };
        if (head_dim == 64U) dispatch_gqa(std::integral_constant<std::uint32_t, 64U>{});
        else dispatch_gqa(std::integral_constant<std::uint32_t, 128U>{});
        return;
    }
    if (aligned16 && split_partial != nullptr && split_count > 0U && num_tokens <= 16U &&
        ((head_dim == 64U && block_size >= 4U && (block_size & 3U) == 0U) ||
         (head_dim == 128U && block_size >= 2U && (block_size & 1U) == 0U) ||
         (head_dim == 256U && block_size >= 1U))) {
        const dim3 sgrid(num_q_heads, split_count, num_tokens);
        if (head_dim == 64U) {
            paged_attention_k8v4_split_kernel<64U, 8U><<<sgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, kv_k_bytes, kv_v_bytes, scale_region_bytes,
                split_partial, split_count, num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
            const dim3 rgrid(num_q_heads, num_tokens);
            paged_attention_f16_split_reduce_kernel<64U><<<rgrid, 64, 0, stream>>>(
                split_partial, static_cast<half*>(out_f16), split_count, num_tokens, num_q_heads);
        } else if (head_dim == 128U) {
            paged_attention_k8v4_split_kernel<128U, 16U><<<sgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, kv_k_bytes, kv_v_bytes, scale_region_bytes,
                split_partial, split_count, num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
            const dim3 rgrid(num_q_heads, num_tokens);
            paged_attention_f16_split_reduce_kernel<128U><<<rgrid, 128, 0, stream>>>(
                split_partial, static_cast<half*>(out_f16), split_count, num_tokens, num_q_heads);
        } else {
            paged_attention_k8v4_split_kernel<256U, 32U><<<sgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, kv_k_bytes, kv_v_bytes, scale_region_bytes,
                split_partial, split_count, num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
            const dim3 rgrid(num_q_heads, num_tokens);
            paged_attention_f16_split_reduce_kernel<256U><<<rgrid, 256, 0, stream>>>(
                split_partial, static_cast<half*>(out_f16), split_count, num_tokens, num_q_heads);
        }
        return;
    }
    const dim3 grid(num_q_heads, num_tokens);
    paged_attention_k8v4_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const half*>(q_f16), kv_u8,
        block_table, seq_lens, positions, token_seq_slots, arena_kv_off256, kv_k_bytes,
        kv_v_bytes, scale_region_bytes, static_cast<half*>(out_f16), num_tokens, num_q_heads,
        num_kv_heads, head_dim, block_size, max_blocks_per_seq, inv_sqrt_d);
}

void launch_qk_norm_rope_and_append_kv_q8(
    void* q_f16, void* k_f16, const void* v_f16,
    const float* q_norm_w_f32, const float* k_norm_w_f32, void* kv_base,
    const std::int32_t* positions, const std::int32_t* token_seq_slots,
    const std::int32_t* block_table, std::uint32_t num_tokens, std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq, bool has_q_norm, bool has_k_norm, float rope_theta,
    float rms_eps, cudaStream_t stream, const std::uint32_t* arena_kv_off256,
    std::uint32_t kv_half_bytes, std::uint32_t scale_region_bytes, const float* inv_freq,
    const std::int32_t* positions_t, const std::int32_t* positions_h,
    const std::int32_t* positions_w, std::uint32_t mrope_s0, std::uint32_t mrope_s1) {
    const dim3 grid(num_q_heads + num_kv_heads, num_tokens);
    qk_norm_rope_append_kv_q8_kernel<<<grid, 128, 0, stream>>>(
        static_cast<half*>(q_f16), static_cast<half*>(k_f16), static_cast<const half*>(v_f16),
        q_norm_w_f32, k_norm_w_f32, static_cast<unsigned char*>(kv_base), positions,
        token_seq_slots, block_table, arena_kv_off256, kv_half_bytes, scale_region_bytes,
        num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
        has_q_norm, has_k_norm, rope_theta, rms_eps, inv_freq, positions_t, positions_h,
        positions_w, mrope_s0, mrope_s1);
}

void launch_paged_attention_q8(const void* q_f16,
                               const void* kv_base,
                               const std::int32_t* block_table,
                               const std::int32_t* seq_lens,
                               const std::int32_t* positions,
                               const std::int32_t* token_seq_slots,
                               void* out_f16,
                               std::uint32_t num_tokens,
                               std::uint32_t num_q_heads,
                               std::uint32_t num_kv_heads,
                               std::uint32_t head_dim,
                               std::uint32_t block_size,
                               std::uint32_t max_blocks_per_seq,
                               float inv_sqrt_d,
                               cudaStream_t stream,
                               const std::uint32_t* arena_kv_off256,
                               std::uint32_t kv_half_bytes,
                               std::uint32_t scale_region_bytes,
                               float* split_partial,
                               std::uint32_t split_count,
                               bool single_seq_batch) {
    const auto* kv_u8 = static_cast<const unsigned char*>(kv_base);
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(q_f16) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(kv_base) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(out_f16) & 15U) == 0U);
    const std::uint32_t gqa = num_kv_heads ? (num_q_heads / num_kv_heads) : 0U;
    if (single_seq_batch && num_tokens > 8U && aligned16 &&
        (head_dim == 64U || head_dim == 128U) && (num_q_heads % num_kv_heads) == 0U &&
        gqa >= 1U && gqa <= 8U) {
        auto launch_gqa = [&](auto dim_tag, auto gqa_tag) {
            constexpr std::uint32_t Dim = decltype(dim_tag)::value;
            constexpr std::uint32_t G = decltype(gqa_tag)::value;
            constexpr std::uint32_t BQ = (32U / G) > 0U ? (32U / G) : 1U;
            const dim3 pgrid(num_kv_heads, (num_tokens + BQ - 1U) / BQ, 1U);
            paged_attention_q8_prefill_kernel<Dim, G><<<pgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, kv_half_bytes, scale_region_bytes,
                static_cast<half*>(out_f16), num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
        };
        auto dispatch_gqa = [&](auto dim_tag) {
            switch (gqa) {
                case 1U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 1U>{}); break;
                case 2U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 2U>{}); break;
                case 3U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 3U>{}); break;
                case 4U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 4U>{}); break;
                case 5U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 5U>{}); break;
                case 6U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 6U>{}); break;
                case 7U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 7U>{}); break;
                case 8U: launch_gqa(dim_tag, std::integral_constant<std::uint32_t, 8U>{}); break;
                default: break;
            }
        };
        if (head_dim == 64U) dispatch_gqa(std::integral_constant<std::uint32_t, 64U>{});
        else dispatch_gqa(std::integral_constant<std::uint32_t, 128U>{});
        return;
    }
    if (aligned16 && split_partial != nullptr && split_count > 0U && num_tokens <= 16U &&
        ((head_dim == 64U && block_size >= 4U && (block_size & 3U) == 0U) ||
         (head_dim == 128U && block_size >= 2U && (block_size & 1U) == 0U) ||
         (head_dim == 256U && block_size >= 1U))) {
        const dim3 sgrid(num_q_heads, split_count, num_tokens);
        if (head_dim == 64U) {
            paged_attention_q8_split_kernel<64U, 8U><<<sgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, kv_half_bytes, scale_region_bytes,
                split_partial, split_count, num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
            const dim3 rgrid(num_q_heads, num_tokens);
            paged_attention_f16_split_reduce_kernel<64U><<<rgrid, 64, 0, stream>>>(
                split_partial, static_cast<half*>(out_f16), split_count, num_tokens, num_q_heads);
        } else if (head_dim == 128U) {
            paged_attention_q8_split_kernel<128U, 16U><<<sgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, kv_half_bytes, scale_region_bytes,
                split_partial, split_count, num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
            const dim3 rgrid(num_q_heads, num_tokens);
            paged_attention_f16_split_reduce_kernel<128U><<<rgrid, 128, 0, stream>>>(
                split_partial, static_cast<half*>(out_f16), split_count, num_tokens, num_q_heads);
        } else {
            paged_attention_q8_split_kernel<256U, 32U><<<sgrid, 256, 0, stream>>>(
                static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
                token_seq_slots, arena_kv_off256, kv_half_bytes, scale_region_bytes,
                split_partial, split_count, num_tokens, num_q_heads, num_kv_heads, block_size,
                max_blocks_per_seq, inv_sqrt_d);
            const dim3 rgrid(num_q_heads, num_tokens);
            paged_attention_f16_split_reduce_kernel<256U><<<rgrid, 256, 0, stream>>>(
                split_partial, static_cast<half*>(out_f16), split_count, num_tokens, num_q_heads);
        }
        return;
    }
    const dim3 grid(num_q_heads, num_tokens);
    paged_attention_q8_generic_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const half*>(q_f16), kv_u8, block_table, seq_lens, positions,
        token_seq_slots, arena_kv_off256, kv_half_bytes, scale_region_bytes,
        static_cast<half*>(out_f16), num_tokens, num_q_heads, num_kv_heads, head_dim, block_size,
        max_blocks_per_seq, inv_sqrt_d);
}

void launch_swiglu_f16(const void* gate_f16,
                       const void* up_f16,
                       void* out_f16,
                       std::uint32_t count,
                       cudaStream_t stream) {
    if ((count & 1U) == 0U && ((reinterpret_cast<std::uintptr_t>(gate_f16) & 3U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(up_f16) & 3U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(out_f16) & 3U) == 0U)) {
        const std::uint32_t pairs = count >> 1;
        const std::uint32_t blocks = (pairs + 255U) / 256U;
        swiglu_f16_v2_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const half2*>(gate_f16), static_cast<const half2*>(up_f16),
            static_cast<half2*>(out_f16), pairs);
    } else {
        const std::uint32_t blocks = (count + 255U) / 256U;
        swiglu_f16_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const half*>(gate_f16), static_cast<const half*>(up_f16),
            static_cast<half*>(out_f16), count);
    }
}

void launch_add_residual_f16(const void* addend_f16,
                             void* accum_io_f16,
                             std::uint32_t count,
                             cudaStream_t stream) {
    if ((count & 1U) == 0U && ((reinterpret_cast<std::uintptr_t>(addend_f16) & 3U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(accum_io_f16) & 3U) == 0U)) {
        const std::uint32_t pairs = count >> 1;
        const std::uint32_t blocks = (pairs + 255U) / 256U;
        add_residual_f16_v2_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const half2*>(addend_f16), static_cast<half2*>(accum_io_f16), pairs);
    } else {
        const std::uint32_t blocks = (count + 255U) / 256U;
        add_residual_f16_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const half*>(addend_f16), static_cast<half*>(accum_io_f16), count);
    }
}

void launch_gather_rows_f16(const void* src_f16,
                            const std::int32_t* row_indices,
                            void* dst_f16,
                            std::uint32_t num_rows,
                            std::uint32_t row_elems,
                            cudaStream_t stream) {
    dim3 grid((row_elems + 255U) / 256U, num_rows);
    gather_rows_f16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const half*>(src_f16), row_indices, static_cast<half*>(dst_f16), num_rows,
        row_elems);
}

// Fast 2-kernel MoE router for Decode/Prefill:
// 1) Coalesced float4 GEMV saturating all SMs (1 block per expert per token)
// 2) Parallel warp softmax + deterministic top-k selection
__global__ void moe_router_gemv_f32_kernel(const half* __restrict__ hidden,
                                           const float* __restrict__ router_w,
                                           float* __restrict__ logits_out,
                                           std::uint32_t num_tokens,
                                           std::uint32_t hidden_size,
                                           std::uint32_t num_experts) {
    const std::uint32_t e = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (e >= num_experts || t >= num_tokens) return;

    const half* x = hidden + static_cast<std::size_t>(t) * hidden_size;
    const float* rw = router_w + static_cast<std::size_t>(e) * hidden_size;
    float acc = 0.0f;

    const std::uint32_t vec_end = hidden_size & ~3U;
    const float4* rw4 = reinterpret_cast<const float4*>(rw);
    const half2* x2 = reinterpret_cast<const half2*>(x);
    const std::uint32_t n4 = vec_end >> 2U;
    for (std::uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 wv = rw4[i];
        const float2 x01 = __half22float2(x2[i * 2U]);
        const float2 x23 = __half22float2(x2[i * 2U + 1U]);
        acc += x01.x * wv.x + x01.y * wv.y + x23.x * wv.z + x23.y * wv.w;
    }
    for (std::uint32_t c = vec_end + threadIdx.x; c < hidden_size; c += blockDim.x) {
        acc += __half2float(x[c]) * rw[c];
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    __shared__ float smem[4];
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    if (lane == 0U) smem[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0U) {
        logits_out[static_cast<std::size_t>(t) * num_experts + e] =
            smem[0] + smem[1] + smem[2] + smem[3];
    }
}

__global__ void moe_router_softmax_topk_kernel(const float* __restrict__ logits_in,
                                               std::int32_t* __restrict__ topk_ids_out,
                                               float* __restrict__ topk_weights_out,
                                               std::uint32_t num_tokens,
                                               std::uint32_t num_experts,
                                               std::uint32_t top_k,
                                               bool norm_topk_prob) {
    const std::uint32_t t = blockIdx.x;
    if (t >= num_tokens) return;
    __shared__ float probs[256];
    const std::uint32_t tid = threadIdx.x;
    const float v = (tid < num_experts)
                        ? logits_in[static_cast<std::size_t>(t) * num_experts + tid]
                        : -1e38f;

    // Parallel block max reduction
    float mx = v;
    for (int offset = 16; offset > 0; offset >>= 1) {
        mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, offset));
    }
    __shared__ float smax[8];
    __shared__ float ssum[8];
    const std::uint32_t warp = tid >> 5U;
    const std::uint32_t lane = tid & 31U;
    if (lane == 0U) smax[warp] = mx;
    __syncthreads();
    float bmax = smax[0];
    for (int i = 1; i < 8; ++i) bmax = fmaxf(bmax, smax[i]);

    const float ex = (tid < num_experts) ? expf(v - bmax) : 0.0f;
    float s = ex;
    for (int offset = 16; offset > 0; offset >>= 1) {
        s += __shfl_down_sync(0xFFFFFFFFu, s, offset);
    }
    if (lane == 0U) ssum[warp] = s;
    __syncthreads();
    float bsum = 0.0f;
    for (int i = 0; i < 8; ++i) bsum += ssum[i];
    const float inv_s = (bsum > 0.0f) ? (1.0f / bsum) : 1.0f;
    if (tid < num_experts) probs[tid] = ex * inv_s;
    __syncthreads();

    if (tid == 0U) {
        float sel_sum = 0.0f;
        for (std::uint32_t k = 0; k < top_k; ++k) {
            float best_p = -1.0f;
            std::int32_t best_e = 0;
            for (std::uint32_t e = 0; e < num_experts; ++e) {
                if (probs[e] > best_p) {
                    best_p = probs[e];
                    best_e = static_cast<std::int32_t>(e);
                }
            }
            topk_ids_out[static_cast<std::size_t>(t) * top_k + k] = best_e;
            topk_weights_out[static_cast<std::size_t>(t) * top_k + k] = best_p;
            sel_sum += best_p;
            probs[best_e] = -1.0f;
        }
        if (norm_topk_prob && sel_sum > 0.0f) {
            const float inv_sel = 1.0f / sel_sum;
            for (std::uint32_t k = 0; k < top_k; ++k) {
                topk_weights_out[static_cast<std::size_t>(t) * top_k + k] *= inv_sel;
            }
        }
    }
}

void launch_moe_router_topk_f32(const void* hidden_f16,
                                const float* router_w_f32,
                                std::int32_t* topk_ids_out,
                                float* topk_weights_out,
                                std::uint32_t num_tokens,
                                std::uint32_t hidden_size,
                                std::uint32_t num_experts,
                                std::uint32_t top_k,
                                bool norm_topk_prob,
                                cudaStream_t stream,
                                float* router_logits_scratch) {
    if (router_logits_scratch != nullptr && num_experts <= 256U &&
        num_experts >= 16U && (hidden_size & 3U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(router_w_f32) & 15U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(hidden_f16) & 3U) == 0U) {
        const dim3 grid(num_experts, num_tokens, 1U);
        moe_router_gemv_f32_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const half*>(hidden_f16), router_w_f32, router_logits_scratch,
            num_tokens, hidden_size, num_experts);
        moe_router_softmax_topk_kernel<<<num_tokens, 256, 0, stream>>>(
            router_logits_scratch, topk_ids_out, topk_weights_out,
            num_tokens, num_experts, top_k, norm_topk_prob);
        return;
    }
    moe_router_topk_f32_kernel<<<num_tokens, 256, 0, stream>>>(
        static_cast<const half*>(hidden_f16), router_w_f32, topk_ids_out, topk_weights_out,
        num_tokens, hidden_size, num_experts, top_k, norm_topk_prob);
}

void launch_moe_linear_indirect_w4a16(const std::uint32_t* w_u32,
                                      const void* scales_f16,
                                      const std::uint8_t* qzeros_u8,
                                      const float* bias_f32,
                                      const void* x_f16,
                                      const std::int32_t* topk_ids,
                                      void* y_f16,
                                      const CudaMoeQuantLinearParams& p,
                                      cudaStream_t stream) {
    dim3 grid((p.out_features + 7U) / 8U, p.total_slots);
    moe_linear_indirect_w4a16_kernel<<<grid, 256, 0, stream>>>(
        w_u32, static_cast<const half*>(scales_f16), qzeros_u8, bias_f32,
        static_cast<const half*>(x_f16), topk_ids, static_cast<half*>(y_f16), p);
}

void launch_moe_arena_linear_w4a16(const void* arena_base,
                                   const std::uint32_t* slot_base_off256,
                                   std::size_t w_sub_off,
                                   std::size_t sc_sub_off,
                                   std::size_t qz_sub_off,
                                   const void* x_f16,
                                   void* y_f16,
                                   const CudaMoeQuantLinearParams& p,
                                   cudaStream_t stream) {
    if (p.total_slots == 0U || p.out_features == 0U) {
        return;
    }
    dim3 grid((p.out_features + 7U) / 8U, p.total_slots);
    const bool vec_ok =
        ((p.k_packs & 3U) == 0U) && (p.group_size >= 32U) && ((p.group_size & 31U) == 0U) &&
        ((w_sub_off & 15U) == 0U) && ((reinterpret_cast<std::uintptr_t>(x_f16) & 15U) == 0U) &&
        ((p.in_features & 7U) == 0U);
    if (vec_ok) {
        moe_arena_linear_w4a16_v4_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(arena_base), slot_base_off256, w_sub_off, sc_sub_off,
            qz_sub_off, static_cast<const half*>(x_f16), static_cast<half*>(y_f16), p);
    } else {
        moe_arena_linear_w4a16_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(arena_base), slot_base_off256, w_sub_off, sc_sub_off,
            qz_sub_off, static_cast<const half*>(x_f16), static_cast<half*>(y_f16), p);
    }
}

void launch_moe_weighted_reduce_f16(const void* expert_out_f16,
                                    const float* topk_weights,
                                    void* accum_out_f16,
                                    std::uint32_t num_tokens,
                                    std::uint32_t hidden_size,
                                    std::uint32_t top_k,
                                    cudaStream_t stream,
                                    const std::uint32_t* active_slot_off256) {
    dim3 grid((hidden_size + 255U) / 256U, num_tokens);
    moe_weighted_reduce_f16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const half*>(expert_out_f16), topk_weights, active_slot_off256,
        static_cast<half*>(accum_out_f16), num_tokens, hidden_size, top_k);
}

void launch_moe_scatter_weighted_add_f16(const void* expert_out_f16,
                                         const float* slot_weights,
                                         const std::int32_t* dst_tok_indices,
                                         void* accum_io_f16,
                                         std::uint32_t num_rows,
                                         std::uint32_t hidden_size,
                                         cudaStream_t stream) {
    if (num_rows == 0U || hidden_size == 0U) {
        return;
    }
    dim3 grid((hidden_size + 255U) / 256U, num_rows);
    moe_scatter_weighted_add_f16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const half*>(expert_out_f16), slot_weights, dst_tok_indices,
        static_cast<half*>(accum_io_f16), num_rows, hidden_size);
}

void launch_moe_shared_gate_combine_f16(const void* hidden_f16,
                                        const float* gate_w_f32,
                                        const void* shared_out_f16,
                                        void* accum_io_f16,
                                        std::uint32_t num_tokens,
                                        std::uint32_t hidden_size,
                                        bool has_gate,
                                        cudaStream_t stream) {
    moe_shared_gate_combine_f16_kernel<<<num_tokens, 256, 0, stream>>>(
        static_cast<const half*>(hidden_f16), gate_w_f32,
        static_cast<const half*>(shared_out_f16), static_cast<half*>(accum_io_f16), num_tokens,
        hidden_size, has_gate);
}

void launch_lm_head_fp16(const void* lm_head_w_f16,
                         const void* hidden_f16,
                         float* logits_out_f32,
                         std::uint32_t vocab_size,
                         std::uint32_t hidden_size,
                         std::uint32_t num_seqs,
                         cudaStream_t stream) {
    if (num_seqs >= 2U && num_seqs <= 8U && (hidden_size & 1U) == 0U) {
        lm_head_fp16_multirow_kernel<<<(vocab_size + 7U) / 8U, 256, 0, stream>>>(
            static_cast<const half*>(lm_head_w_f16), static_cast<const half*>(hidden_f16),
            logits_out_f32, vocab_size, hidden_size, num_seqs);
        return;
    }
    dim3 grid((vocab_size + 7U) / 8U, num_seqs);
    lm_head_fp16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const half*>(lm_head_w_f16), static_cast<const half*>(hidden_f16),
        logits_out_f32, vocab_size, hidden_size, num_seqs);
}

__global__ void score_mode_b_metadata_f16_kernel(const half* __restrict__ q_rep_f16,
                                                 const std::uint8_t* __restrict__ layer_meta_base,
                                                 float* __restrict__ out_scores,
                                                 std::uint32_t end_lb,
                                                 std::uint32_t num_q_heads,
                                                 std::uint32_t num_kv_heads,
                                                 std::uint32_t head_dim,
                                                 std::size_t meta_stride_bytes) {
    const std::uint32_t lb = blockIdx.x;
    if (lb >= end_lb) {
        return;
    }
    const std::uint8_t* m = layer_meta_base + static_cast<std::size_t>(lb) * meta_stride_bytes;
    const half* off_f16 = reinterpret_cast<const half*>(m);
    const half* step_f16 = off_f16 + num_kv_heads;
    const std::uint8_t* min_q = m + static_cast<std::size_t>(num_kv_heads) * 2ULL * sizeof(half);
    const std::uint8_t* max_q = min_q + static_cast<std::size_t>(num_kv_heads) * head_dim;

    const std::uint32_t warp_id = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t gqa = (num_q_heads >= num_kv_heads && num_kv_heads > 0U)
                                  ? (num_q_heads / num_kv_heads)
                                  : 1U;

    float best_warp = -1e30f;
    for (std::uint32_t qh = warp_id; qh < num_q_heads; qh += 8U) {
        const std::uint32_t kh = qh / gqa;
        const half* q_ptr = q_rep_f16 + static_cast<std::size_t>(qh) * head_dim;
        const std::uint8_t* mn_ptr = min_q + static_cast<std::size_t>(kh) * head_dim;
        const std::uint8_t* mx_ptr = max_q + static_cast<std::size_t>(kh) * head_dim;

        float q_sum = 0.0f;
        float acc = 0.0f;
        for (std::uint32_t d = lane; d < head_dim; d += 32U) {
            const float qv = __half2float(__ldg(q_ptr + d));
            const std::uint8_t bmin = __ldg(mn_ptr + d);
            const std::uint8_t bmax = __ldg(mx_ptr + d);
            q_sum += qv;
            acc += qv * static_cast<float>((qv >= 0.0f) ? bmax : bmin);
        }
        for (int delta = 16; delta > 0; delta >>= 1) {
            q_sum += __shfl_down_sync(0xFFFFFFFFU, q_sum, delta);
            acc += __shfl_down_sync(0xFFFFFFFFU, acc, delta);
        }
        if (lane == 0U) {
            const float off_q = __half2float(__ldg(off_f16 + kh));
            const float step_q = __half2float(__ldg(step_f16 + kh));
            const float s = off_q * q_sum + step_q * acc;
            if (s > best_warp) {
                best_warp = s;
            }
        }
    }

    __shared__ float smem_warp_max[8];
    if (lane == 0U) {
        smem_warp_max[warp_id] = best_warp;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        const std::uint32_t active_w = (num_q_heads < 8U) ? num_q_heads : 8U;
        float best = -1e30f;
        for (std::uint32_t w = 0U; w < active_w; ++w) {
            if (smem_warp_max[w] > best) {
                best = smem_warp_max[w];
            }
        }
        out_scores[lb] = best;
    }
}

void launch_score_mode_b_metadata_f16(const void* q_rep_f16,
                                     const std::uint8_t* layer_meta_base,
                                     float* out_scores_f32,
                                     std::uint32_t end_lb,
                                     std::uint32_t num_q_heads,
                                     std::uint32_t num_kv_heads,
                                     std::uint32_t head_dim,
                                     std::size_t meta_stride_bytes,
                                     cudaStream_t stream) {
    if (end_lb == 0U || num_q_heads == 0U || num_kv_heads == 0U || head_dim == 0U) {
        return;
    }
    score_mode_b_metadata_f16_kernel<<<end_lb, 256, 0, stream>>>(
        static_cast<const half*>(q_rep_f16), layer_meta_base, out_scores_f32, end_lb,
        num_q_heads, num_kv_heads, head_dim, meta_stride_bytes);
}

void launch_sample_unified_f32(float* logits_f32,
                               const CudaSampleDynamicMeta* dyn_meta,
                               const std::int32_t* rep_histories,
                               const std::uint32_t* rep_history_lens,
                               std::uint32_t rep_history_stride,
                               CudaSampleCandidate* partials,
                               std::int32_t* out_tokens,
                               std::uint64_t* rng_states,
                               std::uint32_t num_seqs,
                               std::uint32_t vocab_size,
                               std::uint32_t max_stages,
                               cudaStream_t stream) {
    apply_rep_penalty_unified_kernel<<<num_seqs, 256, 0, stream>>>(
        logits_f32, dyn_meta, rep_histories, rep_history_lens, rep_history_stride);

    const std::uint32_t stages = (vocab_size + 255U) / 256U;
    const std::uint32_t clamped_stages = (stages < 1U) ? 1U : (stages > max_stages ? max_stages : stages);

    dim3 grid_s1(clamped_stages, num_seqs);
    sample_unified_stage1_kernel<<<grid_s1, 256, 0, stream>>>(
        logits_f32, dyn_meta, partials, max_stages);

    dim3 grid_s2(1U, num_seqs);
    sample_unified_stage2_kernel<<<grid_s2, 256, 0, stream>>>(
        partials, dyn_meta, out_tokens, rng_states, max_stages);
}

namespace {
__device__ double spec_uniform(std::uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) / 9007199254740992.0;
}
__global__ void spec_prepare(const float* logits, float* probabilities, float* keys,
                             std::int32_t* ids, std::uint32_t vocab,
                             const std::int32_t* history, std::uint32_t history_len,
                             float penalty) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab) return;
    float value = logits[i];
    // Apply once per history occurrence, matching the core sampler.
    if (penalty != 1.0f) {
        for (std::uint32_t h = 0; h < history_len; ++h) {
            if (history[h] == static_cast<std::int32_t>(i))
                value = value > 0.0f ? value / penalty : value * penalty;
        }
    }
    keys[i] = value;
    ids[i] = static_cast<std::int32_t>(i);
    probabilities[i] = 0.0f;
}
__global__ void spec_greedy_partials(const float* keys, std::uint32_t vocab,
                                     float* values, std::int32_t* ids) {
    __shared__ float best[256];
    __shared__ std::int32_t which[256];
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    best[threadIdx.x] = i < vocab ? keys[i] : -CUDART_INF_F;
    which[threadIdx.x] = i < vocab ? static_cast<std::int32_t>(i) : 0x7fffffff;
    __syncthreads();
    for (unsigned s = 128; s; s >>= 1) {
        if (threadIdx.x < s) {
            const unsigned a = threadIdx.x, b = a + s;
            if (best[b] > best[a] || (best[b] == best[a] && which[b] < which[a])) {
                best[a] = best[b]; which[a] = which[b];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { values[blockIdx.x] = best[0]; ids[blockIdx.x] = which[0]; }
}
__global__ void spec_greedy_finish(float* values, std::int32_t* ids,
                                   std::uint32_t count, float* probabilities) {
    float best = -CUDART_INF_F;
    std::int32_t id = 0x7fffffff;
    for (std::uint32_t i = 0; i < count; ++i) {
        if (values[i] > best || (values[i] == best && ids[i] < id)) {
            best = values[i]; id = ids[i];
        }
    }
    probabilities[id] = 1.0f;
    // Publish the winner for the parallel confidence pass.
    values[0] = best;
    ids[0] = id;
}
__global__ void spec_greedy_conf_partials(const float* keys, std::uint32_t vocab,
                                          const float* best_in, float* sums) {
    __shared__ float sh[256];
    const float top = *best_in;
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    float local = 0.0f;
    if (i < vocab) {
        local = isinf(top) ? static_cast<float>(keys[i] == top) : expf(keys[i] - top);
    }
    sh[threadIdx.x] = local;
    __syncthreads();
    for (unsigned s = 128; s; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) sums[blockIdx.x] = sh[0];
}
__global__ void spec_greedy_conf_finish(const float* sums, std::uint32_t blocks,
                                        const std::int32_t* token_in, CudaSpecResult* result) {
    double total = 0.0;
    for (std::uint32_t i = 0; i < blocks; ++i) total += static_cast<double>(sums[i]);
    result->accepted = 0U;
    result->token = *token_in;
    result->probability = total > 0.0 ? static_cast<float>(1.0 / total) : 0.0f;
}
// Both stages process all verification rows in one dispatch apiece.
__global__ void spec_verify_greedy_partials(const float* logits, std::uint32_t vocab,
                                           std::uint32_t row_stride,
                                           const std::int32_t* history, std::uint32_t history_len,
                                           const std::uint32_t* history_lens, std::uint32_t history_stride,
                                           float penalty, float* values, std::int32_t* ids) {
    __shared__ float best[256];
    __shared__ std::int32_t which[256];
    const unsigned row = blockIdx.y;
    const unsigned length = history_lens ? history_lens[row] : history_len + row;
    const std::int32_t* row_history = history + (history_lens ? static_cast<std::size_t>(row) * history_stride : 0U);
    const unsigned i = blockIdx.x * 256U + threadIdx.x;
    float value = i < vocab ? logits[static_cast<std::size_t>(row) * row_stride + i] : -CUDART_INF_F;
    if (i < vocab && penalty != 1.0f) {
        for (unsigned h = 0; h < length; ++h) {
            if (row_history[h] == static_cast<std::int32_t>(i))
                value = value > 0.0f ? value / penalty : value * penalty;
        }
    }
    best[threadIdx.x] = value;
    which[threadIdx.x] = i < vocab ? static_cast<std::int32_t>(i) : 0x7fffffff;
    __syncthreads();
    for (unsigned step = 128U; step; step >>= 1) {
        if (threadIdx.x < step) {
            const unsigned a = threadIdx.x, b = a + step;
            if (best[b] > best[a] || (best[b] == best[a] && which[b] < which[a])) {
                best[a] = best[b]; which[a] = which[b];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        const std::size_t index = static_cast<std::size_t>(row) * gridDim.x + blockIdx.x;
        values[index] = best[0]; ids[index] = which[0];
    }
}
__global__ void spec_verify_greedy_finish(const float* values, const std::int32_t* ids,
                                         std::uint32_t chunks, std::int32_t* out_ids) {
    __shared__ float best[256];
    __shared__ std::int32_t which[256];
    float value = -CUDART_INF_F;
    std::int32_t id = 0x7fffffff;
    for (unsigned chunk = threadIdx.x; chunk < chunks; chunk += 256U) {
        const std::size_t index = static_cast<std::size_t>(blockIdx.x) * chunks + chunk;
        if (values[index] > value || (values[index] == value && ids[index] < id)) {
            value = values[index]; id = ids[index];
        }
    }
    best[threadIdx.x] = value; which[threadIdx.x] = id;
    __syncthreads();
    for (unsigned step = 128U; step; step >>= 1) {
        if (threadIdx.x < step) {
            const unsigned a = threadIdx.x, b = a + step;
            if (best[b] > best[a] || (best[b] == best[a] && which[b] < which[a])) {
                best[a] = best[b]; which[a] = which[b];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) out_ids[blockIdx.x] = which[0];
}

__global__ void spec_normalize(const float* keys, const std::int32_t* ids,
                               float* probabilities, std::uint32_t vocab,
                               std::uint32_t top_k, float top_p, float inv_temp) {
    const std::uint32_t k = top_k == 0 || top_k > vocab ? vocab : top_k;
    double sum = 0.0;
    for (std::uint32_t i = 0; i < k; ++i)
        sum += exp(static_cast<double>(keys[i] - keys[0]) * inv_temp);
    const double threshold = fmin(1.0, fmax(1e-6, static_cast<double>(top_p)));
    double kept = 0.0;
    std::uint32_t cutoff = 0;
    for (; cutoff < k; ++cutoff) {
        kept += exp(static_cast<double>(keys[cutoff] - keys[0]) * inv_temp);
        // Same minimum-two convention as sample_next_token's top-p filter.
        if (kept / sum >= threshold && cutoff > 0) { ++cutoff; break; }
    }
    for (std::uint32_t i = 0; i < cutoff; ++i)
        probabilities[ids[i]] = static_cast<float>(
            exp(static_cast<double>(keys[i] - keys[0]) * inv_temp) / kept);
}
__device__ std::int32_t spec_draw(const float* p, const float* q,
                                 std::uint32_t vocab, bool greedy, std::uint64_t& rng) {
    if (greedy) {
        std::int32_t best = 0;
        for (std::uint32_t i = 1; i < vocab; ++i) if (p[i] > p[best]) best = i;
        return best;
    }
    double total = 0.0;
    for (std::uint32_t i = 0; i < vocab; ++i)
        total += q ? fmaxf(p[i] - q[i], 0.0f) : p[i];
    // A zero residual can only arise through rounding; fall back to p.
    if (!(total > 0.0)) { q = nullptr; for (std::uint32_t i = 0; i < vocab; ++i) total += p[i]; }
    const double u = spec_uniform(rng) * total;
    double cumulative = 0.0;
    std::int32_t last = 0;
    for (std::uint32_t i = 0; i < vocab; ++i) {
        const float mass = q ? fmaxf(p[i] - q[i], 0.0f) : p[i];
        if (mass <= 0.0f) continue;
        last = static_cast<std::int32_t>(i);
        cumulative += mass;
        if (u < cumulative) return last;
    }
    return last;
}
__global__ void spec_sample(const float* p, const float* scores, std::uint32_t vocab, bool greedy,
                            std::uint64_t rng, CudaSpecResult* result) {
    const std::int32_t token = spec_draw(p, nullptr, vocab, greedy, rng);
    float confidence = p[token];
    if (greedy) {
        double sum = 0.0;
        for (std::uint32_t i = 0; i < vocab; ++i)
            sum += exp(static_cast<double>(scores[i] - scores[token]));
        confidence = static_cast<float>(1.0 / sum);
    }
    *result = {rng, 0U, token, confidence};
}
__global__ void spec_verify(const float* target, const float* const* drafts,
                            const std::int32_t* ids, std::uint32_t count,
                            std::uint32_t vocab, std::uint32_t row_stride, bool greedy, std::uint64_t rng,
                            CudaSpecResult* result) {
    for (std::uint32_t i = 0; i < count; ++i) {
        const float* p = target + static_cast<std::size_t>(i) * row_stride;
        const float* q = drafts[i];
        const std::int32_t id = ids[i];
        bool accept;
        if (greedy) accept = p[id] == 1.0f;
        else {
            const double ratio = q[id] > 0.0f ? fmin(1.0, static_cast<double>(p[id]) / q[id]) : 0.0;
            accept = spec_uniform(rng) < ratio;
        }
        if (!accept) {
            const std::int32_t token = spec_draw(p, q, vocab, greedy, rng);
            *result = {rng, i, token, p[token]};
            return;
        }
    }
    const float* bonus = target + static_cast<std::size_t>(count) * row_stride;
    const std::int32_t token = spec_draw(bonus, nullptr, vocab, greedy, rng);
    *result = {rng, count, token, bonus[token]};
}
} // namespace

std::size_t speculative_sort_scratch_bytes(std::uint32_t vocab) {
    std::size_t bytes = 0;
    cub::DeviceRadixSort::SortPairsDescending(nullptr, bytes,
        static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
        static_cast<const std::int32_t*>(nullptr), static_cast<std::int32_t*>(nullptr), vocab);
    return bytes;
}
void launch_spec_distribution(const float* logits, float* probabilities,
                              std::uint32_t vocab, const std::int32_t* history,
                              std::uint32_t history_len, float temperature,
                              std::uint32_t top_k, float top_p, float repetition_penalty,
                              const CudaSpecWorkspace& w, cudaStream_t stream) {
    const unsigned blocks = (vocab + 255U) / 256U;
    spec_prepare<<<blocks, 256, 0, stream>>>(logits, probabilities, w.keys_in,
        w.ids_in, vocab, history, history_len, repetition_penalty);
    if (temperature <= 0.0f) {
        spec_greedy_partials<<<blocks, 256, 0, stream>>>(w.keys_in, vocab, w.keys_out, w.ids_out);
        spec_greedy_finish<<<1, 1, 0, stream>>>(w.keys_out, w.ids_out, blocks, probabilities);
    } else {
        std::size_t bytes = w.sort_bytes;
        cub::DeviceRadixSort::SortPairsDescending(w.sort_temp, bytes, w.keys_in, w.keys_out,
            w.ids_in, w.ids_out, vocab, 0, 8 * sizeof(float), stream);
        spec_normalize<<<1, 1, 0, stream>>>(w.keys_out, w.ids_out, probabilities,
            vocab, top_k, top_p, 1.0f / temperature);
    }
}
void launch_spec_greedy_distribution(const float* logits, float* probabilities,
                                     std::uint32_t vocab, const std::int32_t* history,
                                     std::uint32_t history_len, float repetition_penalty,
                                     const CudaSpecWorkspace& w, CudaSpecResult* result,
                                     cudaStream_t stream) {
    const unsigned blocks = (vocab + 255U) / 256U;
    spec_prepare<<<blocks, 256, 0, stream>>>(logits, probabilities, w.keys_in, w.ids_in, vocab,
                                             history, history_len, repetition_penalty);
    spec_greedy_partials<<<blocks, 256, 0, stream>>>(w.keys_in, vocab, w.keys_out, w.ids_out);
    spec_greedy_finish<<<1, 1, 0, stream>>>(w.keys_out, w.ids_out, blocks, probabilities);
    spec_greedy_conf_partials<<<blocks, 256, 0, stream>>>(w.keys_in, vocab, w.keys_out,
                                                          w.conf_sums);
    spec_greedy_conf_finish<<<1, 1, 0, stream>>>(w.conf_sums, blocks, w.ids_out, result);
}
void launch_spec_sample(const float* p, const float* scores, std::uint32_t vocab, bool greedy,
                        std::uint64_t rng, CudaSpecResult* result, cudaStream_t stream) {
    spec_sample<<<1, 1, 0, stream>>>(p, scores, vocab, greedy, rng, result);
}
void launch_sample_greedy(const float* logits, std::uint32_t rows,
                           std::uint32_t vocab, std::uint32_t row_stride,
                           const std::int32_t* history, const std::uint32_t* history_lens,
                           std::uint32_t history_stride, float repetition_penalty,
                           const CudaSpecWorkspace& w, std::int32_t* out_ids, cudaStream_t stream) {
    const unsigned chunks = (vocab + 255U) / 256U;
    spec_verify_greedy_partials<<<dim3(chunks, rows), 256, 0, stream>>>(logits,
        vocab, row_stride, history, 0U, history_lens, history_stride,
        repetition_penalty, w.keys_out, w.ids_out);
    spec_verify_greedy_finish<<<rows, 256, 0, stream>>>(w.keys_out, w.ids_out, chunks, out_ids);
}
void launch_spec_verify_greedy(const float* logits, std::uint32_t rows,
                               std::uint32_t vocab, std::uint32_t row_stride,
                               const std::int32_t* history, std::uint32_t history_len,
                               float repetition_penalty, const CudaSpecWorkspace& w,
                               std::int32_t* out_ids, cudaStream_t stream) {
    const unsigned chunks = (vocab + 255U) / 256U;
    spec_verify_greedy_partials<<<dim3(chunks, rows), 256, 0, stream>>>(logits,
        vocab, row_stride, history, history_len, nullptr, 0U, repetition_penalty, w.keys_out, w.ids_out);
    spec_verify_greedy_finish<<<rows, 256, 0, stream>>>(w.keys_out, w.ids_out, chunks, out_ids);
}
void launch_spec_verify(const float* target, const float* const* drafts,
                        const std::int32_t* ids, std::uint32_t count, std::uint32_t vocab,
                        std::uint32_t row_stride, bool greedy, std::uint64_t rng, CudaSpecResult* result, cudaStream_t stream) {
    spec_verify<<<1, 1, 0, stream>>>(target, drafts, ids, count, vocab, row_stride, greedy, rng, result);
}


namespace {
// Symmetric per-token INT8 with an FP16 scale, matching core/activation_codec:
// scale = fp16(max_abs / 127), q = clamp(rint_rne(v / scale), -127, 127).
__global__ void quantize_int8_per_token_kernel(const __half* src, unsigned char* wire,
                                               unsigned hidden) {
    const unsigned row = blockIdx.x;
    const __half* in = src + static_cast<size_t>(row) * hidden;
    __shared__ float s_max[256];
    float m = 0.0f;
    for (unsigned c = threadIdx.x; c < hidden; c += blockDim.x) {
        m = fmaxf(m, fabsf(__half2float(in[c])));
    }
    s_max[threadIdx.x] = m;
    __syncthreads();
    for (unsigned stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    __shared__ __half s_scale;
    if (threadIdx.x == 0) {
        const __half scale = __float2half_rn(s_max[0] / 127.0f);
        s_scale = scale;
        const unsigned short bits = __half_as_ushort(scale);
        unsigned char* out = wire + static_cast<size_t>(row) * (hidden + 2U);
        // Single 16-bit little-endian store: per-byte stores into the same word
        // were observed to leave the low byte uncoalesced on sm_86.
        *reinterpret_cast<unsigned short*>(out) = bits;
    }
    __syncthreads();
    signed char* q = reinterpret_cast<signed char*>(
        wire + static_cast<size_t>(row) * (hidden + 2U) + 2U);
    const float scale_f = __half2float(s_scale);
    if (!(scale_f > 0.0f)) {
        for (unsigned c = threadIdx.x; c < hidden; c += blockDim.x) q[c] = 0;
        return;
    }
    const float inv = 1.0f / scale_f;
    for (unsigned c = threadIdx.x; c < hidden; c += blockDim.x) {
        int v = __float2int_rn(__half2float(in[c]) * inv);
        v = max(-127, min(127, v));
        q[c] = static_cast<signed char>(v);
    }
}

__global__ void dequantize_int8_per_token_kernel(const unsigned char* wire, __half* dst_hidden,
                                                 __half* dst_residual, unsigned hidden) {
    const unsigned row = blockIdx.x;
    const unsigned char* in = wire + static_cast<size_t>(row) * (hidden + 2U);
    const unsigned short bits = static_cast<unsigned short>(in[0] | (in[1] << 8));
    const __half scale = __ushort_as_half(bits);
    const signed char* q = reinterpret_cast<const signed char*>(in + 2U);
    const size_t off = static_cast<size_t>(row) * hidden;
    const float scale_f = __half2float(scale);
    for (unsigned c = threadIdx.x; c < hidden; c += blockDim.x) {
        const __half v = __float2half_rn(static_cast<float>(q[c]) * scale_f);
        dst_hidden[off + c] = v;
        dst_residual[off + c] = v;
    }
}
}  // namespace

void launch_quantize_int8_per_token(const void* src_f16, void* dst_wire,
                                    std::uint32_t num_tokens, std::uint32_t hidden_size,
                                    cudaStream_t stream) {
    if (num_tokens == 0U || hidden_size == 0U) return;
    quantize_int8_per_token_kernel<<<num_tokens, 256, 0, stream>>>(
        static_cast<const __half*>(src_f16), static_cast<unsigned char*>(dst_wire), hidden_size);
}

void launch_dequantize_int8_per_token(const void* src_wire, void* dst_hidden,
                                      void* dst_residual, std::uint32_t num_tokens,
                                      std::uint32_t hidden_size, cudaStream_t stream) {
    if (num_tokens == 0U || hidden_size == 0U) return;
    dequantize_int8_per_token_kernel<<<num_tokens, 256, 0, stream>>>(
        static_cast<const unsigned char*>(src_wire), static_cast<__half*>(dst_hidden),
        static_cast<__half*>(dst_residual), hidden_size);
}

} // namespace udf::backends::cuda_kernels
