#include "cuda_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
#  include <mma.h>
#endif

#include <cstdint>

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
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFU, val, offset));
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
                                              std::uint32_t num_tokens,
                                              std::uint32_t num_q_heads,
                                              std::uint32_t num_kv_heads,
                                              std::uint32_t head_dim,
                                              std::uint32_t block_size,
                                              std::uint32_t max_blocks_per_seq,
                                              bool has_q_norm,
                                              bool has_k_norm,
                                              float rope_theta,
                                              float rms_eps) {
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
        const float freq = 1.0f / powf(rope_theta, static_cast<float>(2U * d) / head_dim);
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
            const std::size_t kv_dst =
                ((static_cast<std::size_t>(phys_blk) * num_kv_heads + local_h) * block_size + off) *
                head_dim;
            const half* v_src = v_buf +
                                static_cast<std::size_t>(t) * num_kv_heads * head_dim +
                                static_cast<std::size_t>(local_h) * head_dim;
            for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
                kv_k[kv_dst + d] = vec[d];
                kv_v[kv_dst + d] = v_src[d];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Split-KV FlashDecoding Paged Attention (8 warps / head)
// -----------------------------------------------------------------------------
__global__ void paged_attention_f16_kernel(const half* __restrict__ q_buf,
                                           const half* __restrict__ kv_k,
                                           const half* __restrict__ kv_v,
                                           const std::int32_t* __restrict__ block_table,
                                           const std::int32_t* __restrict__ seq_lens,
                                           const std::int32_t* __restrict__ positions,
                                           const std::int32_t* __restrict__ token_seq_slots,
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
        if (phys_blk < 0) {
            continue;
        }
        const std::uint32_t blk_start_pos = lb * block_size;
        const std::size_t blk_base =
            (static_cast<std::size_t>(phys_blk) * num_kv_heads + kvh) * block_size * head_dim;

        for (std::uint32_t off = 0; off < block_size; ++off) {
            const std::uint32_t gpos = blk_start_pos + off;
            if (gpos > max_attend_pos) {
                break;
            }
            const std::size_t kv_off = blk_base + static_cast<std::size_t>(off) * head_dim;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
                if (d < head_dim) {
                    dot += q_reg[i] * __half2float(kv_k[kv_off + d]);
                }
            }
            // All lanes in the warp need the reduced score.
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
            }
            const float score = dot * inv_sqrt_d;
            const float new_m = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? expf(m_w - new_m) : 0.0f;
            const float beta = expf(score - new_m);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t d = lane + static_cast<std::uint32_t>(i) * 32U;
                if (d < head_dim) {
                    o_reg[i] = o_reg[i] * alpha + beta * __half2float(kv_v[kv_off + d]);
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
        const float wk = (sh_l[k] > 0.0f) ? (expf(sh_m[k] - m_all)) : 0.0f;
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

__global__ void add_residual_f16_kernel(const half* __restrict__ addend,
                                        half* __restrict__ accum_io,
                                        std::uint32_t count) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    accum_io[i] = __float2half_rn(__half2float(accum_io[i]) + __half2float(addend[i]));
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

__global__ void moe_weighted_reduce_f16_kernel(const half* __restrict__ expert_out,
                                               const float* __restrict__ topk_weights,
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
        acc += topk_weights[slot] *
               __half2float(expert_out[static_cast<std::size_t>(slot) * hidden_size + c]);
    }
    accum_out[static_cast<std::size_t>(t) * hidden_size + c] = __float2half_rn(acc);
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
        const std::uint32_t blocks = (p.out_features + 7U) / 8U;
        linear_w4a16_decode_kernel<false><<<blocks, 256, 0, stream>>>(
            w_u32, static_cast<const half*>(scales_f16), qzeros_u8, bias_f32,
            static_cast<const half*>(x_f16), static_cast<half*>(y_f16), nullptr, nullptr, mp);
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
        const std::uint32_t blocks = (p.total_out_features + 7U) / 8U;
        linear_w4a16_decode_kernel<true><<<blocks, 256, 0, stream>>>(
            w_u32, static_cast<const half*>(scales_f16), qzeros_u8, bias_f32,
            static_cast<const half*>(x_f16), static_cast<half*>(y0_f16),
            static_cast<half*>(y1_f16), static_cast<half*>(y2_f16), p);
    } else {
        dim3 block(256);
        dim3 grid((p.total_out_features + 63U) / 64U, (p.batch_rows + 63U) / 64U);
        linear_w4a16_prefill_kernel<true><<<grid, block, 0, stream>>>(
            w_u32, static_cast<const half*>(scales_f16), qzeros_u8, bias_f32,
            static_cast<const half*>(x_f16), static_cast<half*>(y0_f16),
            static_cast<half*>(y1_f16), static_cast<half*>(y2_f16), p);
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
                                           cudaStream_t stream) {
    dim3 grid(num_q_heads + num_kv_heads, num_tokens);
    qk_norm_rope_append_kv_kernel<<<grid, 128, 0, stream>>>(
        static_cast<half*>(q_f16), static_cast<half*>(k_f16), static_cast<const half*>(v_f16),
        q_norm_w_f32, k_norm_w_f32, static_cast<half*>(kv_k_f16), static_cast<half*>(kv_v_f16),
        positions, token_seq_slots, block_table, num_tokens, num_q_heads, num_kv_heads, head_dim,
        block_size, max_blocks_per_seq, has_q_norm, has_k_norm, rope_theta, rms_eps);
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
                                cudaStream_t stream) {
    dim3 grid(num_q_heads, num_tokens);
    paged_attention_f16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const half*>(q_f16), static_cast<const half*>(kv_k_f16),
        static_cast<const half*>(kv_v_f16), block_table, seq_lens, positions, token_seq_slots,
        static_cast<half*>(out_f16), num_tokens, num_q_heads, num_kv_heads, head_dim, block_size,
        max_blocks_per_seq, inv_sqrt_d);
}

void launch_swiglu_f16(const void* gate_f16,
                       const void* up_f16,
                       void* out_f16,
                       std::uint32_t count,
                       cudaStream_t stream) {
    const std::uint32_t blocks = (count + 255U) / 256U;
    swiglu_f16_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const half*>(gate_f16), static_cast<const half*>(up_f16),
        static_cast<half*>(out_f16), count);
}

void launch_add_residual_f16(const void* addend_f16,
                             void* accum_io_f16,
                             std::uint32_t count,
                             cudaStream_t stream) {
    const std::uint32_t blocks = (count + 255U) / 256U;
    add_residual_f16_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const half*>(addend_f16), static_cast<half*>(accum_io_f16), count);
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

void launch_moe_router_topk_f32(const void* hidden_f16,
                                const float* router_w_f32,
                                std::int32_t* topk_ids_out,
                                float* topk_weights_out,
                                std::uint32_t num_tokens,
                                std::uint32_t hidden_size,
                                std::uint32_t num_experts,
                                std::uint32_t top_k,
                                bool norm_topk_prob,
                                cudaStream_t stream) {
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

void launch_moe_weighted_reduce_f16(const void* expert_out_f16,
                                    const float* topk_weights,
                                    void* accum_out_f16,
                                    std::uint32_t num_tokens,
                                    std::uint32_t hidden_size,
                                    std::uint32_t top_k,
                                    cudaStream_t stream) {
    dim3 grid((hidden_size + 255U) / 256U, num_tokens);
    moe_weighted_reduce_f16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const half*>(expert_out_f16), topk_weights,
        static_cast<half*>(accum_out_f16), num_tokens, hidden_size, top_k);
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
    dim3 grid((vocab_size + 7U) / 8U, num_seqs);
    lm_head_fp16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const half*>(lm_head_w_f16), static_cast<const half*>(hidden_f16),
        logits_out_f32, vocab_size, hidden_size, num_seqs);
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

} // namespace udf::backends::cuda_kernels
