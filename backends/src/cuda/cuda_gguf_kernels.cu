#include "cuda_gguf_kernels.cuh"

#include <cuda_fp16.h>

namespace udf::backends::cuda_kernels {

namespace {

__device__ __forceinline__ float gguf_half_at(const unsigned char* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(p)));
}
__device__ __forceinline__ float gguf_f32_at(const unsigned char* p) {
    return *reinterpret_cast<const float*>(p);
}
__device__ __forceinline__ float gguf_bf16_at(const unsigned char* p) {
    const unsigned int bits = static_cast<unsigned int>(
                                  *reinterpret_cast<const unsigned short*>(p))
                              << 16u;
    return __uint_as_float(bits);
}
__device__ __forceinline__ void gguf_q4k_scale_min(int j, const unsigned char* q,
                                                   unsigned char& d, unsigned char& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ float gguf_block_dot(unsigned int type, const unsigned char* b,
                                const __half* x) {
    if (type == 0u) return gguf_f32_at(b) * __half2float(x[0]);
    if (type == 1u) return gguf_half_at(b) * __half2float(x[0]);
    if (type == 30u) return gguf_bf16_at(b) * __half2float(x[0]);
    if (type == 2u) {
        const float d = gguf_half_at(b);
        const unsigned char* qs = b + 2;
        float acc = 0.0f;
        for (unsigned int j = 0; j < 16u; ++j) {
            acc += static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) *
                   __half2float(x[j]);
            acc += static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) *
                   __half2float(x[j + 16u]);
        }
        return d * acc;
    }
    if (type == 6u) {
        const float d = gguf_half_at(b);
        const unsigned char* qh = b + 2;
        const unsigned char* qs = b + 6;
        const unsigned int qhb = static_cast<unsigned int>(qh[0]) |
                                 (static_cast<unsigned int>(qh[1]) << 8u) |
                                 (static_cast<unsigned int>(qh[2]) << 16u) |
                                 (static_cast<unsigned int>(qh[3]) << 24u);
        float acc = 0.0f;
        for (unsigned int j = 0; j < 16u; ++j) {
            const int lo = static_cast<int>((qs[j] & 0x0Fu) | (((qhb >> j) & 1u) << 4)) - 16;
            const int hi = static_cast<int>((qs[j] >> 4) |
                                            (((qhb >> (j + 16u)) & 1u) << 4)) - 16;
            acc += static_cast<float>(lo) * __half2float(x[j]);
            acc += static_cast<float>(hi) * __half2float(x[j + 16u]);
        }
        return d * acc;
    }
    if (type == 8u) {
        const float d = gguf_half_at(b);
        const unsigned char* qs = b + 2;
        float acc = 0.0f;
        for (unsigned int j = 0; j < 32u; ++j) {
            acc += static_cast<float>(static_cast<signed char>(qs[j])) * __half2float(x[j]);
        }
        return d * acc;
    }
    if (type == 12u) {
        const float d = gguf_half_at(b);
        const float dmin = gguf_half_at(b + 2);
        const unsigned char* sc = b + 4;
        const unsigned char* qs = b + 16;
        float acc = 0.0f;
        unsigned int is = 0;
        for (unsigned int g = 0; g < 4u; ++g) {
            unsigned char s0, m0, s1, m1;
            gguf_q4k_scale_min(static_cast<int>(is), sc, s0, m0);
            gguf_q4k_scale_min(static_cast<int>(is + 1u), sc, s1, m1);
            const float d1 = d * static_cast<float>(s0);
            const float m_1 = dmin * static_cast<float>(m0);
            const float d2 = d * static_cast<float>(s1);
            const float m_2 = dmin * static_cast<float>(m1);
            for (unsigned int l = 0; l < 32u; ++l) {
                acc += (d1 * static_cast<float>(qs[l] & 0x0Fu) - m_1) *
                       __half2float(x[g * 64u + l]);
                acc += (d2 * static_cast<float>(qs[l] >> 4) - m_2) *
                       __half2float(x[g * 64u + 32u + l]);
            }
            qs += 32;
            is += 2;
        }
        return acc;
    }
    if (type == 14u) {
        const float d = gguf_half_at(b + 208);
        const unsigned char* ql = b;
        const unsigned char* qh = b + 128;
        const unsigned char* sc = b + 192;
        float acc = 0.0f;
        for (unsigned int n = 0; n < 256u; n += 128u) {
            const unsigned int ql_off = n / 2u;
            const unsigned int qh_off = n / 4u;
            const unsigned int sc_off = (n / 128u) * 8u;
            for (unsigned int l = 0; l < 32u; ++l) {
                const int is = static_cast<int>(l / 16u);
                const int q1 = static_cast<int>(
                                   (ql[ql_off + l] & 0x0Fu) |
                                   (((qh[qh_off + l] >> 0u) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>(
                                   (ql[ql_off + 32u + l] & 0x0Fu) |
                                   (((qh[qh_off + l] >> 2u) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>(
                                   (ql[ql_off + l] >> 4) |
                                   (((qh[qh_off + l] >> 4u) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>(
                                   (ql[ql_off + 32u + l] >> 4) |
                                   (((qh[qh_off + l] >> 6u) & 3u) << 4)) - 32;
                acc += d * static_cast<float>(static_cast<signed char>(sc[sc_off + is + 0])) *
                       static_cast<float>(q1) * __half2float(x[n + l]);
                acc += d * static_cast<float>(static_cast<signed char>(sc[sc_off + is + 2])) *
                       static_cast<float>(q2) * __half2float(x[n + 32u + l]);
                acc += d * static_cast<float>(static_cast<signed char>(sc[sc_off + is + 4])) *
                       static_cast<float>(q3) * __half2float(x[n + 64u + l]);
                acc += d * static_cast<float>(static_cast<signed char>(sc[sc_off + is + 6])) *
                       static_cast<float>(q4) * __half2float(x[n + 96u + l]);
            }
        }
        return acc;
    }
    return 0.0f;
}

__device__ float block_reduce_256(float v, float* shared) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5u;
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0u) shared[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (threadIdx.x == 0u) {
        for (unsigned int i = 0; i < 8u; ++i) total += shared[i];
    }
    return total;
}

__global__ void linear_gguf_kernel(const unsigned char* __restrict__ w,
                                   const float* __restrict__ bias,
                                   const __half* __restrict__ x,
                                   __half* __restrict__ y,
                                   CudaGgufLinearParams p) {
    const unsigned int row = blockIdx.x;
    const unsigned int b = blockIdx.y;
    if (row >= p.out_features || b >= p.batch_rows) return;
    const unsigned int nblocks = p.in_features / p.block_elems;
    const unsigned char* row_ptr = w + static_cast<unsigned long long>(row) * p.row_stride_bytes;
    const __half* xb = x + static_cast<unsigned long long>(b) * p.in_features;
    float acc = 0.0f;
    for (unsigned int blk = threadIdx.x; blk < nblocks; blk += blockDim.x) {
        acc += gguf_block_dot(p.type, row_ptr + static_cast<unsigned long long>(blk) * p.block_bytes,
                              xb + static_cast<unsigned long long>(blk) * p.block_elems);
    }
    __shared__ float shared[8];
    const float total = block_reduce_256(acc, shared);
    if (threadIdx.x == 0u) {
        y[static_cast<unsigned long long>(b) * p.out_features + row] =
            __float2half(total + (p.has_bias ? bias[row] : 0.0f));
    }
}

__global__ void lm_head_gguf_kernel(const unsigned char* __restrict__ w,
                                    const __half* __restrict__ hidden,
                                    float* __restrict__ logits,
                                    CudaGgufLmHeadParams p) {
    const unsigned int row = blockIdx.x;
    const unsigned int s = blockIdx.y;
    if (row >= p.vocab_size || s >= p.num_seqs) return;
    const unsigned int nblocks = p.hidden_size / p.block_elems;
    const unsigned char* row_ptr = w + static_cast<unsigned long long>(row) * p.row_stride_bytes;
    const __half* xs = hidden + static_cast<unsigned long long>(s) * p.hidden_size;
    float acc = 0.0f;
    for (unsigned int blk = threadIdx.x; blk < nblocks; blk += blockDim.x) {
        acc += gguf_block_dot(p.type, row_ptr + static_cast<unsigned long long>(blk) * p.block_bytes,
                              xs + static_cast<unsigned long long>(blk) * p.block_elems);
    }
    __shared__ float shared[8];
    const float total = block_reduce_256(acc, shared);
    if (threadIdx.x == 0u) {
        logits[static_cast<unsigned long long>(s) * p.vocab_size + row] = total;
    }
}

__device__ float gguf_elem(unsigned int type, const unsigned char* b, unsigned int idx) {
    if (type == 0u) return gguf_f32_at(b + idx * 4u);
    if (type == 1u) return gguf_half_at(b + idx * 2u);
    if (type == 30u) return gguf_bf16_at(b + idx * 2u);
    if (type == 2u) {
        const float d = gguf_half_at(b);
        const unsigned int j = idx & 31u;
        const unsigned char byte = b[2u + (j & 15u)];
        const unsigned int q = (j < 16u) ? (byte & 0x0Fu) : (byte >> 4);
        return d * static_cast<float>(static_cast<int>(q) - 8);
    }
    if (type == 6u) {
        const float d = gguf_half_at(b);
        const unsigned char* qh = b + 2;
        const unsigned int qhb = static_cast<unsigned int>(qh[0]) |
                                 (static_cast<unsigned int>(qh[1]) << 8u) |
                                 (static_cast<unsigned int>(qh[2]) << 16u) |
                                 (static_cast<unsigned int>(qh[3]) << 24u);
        const unsigned int j = idx & 31u;
        const unsigned char byte = b[6u + (j & 15u)];
        const unsigned int low = (j < 16u) ? (byte & 0x0Fu) : (byte >> 4);
        const unsigned int q = low | (((qhb >> j) & 1u) << 4);
        return d * static_cast<float>(static_cast<int>(q) - 16);
    }
    if (type == 8u) {
        const float d = gguf_half_at(b);
        return d * static_cast<float>(static_cast<signed char>(b[2u + idx]));
    }
    if (type == 12u) {
        const float d = gguf_half_at(b);
        const float dmin = gguf_half_at(b + 2);
        const unsigned char* sc = b + 4;
        const unsigned char* qs = b + 16;
        const unsigned int g = idx / 64u;
        const unsigned int l = idx & 63u;
        unsigned char s, m;
        gguf_q4k_scale_min(static_cast<int>(g * 2u + (l >= 32u ? 1u : 0u)), sc, s, m);
        const unsigned char byte = qs[g * 32u + (l & 31u)];
        const unsigned int q = (l < 32u) ? (byte & 0x0Fu) : (byte >> 4);
        return d * static_cast<float>(s) * static_cast<float>(q) - dmin * static_cast<float>(m);
    }
    if (type == 14u) {
        const float d = gguf_half_at(b + 208);
        const unsigned char* ql = b;
        const unsigned char* qh = b + 128;
        const unsigned char* sc = b + 192;
        const unsigned int n = (idx / 128u) * 128u;
        const unsigned int within = idx - n;
        const unsigned int l = within & 31u;
        const unsigned int group = within / 32u;
        const unsigned int ql_off = n / 2u + (group & 1u) * 32u;
        const unsigned int qh_off = n / 4u + l;
        unsigned int q6 = 0u;
        if (group == 0u) q6 = (ql[ql_off + l] & 0x0Fu) | (((qh[qh_off] >> 0u) & 3u) << 4);
        else if (group == 1u) q6 = (ql[ql_off + l] & 0x0Fu) | (((qh[qh_off] >> 2u) & 3u) << 4);
        else if (group == 2u) q6 = (ql[ql_off + l] >> 4) | (((qh[qh_off] >> 4u) & 3u) << 4);
        else q6 = (ql[ql_off + l] >> 4) | (((qh[qh_off] >> 6u) & 3u) << 4);
        const int is = static_cast<int>(l / 16u);
        const unsigned int scale_idx = (n / 128u) * 8u + is + group * 2u;
        return d * static_cast<float>(static_cast<signed char>(sc[scale_idx])) *
               static_cast<float>(static_cast<int>(q6) - 32);
    }
    return 0.0f;
}

__global__ void embed_gguf_kernel(const unsigned char* __restrict__ table,
                                  const int* __restrict__ token_ids,
                                  __half* __restrict__ out,
                                  CudaGgufEmbedParams p) {
    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int t = blockIdx.y;
    if (c >= p.hidden_size || t >= p.num_tokens) return;
    const int tid = token_ids[t];
    __half v = __float2half(0.0f);
    if (tid >= 0 && static_cast<unsigned int>(tid) < p.vocab_size) {
        const unsigned char* row =
            table + static_cast<unsigned long long>(static_cast<unsigned int>(tid)) *
                        p.row_stride_bytes;
        const unsigned int blk = c / p.block_elems;
        const unsigned int sub = c - blk * p.block_elems;
        v = __float2half(gguf_elem(p.type, row + static_cast<unsigned long long>(blk) * p.block_bytes,
                                   sub));
    }
    out[static_cast<unsigned long long>(t) * p.hidden_size + c] = v;
}

} // namespace


// Batched prefill path: one warp per token in an 8-token tile for a single output
// row. Warps share the weight row through L1/L2 instead of re-reading it per token,
// and every warp keeps its 32 lanes busy over the quantized blocks.
__global__ void linear_gguf_batch_kernel(const unsigned char* __restrict__ w,
                                         const float* __restrict__ bias,
                                         const __half* __restrict__ x,
                                         __half* __restrict__ y,
                                         CudaGgufLinearParams p) {
    const unsigned int row = blockIdx.x;
    const unsigned int warp = threadIdx.x >> 5u;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int b = blockIdx.y * 8u + warp;
    if (row >= p.out_features || b >= p.batch_rows) return;
    const unsigned int nblocks = p.in_features / p.block_elems;
    const unsigned char* row_ptr =
        w + static_cast<unsigned long long>(row) * p.row_stride_bytes;
    const __half* xb = x + static_cast<unsigned long long>(b) * p.in_features;
    float acc = 0.0f;
    for (unsigned int blk = lane; blk < nblocks; blk += 32u) {
        acc += gguf_block_dot(p.type, row_ptr + static_cast<unsigned long long>(blk) * p.block_bytes,
                              xb + static_cast<unsigned long long>(blk) * p.block_elems);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0u) {
        y[static_cast<unsigned long long>(b) * p.out_features + row] =
            __float2half(acc + (p.has_bias ? bias[row] : 0.0f));
    }
}

void launch_linear_gguf(const void* w, const float* bias, const void* x_f16, void* y_f16,
                        const CudaGgufLinearParams& p, cudaStream_t stream) {
    if (p.batch_rows > 1u) {
        const dim3 grid(p.out_features, (p.batch_rows + 7u) / 8u, 1);
        linear_gguf_batch_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const unsigned char*>(w), bias, static_cast<const __half*>(x_f16),
            static_cast<__half*>(y_f16), p);
        return;
    }
    const dim3 grid(p.out_features, p.batch_rows, 1);
    linear_gguf_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const unsigned char*>(w), bias, static_cast<const __half*>(x_f16),
        static_cast<__half*>(y_f16), p);
}

void launch_lm_head_gguf(const void* w, const void* hidden_f16, float* logits,
                         const CudaGgufLmHeadParams& p, cudaStream_t stream) {
    const dim3 grid(p.vocab_size, p.num_seqs, 1);
    lm_head_gguf_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const unsigned char*>(w), static_cast<const __half*>(hidden_f16), logits, p);
}

void launch_embed_gguf(const void* table, const std::int32_t* token_ids, void* out_f16,
                       const CudaGgufEmbedParams& p, cudaStream_t stream) {
    const unsigned int threads = 256;
    const dim3 grid((p.hidden_size + threads - 1u) / threads, p.num_tokens, 1);
    embed_gguf_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const unsigned char*>(table), token_ids, static_cast<__half*>(out_f16), p);
}

} // namespace udf::backends::cuda_kernels
