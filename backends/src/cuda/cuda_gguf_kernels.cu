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

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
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
            acc += static_cast<float>(static_cast<signed char>(qs[j])) *
                   __half2float(x[j]);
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

// One warp computes a single output row for one activation row. Every block-quantised
// lane walks all 32 lanes in parallel, keeping the weight stream coalesced and avoiding
// the idle-thread pattern of the old per-block reduction.
__device__ __forceinline__ float warp_dot_gguf(unsigned int type,
                                                const unsigned char* row,
                                                const __half* x,
                                                std::uint32_t in_features,
                                                std::uint32_t block_elems,
                                                std::uint32_t block_bytes,
                                                std::uint32_t lane) {
    if (type == 12u && block_elems == 256u && block_bytes == 144u) {
        const std::uint32_t nblocks = in_features / 256u;
        float acc = 0.0f;
        for (std::uint32_t blk = 0; blk < nblocks; ++blk) {
            const unsigned char* b = row + static_cast<unsigned long long>(blk) * 144ULL;
            const float d = gguf_half_at(b);
            const float dmin = gguf_half_at(b + 2);
            const unsigned char* sc = b + 4;
            const unsigned char* qs = b + 16;
            const unsigned long long xbase =
                static_cast<unsigned long long>(blk) * 256ULL;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                unsigned char s0, m0, s1, m1;
                gguf_q4k_scale_min(g * 2, sc, s0, m0);
                gguf_q4k_scale_min(g * 2 + 1, sc, s1, m1);
                const unsigned int byte = qs[g * 32 + lane];
                const float x0 = __half2float(x[xbase + g * 64 + lane]);
                const float x1 = __half2float(x[xbase + g * 64 + 32 + lane]);
                acc += (d * static_cast<float>(s0) * static_cast<float>(byte & 0x0Fu) -
                        dmin * static_cast<float>(m0)) * x0;
                acc += (d * static_cast<float>(s1) * static_cast<float>(byte >> 4) -
                        dmin * static_cast<float>(m1)) * x1;
            }
        }
        return warp_reduce_sum(acc);
    }
    if (type == 14u && block_elems == 256u && block_bytes == 210u) {
        const std::uint32_t nblocks = in_features / 256u;
        float acc = 0.0f;
        for (std::uint32_t blk = 0; blk < nblocks; ++blk) {
            const unsigned char* b = row + static_cast<unsigned long long>(blk) * 210ULL;
            const float d = gguf_half_at(b + 208);
            const unsigned char* ql = b;
            const unsigned char* qh = b + 128;
            const signed char* sc = reinterpret_cast<const signed char*>(b + 192);
            const unsigned long long xbase =
                static_cast<unsigned long long>(blk) * 256ULL;
#pragma unroll
            for (unsigned int n = 0; n < 256u; n += 128u) {
                const unsigned int l = lane;
                const unsigned int ql_off = n / 2u;
                const unsigned int qh_off = n / 4u;
                const unsigned int sc_off = (n / 128u) * 8u;
                const unsigned int is = l >> 4u;
                const unsigned int qlb0 = ql[ql_off + l];
                const unsigned int qlb1 = ql[ql_off + 32u + l];
                const unsigned int qhb = qh[qh_off + l];
                const int q1 = static_cast<int>((qlb0 & 0x0Fu) | (((qhb >> 0u) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((qlb1 & 0x0Fu) | (((qhb >> 2u) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((qlb0 >> 4) | (((qhb >> 4u) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((qlb1 >> 4) | (((qhb >> 6u) & 3u) << 4)) - 32;
                const float s0 = static_cast<float>(sc[sc_off + is + 0]);
                const float s1 = static_cast<float>(sc[sc_off + is + 2]);
                const float s2 = static_cast<float>(sc[sc_off + is + 4]);
                const float s3 = static_cast<float>(sc[sc_off + is + 6]);
                acc += d * s0 * static_cast<float>(q1) * __half2float(x[xbase + n + l]);
                acc += d * s1 * static_cast<float>(q2) * __half2float(x[xbase + n + 32u + l]);
                acc += d * s2 * static_cast<float>(q3) * __half2float(x[xbase + n + 64u + l]);
                acc += d * s3 * static_cast<float>(q4) * __half2float(x[xbase + n + 96u + l]);
            }
        }
        return warp_reduce_sum(acc);
    }
    if (type == 8u && block_elems == 32u && block_bytes == 34u) {
        const std::uint32_t nblocks = in_features / 32u;
        float acc = 0.0f;
        for (std::uint32_t blk = 0; blk < nblocks; ++blk) {
            const unsigned char* b = row + static_cast<unsigned long long>(blk) * 34ULL;
            const float d = gguf_half_at(b);
            const float q = static_cast<float>(static_cast<signed char>(b[2u + lane]));
            acc += d * q *
                   __half2float(x[static_cast<unsigned long long>(blk) * 32ULL + lane]);
        }
        return warp_reduce_sum(acc);
    }
    if (type == 2u && block_elems == 32u && block_bytes == 18u) {
        const std::uint32_t nblocks = in_features / 32u;
        float acc = 0.0f;
        const unsigned int j = lane & 15u;
        const bool high = lane >= 16u;
        for (std::uint32_t blk = 0; blk < nblocks; ++blk) {
            const unsigned char* b = row + static_cast<unsigned long long>(blk) * 18ULL;
            const float d = gguf_half_at(b);
            const unsigned char byte = b[2u + j];
            const unsigned int q = high ? (byte >> 4) : (byte & 0x0Fu);
            acc += d * static_cast<float>(static_cast<int>(q) - 8) *
                   __half2float(x[static_cast<unsigned long long>(blk) * 32ULL + lane]);
        }
        return warp_reduce_sum(acc);
    }
    if (type == 6u && block_elems == 32u && block_bytes == 22u) {
        const std::uint32_t nblocks = in_features / 32u;
        float acc = 0.0f;
        const unsigned int j = lane & 15u;
        const bool high = lane >= 16u;
        for (std::uint32_t blk = 0; blk < nblocks; ++blk) {
            const unsigned char* b = row + static_cast<unsigned long long>(blk) * 22ULL;
            const float d = gguf_half_at(b);
            const unsigned int qhb = static_cast<unsigned int>(b[2]) |
                                     (static_cast<unsigned int>(b[3]) << 8u) |
                                     (static_cast<unsigned int>(b[4]) << 16u) |
                                     (static_cast<unsigned int>(b[5]) << 24u);
            const unsigned char byte = b[6u + j];
            const unsigned int low = high ? (byte >> 4) : (byte & 0x0Fu);
            const unsigned int q = low | (((qhb >> lane) & 1u) << 4);
            acc += d * static_cast<float>(static_cast<int>(q) - 16) *
                   __half2float(x[static_cast<unsigned long long>(blk) * 32ULL + lane]);
        }
        return warp_reduce_sum(acc);
    }
    if (type == 1u && block_elems == 1u && block_bytes == 2u) {
        const __half* w = reinterpret_cast<const __half*>(row);
        float acc = 0.0f;
        for (std::uint32_t i = lane; i < in_features; i += 32u) {
            acc += __half2float(w[i]) * __half2float(x[i]);
        }
        return warp_reduce_sum(acc);
    }
    if (type == 0u && block_elems == 1u && block_bytes == 4u) {
        const float* w = reinterpret_cast<const float*>(row);
        float acc = 0.0f;
        for (std::uint32_t i = lane; i < in_features; i += 32u) {
            acc += w[i] * __half2float(x[i]);
        }
        return warp_reduce_sum(acc);
    }
    if (type == 30u && block_elems == 1u && block_bytes == 2u) {
        const unsigned short* w = reinterpret_cast<const unsigned short*>(row);
        float acc = 0.0f;
        for (std::uint32_t i = lane; i < in_features; i += 32u) {
            const unsigned int bits = static_cast<unsigned int>(w[i]) << 16u;
            acc += __uint_as_float(bits) * __half2float(x[i]);
        }
        return warp_reduce_sum(acc);
    }
    const std::uint32_t nblocks =
        block_elems == 0 ? 0 : (in_features / block_elems);
    float acc = 0.0f;
    for (std::uint32_t blk = lane; blk < nblocks; blk += 32u) {
        acc += gguf_block_dot(type,
                              row + static_cast<unsigned long long>(blk) * block_bytes,
                              x + static_cast<unsigned long long>(blk) * block_elems);
    }
    return warp_reduce_sum(acc);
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

__global__ void linear_gguf_warp_kernel(const unsigned char* __restrict__ w,
                                        const float* __restrict__ bias,
                                        const __half* __restrict__ x,
                                        __half* __restrict__ y,
                                        CudaGgufLinearParams p) {
    const unsigned int warp = threadIdx.x >> 5u;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int row = blockIdx.x * 8u + warp;
    const unsigned int b = blockIdx.y;
    if (row >= p.out_features || b >= p.batch_rows) return;
    const unsigned char* row_ptr =
        w + static_cast<unsigned long long>(row) * p.row_stride_bytes;
    const __half* xb = x + static_cast<unsigned long long>(b) * p.in_features;
    const float acc = warp_dot_gguf(p.type, row_ptr, xb, p.in_features, p.block_elems,
                                    p.block_bytes, lane);
    if (lane == 0u) {
        y[static_cast<unsigned long long>(b) * p.out_features + row] =
            __float2half(acc + (p.has_bias ? bias[row] : 0.0f));
    }
}

__global__ void lm_head_gguf_warp_kernel(const unsigned char* __restrict__ w,
                                         const __half* __restrict__ hidden,
                                         float* __restrict__ logits,
                                         CudaGgufLmHeadParams p) {
    const unsigned int warp = threadIdx.x >> 5u;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int row = blockIdx.x * 8u + warp;
    const unsigned int s = blockIdx.y;
    if (row >= p.vocab_size || s >= p.num_seqs) return;
    const unsigned char* row_ptr =
        w + static_cast<unsigned long long>(row) * p.row_stride_bytes;
    const __half* xs = hidden + static_cast<unsigned long long>(s) * p.hidden_size;
    const float total = warp_dot_gguf(p.type, row_ptr, xs, p.hidden_size, p.block_elems,
                                      p.block_bytes, lane);
    if (lane == 0u) {
        logits[static_cast<unsigned long long>(s) * p.vocab_size + row] = total;
    }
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
        v = __float2half(gguf_elem(p.type,
                                   row + static_cast<unsigned long long>(blk) * p.block_bytes,
                                   sub));
    }
    out[static_cast<unsigned long long>(t) * p.hidden_size + c] = v;
}

__global__ void dequant_kquant_f16_kernel(const unsigned char* __restrict__ w,
                                          __half* __restrict__ out,
                                          CudaGgufLinearParams p) {
    const unsigned int warp = threadIdx.x >> 5u;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned long long bpr = p.in_features / p.block_elems;
    const unsigned long long total_blocks =
        static_cast<unsigned long long>(p.out_features) * bpr;
    const unsigned long long bidx =
        static_cast<unsigned long long>(blockIdx.x) * 8ULL + warp;
    if (bidx >= total_blocks) return;
    const unsigned int row = static_cast<unsigned int>(bidx / bpr);
    const unsigned int cb = static_cast<unsigned int>(bidx - row * bpr);
    const unsigned char* b =
        w + static_cast<unsigned long long>(row) * p.row_stride_bytes +
        static_cast<unsigned long long>(cb) * p.block_bytes;
    __half* o = out + static_cast<unsigned long long>(row) * p.in_features +
                static_cast<unsigned long long>(cb) * p.block_elems;
    if (p.type == 12u) {
        const float d = gguf_half_at(b);
        const float dmin = gguf_half_at(b + 2);
        const unsigned char* sc = b + 4;
        const unsigned char* qs = b + 16;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            unsigned char s0, m0, s1, m1;
            gguf_q4k_scale_min(g * 2, sc, s0, m0);
            gguf_q4k_scale_min(g * 2 + 1, sc, s1, m1);
            const unsigned int byte = qs[g * 32 + lane];
            o[g * 64 + lane] = __float2half(
                d * static_cast<float>(s0) * static_cast<float>(byte & 0x0Fu) -
                dmin * static_cast<float>(m0));
            o[g * 64 + 32 + lane] = __float2half(
                d * static_cast<float>(s1) * static_cast<float>(byte >> 4) -
                dmin * static_cast<float>(m1));
        }
        return;
    }
    if (p.type == 14u) {
        const float d = gguf_half_at(b + 208);
        const unsigned char* ql = b;
        const unsigned char* qh = b + 128;
        const signed char* sc = reinterpret_cast<const signed char*>(b + 192);
#pragma unroll
        for (unsigned int n = 0; n < 256u; n += 128u) {
            const unsigned int l = lane;
            const unsigned int ql_off = n / 2u;
            const unsigned int qh_off = n / 4u;
            const unsigned int sc_off = (n / 128u) * 8u;
            const unsigned int is = l >> 4u;
            const unsigned int qlb0 = ql[ql_off + l];
            const unsigned int qlb1 = ql[ql_off + 32u + l];
            const unsigned int qhb = qh[qh_off + l];
            const int q1 = static_cast<int>((qlb0 & 0x0Fu) | (((qhb >> 0u) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((qlb1 & 0x0Fu) | (((qhb >> 2u) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((qlb0 >> 4) | (((qhb >> 4u) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((qlb1 >> 4) | (((qhb >> 6u) & 3u) << 4)) - 32;
            o[n + l] = __float2half(d * static_cast<float>(sc[sc_off + is + 0]) *
                                    static_cast<float>(q1));
            o[n + 32u + l] = __float2half(d * static_cast<float>(sc[sc_off + is + 2]) *
                                          static_cast<float>(q2));
            o[n + 64u + l] = __float2half(d * static_cast<float>(sc[sc_off + is + 4]) *
                                          static_cast<float>(q3));
            o[n + 96u + l] = __float2half(d * static_cast<float>(sc[sc_off + is + 6]) *
                                          static_cast<float>(q4));
        }
        return;
    }
}

__global__ void dequant_block32_f16_kernel(const unsigned char* __restrict__ w,
                                           __half* __restrict__ out,
                                           CudaGgufLinearParams p) {
    const unsigned int warp = threadIdx.x >> 5u;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned long long bpr = p.in_features / 32u;
    const unsigned long long total_blocks =
        static_cast<unsigned long long>(p.out_features) * bpr;
    const unsigned long long warp_global =
        static_cast<unsigned long long>(blockIdx.x) * 8ULL + warp;
    const unsigned long long base = warp_global * 8ULL;
    for (unsigned long long k = 0; k < 8ULL; ++k) {
        const unsigned long long bidx = base + k;
        if (bidx >= total_blocks) return;
        const unsigned int row = static_cast<unsigned int>(bidx / bpr);
        const unsigned int cb = static_cast<unsigned int>(bidx - row * bpr);
        const unsigned char* b =
            w + static_cast<unsigned long long>(row) * p.row_stride_bytes +
            static_cast<unsigned long long>(cb) * p.block_bytes;
        __half* o = out + static_cast<unsigned long long>(row) * p.in_features +
                    static_cast<unsigned long long>(cb) * 32ULL + lane;
        const float d = gguf_half_at(b);
        if (p.type == 8u) {
            *o = __float2half(d * static_cast<float>(static_cast<signed char>(b[2u + lane])));
        } else if (p.type == 2u) {
            const unsigned int j = lane & 15u;
            const unsigned char byte = b[2u + j];
            const unsigned int q = (lane < 16u) ? (byte & 0x0Fu) : (byte >> 4);
            *o = __float2half(d * static_cast<float>(static_cast<int>(q) - 8));
        } else {
            const unsigned int j = lane & 15u;
            const unsigned int qhb = static_cast<unsigned int>(b[2]) |
                                     (static_cast<unsigned int>(b[3]) << 8u) |
                                     (static_cast<unsigned int>(b[4]) << 16u) |
                                     (static_cast<unsigned int>(b[5]) << 24u);
            const unsigned char byte = b[6u + j];
            const unsigned int low = (lane < 16u) ? (byte & 0x0Fu) : (byte >> 4);
            const unsigned int q = low | (((qhb >> lane) & 1u) << 4);
            *o = __float2half(d * static_cast<float>(static_cast<int>(q) - 16));
        }
    }
}

__global__ void dequant_dense_f16_kernel(const unsigned char* __restrict__ w,
                                         __half* __restrict__ out,
                                         CudaGgufLinearParams p) {
    const unsigned long long idx =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total =
        static_cast<unsigned long long>(p.out_features) * p.in_features;
    if (idx >= total) return;
    const unsigned int row = static_cast<unsigned int>(idx / p.in_features);
    const unsigned int col = static_cast<unsigned int>(idx - static_cast<unsigned long long>(row) * p.in_features);
    const unsigned char* src = w + static_cast<unsigned long long>(row) * p.row_stride_bytes;
    float v = 0.0f;
    if (p.type == 0u) v = gguf_f32_at(src + col * 4u);
    else if (p.type == 1u) v = gguf_half_at(src + col * 2u);
    else if (p.type == 30u) v = gguf_bf16_at(src + col * 2u);
    out[idx] = __float2half(v);
}

__global__ void bias_add_f16_kernel(__half* __restrict__ y, const float* __restrict__ bias,
                                    unsigned long long total, unsigned int cols) {
    const unsigned long long idx =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const unsigned int c = static_cast<unsigned int>(idx % cols);
    y[idx] = __float2half(__half2float(y[idx]) + bias[c]);
}

}  // namespace

// Small-batch fallback: one warp per token in an 8-token tile shares the weight row
// through L1/L2 while each warp streams a quantised block across its 32 lanes.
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
    const unsigned char* row_ptr =
        w + static_cast<unsigned long long>(row) * p.row_stride_bytes;
    const __half* xb = x + static_cast<unsigned long long>(b) * p.in_features;
    const float acc = warp_dot_gguf(p.type, row_ptr, xb, p.in_features, p.block_elems,
                                    p.block_bytes, lane);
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
    const dim3 grid((p.out_features + 7u) / 8u, p.batch_rows, 1);
    linear_gguf_warp_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const unsigned char*>(w), bias, static_cast<const __half*>(x_f16),
        static_cast<__half*>(y_f16), p);
}

void launch_lm_head_gguf(const void* w, const void* hidden_f16, float* logits,
                         const CudaGgufLmHeadParams& p, cudaStream_t stream) {
    const dim3 grid((p.vocab_size + 7u) / 8u, p.num_seqs, 1);
    lm_head_gguf_warp_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const unsigned char*>(w), static_cast<const __half*>(hidden_f16), logits,
        p);
}

void launch_embed_gguf(const void* table, const std::int32_t* token_ids, void* out_f16,
                       const CudaGgufEmbedParams& p, cudaStream_t stream) {
    const unsigned int threads = 256;
    const dim3 grid((p.hidden_size + threads - 1u) / threads, p.num_tokens, 1);
    embed_gguf_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const unsigned char*>(table), token_ids, static_cast<__half*>(out_f16), p);
}

void launch_dequant_gguf_f16(const void* w, void* out_f16, const CudaGgufLinearParams& p,
                             cudaStream_t stream) {
    const auto* src = static_cast<const unsigned char*>(w);
    auto* dst = static_cast<__half*>(out_f16);
    if (p.type == 12u || p.type == 14u) {
        const unsigned long long bpr = p.in_features / p.block_elems;
        const unsigned long long total_blocks =
            static_cast<unsigned long long>(p.out_features) * bpr;
        const dim3 grid(static_cast<unsigned int>((total_blocks + 7ULL) / 8ULL), 1, 1);
        dequant_kquant_f16_kernel<<<grid, 256, 0, stream>>>(src, dst, p);
        return;
    }
    if (p.type == 8u || p.type == 2u || p.type == 6u) {
        const unsigned long long bpr = p.in_features / 32u;
        const unsigned long long total_blocks =
            static_cast<unsigned long long>(p.out_features) * bpr;
        const dim3 grid(static_cast<unsigned int>((total_blocks + 63ULL) / 64ULL), 1, 1);
        dequant_block32_f16_kernel<<<grid, 256, 0, stream>>>(src, dst, p);
        return;
    }
    const unsigned long long total =
        static_cast<unsigned long long>(p.out_features) * p.in_features;
    const dim3 grid(static_cast<unsigned int>((total + 255ULL) / 256ULL), 1, 1);
    dequant_dense_f16_kernel<<<grid, 256, 0, stream>>>(src, dst, p);
}

void launch_bias_add_f16(void* y_f16, const float* bias, std::uint32_t rows,
                         std::uint32_t cols, cudaStream_t stream) {
    const unsigned long long total = static_cast<unsigned long long>(rows) * cols;
    const dim3 grid(static_cast<unsigned int>((total + 255ULL) / 256ULL), 1, 1);
    bias_add_f16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<__half*>(y_f16), bias, total, cols);
}

}  // namespace udf::backends::cuda_kernels
