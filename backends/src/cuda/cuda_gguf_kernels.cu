#include "cuda_gguf_kernels.cuh"

#include <cuda_fp16.h>

#include <type_traits>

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
    if (type == 10u) { // Q2_K
        const unsigned char* scales = b;
        const unsigned char* q = b + 16;
        const float d = gguf_half_at(b + 80);
        const float dmin = gguf_half_at(b + 82);
        float acc = 0.0f;
        unsigned int is = 0u;
        for (unsigned int n = 0u; n < 256u; n += 128u) {
            unsigned int shift = 0u;
            for (unsigned int j = 0u; j < 4u; ++j) {
                unsigned char sc = scales[is++];
                float dl = d * static_cast<float>(sc & 0x0Fu);
                float ml = dmin * static_cast<float>(sc >> 4u);
                for (unsigned int l = 0u; l < 16u; ++l) {
                    acc += (dl * static_cast<float>((q[l] >> shift) & 3u) - ml) *
                           __half2float(x[n + j * 32u + l]);
                }
                sc = scales[is++];
                dl = d * static_cast<float>(sc & 0x0Fu);
                ml = dmin * static_cast<float>(sc >> 4u);
                for (unsigned int l = 0u; l < 16u; ++l) {
                    acc += (dl * static_cast<float>((q[l + 16u] >> shift) & 3u) - ml) *
                           __half2float(x[n + j * 32u + 16u + l]);
                }
                shift += 2u;
            }
            q += 32;
        }
        return acc;
    }
    if (type == 11u) { // Q3_K
        const unsigned char* hm = b;
        const unsigned char* q = b + 32;
        const unsigned char* sr = b + 96;
        unsigned int a0 = static_cast<unsigned int>(sr[0]) | (static_cast<unsigned int>(sr[1]) << 8u) |
                          (static_cast<unsigned int>(sr[2]) << 16u) | (static_cast<unsigned int>(sr[3]) << 24u);
        unsigned int a1 = static_cast<unsigned int>(sr[4]) | (static_cast<unsigned int>(sr[5]) << 8u) |
                          (static_cast<unsigned int>(sr[6]) << 16u) | (static_cast<unsigned int>(sr[7]) << 24u);
        unsigned int tmp = static_cast<unsigned int>(sr[8]) | (static_cast<unsigned int>(sr[9]) << 8u) |
                           (static_cast<unsigned int>(sr[10]) << 16u) | (static_cast<unsigned int>(sr[11]) << 24u);
        const unsigned int kmask1 = 0x03030303u;
        const unsigned int kmask2 = 0x0f0f0f0fu;
        unsigned int o2 = ((a0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
        unsigned int o3 = ((a1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);
        unsigned int o0 = (a0 & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
        unsigned int o1 = (a1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
        signed char scales[16];
        for (unsigned int i = 0u; i < 4u; ++i) {
            scales[i]      = static_cast<signed char>((o0 >> (i * 8u)) & 0xFFu);
            scales[i + 4u] = static_cast<signed char>((o1 >> (i * 8u)) & 0xFFu);
            scales[i + 8u] = static_cast<signed char>((o2 >> (i * 8u)) & 0xFFu);
            scales[i + 12u]= static_cast<signed char>((o3 >> (i * 8u)) & 0xFFu);
        }
        const float d_all = gguf_half_at(b + 108);
        float acc = 0.0f;
        unsigned int m = 1u;
        unsigned int is = 0u;
        for (unsigned int n = 0u; n < 256u; n += 128u) {
            unsigned int shift = 0u;
            for (unsigned int j = 0u; j < 4u; ++j) {
                float dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                for (unsigned int l = 0u; l < 16u; ++l) {
                    const int qv = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                    acc += (dl * static_cast<float>(qv)) * __half2float(x[n + j * 32u + l]);
                }
                dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                for (unsigned int l = 0u; l < 16u; ++l) {
                    const int qv = static_cast<int>((q[l + 16u] >> shift) & 3u) - ((hm[l + 16u] & m) ? 0 : 4);
                    acc += (dl * static_cast<float>(qv)) * __half2float(x[n + j * 32u + 16u + l]);
                }
                shift += 2u;
                m <<= 1u;
            }
            q += 32;
        }
        return acc;
    }
    if (type == 23u) { // IQ4_XS
        static constexpr int kIq4Nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        const float d = gguf_half_at(b);
        const unsigned int scales_h = static_cast<unsigned int>(b[2]) |
                                      (static_cast<unsigned int>(b[3]) << 8u);
        const unsigned char* scales_l = b + 4;
        const unsigned char* qs = b + 8;
        float acc = 0.0f;
        for (unsigned int ib = 0u; ib < 8u; ++ib) {
            const int ls = static_cast<int>(((scales_l[ib >> 1u] >> (4u * (ib & 1u))) & 0x0Fu) |
                                            (((scales_h >> (2u * ib)) & 3u) << 4u));
            const float dl = d * static_cast<float>(ls - 32);
            const unsigned char* q = qs + ib * 16u;
            float sub = 0.0f;
            for (unsigned int j = 0u; j < 16u; ++j) {
                sub += static_cast<float>(kIq4Nl[q[j] & 0x0Fu]) * __half2float(x[ib * 32u + j]);
                sub += static_cast<float>(kIq4Nl[q[j] >> 4u]) * __half2float(x[ib * 32u + j + 16u]);
            }
            acc += dl * sub;
        }
        return acc;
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
    if (type == 13u) {
        const float d = gguf_half_at(b);
        const float dmin = gguf_half_at(b + 2);
        const unsigned char* sc = b + 4;
        const unsigned char* qh = b + 16;
        const unsigned char* qs = b + 48;
        float acc = 0.0f;
        for (unsigned int g = 0; g < 4u; ++g) {
            unsigned char s0, m0, s1, m1;
            gguf_q4k_scale_min(static_cast<int>(g * 2u), sc, s0, m0);
            gguf_q4k_scale_min(static_cast<int>(g * 2u + 1u), sc, s1, m1);
            const float d1 = d * static_cast<float>(s0);
            const float m_1 = dmin * static_cast<float>(m0);
            const float d2 = d * static_cast<float>(s1);
            const float m_2 = dmin * static_cast<float>(m1);
            for (unsigned int l = 0; l < 32u; ++l) {
                const unsigned char byte = qs[g * 32u + l];
                const unsigned char hb = qh[l];
                const int qlo = static_cast<int>(byte & 0x0Fu) +
                                ((hb & (1u << (2u * g))) ? 16 : 0);
                const int qhi = static_cast<int>(byte >> 4) +
                                ((hb & (1u << (2u * g + 1u))) ? 16 : 0);
                acc += (d1 * static_cast<float>(qlo) - m_1) *
                       __half2float(x[g * 64u + l]);
                acc += (d2 * static_cast<float>(qhi) - m_2) *
                       __half2float(x[g * 64u + 32u + l]);
            }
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
    if (type == 13u && block_elems == 256u && block_bytes == 176u) {
        const std::uint32_t nblocks = in_features / 256u;
        float acc = 0.0f;
        for (std::uint32_t blk = 0; blk < nblocks; ++blk) {
            const unsigned char* b = row + static_cast<unsigned long long>(blk) * 176ULL;
            const float d = gguf_half_at(b);
            const float dmin = gguf_half_at(b + 2);
            const unsigned char* sc = b + 4;
            const unsigned char* qh = b + 16;
            const unsigned char* qs = b + 48;
            const unsigned long long xbase =
                static_cast<unsigned long long>(blk) * 256ULL;
            const unsigned char hb = qh[lane];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                unsigned char s0, m0, s1, m1;
                gguf_q4k_scale_min(g * 2, sc, s0, m0);
                gguf_q4k_scale_min(g * 2 + 1, sc, s1, m1);
                const unsigned int byte = qs[g * 32 + lane];
                const int q0 = static_cast<int>(byte & 0x0Fu) +
                               ((hb & (1u << (2 * g))) ? 16 : 0);
                const int q1 = static_cast<int>(byte >> 4) +
                               ((hb & (1u << (2 * g + 1))) ? 16 : 0);
                const float x0 = __half2float(x[xbase + g * 64 + lane]);
                const float x1 = __half2float(x[xbase + g * 64 + 32 + lane]);
                acc += (d * static_cast<float>(s0) * static_cast<float>(q0) -
                        dmin * static_cast<float>(m0)) * x0;
                acc += (d * static_cast<float>(s1) * static_cast<float>(q1) -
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
    if (type == 10u) { // Q2_K
        const unsigned char* scales = b;
        const unsigned char* qs = b + 16;
        const float d = gguf_half_at(b + 80);
        const float dmin = gguf_half_at(b + 82);
        const unsigned int half_idx = idx / 128u;
        const unsigned int within = idx & 127u;
        const unsigned int j = within / 32u;
        const unsigned int l = within & 31u;
        const unsigned int is = half_idx * 8u + j * 2u + (l >= 16u ? 1u : 0u);
        const unsigned char sc = scales[is];
        const unsigned int qv = (qs[half_idx * 32u + l] >> (j * 2u)) & 3u;
        return d * static_cast<float>(sc & 0x0Fu) * static_cast<float>(qv) -
               dmin * static_cast<float>(sc >> 4u);
    }
    if (type == 11u) { // Q3_K
        const unsigned char* hm = b;
        const unsigned char* qs = b + 32;
        const unsigned char* sr = b + 96;
        unsigned int a0 = static_cast<unsigned int>(sr[0]) | (static_cast<unsigned int>(sr[1]) << 8u) |
                          (static_cast<unsigned int>(sr[2]) << 16u) | (static_cast<unsigned int>(sr[3]) << 24u);
        unsigned int a1 = static_cast<unsigned int>(sr[4]) | (static_cast<unsigned int>(sr[5]) << 8u) |
                          (static_cast<unsigned int>(sr[6]) << 16u) | (static_cast<unsigned int>(sr[7]) << 24u);
        unsigned int tmp = static_cast<unsigned int>(sr[8]) | (static_cast<unsigned int>(sr[9]) << 8u) |
                           (static_cast<unsigned int>(sr[10]) << 16u) | (static_cast<unsigned int>(sr[11]) << 24u);
        const unsigned int kmask1 = 0x03030303u;
        const unsigned int kmask2 = 0x0f0f0f0fu;
        unsigned int o2 = ((a0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
        unsigned int o3 = ((a1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);
        unsigned int o0 = (a0 & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
        unsigned int o1 = (a1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
        signed char scales[16];
        for (unsigned int i = 0u; i < 4u; ++i) {
            scales[i]      = static_cast<signed char>((o0 >> (i * 8u)) & 0xFFu);
            scales[i + 4u] = static_cast<signed char>((o1 >> (i * 8u)) & 0xFFu);
            scales[i + 8u] = static_cast<signed char>((o2 >> (i * 8u)) & 0xFFu);
            scales[i + 12u]= static_cast<signed char>((o3 >> (i * 8u)) & 0xFFu);
        }
        const float d_all = gguf_half_at(b + 108);
        const unsigned int half_idx = idx / 128u;
        const unsigned int within = idx & 127u;
        const unsigned int j = within / 32u;
        const unsigned int l = within & 31u;
        const unsigned int is = half_idx * 8u + j * 2u + (l >= 16u ? 1u : 0u);
        const unsigned int m = 1u << (half_idx * 4u + j);
        const int qv = static_cast<int>((qs[half_idx * 32u + l] >> (j * 2u)) & 3u) -
                       ((hm[l] & m) ? 0 : 4);
        return d_all * static_cast<float>(static_cast<int>(scales[is]) - 32) * static_cast<float>(qv);
    }
    if (type == 23u) { // IQ4_XS
        static constexpr int kIq4Nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        const float d = gguf_half_at(b);
        const unsigned int scales_h = static_cast<unsigned int>(b[2]) |
                                      (static_cast<unsigned int>(b[3]) << 8u);
        const unsigned char* scales_l = b + 4;
        const unsigned char* qs = b + 8;
        const unsigned int ib = idx / 32u;
        const unsigned int within = idx & 31u;
        const int ls = static_cast<int>(((scales_l[ib >> 1u] >> (4u * (ib & 1u))) & 0x0Fu) |
                                        (((scales_h >> (2u * ib)) & 3u) << 4u));
        const unsigned char byte = qs[ib * 16u + (within & 15u)];
        const unsigned int q = (within < 16u) ? (byte & 0x0Fu) : (byte >> 4u);
        return d * static_cast<float>(ls - 32) * static_cast<float>(kIq4Nl[q]);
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
    if (type == 13u) {
        const float d = gguf_half_at(b);
        const float dmin = gguf_half_at(b + 2);
        const unsigned char* sc = b + 4;
        const unsigned char* qh = b + 16;
        const unsigned char* qs = b + 48;
        const unsigned int g = idx / 64u;
        const unsigned int l = idx & 63u;
        const unsigned int half = (l >= 32u) ? 1u : 0u;
        const unsigned int l32 = l & 31u;
        unsigned char s, m;
        gguf_q4k_scale_min(static_cast<int>(g * 2u + half), sc, s, m);
        const unsigned char byte = qs[g * 32u + l32];
        const unsigned int nib = (half == 0u) ? (byte & 0x0Fu) : (byte >> 4);
        const unsigned int q = nib + ((qh[l32] & (1u << (g * 2u + half))) ? 16u : 0u);
        return d * static_cast<float>(s) * static_cast<float>(q) -
               dmin * static_cast<float>(m);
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
    if (p.type == 10u || p.type == 11u || p.type == 23u) {
#pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            const unsigned int idx = lane + k * 32u;
            o[idx] = __float2half(gguf_elem(p.type, b, idx));
        }
        return;
    }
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
    if (p.type == 13u) {
        const float d = gguf_half_at(b);
        const float dmin = gguf_half_at(b + 2);
        const unsigned char* sc = b + 4;
        const unsigned char* qh = b + 16;
        const unsigned char* qs = b + 48;
        const unsigned char hbits = qh[lane];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            unsigned char s0 = 0, m0 = 0, s1 = 0, m1 = 0;
            gguf_q4k_scale_min(g * 2, sc, s0, m0);
            gguf_q4k_scale_min(g * 2 + 1, sc, s1, m1);
            const unsigned int byte = qs[g * 32 + lane];
            const unsigned int qlo = (byte & 0x0Fu) +
                                     ((hbits & (1u << (2 * g))) ? 16u : 0u);
            const unsigned int qhi = (byte >> 4u) +
                                     ((hbits & (1u << (2 * g + 1))) ? 16u : 0u);
            o[g * 64 + lane] = __float2half(
                d * static_cast<float>(s0) * static_cast<float>(qlo) -
                dmin * static_cast<float>(m0));
            o[g * 64 + 32 + lane] = __float2half(
                d * static_cast<float>(s1) * static_cast<float>(qhi) -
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


// -----------------------------------------------------------------------------
// Sprint 6F: Online Q8_1x2 activation quantization + __dp4a MMVQ kernels.
// Two 8-bit levels keep reconstruction error ~1e-5 relative, so outputs stay
// within 1e-3 of the exact FP32 reference while unlocking packed int8 MACs.
// -----------------------------------------------------------------------------
__device__ __forceinline__ unsigned int ld_u32_2a(const unsigned char* p) {
    // All supported GGUF blocks are even-sized, so p is guaranteed 2-byte aligned.
    const unsigned short* p16 = reinterpret_cast<const unsigned short*>(p);
    return static_cast<unsigned int>(p16[0]) |
           (static_cast<unsigned int>(p16[1]) << 16u);
}

__device__ __forceinline__ int warp_sum_half16(int v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off, 16);
    }
    return v;
}

__global__ void quantize_x_q8_kernel(const __half* __restrict__ x,
                                     CudaQ8Block* __restrict__ out,
                                     std::uint32_t total_chunks,
                                     std::uint32_t chunks_per_row) {
    const std::uint32_t warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (warp_global >= total_chunks) return;
    const std::uint32_t row = warp_global / chunks_per_row;
    const std::uint32_t c = warp_global - row * chunks_per_row;
    const float v = __half2float(x[(static_cast<std::size_t>(row) * chunks_per_row + c) *
                                      32ULL + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d1 = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    int q1 = 0;
    if (d1 > 0.0f) {
        q1 = __float2int_rn(v / d1);
        q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    }
    const float r = v - d1 * static_cast<float>(q1);
    float rmax = fabsf(r);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
    }
    const float d2 = rmax > 0.0f ? (rmax / 127.0f) : 0.0f;
    int q2 = 0;
    if (d2 > 0.0f) {
        q2 = __float2int_rn(r / d2);
        q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    }
    CudaQ8Block* dst = out + warp_global;
    reinterpret_cast<signed char*>(dst->q1)[lane] = static_cast<signed char>(q1);
    reinterpret_cast<signed char*>(dst->q2)[lane] = static_cast<signed char>(q2);
    const int s1 = warp_sum_half16(q1);
    const int s2 = warp_sum_half16(q2);
    if (lane == 0u) {
        dst->d1 = d1;
        dst->d2 = d2;
        dst->sum1_lo = s1;
        dst->sum2_lo = s2;
    } else if (lane == 16u) {
        dst->sum1_hi = s1;
        dst->sum2_hi = s2;
    }
}

__device__ __forceinline__ unsigned int spread_high_bit5(unsigned int v) {
    return ((v & 1u) << 4u) | ((v & 2u) << 11u) | ((v & 4u) << 18u) |
           ((v & 8u) << 25u);
}

__device__ __forceinline__ void load_x_words(const CudaQ8Block& xb, int* x1, int* x2) {
    const uint4 a = *reinterpret_cast<const uint4*>(xb.q1);
    const uint4 b = *reinterpret_cast<const uint4*>(xb.q1 + 16);
    const uint4 c = *reinterpret_cast<const uint4*>(xb.q2);
    const uint4 d = *reinterpret_cast<const uint4*>(xb.q2 + 16);
    x1[0] = static_cast<int>(a.x); x1[1] = static_cast<int>(a.y);
    x1[2] = static_cast<int>(a.z); x1[3] = static_cast<int>(a.w);
    x1[4] = static_cast<int>(b.x); x1[5] = static_cast<int>(b.y);
    x1[6] = static_cast<int>(b.z); x1[7] = static_cast<int>(b.w);
    x2[0] = static_cast<int>(c.x); x2[1] = static_cast<int>(c.y);
    x2[2] = static_cast<int>(c.z); x2[3] = static_cast<int>(c.w);
    x2[4] = static_cast<int>(d.x); x2[5] = static_cast<int>(d.y);
    x2[6] = static_cast<int>(d.z); x2[7] = static_cast<int>(d.w);
}

__device__ __forceinline__ void q4k_chunk_dot(const unsigned char* b, std::uint32_t c,
                                              const CudaQ8Block& xb, float& acc) {
    const float d = gguf_half_at(b);
    const float dmin = gguf_half_at(b + 2);
    unsigned char s = 0, m = 0;
    gguf_q4k_scale_min(static_cast<int>(c), b + 4, s, m);
    const std::uint32_t group = c >> 1u;
    const bool high = (c & 1u) != 0u;
    const unsigned char* qs = b + 16 + group * 32u;
    const uint4 v0 = *reinterpret_cast<const uint4*>(qs);
    const uint4 v1 = *reinterpret_cast<const uint4*>(qs + 16);
    const unsigned int wv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    int x1[8], x2[8];
    load_x_words(xb, x1, x2);
    int a1 = 0;
    int a2 = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned int packed =
            high ? ((wv[j] >> 4) & 0x0F0F0F0Fu) : (wv[j] & 0x0F0F0F0Fu);
        a1 = __dp4a(static_cast<int>(packed), x1[j], a1);
        a2 = __dp4a(static_cast<int>(packed), x2[j], a2);
    }
    const float sf = d * static_cast<float>(s);
    const float mf = dmin * static_cast<float>(m);
    const float sumx = xb.d1 * static_cast<float>(xb.sum1_lo + xb.sum1_hi) +
                       xb.d2 * static_cast<float>(xb.sum2_lo + xb.sum2_hi);
    acc += sf * (xb.d1 * static_cast<float>(a1) + xb.d2 * static_cast<float>(a2)) -
           mf * sumx;
}

__device__ __forceinline__ void q5k_chunk_dot(const unsigned char* b, std::uint32_t c,
                                              const CudaQ8Block& xb, float& acc) {
    const float d = gguf_half_at(b);
    const float dmin = gguf_half_at(b + 2);
    unsigned char s = 0, m = 0;
    gguf_q4k_scale_min(static_cast<int>(c), b + 4, s, m);
    const std::uint32_t group = c >> 1u;
    const bool high = (c & 1u) != 0u;
    const unsigned char* qs = b + 48 + group * 32u;
    const unsigned char* qh = b + 16;
    const uint4 v0 = *reinterpret_cast<const uint4*>(qs);
    const uint4 v1 = *reinterpret_cast<const uint4*>(qs + 16);
    const uint4 h0 = *reinterpret_cast<const uint4*>(qh);
    const uint4 h1 = *reinterpret_cast<const uint4*>(qh + 16);
    const unsigned int wv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    const unsigned int hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    int x1[8], x2[8];
    load_x_words(xb, x1, x2);
    int a1 = 0;
    int a2 = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned int nib = high ? ((wv[j] >> 4u) & 0x0F0F0F0Fu)
                                      : (wv[j] & 0x0F0F0F0Fu);
        const unsigned int hb = (hv[j] >> c) & 0x01010101u;
        const int w = static_cast<int>(nib | (hb << 4u));
        a1 = __dp4a(w, x1[j], a1);
        a2 = __dp4a(w, x2[j], a2);
    }
    const float sf = d * static_cast<float>(s);
    const float mf = dmin * static_cast<float>(m);
    const float sumx = xb.d1 * static_cast<float>(xb.sum1_lo + xb.sum1_hi) +
                       xb.d2 * static_cast<float>(xb.sum2_lo + xb.sum2_hi);
    acc += sf * (xb.d1 * static_cast<float>(a1) + xb.d2 * static_cast<float>(a2)) -
           mf * sumx;
}

__device__ __forceinline__ void q6k_chunk_dot(const unsigned char* b, std::uint32_t c,
                                              const CudaQ8Block& xb, float& acc) {
    const float d = gguf_half_at(b + 208);
    const std::uint32_t n = (c >> 2u) << 7u;
    const std::uint32_t g = c & 3u;
    const unsigned char* ql = b + (n >> 1u) + ((g & 1u) ? 32u : 0u);
    const unsigned char* qh = b + 128u + (n >> 2u);
    const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(b + 192u);
    const std::uint32_t sc_base = ((n >> 7u) << 3u) + g * 2u;
    const std::uint32_t shift = g * 2u;
    const bool high_nib = g >= 2u;
    int x1[8], x2[8];
    load_x_words(xb, x1, x2);
    int d1_lo = 0, d2_lo = 0, d1_hi = 0, d2_hi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned int qlw = ld_u32_2a(ql + j * 4);
        const unsigned int qhw = ld_u32_2a(qh + j * 4);
        const unsigned int nib = high_nib ? ((qlw >> 4u) & 0x0F0F0F0Fu)
                                          : (qlw & 0x0F0F0F0Fu);
        const unsigned int hb = (qhw >> shift) & 0x03030303u;
        const int w = static_cast<int>(nib | (hb << 4u));
        if (j < 4) {
            d1_lo = __dp4a(w, x1[j], d1_lo);
            d2_lo = __dp4a(w, x2[j], d2_lo);
        } else {
            d1_hi = __dp4a(w, x1[j], d1_hi);
            d2_hi = __dp4a(w, x2[j], d2_hi);
        }
    }
    const float s_lo = static_cast<float>(sc[sc_base + 0u]);
    const float s_hi = static_cast<float>(sc[sc_base + 1u]);
    const float x_lo = xb.d1 * static_cast<float>(xb.sum1_lo) +
                       xb.d2 * static_cast<float>(xb.sum2_lo);
    const float x_hi = xb.d1 * static_cast<float>(xb.sum1_hi) +
                       xb.d2 * static_cast<float>(xb.sum2_hi);
    const float dot_lo = d * s_lo *
        (xb.d1 * static_cast<float>(d1_lo) + xb.d2 * static_cast<float>(d2_lo) -
         32.0f * x_lo);
    const float dot_hi = d * s_hi *
        (xb.d1 * static_cast<float>(d1_hi) + xb.d2 * static_cast<float>(d2_hi) -
         32.0f * x_hi);
    acc += dot_lo + dot_hi;
}

__device__ __forceinline__ void q8_0_chunk_dot(const unsigned char* b, const CudaQ8Block& xb,
                                               float& acc) {
    const float d = gguf_half_at(b);
    int x1[8], x2[8];
    load_x_words(xb, x1, x2);
    int a1 = 0;
    int a2 = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int w = static_cast<int>(ld_u32_2a(b + 2u + j * 4u));
        a1 = __dp4a(w, x1[j], a1);
        a2 = __dp4a(w, x2[j], a2);
    }
    acc += d * (xb.d1 * static_cast<float>(a1) + xb.d2 * static_cast<float>(a2));
}

__device__ __forceinline__ void q4_0_chunk_dot(const unsigned char* b, const CudaQ8Block& xb,
                                               float& acc) {
    const float d = gguf_half_at(b);
    int x1[8], x2[8];
    load_x_words(xb, x1, x2);
    int a1 = 0;
    int a2 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned int w = ld_u32_2a(b + 2u + j * 4u);
        const int lo = static_cast<int>(w & 0x0F0F0F0Fu);
        const int hi = static_cast<int>((w >> 4u) & 0x0F0F0F0Fu);
        a1 = __dp4a(lo, x1[j], a1);
        a1 = __dp4a(hi, x1[j + 4], a1);
        a2 = __dp4a(lo, x2[j], a2);
        a2 = __dp4a(hi, x2[j + 4], a2);
    }
    const float sumx = xb.d1 * static_cast<float>(xb.sum1_lo + xb.sum1_hi) +
                       xb.d2 * static_cast<float>(xb.sum2_lo + xb.sum2_hi);
    acc += d * (xb.d1 * static_cast<float>(a1) + xb.d2 * static_cast<float>(a2) -
                8.0f * sumx);
}

__device__ __forceinline__ void q5_0_chunk_dot(const unsigned char* b, const CudaQ8Block& xb,
                                               float& acc) {
    const float d = gguf_half_at(b);
    const unsigned int qhb = ld_u32_2a(b + 2u);
    int x1[8], x2[8];
    load_x_words(xb, x1, x2);
    int a1 = 0;
    int a2 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned int w = ld_u32_2a(b + 6u + j * 4u);
        const int lo = static_cast<int>((w & 0x0F0F0F0Fu) |
                       spread_high_bit5(qhb >> (4u * j)));
        const int hi = static_cast<int>(((w >> 4u) & 0x0F0F0F0Fu) |
                       spread_high_bit5(qhb >> (16u + 4u * j)));
        a1 = __dp4a(lo, x1[j], a1);
        a1 = __dp4a(hi, x1[j + 4], a1);
        a2 = __dp4a(lo, x2[j], a2);
        a2 = __dp4a(hi, x2[j + 4], a2);
    }
    const float sumx = xb.d1 * static_cast<float>(xb.sum1_lo + xb.sum1_hi) +
                       xb.d2 * static_cast<float>(xb.sum2_lo + xb.sum2_hi);
    acc += d * (xb.d1 * static_cast<float>(a1) + xb.d2 * static_cast<float>(a2) -
                16.0f * sumx);
}

template <std::uint32_t Type>
__device__ __forceinline__ float mmvq_chunk_contrib(const unsigned char* b,
                                                    std::uint32_t chunk,
                                                    const CudaQ8Block& xb) {
    float acc = 0.0f;
    if constexpr (Type == 12u) {
        q4k_chunk_dot(b, chunk, xb, acc);
    } else if constexpr (Type == 13u) {
        q5k_chunk_dot(b, chunk, xb, acc);
    } else if constexpr (Type == 14u) {
        q6k_chunk_dot(b, chunk, xb, acc);
    } else if constexpr (Type == 8u) {
        q8_0_chunk_dot(b, xb, acc);
    } else if constexpr (Type == 2u) {
        q4_0_chunk_dot(b, xb, acc);
    } else if constexpr (Type == 6u) {
        q5_0_chunk_dot(b, xb, acc);
    }
    return acc;
}

template <std::uint32_t Type, std::uint32_t Tile>
__device__ __forceinline__ void mmvq_chunk_multi(const unsigned char* b,
                                                 std::uint32_t c,
                                                 const CudaQ8Block* xbase,
                                                 std::uint32_t x_stride,
                                                 std::uint32_t valid_rows,
                                                 float* acc) {
    if constexpr (Type == 12u) {
        const float d = gguf_half_at(b);
        const float dmin = gguf_half_at(b + 2);
        unsigned char s = 0, m = 0;
        gguf_q4k_scale_min(static_cast<int>(c), b + 4, s, m);
        const std::uint32_t group = c >> 1u;
        const bool high = (c & 1u) != 0u;
        const unsigned char* qs = b + 16 + group * 32u;
        const uint4 v0 = *reinterpret_cast<const uint4*>(qs);
        const uint4 v1 = *reinterpret_cast<const uint4*>(qs + 16);
        const unsigned int wv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        const float sf = d * static_cast<float>(s);
        const float mf = dmin * static_cast<float>(m);
        unsigned int packed[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            packed[j] = high ? ((wv[j] >> 4) & 0x0F0F0F0Fu) : (wv[j] & 0x0F0F0F0Fu);
        }
#pragma unroll
        for (std::uint32_t t = 0; t < Tile; ++t) {
            if (t >= valid_rows) break;
            const CudaQ8Block& xb = xbase[t * x_stride];
            int x1[8], x2[8];
            load_x_words(xb, x1, x2);
            int a1 = 0, a2 = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                a1 = __dp4a(static_cast<int>(packed[j]), x1[j], a1);
                a2 = __dp4a(static_cast<int>(packed[j]), x2[j], a2);
            }
            const float sumx = xb.d1 * static_cast<float>(xb.sum1_lo + xb.sum1_hi) +
                               xb.d2 * static_cast<float>(xb.sum2_lo + xb.sum2_hi);
            acc[t] += sf * (xb.d1 * static_cast<float>(a1) + xb.d2 * static_cast<float>(a2)) -
                      mf * sumx;
        }
    } else if constexpr (Type == 13u) {
        const float d = gguf_half_at(b);
        const float dmin = gguf_half_at(b + 2);
        unsigned char s = 0, m = 0;
        gguf_q4k_scale_min(static_cast<int>(c), b + 4, s, m);
        const std::uint32_t group = c >> 1u;
        const bool high = (c & 1u) != 0u;
        const unsigned char* qs = b + 48 + group * 32u;
        const unsigned char* qh = b + 16;
        const uint4 v0 = *reinterpret_cast<const uint4*>(qs);
        const uint4 v1 = *reinterpret_cast<const uint4*>(qs + 16);
        const uint4 h0 = *reinterpret_cast<const uint4*>(qh);
        const uint4 h1 = *reinterpret_cast<const uint4*>(qh + 16);
        const unsigned int wv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        const unsigned int hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        const float sf = d * static_cast<float>(s);
        const float mf = dmin * static_cast<float>(m);
        int w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned int nib = high ? ((wv[j] >> 4u) & 0x0F0F0F0Fu)
                                          : (wv[j] & 0x0F0F0F0Fu);
            const unsigned int hb = (hv[j] >> c) & 0x01010101u;
            w[j] = static_cast<int>(nib | (hb << 4u));
        }
#pragma unroll
        for (std::uint32_t t = 0; t < Tile; ++t) {
            if (t >= valid_rows) break;
            const CudaQ8Block& xb = xbase[t * x_stride];
            int x1[8], x2[8];
            load_x_words(xb, x1, x2);
            int a1 = 0, a2 = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                a1 = __dp4a(w[j], x1[j], a1);
                a2 = __dp4a(w[j], x2[j], a2);
            }
            const float sumx = xb.d1 * static_cast<float>(xb.sum1_lo + xb.sum1_hi) +
                               xb.d2 * static_cast<float>(xb.sum2_lo + xb.sum2_hi);
            acc[t] += sf * (xb.d1 * static_cast<float>(a1) + xb.d2 * static_cast<float>(a2)) -
                      mf * sumx;
        }
    } else if constexpr (Type == 14u) {
        const float d = gguf_half_at(b + 208);
        const std::uint32_t n = (c >> 2u) << 7u;
        const std::uint32_t g = c & 3u;
        const unsigned char* ql = b + (n >> 1u) + ((g & 1u) ? 32u : 0u);
        const unsigned char* qh = b + 128u + (n >> 2u);
        const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(b + 192u);
        const std::uint32_t sc_base = ((n >> 7u) << 3u) + g * 2u;
        const std::uint32_t shift = g * 2u;
        const bool high_nib = g >= 2u;
        int w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned int qlw = ld_u32_2a(ql + j * 4);
            const unsigned int qhw = ld_u32_2a(qh + j * 4);
            const unsigned int nib = high_nib ? ((qlw >> 4u) & 0x0F0F0F0Fu)
                                              : (qlw & 0x0F0F0F0Fu);
            const unsigned int hb = (qhw >> shift) & 0x03030303u;
            w[j] = static_cast<int>(nib | (hb << 4u));
        }
        const float s_lo = static_cast<float>(sc[sc_base + 0u]);
        const float s_hi = static_cast<float>(sc[sc_base + 1u]);
        const float d_lo = d * s_lo;
        const float d_hi = d * s_hi;
#pragma unroll
        for (std::uint32_t t = 0; t < Tile; ++t) {
            if (t >= valid_rows) break;
            const CudaQ8Block& xb = xbase[t * x_stride];
            int x1[8], x2[8];
            load_x_words(xb, x1, x2);
            int d1_lo = 0, d2_lo = 0, d1_hi = 0, d2_hi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < 4) {
                    d1_lo = __dp4a(w[j], x1[j], d1_lo);
                    d2_lo = __dp4a(w[j], x2[j], d2_lo);
                } else {
                    d1_hi = __dp4a(w[j], x1[j], d1_hi);
                    d2_hi = __dp4a(w[j], x2[j], d2_hi);
                }
            }
            const float x_lo = xb.d1 * static_cast<float>(xb.sum1_lo) +
                               xb.d2 * static_cast<float>(xb.sum2_lo);
            const float x_hi = xb.d1 * static_cast<float>(xb.sum1_hi) +
                               xb.d2 * static_cast<float>(xb.sum2_hi);
            acc[t] += d_lo * (xb.d1 * static_cast<float>(d1_lo) +
                              xb.d2 * static_cast<float>(d2_lo) - 32.0f * x_lo) +
                      d_hi * (xb.d1 * static_cast<float>(d1_hi) +
                              xb.d2 * static_cast<float>(d2_hi) - 32.0f * x_hi);
        }
    } else if constexpr (Type == 8u) {
        const float d = gguf_half_at(b);
        int w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[j] = static_cast<int>(ld_u32_2a(b + 2u + j * 4u));
        }
#pragma unroll
        for (std::uint32_t t = 0; t < Tile; ++t) {
            if (t >= valid_rows) break;
            const CudaQ8Block& xb = xbase[t * x_stride];
            int x1[8], x2[8];
            load_x_words(xb, x1, x2);
            int a1 = 0, a2 = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                a1 = __dp4a(w[j], x1[j], a1);
                a2 = __dp4a(w[j], x2[j], a2);
            }
            acc[t] += d * (xb.d1 * static_cast<float>(a1) + xb.d2 * static_cast<float>(a2));
        }
    } else if constexpr (Type == 2u) {
        const float d = gguf_half_at(b);
        int w_lo[4], w_hi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int w = ld_u32_2a(b + 2u + j * 4u);
            w_lo[j] = static_cast<int>(w & 0x0F0F0F0Fu);
            w_hi[j] = static_cast<int>((w >> 4u) & 0x0F0F0F0Fu);
        }
#pragma unroll
        for (std::uint32_t t = 0; t < Tile; ++t) {
            if (t >= valid_rows) break;
            const CudaQ8Block& xb = xbase[t * x_stride];
            int x1[8], x2[8];
            load_x_words(xb, x1, x2);
            int a1 = 0, a2 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a1 = __dp4a(w_lo[j], x1[j], a1);
                a1 = __dp4a(w_hi[j], x1[j + 4], a1);
                a2 = __dp4a(w_lo[j], x2[j], a2);
                a2 = __dp4a(w_hi[j], x2[j + 4], a2);
            }
            const float sumx = xb.d1 * static_cast<float>(xb.sum1_lo + xb.sum1_hi) +
                               xb.d2 * static_cast<float>(xb.sum2_lo + xb.sum2_hi);
            acc[t] += d * (xb.d1 * static_cast<float>(a1) + xb.d2 * static_cast<float>(a2) -
                          8.0f * sumx);
        }
    } else if constexpr (Type == 6u) {
        const float d = gguf_half_at(b);
        const unsigned int qhb = ld_u32_2a(b + 2u);
        int w_lo[4], w_hi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int w = ld_u32_2a(b + 6u + j * 4u);
            w_lo[j] = static_cast<int>((w & 0x0F0F0F0Fu) |
                                       spread_high_bit5(qhb >> (4u * j)));
            w_hi[j] = static_cast<int>(((w >> 4u) & 0x0F0F0F0Fu) |
                                       spread_high_bit5(qhb >> (16u + 4u * j)));
        }
#pragma unroll
        for (std::uint32_t t = 0; t < Tile; ++t) {
            if (t >= valid_rows) break;
            const CudaQ8Block& xb = xbase[t * x_stride];
            int x1[8], x2[8];
            load_x_words(xb, x1, x2);
            int a1 = 0, a2 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a1 = __dp4a(w_lo[j], x1[j], a1);
                a1 = __dp4a(w_hi[j], x1[j + 4], a1);
                a2 = __dp4a(w_lo[j], x2[j], a2);
                a2 = __dp4a(w_hi[j], x2[j + 4], a2);
            }
            const float sumx = xb.d1 * static_cast<float>(xb.sum1_lo + xb.sum1_hi) +
                               xb.d2 * static_cast<float>(xb.sum2_lo + xb.sum2_hi);
            acc[t] += d * (xb.d1 * static_cast<float>(a1) + xb.d2 * static_cast<float>(a2) -
                          16.0f * sumx);
        }
    }
}

__device__ __forceinline__ float reduce_row8(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 8);
    return v;
}

template <std::uint32_t Type, std::uint32_t Tile>
__global__ void linear_gguf_mmvq_kernel(const unsigned char* __restrict__ w,
                                        const float* __restrict__ bias,
                                        const CudaQ8Block* __restrict__ xq,
                                        __half* __restrict__ y,
                                        CudaGgufLinearParams p) {
    constexpr std::uint32_t kWarpsPerBlock = 4u;
    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row_in_warp = lane >> 3u;
    const std::uint32_t chunk = lane & 7u;
    const std::uint32_t row = (blockIdx.x * kWarpsPerBlock + warp) * 4u + row_in_warp;
    if (row >= p.out_features) return;
    const std::uint32_t chunks_per_row = p.in_features >> 5u;
    constexpr std::uint32_t chunks_per_block =
        (Type == 12u || Type == 13u || Type == 14u) ? 8u : 1u;
    const std::uint32_t b0 = blockIdx.y * Tile;
    const unsigned char* row_ptr =
        w + static_cast<std::uint64_t>(row) * p.row_stride_bytes;
    float acc[Tile];
#pragma unroll
    for (std::uint32_t t = 0; t < Tile; ++t) acc[t] = 0.0f;
    for (std::uint32_t idx = chunk; idx < chunks_per_row; idx += 8u) {
        const std::uint32_t blk = idx / chunks_per_block;
        const std::uint32_t chunk_in_blk = idx % chunks_per_block;
        const unsigned char* b = row_ptr + static_cast<std::uint64_t>(blk) * p.block_bytes;
#pragma unroll
        for (std::uint32_t t = 0; t < Tile; ++t) {
            const std::uint32_t row_x = b0 + t;
            if (Tile > 1u && row_x >= p.batch_rows) continue;
            const CudaQ8Block& xb =
                xq[static_cast<std::size_t>(row_x) * chunks_per_row + idx];
            acc[t] += mmvq_chunk_contrib<Type>(b, chunk_in_blk, xb);
        }
    }
    const float bv = p.has_bias ? bias[row] : 0.0f;
#pragma unroll
    for (std::uint32_t t = 0; t < Tile; ++t) {
        const std::uint32_t row_x = b0 + t;
        if (Tile > 1u && row_x >= p.batch_rows) continue;
        const float sum = reduce_row8(acc[t]);
        if (chunk == 0u) {
            y[static_cast<std::size_t>(row_x) * p.out_features + row] =
                __float2half(sum + bv);
        }
    }
}

template <std::uint32_t Type, std::uint32_t Tile>
__global__ void lm_head_gguf_mmvq_kernel(const unsigned char* __restrict__ w,
                                         const CudaQ8Block* __restrict__ xq,
                                         float* __restrict__ logits,
                                         CudaGgufLmHeadParams p) {
    constexpr std::uint32_t kWarpsPerBlock = 4u;
    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row_in_warp = lane >> 3u;
    const std::uint32_t chunk = lane & 7u;
    const std::uint32_t row = (blockIdx.x * kWarpsPerBlock + warp) * 4u + row_in_warp;
    if (row >= p.vocab_size) return;
    const std::uint32_t chunks_per_row = p.hidden_size >> 5u;
    constexpr std::uint32_t chunks_per_block =
        (Type == 12u || Type == 13u || Type == 14u) ? 8u : 1u;
    const std::uint32_t b0 = blockIdx.y * Tile;
    const unsigned char* row_ptr =
        w + static_cast<std::uint64_t>(row) * p.row_stride_bytes;
    float acc[Tile];
#pragma unroll
    for (std::uint32_t t = 0; t < Tile; ++t) acc[t] = 0.0f;
    for (std::uint32_t idx = chunk; idx < chunks_per_row; idx += 8u) {
        const std::uint32_t blk = idx / chunks_per_block;
        const std::uint32_t chunk_in_blk = idx % chunks_per_block;
        const unsigned char* b = row_ptr + static_cast<std::uint64_t>(blk) * p.block_bytes;
#pragma unroll
        for (std::uint32_t t = 0; t < Tile; ++t) {
            const std::uint32_t row_x = b0 + t;
            if (Tile > 1u && row_x >= p.num_seqs) continue;
            const CudaQ8Block& xb =
                xq[static_cast<std::size_t>(row_x) * chunks_per_row + idx];
            acc[t] += mmvq_chunk_contrib<Type>(b, chunk_in_blk, xb);
        }
    }
#pragma unroll
    for (std::uint32_t t = 0; t < Tile; ++t) {
        const std::uint32_t row_x = b0 + t;
        if (Tile > 1u && row_x >= p.num_seqs) continue;
        const float sum = reduce_row8(acc[t]);
        if (chunk == 0u) {
            logits[static_cast<std::size_t>(row_x) * p.vocab_size + row] = sum;
        }
    }
}

template <std::uint32_t Type, std::uint32_t Tile>
__global__ void linear_gguf_mmvq_multi_kernel(const unsigned char* __restrict__ w,
                                              const float* __restrict__ bias,
                                              const CudaQ8Block* __restrict__ xq,
                                              __half* __restrict__ y,
                                              CudaGgufLinearParams p) {
    constexpr std::uint32_t kWarpsPerBlock = 4u;
    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row_in_warp = lane >> 3u;
    const std::uint32_t chunk = lane & 7u;
    const std::uint32_t row = (blockIdx.x * kWarpsPerBlock + warp) * 4u + row_in_warp;
    if (row >= p.out_features) return;
    const std::uint32_t chunks_per_row = p.in_features >> 5u;
    constexpr std::uint32_t chunks_per_block =
        (Type == 12u || Type == 13u || Type == 14u) ? 8u : 1u;
    const std::uint32_t b0 = blockIdx.y * Tile;
    if (b0 >= p.batch_rows) return;
    const std::uint32_t valid_rows =
        min(Tile, p.batch_rows - b0);
    const unsigned char* row_ptr =
        w + static_cast<std::uint64_t>(row) * p.row_stride_bytes;
    const CudaQ8Block* xq_b0 = xq + static_cast<std::size_t>(b0) * chunks_per_row;
    float acc[Tile];
#pragma unroll
    for (std::uint32_t t = 0; t < Tile; ++t) acc[t] = 0.0f;
    for (std::uint32_t idx = chunk; idx < chunks_per_row; idx += 8u) {
        const std::uint32_t blk = idx / chunks_per_block;
        const std::uint32_t chunk_in_blk = idx % chunks_per_block;
        const unsigned char* b = row_ptr + static_cast<std::uint64_t>(blk) * p.block_bytes;
        mmvq_chunk_multi<Type, Tile>(b, chunk_in_blk, xq_b0 + idx, chunks_per_row,
                                     valid_rows, acc);
    }
    const float bv = p.has_bias ? bias[row] : 0.0f;
#pragma unroll
    for (std::uint32_t t = 0; t < Tile; ++t) {
        if (t >= valid_rows) break;
        const float sum = reduce_row8(acc[t]);
        if (chunk == 0u) {
            y[static_cast<std::size_t>(b0 + t) * p.out_features + row] =
                __float2half(sum + bv);
        }
    }
}

template <std::uint32_t Type, std::uint32_t Tile>
__global__ void lm_head_gguf_mmvq_multi_kernel(const unsigned char* __restrict__ w,
                                               const CudaQ8Block* __restrict__ xq,
                                               float* __restrict__ logits,
                                               CudaGgufLmHeadParams p) {
    constexpr std::uint32_t kWarpsPerBlock = 4u;
    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row_in_warp = lane >> 3u;
    const std::uint32_t chunk = lane & 7u;
    const std::uint32_t row = (blockIdx.x * kWarpsPerBlock + warp) * 4u + row_in_warp;
    if (row >= p.vocab_size) return;
    const std::uint32_t chunks_per_row = p.hidden_size >> 5u;
    constexpr std::uint32_t chunks_per_block =
        (Type == 12u || Type == 13u || Type == 14u) ? 8u : 1u;
    const std::uint32_t b0 = blockIdx.y * Tile;
    if (b0 >= p.num_seqs) return;
    const std::uint32_t valid_rows = min(Tile, p.num_seqs - b0);
    const unsigned char* row_ptr =
        w + static_cast<std::uint64_t>(row) * p.row_stride_bytes;
    const CudaQ8Block* xq_b0 = xq + static_cast<std::size_t>(b0) * chunks_per_row;
    float acc[Tile];
#pragma unroll
    for (std::uint32_t t = 0; t < Tile; ++t) acc[t] = 0.0f;
    for (std::uint32_t idx = chunk; idx < chunks_per_row; idx += 8u) {
        const std::uint32_t blk = idx / chunks_per_block;
        const std::uint32_t chunk_in_blk = idx % chunks_per_block;
        const unsigned char* b = row_ptr + static_cast<std::uint64_t>(blk) * p.block_bytes;
        mmvq_chunk_multi<Type, Tile>(b, chunk_in_blk, xq_b0 + idx, chunks_per_row,
                                     valid_rows, acc);
    }
#pragma unroll
    for (std::uint32_t t = 0; t < Tile; ++t) {
        if (t >= valid_rows) break;
        const float sum = reduce_row8(acc[t]);
        if (chunk == 0u) {
            logits[static_cast<std::size_t>(b0 + t) * p.vocab_size + row] = sum;
        }
    }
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
    if (p.type == 10u || p.type == 11u || p.type == 12u || p.type == 13u || p.type == 14u ||
        p.type == 23u) {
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


bool gguf_mmvq_supported(std::uint32_t type) noexcept {
    return type == 12u || type == 13u || type == 14u || type == 8u || type == 2u || type == 6u;
}

void launch_quantize_x_q8(const void* x_f16, CudaQ8Block* out, std::uint32_t batch_rows,
                          std::uint32_t in_features, cudaStream_t stream) {
    if (!x_f16 || !out || batch_rows == 0u || in_features < 32u || (in_features & 31u) != 0u)
        return;
    const std::uint32_t chunks_per_row = in_features >> 5u;
    const std::uint32_t total_chunks = batch_rows * chunks_per_row;
    const std::uint32_t threads = 128u;
    const std::uint32_t warps_per_block = threads / 32u;
    const std::uint32_t blocks = (total_chunks + warps_per_block - 1u) / warps_per_block;
    quantize_x_q8_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __half*>(x_f16), out, total_chunks, chunks_per_row);
}

void launch_linear_gguf_q8(const void* w, const float* bias, const CudaQ8Block* xq,
                           void* y_f16, const CudaGgufLinearParams& p,
                           cudaStream_t stream) {
    if (!w || !xq || !y_f16 || p.out_features == 0u || p.batch_rows == 0u) return;
    const auto* wb = static_cast<const unsigned char*>(w);
    auto* yb = static_cast<__half*>(y_f16);
    const std::uint32_t warps_per_block = 4u;
    const std::uint32_t rows_per_block = warps_per_block * 4u;
    const std::uint32_t gx = (p.out_features + rows_per_block - 1u) / rows_per_block;
    auto run_multi = [&](auto tag_type, auto tag_tile) {
        constexpr std::uint32_t Type = decltype(tag_type)::value;
        constexpr std::uint32_t Tile = decltype(tag_tile)::value;
        const std::uint32_t gy = (p.batch_rows + Tile - 1u) / Tile;
        linear_gguf_mmvq_multi_kernel<Type, Tile><<<dim3(gx, gy, 1u), 128u, 0, stream>>>(
            wb, bias, xq, yb, p);
    };
    auto run_type = [&](auto tag_type) {
        constexpr std::uint32_t Type = decltype(tag_type)::value;
        if (p.batch_rows == 1u) {
            linear_gguf_mmvq_kernel<Type, 1u><<<dim3(gx, 1u, 1u), 128u, 0, stream>>>(
                wb, bias, xq, yb, p);
        } else if (p.batch_rows <= 4u) {
            run_multi(tag_type, std::integral_constant<std::uint32_t, 4u>{});
        } else if (p.batch_rows <= 8u) {
            run_multi(tag_type, std::integral_constant<std::uint32_t, 8u>{});
        } else {
            run_multi(tag_type, std::integral_constant<std::uint32_t, 16u>{});
        }
    };
    switch (p.type) {
        case 12u: run_type(std::integral_constant<std::uint32_t, 12u>{}); break;
        case 13u: run_type(std::integral_constant<std::uint32_t, 13u>{}); break;
        case 14u: run_type(std::integral_constant<std::uint32_t, 14u>{}); break;
        case 8u: run_type(std::integral_constant<std::uint32_t, 8u>{}); break;
        case 2u: run_type(std::integral_constant<std::uint32_t, 2u>{}); break;
        case 6u: run_type(std::integral_constant<std::uint32_t, 6u>{}); break;
        default: break;
    }
}

void launch_lm_head_gguf_q8(const void* w, const CudaQ8Block* xq, float* logits,
                            const CudaGgufLmHeadParams& p, cudaStream_t stream) {
    if (!w || !xq || !logits || p.vocab_size == 0u || p.num_seqs == 0u) return;
    const auto* wb = static_cast<const unsigned char*>(w);
    const std::uint32_t warps_per_block = 4u;
    const std::uint32_t rows_per_block = warps_per_block * 4u;
    const std::uint32_t gx = (p.vocab_size + rows_per_block - 1u) / rows_per_block;
    auto run_multi = [&](auto tag_type, auto tag_tile) {
        constexpr std::uint32_t Type = decltype(tag_type)::value;
        constexpr std::uint32_t Tile = decltype(tag_tile)::value;
        const std::uint32_t gy = (p.num_seqs + Tile - 1u) / Tile;
        lm_head_gguf_mmvq_multi_kernel<Type, Tile><<<dim3(gx, gy, 1u), 128u, 0, stream>>>(
            wb, xq, logits, p);
    };
    auto run_type = [&](auto tag_type) {
        constexpr std::uint32_t Type = decltype(tag_type)::value;
        if (p.num_seqs == 1u) {
            lm_head_gguf_mmvq_kernel<Type, 1u><<<dim3(gx, 1u, 1u), 128u, 0, stream>>>(
                wb, xq, logits, p);
        } else if (p.num_seqs <= 4u) {
            run_multi(tag_type, std::integral_constant<std::uint32_t, 4u>{});
        } else if (p.num_seqs <= 8u) {
            run_multi(tag_type, std::integral_constant<std::uint32_t, 8u>{});
        } else {
            run_multi(tag_type, std::integral_constant<std::uint32_t, 16u>{});
        }
    };
    switch (p.type) {
        case 12u: run_type(std::integral_constant<std::uint32_t, 12u>{}); break;
        case 13u: run_type(std::integral_constant<std::uint32_t, 13u>{}); break;
        case 14u: run_type(std::integral_constant<std::uint32_t, 14u>{}); break;
        case 8u: run_type(std::integral_constant<std::uint32_t, 8u>{}); break;
        case 2u: run_type(std::integral_constant<std::uint32_t, 2u>{}); break;
        case 6u: run_type(std::integral_constant<std::uint32_t, 6u>{}); break;
        default: break;
    }
}

namespace {

template <std::uint32_t Type>
__global__ void moe_fused_gate_up_silu_q8_kernel(const void* const* __restrict__ gate_ptrs,
                                                 const void* const* __restrict__ up_ptrs,
                                                 const std::int32_t* __restrict__ expert_ids,
                                                 const CudaQ8Block* __restrict__ xq,
                                                 __half* __restrict__ out_f16,
                                                 CudaGgufMoeParams p) {
    constexpr std::uint32_t kWarpsPerBlock = 4u;
    constexpr std::uint32_t kMaxSmemChunks = 64u; // Covers hidden_size <= 2048 (6 KiB smem)
    __shared__ CudaQ8Block s_xq[kMaxSmemChunks];

    const std::uint32_t k = blockIdx.y;
    const std::uint32_t tok = blockIdx.z;
    const std::uint32_t pair = tok * p.active_k + k;
    const std::uint32_t chunks_per_row = p.in_features >> 5u;
    const CudaQ8Block* xtok = xq + static_cast<std::size_t>(tok) * chunks_per_row;
    const bool use_smem = (chunks_per_row <= kMaxSmemChunks);
    if (use_smem) {
        // Cooperative coalesced copy of xq into shared memory (128 threads, 96B blocks)
        const std::uint32_t total_u4 = chunks_per_row * (sizeof(CudaQ8Block) / 16u);
        const uint4* src4 = reinterpret_cast<const uint4*>(xtok);
        uint4* dst4 = reinterpret_cast<uint4*>(s_xq);
        for (std::uint32_t i = threadIdx.x; i < total_u4; i += 128u) {
            dst4[i] = src4[i];
        }
        __syncthreads();
    }

    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row_in_warp = lane >> 3u;
    const std::uint32_t chunk = lane & 7u;
    const std::uint32_t row = (blockIdx.x * kWarpsPerBlock + warp) * 4u + row_in_warp;
    if (k >= p.active_k || row >= p.out_features) return;

    const std::int32_t eid = expert_ids[pair];
    if (eid < 0 || static_cast<std::uint32_t>(eid) >= p.num_experts) {
        if (chunk == 0u) {
            out_f16[static_cast<std::size_t>(pair) * p.out_features + row] = __float2half(0.0f);
        }
        return;
    }
    const auto* gw = static_cast<const unsigned char*>(gate_ptrs[eid]) +
                     static_cast<std::size_t>(row) * p.row_stride_bytes;
    const auto* uw = static_cast<const unsigned char*>(up_ptrs[eid]) +
                     static_cast<std::size_t>(row) * p.row_stride_bytes;

    constexpr std::uint32_t chunks_per_block =
        (Type == 12u || Type == 13u || Type == 14u) ? 8u : 1u;
    const CudaQ8Block* x_base = use_smem ? s_xq : xtok;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (std::uint32_t idx = chunk; idx < chunks_per_row; idx += 8u) {
        const std::uint32_t blk = idx / chunks_per_block;
        const std::uint32_t chunk_in_blk = idx % chunks_per_block;
        const std::size_t boff = static_cast<std::size_t>(blk) * p.block_bytes;
        const CudaQ8Block& xb = x_base[idx];
        acc_g += mmvq_chunk_contrib<Type>(gw + boff, chunk_in_blk, xb);
        acc_u += mmvq_chunk_contrib<Type>(uw + boff, chunk_in_blk, xb);
    }
    const float g = reduce_row8(acc_g);
    const float u = reduce_row8(acc_u);
    if (chunk == 0u) {
        const float silu = g / (1.0f + __expf(-g));
        out_f16[static_cast<std::size_t>(pair) * p.out_features + row] = __float2half(silu * u);
    }
}

template <std::uint32_t Type>
__global__ void moe_grouped_down_q8_kernel(const void* const* __restrict__ down_ptrs,
                                           const std::int32_t* __restrict__ expert_ids,
                                           const CudaQ8Block* __restrict__ xq,
                                           __half* __restrict__ out_f16,
                                           CudaGgufMoeParams p) {
    constexpr std::uint32_t kWarpsPerBlock = 4u;
    constexpr std::uint32_t kMaxSmemChunks = 64u;
    __shared__ CudaQ8Block s_xq[kMaxSmemChunks];

    const std::uint32_t k = blockIdx.y;
    const std::uint32_t tok = blockIdx.z;
    const std::uint32_t pair = tok * p.active_k + k;
    const std::uint32_t chunks_per_row = p.in_features >> 5u;
    const CudaQ8Block* xrow = xq + static_cast<std::size_t>(pair) * chunks_per_row;
    const bool use_smem = (chunks_per_row <= kMaxSmemChunks);
    if (use_smem) {
        const std::uint32_t total_u4 = chunks_per_row * (sizeof(CudaQ8Block) / 16u);
        const uint4* src4 = reinterpret_cast<const uint4*>(xrow);
        uint4* dst4 = reinterpret_cast<uint4*>(s_xq);
        for (std::uint32_t i = threadIdx.x; i < total_u4; i += 128u) {
            dst4[i] = src4[i];
        }
        __syncthreads();
    }

    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row_in_warp = lane >> 3u;
    const std::uint32_t chunk = lane & 7u;
    const std::uint32_t row = (blockIdx.x * kWarpsPerBlock + warp) * 4u + row_in_warp;
    if (k >= p.active_k || row >= p.out_features) return;

    const std::int32_t eid = expert_ids[pair];
    if (eid < 0 || static_cast<std::uint32_t>(eid) >= p.num_experts) {
        if (chunk == 0u) {
            out_f16[static_cast<std::size_t>(pair) * p.out_features + row] = __float2half(0.0f);
        }
        return;
    }
    const auto* dw = static_cast<const unsigned char*>(down_ptrs[eid]) +
                     static_cast<std::size_t>(row) * p.row_stride_bytes;
    constexpr std::uint32_t chunks_per_block =
        (Type == 12u || Type == 13u || Type == 14u) ? 8u : 1u;
    const CudaQ8Block* x_base = use_smem ? s_xq : xrow;
    float acc = 0.0f;
    for (std::uint32_t idx = chunk; idx < chunks_per_row; idx += 8u) {
        const std::uint32_t blk = idx / chunks_per_block;
        const std::uint32_t chunk_in_blk = idx % chunks_per_block;
        const std::size_t boff = static_cast<std::size_t>(blk) * p.block_bytes;
        acc += mmvq_chunk_contrib<Type>(dw + boff, chunk_in_blk, x_base[idx]);
    }
    const float sum = reduce_row8(acc);
    if (chunk == 0u) {
        out_f16[static_cast<std::size_t>(pair) * p.out_features + row] = __float2half(sum);
    }
}

__global__ void moe_weighted_reduce_deterministic_f16_kernel(
    const __half* __restrict__ expert_outs,
    const float* __restrict__ topk_weights,
    __half* __restrict__ out_accum,
    std::uint32_t active_k,
    std::uint32_t hidden_size,
    std::uint32_t add_to_existing) {
    const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t tok = blockIdx.y;
    if (col >= hidden_size) return;
    const __half* e_tok =
        expert_outs + static_cast<std::size_t>(tok) * active_k * hidden_size;
    const float* w_tok = topk_weights + static_cast<std::size_t>(tok) * active_k;
    __half* o_tok = out_accum + static_cast<std::size_t>(tok) * hidden_size;
    float sum = add_to_existing ? __half2float(o_tok[col]) : 0.0f;
    for (std::uint32_t k = 0u; k < active_k; ++k) {
        sum += w_tok[k] * __half2float(e_tok[static_cast<std::size_t>(k) * hidden_size + col]);
    }
    o_tok[col] = __float2half(sum);
}

}  // namespace

bool gguf_moe_fused_supported(std::uint32_t type) noexcept {
    return gguf_mmvq_supported(type);
}

void launch_moe_fused_gate_up_silu_q8(const void* const* gate_ptrs,
                                      const void* const* up_ptrs,
                                      const std::int32_t* expert_ids,
                                      const CudaQ8Block* xq,
                                      void* out_f16,
                                      const CudaGgufMoeParams& p,
                                      cudaStream_t stream,
                                      std::uint32_t num_tokens) {
    if (!gate_ptrs || !up_ptrs || !expert_ids || !xq || !out_f16 ||
        p.active_k == 0u || p.out_features == 0u || (p.in_features & 31u) != 0u ||
        num_tokens == 0u) {
        return;
    }
    const dim3 grid((p.out_features + 15u) / 16u, p.active_k, num_tokens);
    auto* yb = static_cast<__half*>(out_f16);
    switch (p.type) {
        case 12u: moe_fused_gate_up_silu_q8_kernel<12u><<<grid, 128u, 0, stream>>>(gate_ptrs, up_ptrs, expert_ids, xq, yb, p); break;
        case 13u: moe_fused_gate_up_silu_q8_kernel<13u><<<grid, 128u, 0, stream>>>(gate_ptrs, up_ptrs, expert_ids, xq, yb, p); break;
        case 14u: moe_fused_gate_up_silu_q8_kernel<14u><<<grid, 128u, 0, stream>>>(gate_ptrs, up_ptrs, expert_ids, xq, yb, p); break;
        case 8u:  moe_fused_gate_up_silu_q8_kernel<8u><<<grid, 128u, 0, stream>>>(gate_ptrs, up_ptrs, expert_ids, xq, yb, p); break;
        case 2u:  moe_fused_gate_up_silu_q8_kernel<2u><<<grid, 128u, 0, stream>>>(gate_ptrs, up_ptrs, expert_ids, xq, yb, p); break;
        case 6u:  moe_fused_gate_up_silu_q8_kernel<6u><<<grid, 128u, 0, stream>>>(gate_ptrs, up_ptrs, expert_ids, xq, yb, p); break;
        default: break;
    }
}

void launch_moe_grouped_down_q8(const void* const* down_ptrs,
                                const std::int32_t* expert_ids,
                                const CudaQ8Block* xq,
                                void* out_f16,
                                const CudaGgufMoeParams& p,
                                cudaStream_t stream,
                                std::uint32_t num_tokens) {
    if (!down_ptrs || !expert_ids || !xq || !out_f16 ||
        p.active_k == 0u || p.out_features == 0u || (p.in_features & 31u) != 0u ||
        num_tokens == 0u) {
        return;
    }
    const dim3 grid((p.out_features + 15u) / 16u, p.active_k, num_tokens);
    auto* yb = static_cast<__half*>(out_f16);
    switch (p.type) {
        case 12u: moe_grouped_down_q8_kernel<12u><<<grid, 128u, 0, stream>>>(down_ptrs, expert_ids, xq, yb, p); break;
        case 13u: moe_grouped_down_q8_kernel<13u><<<grid, 128u, 0, stream>>>(down_ptrs, expert_ids, xq, yb, p); break;
        case 14u: moe_grouped_down_q8_kernel<14u><<<grid, 128u, 0, stream>>>(down_ptrs, expert_ids, xq, yb, p); break;
        case 8u:  moe_grouped_down_q8_kernel<8u><<<grid, 128u, 0, stream>>>(down_ptrs, expert_ids, xq, yb, p); break;
        case 2u:  moe_grouped_down_q8_kernel<2u><<<grid, 128u, 0, stream>>>(down_ptrs, expert_ids, xq, yb, p); break;
        case 6u:  moe_grouped_down_q8_kernel<6u><<<grid, 128u, 0, stream>>>(down_ptrs, expert_ids, xq, yb, p); break;
        default: break;
    }
}

void launch_moe_weighted_reduce_deterministic_f16(const void* expert_outs_f16,
                                                  const float* topk_weights,
                                                  void* out_accum_f16,
                                                  std::uint32_t active_k,
                                                  std::uint32_t hidden_size,
                                                  bool add_to_existing,
                                                  cudaStream_t stream,
                                                  std::uint32_t num_tokens) {
    if (!expert_outs_f16 || !topk_weights || !out_accum_f16 || hidden_size == 0u ||
        num_tokens == 0u) return;
    const dim3 grid((hidden_size + 255u) / 256u, num_tokens, 1u);
    moe_weighted_reduce_deterministic_f16_kernel<<<grid, 256u, 0, stream>>>(
        static_cast<const __half*>(expert_outs_f16), topk_weights,
        static_cast<__half*>(out_accum_f16), active_k, hidden_size,
        add_to_existing ? 1u : 0u);
}


}  // namespace udf::backends::cuda_kernels
