#pragma once
// Auto-generated from backends/src/metal/metal_kernels.metal by scripts/embed_metal_kernels.py
// SHA-256: 05d6d6c8d1308c13a96f3cd93b330e36add4d695db0c37c1b15fae7186a24d89

#include <string>

namespace udf::backends::detail {

inline constexpr const char* kMetalKernelsSourcePart1 = R"UDF_METAL_SRC(#include <metal_stdlib>
using namespace metal;

struct EmbedParams {
    uint num_tokens;
    uint hidden_size;
    uint vocab_size;
    uint pad0;
};

struct RmsNormParams {
    uint rows;
    uint hidden_size;
    float eps;
    uint mode; // 0 = x->out, 1 = residual+=x then norm(residual)->out, 2 = read x, mirror->residual, norm(x)->out
};

struct QuantLinearParams {
    uint in_features;
    uint out_features;
    uint group_size;
    uint num_groups;
    uint batch_rows;
    uint asymmetric;
    uint has_bias;
    uint k_packs; // in_features / 8
};

struct MoeQuantLinearParams {
    uint in_features;
    uint out_features;
    uint group_size;
    uint num_groups;
    uint total_slots; // num_tokens * top_k
    uint top_k;
    uint asymmetric;
    uint has_bias;
    uint k_packs;
    uint x_per_slot; // 0 = x indexed by slot/top_k (gate/up), 1 = x indexed by slot (down)
    uint w_stride_words;
    uint sz_stride_elems; // scales/qzeros stride per expert in elements
};

struct QkNormRopeParams {
    uint num_tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint block_size;
    uint max_blocks_per_seq;
    uint has_q_norm;
    uint has_k_norm;
    float rope_theta;
    float rms_eps;
    uint arena_v_half_elems;
    uint use_arena_kv;
    uint has_inv_freq;
};

struct PagedAttnParams {
    uint num_tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint block_size;
    uint max_blocks_per_seq;
    float inv_sqrt_d;
    uint arena_v_half_elems;
    uint use_arena_kv;
    uint pad0;
};

struct ElementwiseParams {
    uint count;
    uint hidden_size;
    uint top_k;
    uint num_experts;
    uint norm_topk_prob;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct LmHeadParams {
    uint vocab_size;
    uint hidden_size;
    uint num_seqs;
    uint pad0;
};

struct SampleCandidate {
    float val;
    int idx;
};

struct SampleParams {
    uint vocab_size;
    uint num_stages; // stage1 workgroup count
    uint top_k;      // effective K for stage1/stage2
    uint seq_idx;
    float inv_temp;
    float top_p;
    float rep_penalty;
    uint history_len;
};

// -----------------------------------------------------------------------------
// 1. Token Embedding Lookup (FP16)
// -----------------------------------------------------------------------------
kernel void udf_embed_tokens_f16(device const half* embed_table [[buffer(0)]],
                                 device const int* token_ids [[buffer(1)]],
                                 device half* hidden_out [[buffer(2)]],
                                 constant EmbedParams& p [[buffer(3)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.hidden_size || t >= p.num_tokens) {
        return;
    }
    const int tid = token_ids[t];
    half v = half(0.0h);
    if (tid >= 0 && uint(tid) < p.vocab_size) {
        v = embed_table[ulong(uint(tid)) * p.hidden_size + c];
    }
    hidden_out[ulong(t) * p.hidden_size + c] = v;
}

// -----------------------------------------------------------------------------
// 2. Fused RMSNorm + Residual Add (FP16 IO, FP32 Accum)
// -----------------------------------------------------------------------------
kernel void udf_rmsnorm_residual_f16(device const half* x [[buffer(0)]],
                                     device half* residual [[buffer(1)]],
                                     device const float* norm_w [[buffer(2)]],
                                     device half* out [[buffer(3)]],
                                     constant RmsNormParams& p [[buffer(4)]],
                                     uint tg_id [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg_id [[simdgroup_index_in_threadgroup]]) {
    if (tg_id >= p.rows) {
        return;
    }
    const ulong base = ulong(tg_id) * p.hidden_size;
    threadgroup float sg_sums[8];

    float local_ss = 0.0f;
    for (uint c = tid; c < p.hidden_size; c += 256u) {
        float v = float(x[base + c]);
        if (p.mode == 1u) {
            v += float(residual[base + c]);
            residual[base + c] = half(v);
        } else if (p.mode == 2u) {
            residual[base + c] = half(v);
        }
        local_ss += v * v;
    }

    const float sg_sum = simd_sum(local_ss);
    if (lane == 0u) {
        sg_sums[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float val = (lane < 8u) ? sg_sums[lane] : 0.0f;
        const float total_ss = simd_sum(val);
        if (lane == 0u) {
            sg_sums[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_sums[0];
    device const half* src = (p.mode == 0u) ? x : residual;
    for (uint c = tid; c < p.hidden_size; c += 256u) {
        const float v = float(src[base + c]);
        out[base + c] = half(v * inv_rms * norm_w[c]);
    }
}

// -----------------------------------------------------------------------------
// 3. Quantized W4A16 GEMV / GEMM (Decode M=1, M<=8, Prefill M>8)
// -----------------------------------------------------------------------------
kernel void udf_linear_w4a16_decode_m1(device const uint* w_u32 [[buffer(0)]],
                                       device const half* scales_f16 [[buffer(1)]],
                                       device const uchar* qzeros_u8 [[buffer(2)]],
                                       device const float* bias_f32 [[buffer(3)]],
                                       device const half* x [[buffer(4)]],
                                       device half* y [[buffer(5)]],
                                       constant QuantLinearParams& p [[buffer(6)]],
                                       uint tg_id [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint sub = lane >> 4;
    const uint sl = lane & 15u;
    const uint r0 = (tg_id * 4u + sg_id) * 4u + sub * 2u;
    if (r0 >= p.out_features) {
        return;
    }
    const bool has1 = (r0 + 1u) < p.out_features;
    const uint packs_per_group = p.group_size / 8u;

    device const uint* wr0 = w_u32 + ulong(r0) * p.k_packs;
    device const half* sr0 = scales_f16 + ulong(r0) * p.num_groups;
    device const uchar* zr0 = qzeros_u8 + ulong(r0) * p.num_groups;
    device const uint* wr1 = w_u32 + ulong(r0 + 1u) * p.k_packs;
    device const half* sr1 = scales_f16 + ulong(r0 + 1u) * p.num_groups;
    device const uchar* zr1 = qzeros_u8 + ulong(r0 + 1u) * p.num_groups;

    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint g = 0u; g < p.num_groups; ++g) {
        const half sc0 = sr0[g];
        const half zp0 = p.asymmetric ? half(zr0[g]) : half(8.0h);
        const half sc1 = has1 ? sr1[g] : half(0.0h);
        const half zp1 = (has1 && p.asymmetric) ? half(zr1[g]) : half(8.0h);

        for (uint p_in_g = sl; p_in_g < packs_per_group; p_in_g += 16u) {
            const uint k_pk = g * packs_per_group + p_in_g;
            const uint k0 = k_pk * 8u;
            const half4 hx0 = *(reinterpret_cast<device const half4*>(x + k0));
            const half4 hx1 = *(reinterpret_cast<device const half4*>(x + k0 + 4u));
            const half sx = (hx0.x + hx0.y + hx0.z + hx0.w) + (hx1.x + hx1.y + hx1.z + hx1.w);

            {
                const uint word = wr0[k_pk];
                const half4 w0 = half4(half(word & 0xFu), half((word >> 4) & 0xFu),
                                       half((word >> 8) & 0xFu), half((word >> 12) & 0xFu));
                const half4 w1 = half4(half((word >> 16) & 0xFu), half((word >> 20) & 0xFu),
                                       half((word >> 24) & 0xFu), half((word >> 28) & 0xFu));
                a0 += float(sc0) * float(dot(w0, hx0) + dot(w1, hx1) - zp0 * sx);
            }
            if (has1) {
                const uint word = wr1[k_pk];
                const half4 w0 = half4(half(word & 0xFu), half((word >> 4) & 0xFu),
                                       half((word >> 8) & 0xFu), half((word >> 12) & 0xFu));
                const half4 w1 = half4(half((word >> 16) & 0xFu), half((word >> 20) & 0xFu),
                                       half((word >> 24) & 0xFu), half((word >> 28) & 0xFu));
                a1 += float(sc1) * float(dot(w0, hx0) + dot(w1, hx1) - zp1 * sx);
            }
        }
    }

    a0 += simd_shuffle_xor(a0, 8);
    a0 += simd_shuffle_xor(a0, 4);
    a0 += simd_shuffle_xor(a0, 2);
    a0 += simd_shuffle_xor(a0, 1);

    a1 += simd_shuffle_xor(a1, 8);
    a1 += simd_shuffle_xor(a1, 4);
    a1 += simd_shuffle_xor(a1, 2);
    a1 += simd_shuffle_xor(a1, 1);

    if (sl == 0u) {
        y[r0] = half(a0 + (p.has_bias ? bias_f32[r0] : 0.0f));
        if (has1) {
            y[r0 + 1u] = half(a1 + (p.has_bias ? bias_f32[r0 + 1u] : 0.0f));
        }
    }
}

kernel void udf_linear_w4a16_decode_mb(device const uint* w_u32 [[buffer(0)]],
                                      device const half* scales_f16 [[buffer(1)]],
                                      device const uchar* qzeros_u8 [[buffer(2)]],
                                      device const float* bias_f32 [[buffer(3)]],
                                      device const half* x [[buffer(4)]],
                                      device half* y [[buffer(5)]],
                                      constant QuantLinearParams& p [[buffer(6)]],
                                      uint tg_id [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg_id [[simdgroup_index_in_threadgroup]]) {
    // Match M1's half arithmetic, group traversal and 16-lane reduction exactly,
    // while loading each packed weight/scale/zero only once for all batch rows.
    const uint sub = lane >> 4;
    const uint sl = lane & 15u;
    const uint r0 = (tg_id * 4u + sg_id) * 4u + sub * 2u;
    if (r0 >= p.out_features) return;
    const bool has1 = (r0 + 1u) < p.out_features;
    const uint packs_per_group = p.group_size / 8u;
    float a0[8], a1[8];
    for (uint b = 0u; b < p.batch_rows; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }
    for (uint g = 0u; g < p.num_groups; ++g) {
        const half sc0 = scales_f16[ulong(r0) * p.num_groups + g];
        const half zp0 = p.asymmetric ? half(qzeros_u8[ulong(r0) * p.num_groups + g]) : half(8.0h);
        const half sc1 = has1 ? scales_f16[ulong(r0 + 1u) * p.num_groups + g] : half(0.0h);
        const half zp1 = (has1 && p.asymmetric) ? half(qzeros_u8[ulong(r0 + 1u) * p.num_groups + g]) : half(8.0h);
        for (uint p_in_g = sl; p_in_g < packs_per_group; p_in_g += 16u) {
            const uint k_pk = g * packs_per_group + p_in_g;
            const uint k0 = k_pk * 8u;
            const uint word0 = w_u32[ulong(r0) * p.k_packs + k_pk];
            const uint word1 = has1 ? w_u32[ulong(r0 + 1u) * p.k_packs + k_pk] : 0u;
            const half4 wa0 = half4(half(word0 & 0xFu), half((word0 >> 4) & 0xFu),
                                    half((word0 >> 8) & 0xFu), half((word0 >> 12) & 0xFu));
            const half4 wa1 = half4(half((word0 >> 16) & 0xFu), half((word0 >> 20) & 0xFu),
                                    half((word0 >> 24) & 0xFu), half((word0 >> 28) & 0xFu));
            const half4 wb0 = half4(half(word1 & 0xFu), half((word1 >> 4) & 0xFu),
                                    half((word1 >> 8) & 0xFu), half((word1 >> 12) & 0xFu));
            const half4 wb1 = half4(half((word1 >> 16) & 0xFu), half((word1 >> 20) & 0xFu),
                                    half((word1 >> 24) & 0xFu), half((word1 >> 28) & 0xFu));
            for (uint b = 0u; b < p.batch_rows; ++b) {
                device const half* xb = x + ulong(b) * p.in_features + k0;
                const half4 hx0 = *(reinterpret_cast<device const half4*>(xb));
                const half4 hx1 = *(reinterpret_cast<device const half4*>(xb + 4u));
                const half sx = (hx0.x + hx0.y + hx0.z + hx0.w) + (hx1.x + hx1.y + hx1.z + hx1.w);
                a0[b] += float(sc0) * float(dot(wa0, hx0) + dot(wa1, hx1) - zp0 * sx);
                if (has1) a1[b] += float(sc1) * float(dot(wb0, hx0) + dot(wb1, hx1) - zp1 * sx);
            }
        }
    }
    for (uint b = 0u; b < p.batch_rows; ++b) {
        float sum0 = a0[b], sum1 = a1[b];
        sum0 += simd_shuffle_xor(sum0, 8);
        sum0 += simd_shuffle_xor(sum0, 4);
        sum0 += simd_shuffle_xor(sum0, 2);
        sum0 += simd_shuffle_xor(sum0, 1);
        sum1 += simd_shuffle_xor(sum1, 8);
        sum1 += simd_shuffle_xor(sum1, 4);
        sum1 += simd_shuffle_xor(sum1, 2);
        sum1 += simd_shuffle_xor(sum1, 1);
        if (sl == 0u) {
            y[ulong(b) * p.out_features + r0] = half(sum0 + (p.has_bias ? bias_f32[r0] : 0.0f));
            if (has1) y[ulong(b) * p.out_features + r0 + 1u] = half(sum1 + (p.has_bias ? bias_f32[r0 + 1u] : 0.0f));
        }
    }
}

kernel void udf_linear_w4a16_prefill(device const uint* w_u32 [[buffer(0)]],
                                     device const half* scales_f16 [[buffer(1)]],
                                     device const uchar* qzeros_u8 [[buffer(2)]],
                                     device const float* bias_f32 [[buffer(3)]],
                                     device const half* x [[buffer(4)]],
                                     device half* y [[buffer(5)]],
                                     constant QuantLinearParams& p [[buffer(6)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint2 tid2 [[thread_position_in_threadgroup]]) {
    const uint lx = tid2.x; // 0..15 output row within tile
    const uint ly = tid2.y; // 0..15 batch row within tile
    const uint tid_lin = ly * 16u + lx;

    const uint n_base = tgid.x * 16u;
    const uint m_base = tgid.y * 16u;

    threadgroup half sh_x[16][64];
    threadgroup half sh_w[16][64];

    float acc = 0.0f;

    for (uint k0 = 0u; k0 < p.in_features; k0 += 64u) {
        // Load sh_x[16][64]: 256 threads * 4 halfs = 1024 halfs
        {
            const uint xr = tid_lin >> 4;
            const uint xc = (tid_lin & 15u) * 4u;
            const uint gm = m_base + xr;
            const uint gk = k0 + xc;
            if (gm < p.batch_rows && gk + 3u < p.in_features) {
                const half4 hv = *(reinterpret_cast<device const half4*>(
                    x + ulong(gm) * p.in_features + gk));
                sh_x[xr][xc] = hv.x;
                sh_x[xr][xc + 1u] = hv.y;
                sh_x[xr][xc + 2u] = hv.z;
                sh_x[xr][xc + 3u] = hv.w;
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    sh_x[xr][xc + j] =
                        (gm < p.batch_rows && gk + j < p.in_features)
                            ? x[ulong(gm) * p.in_features + gk + j]
                            : half(0.0h);
                }
            }
        }

        // Load & dequantize sh_w[16][64]: 16 rows * 8 uint32 words = 128 words
        if (tid_lin < 128u) {
            const uint wr = tid_lin >> 3;         // 0..15 output row
            const uint wpk = tid_lin & 7u;        // 0..7 uint32 word within 64-k tile
            const uint wc = wpk * 8u;
            const uint gn = n_base + wr;
            const uint gk = k0 + wc;
            if (gn < p.out_features && gk < p.in_features) {
                const uint k_pk = gk >> 3;
                const uint g = gk / p.group_size;
                const uint word = w_u32[ulong(gn) * p.k_packs + k_pk];
                const float s = float(scales_f16[ulong(gn) * p.num_groups + g]);
                const float z = p.asymmetric ? float(qzeros_u8[ulong(gn) * p.num_groups + g]) : 8.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    const float q = float((word >> (j * 4u)) & 0xFu);
                    sh_w[wr][wc + j] = half((q - z) * s);
                }
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    sh_w[wr][wc + j] = half(0.0h);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 64u; kk += 4u) {
            const float4 vx = float4(float(sh_x[ly][kk]), float(sh_x[ly][kk + 1u]),
                                     float(sh_x[ly][kk + 2u]), float(sh_x[ly][kk + 3u]));
            const float4 vw = float4(float(sh_w[lx][kk]), float(sh_w[lx][kk + 1u]),
                                     float(sh_w[lx][kk + 2u]), float(sh_w[lx][kk + 3u]));
            acc += dot(vx, vw);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gm = m_base + ly;
    const uint gn = n_base + lx;
    if (gm < p.batch_rows && gn < p.out_features) {
        const float b = p.has_bias ? bias_f32[gn] : 0.0f;
        y[ulong(gm) * p.out_features + gn] = half(acc + b);
    }
}

// -----------------------------------------------------------------------------
// 4. QK-Norm (optional) + NeoX RoPE + Paged KV Append (FP16)
// -----------------------------------------------------------------------------
kernel void udf_qk_norm_rope_append_kv_f16(device half* q_buf [[buffer(0)]],
                                           device half* k_buf [[buffer(1)]],
                                           device const half* v_buf [[buffer(2)]],
                                           device const float* q_norm_w [[buffer(3)]],
                                           device const float* k_norm_w [[buffer(4)]],
                                           device half* kv_cache_k [[buffer(5)]],
                                           device half* kv_cache_v [[buffer(6)]],
                                           device const int* positions [[buffer(7)]],
                                           device const int* token_seq_slots [[buffer(8)]],
                                           device const int* block_table [[buffer(9)]],
                                           constant QkNormRopeParams& p [[buffer(10)]],
                                           device const uint* arena_kv_off256 [[buffer(11)]],
                                           device const float* rope_inv_freq [[buffer(12)]],
                                           uint2 tgid [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint h_global = tgid.x;
    const uint t = tgid.y;
    const uint total_heads = p.num_q_heads + p.num_kv_heads;
    if (h_global >= total_heads || t >= p.num_tokens) {
        return;
    }

    const uint half_dim = p.head_dim / 2u;
    const bool is_q = h_global < p.num_q_heads;
    const uint head_idx = is_q ? h_global : (h_global - p.num_q_heads);
    const uint q_dim = p.num_q_heads * p.head_dim;
    const uint kv_dim = p.num_kv_heads * p.head_dim;

    device half* head = is_q
                            ? (q_buf + ulong(t) * q_dim + ulong(head_idx) * p.head_dim)
                            : (k_buf + ulong(t) * kv_dim + ulong(head_idx) * p.head_dim);

    const bool use_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
    device const float* norm_w = is_q ? q_norm_w : k_norm_w;

    threadgroup float sg_sums[4];
    float inv_rms = 1.0f;
    if (use_norm) {
        float local_ss = 0.0f;
        for (uint d = tid; d < half_dim; d += 128u) {
            const float x0 = float(head[d]);
            const float x1 = float(head[d + half_dim]);
            local_ss += x0 * x0 + x1 * x1;
        }
        const float sg_s = simd_sum(local_ss);
        if (lane == 0u) {
            sg_sums[sg_id] = sg_s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float v = (lane < 4u) ? sg_sums[lane] : 0.0f;
            const float tot = simd_sum(v);
            if (lane == 0u) {
                sg_sums[0] = rsqrt(tot / float(p.head_dim) + p.rms_eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms = sg_sums[0];
    }

    const int pos = positions[t];
    ulong kv_dst_base_k = 0;
    ulong kv_dst_base_v = 0;
    device const half* v_src = nullptr;
    if (!is_q) {
        const uint seq_slot = uint(token_seq_slots[t]);
        const uint logical_blk = uint(pos) / p.block_size;
        const uint slot_in_blk = uint(pos) % p.block_size;
        const int phys_blk = block_table[ulong(seq_slot) * p.max_blocks_per_seq + logical_blk];
        const ulong in_blk_off = (ulong(slot_in_blk) * kv_dim) + ulong(head_idx) * p.head_dim;
        if (p.use_arena_kv != 0u) {
            const ulong blk_half_base = ulong(arena_kv_off256[phys_blk]) << 7;
            kv_dst_base_k = blk_half_base + in_blk_off;
            kv_dst_base_v = blk_half_base + ulong(p.arena_v_half_elems) + in_blk_off;
        } else {
            const ulong base =
                (ulong(uint(phys_blk)) * p.block_size + slot_in_blk) * kv_dim +
                ulong(head_idx) * p.head_dim;
            kv_dst_base_k = base;
            kv_dst_base_v = base;
        }
        v_src = v_buf + ulong(t) * kv_dim + ulong(head_idx) * p.head_dim;
    }

    for (uint d = tid; d < half_dim; d += 128u) {
        float x0 = float(head[d]);
        float x1 = float(head[d + half_dim]);
        if (use_norm) {
            x0 = x0 * inv_rms * norm_w[d];
            x1 = x1 * inv_rms * norm_w[d + half_dim];
        }
        const float freq = p.has_inv_freq != 0u
                               ? rope_inv_freq[d]
                               : 1.0f / pow(p.rope_theta, float(2u * d) / float(p.head_dim));
        const float angle = float(pos) * freq;
        const float c = cos(angle);
        const float s = sin(angle);
        const half out0 = half(x0 * c - x1 * s);
        const half out1 = half(x1 * c + x0 * s);
        head[d] = out0;
        head[d + half_dim] = out1;
        if (!is_q) {
            kv_cache_k[kv_dst_base_k + d] = out0;
            kv_cache_k[kv_dst_base_k + d + half_dim] = out1;
            kv_cache_v[kv_dst_base_v + d] = v_src[d];
            kv_cache_v[kv_dst_base_v + d + half_dim] = v_src[d + half_dim];
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Split-KV FlashDecoding Paged Causal Attention (8 Simdgroups per Head)
// -----------------------------------------------------------------------------
kernel void udf_paged_attention_f16(device const half* q_buf [[buffer(0)]],
                                    device const half* kv_cache_k [[buffer(1)]],
                                    device const half* kv_cache_v [[buffer(2)]],
                                    device const int* block_table [[buffer(3)]],
                                    device const int* seq_lens [[buffer(4)]],
                                    device const int* positions [[buffer(5)]],
                                    device const int* token_seq_slots [[buffer(6)]],
                                    device half* attn_out [[buffer(7)]],
                                    constant PagedAttnParams& p [[buffer(8)]],
                                    device const uint* arena_kv_off256 [[buffer(9)]],
                                    device const int* true_seq_lens [[buffer(10)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint qh = tgid.x;
    const uint t = tgid.y;
    if (qh >= p.num_q_heads || t >= p.num_tokens) {
        return;
    }

    const uint q_dim = p.num_q_heads * p.head_dim;
    const uint kv_dim = p.num_kv_heads * p.head_dim;
    const uint gqa_group = p.num_q_heads / p.num_kv_heads;
    const uint kvh = qh / gqa_group;

    const uint seq_slot = uint(token_seq_slots[t]);
    const uint q_pos = uint(positions[t]);
    const uint compact_len = uint(seq_lens[seq_slot]);
    const uint true_len = uint(true_seq_lens[seq_slot]);
    // Sparse compaction preserves the contiguous recent suffix, including all
    // verification rows. Hide that suffix separately for each causal query.
    const uint future_suffix = true_len - min(true_len, q_pos + 1u);
    const uint max_kv = p.pad0 ? compact_len - min(compact_len, future_suffix)
                               : min(compact_len, q_pos + 1u);
    device const int* seq_blocks = block_table + ulong(seq_slot) * p.max_blocks_per_seq;
    device const half* q_head = q_buf + ulong(t) * q_dim + ulong(qh) * p.head_dim;
    device half* o_head = attn_out + ulong(t) * q_dim + ulong(qh) * p.head_dim;

    // Supports up to head_dim = 256 (8 floats per lane).
    float q_reg[8];
    float o_reg[8];
    uint n_elems = 0u;
    for (uint d = lane; d < p.head_dim && n_elems < 8u; d += 32u) {
        q_reg[n_elems] = float(q_head[d]);
        o_reg[n_elems] = 0.0f;
        ++n_elems;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    for (uint pos = sg_id; pos < max_kv; pos += 8u) {
        const int phys_blk = seq_blocks[pos / p.block_size];
        const uint sb = pos % p.block_size;
        const ulong in_blk_off = ulong(sb) * kv_dim + ulong(kvh) * p.head_dim;
        device const half* k_head = nullptr;
        device const half* v_head = nullptr;
        if (p.use_arena_kv != 0u) {
            const ulong blk_half_base = ulong(arena_kv_off256[phys_blk]) << 7;
            k_head = kv_cache_k + blk_half_base + in_blk_off;
            v_head = kv_cache_v + blk_half_base + ulong(p.arena_v_half_elems) + in_blk_off;
        } else {
            const ulong slot_off =
                (ulong(uint(phys_blk)) * p.block_size + sb) * kv_dim + ulong(kvh) * p.head_dim;
            k_head = kv_cache_k + slot_off;
            v_head = kv_cache_v + slot_off;
        }

        float partial_dot = 0.0f;
        for (uint j = 0u; j < n_elems; ++j) {
            partial_dot += q_reg[j] * float(k_head[lane + j * 32u]);
        }
        const float dot_val = simd_sum(partial_dot);
        const float score = dot_val * p.inv_sqrt_d;
        const float m_new = max(m_i, score);
        const float alpha = (score > m_i) ? exp(m_i - m_new) : 1.0f;
        const float p_ij = (score > m_i) ? 1.0f : exp(score - m_new);

        for (uint j = 0u; j < n_elems; ++j) {
            o_reg[j] = o_reg[j] * alpha + p_ij * float(v_head[lane + j * 32u]);
        }
        l_i = l_i * alpha + p_ij;
        m_i = m_new;
    }

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8][256];
    if (lane == 0u) {
        sh_m[sg_id] = m_i;
        sh_l[sg_id] = l_i;
    }
    for (uint j = 0u; j < n_elems; ++j) {
        sh_o[sg_id][lane + j * 32u] = o_reg[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float mg = -1e30f;
        for (uint s = 0u; s < 8u; ++s) {
            if (sh_l[s] > 0.0f) {
                mg = max(mg, sh_m[s]);
            }
        }
        float lg = 0.0f;
        float acc[8];
        for (uint j = 0u; j < n_elems; ++j) {
            acc[j] = 0.0f;
        }
        for (uint s = 0u; s < 8u; ++s) {
            if (sh_l[s] > 0.0f) {
                const float w = exp(sh_m[s] - mg);
                lg += sh_l[s] * w;
                for (uint j = 0u; j < n_elems; ++j) {
                    acc[j] += w * sh_o[s][lane + j * 32u];
                }
            }
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        for (uint j = 0u; j < n_elems; ++j) {
            o_head[lane + j * 32u] = half(acc[j] * inv_l);
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Elementwise Helpers (SwiGLU, Residual Add, Gather Rows)
// -----------------------------------------------------------------------------
kernel void udf_swiglu_f16(device const half* gate [[buffer(0)]],
                           device const half* up [[buffer(1)]],
                           device half* out [[buffer(2)]],
                           constant ElementwiseParams& p [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) {
        return;
    }
    const float g = float(gate[gid]);
    const float silu = g / (1.0f + exp(-g));
    out[gid] = half(silu * float(up[gid]));
}

kernel void udf_add_residual_f16(device const half* addend [[buffer(0)]],
                                 device half* accum [[buffer(1)]],
                                 constant ElementwiseParams& p [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) {
        return;
    }
    accum[gid] = half(float(accum[gid]) + float(addend[gid]));
}

kernel void udf_gather_rows_f16(device const half* src [[buffer(0)]],
                                device const int* row_indices [[buffer(1)]],
                                device half* dst [[buffer(2)]],
                                constant ElementwiseParams& p [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.hidden_size || r >= p.count) {
        return;
    }
    const int src_row = row_indices[r];
)UDF_METAL_SRC";
inline constexpr const char* kMetalKernelsSourcePart2 = R"UDF_METAL_SRC(    dst[ulong(r) * p.hidden_size + c] = src[ulong(uint(src_row)) * p.hidden_size + c];
}

// -----------------------------------------------------------------------------
// 7. MoE Router Top-K + Indirect Quantized Expert Forward + Shared Expert
// -----------------------------------------------------------------------------
kernel void udf_moe_router_topk_f16(device const half* hidden [[buffer(0)]],
                                    device const float* router_w [[buffer(1)]],
                                    device int* topk_ids [[buffer(2)]],
                                    device float* topk_weights [[buffer(3)]],
                                    constant ElementwiseParams& p [[buffer(4)]],
                                    uint tg_id [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint t = tg_id;
    if (t >= p.count) {
        return;
    }
    // Supports up to 256 experts in threadgroup memory.
    threadgroup float logits[256];
    threadgroup float sg_sums[8];
    const ulong x_base = ulong(t) * p.hidden_size;

    for (uint e = 0u; e < p.num_experts; ++e) {
        device const float* rw = router_w + ulong(e) * p.hidden_size;
        float acc = 0.0f;
        for (uint c = tid; c < p.hidden_size; c += 256u) {
            acc += float(hidden[x_base + c]) * rw[c];
        }
        const float s = simd_sum(acc);
        if (lane == 0u) {
            sg_sums[sg_id] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float val = (lane < 8u) ? sg_sums[lane] : 0.0f;
            const float tot = simd_sum(val);
            if (lane == 0u) {
                logits[e] = tot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float mx = -1e30f;
        for (uint e = 0u; e < p.num_experts; ++e) {
            mx = max(mx, logits[e]);
        }
        float sum_e = 0.0f;
        for (uint e = 0u; e < p.num_experts; ++e) {
            logits[e] = exp(logits[e] - mx);
            sum_e += logits[e];
        }
        const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 1.0f;
        for (uint e = 0u; e < p.num_experts; ++e) {
            logits[e] *= inv_s;
        }

        float w_sum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint best_e = 0u;
            float best_v = -2.0f;
            for (uint e = 0u; e < p.num_experts; ++e) {
                if (logits[e] > best_v) {
                    best_v = logits[e];
                    best_e = e;
                }
            }
            topk_ids[ulong(t) * p.top_k + k] = int(best_e);
            topk_weights[ulong(t) * p.top_k + k] = best_v;
            w_sum += best_v;
            logits[best_e] = -3.0f;
        }
        if (p.norm_topk_prob != 0u && w_sum > 0.0f) {
            for (uint k = 0u; k < p.top_k; ++k) {
                topk_weights[ulong(t) * p.top_k + k] /= w_sum;
            }
        }
    }
}

kernel void udf_moe_linear_indirect_f16(device const uint* w_all [[buffer(0)]],
                                        device const half* scales_all [[buffer(1)]],
                                        device const uchar* qzeros_all [[buffer(2)]],
                                        device const float* bias_all [[buffer(3)]],
                                        device const half* x [[buffer(4)]],
                                        device const int* topk_ids [[buffer(5)]],
                                        device half* y [[buffer(6)]],
                                        constant MoeQuantLinearParams& p [[buffer(7)]],
                                        uint2 tgid [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgid.y;
    const uint row = tgid.x * 4u + sg_id;
    if (slot >= p.total_slots || row >= p.out_features) {
        return;
    }

    const int eid = topk_ids[slot];
    const uint x_row = p.x_per_slot ? slot : (slot / p.top_k);
    device const half* xr = x + ulong(x_row) * p.in_features;

    device const uint* w_ptr = w_all + ulong(uint(eid)) * p.w_stride_words + ulong(row) * p.k_packs;
    device const half* s_ptr =
        scales_all + ulong(uint(eid)) * p.sz_stride_elems + ulong(row) * p.num_groups;
    device const uchar* z_ptr =
        qzeros_all + ulong(uint(eid)) * p.sz_stride_elems + ulong(row) * p.num_groups;

    float acc = 0.0f;
    for (uint k_pk = lane; k_pk < p.k_packs; k_pk += 32u) {
        const uint k0 = k_pk * 8u;
        const uint g = k0 / p.group_size;
        const uint word = w_ptr[k_pk];
        const float s = float(s_ptr[g]);
        const float z = p.asymmetric ? float(z_ptr[g]) : 8.0f;

        const float4 fx0 = float4(*(reinterpret_cast<device const half4*>(xr + k0)));
        const float4 fx1 = float4(*(reinterpret_cast<device const half4*>(xr + k0 + 4u)));
        const float4 w0 = float4(float(word & 0xFu), float((word >> 4) & 0xFu),
                                 float((word >> 8) & 0xFu), float((word >> 12) & 0xFu));
        const float4 w1 = float4(float((word >> 16) & 0xFu), float((word >> 20) & 0xFu),
                                 float((word >> 24) & 0xFu), float((word >> 28) & 0xFu));
        const float sum_x = (fx0.x + fx0.y + fx0.z + fx0.w) +
                            (fx1.x + fx1.y + fx1.z + fx1.w);
        acc += s * (dot(w0, fx0) + dot(w1, fx1) - z * sum_x);
    }

    const float total = simd_sum(acc);
    if (lane == 0u) {
        const float b = p.has_bias ? bias_all[ulong(uint(eid)) * p.out_features + row] : 0.0f;
        y[ulong(slot) * p.out_features + row] = half(total + b);
    }
}

kernel void udf_moe_weighted_reduce_f16(device const half* expert_outs [[buffer(0)]],
                                        device const float* topk_weights [[buffer(1)]],
                                        device half* out_accum [[buffer(2)]],
                                        constant ElementwiseParams& p [[buffer(3)]],
                                        uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.hidden_size || t >= p.count) {
        return;
    }
    float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        const uint slot = t * p.top_k + k;
        const float w = topk_weights[slot];
        acc += w * float(expert_outs[ulong(slot) * p.hidden_size + c]);
    }
    out_accum[ulong(t) * p.hidden_size + c] = half(acc);
}

kernel void udf_moe_shared_gate_combine_f16(device const half* hidden [[buffer(0)]],
                                            device const float* gate_w [[buffer(1)]],
                                            device const half* shared_out [[buffer(2)]],
                                            device half* accum_io [[buffer(3)]],
                                            constant ElementwiseParams& p [[buffer(4)]],
                                            uint tg_id [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint t = tg_id;
    if (t >= p.count) {
        return;
    }
    threadgroup float sg_sums[8];
    const ulong base = ulong(t) * p.hidden_size;

    float scale = 1.0f;
    if (p.norm_topk_prob != 0u) {
        float acc = 0.0f;
        for (uint c = tid; c < p.hidden_size; c += 256u) {
            acc += float(hidden[base + c]) * gate_w[c];
        }
        const float s = simd_sum(acc);
        if (lane == 0u) {
            sg_sums[sg_id] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float val = (lane < 8u) ? sg_sums[lane] : 0.0f;
            const float logit = simd_sum(val);
            if (lane == 0u) {
                sg_sums[0] = 1.0f / (1.0f + exp(-logit));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scale = sg_sums[0];
    }

    for (uint c = tid; c < p.hidden_size; c += 256u) {
        accum_io[base + c] =
            half(float(accum_io[base + c]) + scale * float(shared_out[base + c]));
    }
}

// -----------------------------------------------------------------------------
// 8. LM Head FP16 GEMV / GEMM (FP16 Weights x FP16 Hidden -> FP32 Logits)
// -----------------------------------------------------------------------------
kernel void udf_lm_head_fp16_metal(device const half* lm_head_w [[buffer(0)]],
                                   device const half* hidden [[buffer(1)]],
                                   device float* logits_out [[buffer(2)]],
                                   constant LmHeadParams& p [[buffer(3)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint s = tgid.y;
    const uint sub = lane >> 4;
    const uint sl = lane & 15u;
    const uint r0 = (tgid.x * 4u + sg_id) * 4u + sub * 2u;
    if (s >= p.num_seqs || r0 >= p.vocab_size) {
        return;
    }

    device const half* x = hidden + ulong(s) * p.hidden_size;
    device const half* w0 = lm_head_w + ulong(r0) * p.hidden_size;
    const bool has1 = (r0 + 1u) < p.vocab_size;
    device const half* w1 = lm_head_w + ulong(r0 + 1u) * p.hidden_size;

    float a0 = 0.0f;
    float a1 = 0.0f;
    const uint vec8_end = (p.hidden_size / 8u) * 8u;
    for (uint c = sl * 8u; c + 8u <= vec8_end; c += 128u) {
        const half4 x0 = *(reinterpret_cast<device const half4*>(x + c));
        const half4 x1 = *(reinterpret_cast<device const half4*>(x + c + 4u));
        const half4 wa0 = *(reinterpret_cast<device const half4*>(w0 + c));
        const half4 wa1 = *(reinterpret_cast<device const half4*>(w0 + c + 4u));
        a0 += float(dot(wa0, x0) + dot(wa1, x1));
        if (has1) {
            const half4 wb0 = *(reinterpret_cast<device const half4*>(w1 + c));
            const half4 wb1 = *(reinterpret_cast<device const half4*>(w1 + c + 4u));
            a1 += float(dot(wb0, x0) + dot(wb1, x1));
        }
    }
    if (sl == 0u && vec8_end < p.hidden_size) {
        for (uint c = vec8_end; c < p.hidden_size; ++c) {
            const float xv = float(x[c]);
            a0 += float(w0[c]) * xv;
            if (has1) {
                a1 += float(w1[c]) * xv;
            }
        }
    }

    a0 += simd_shuffle_xor(a0, 8);
    a0 += simd_shuffle_xor(a0, 4);
    a0 += simd_shuffle_xor(a0, 2);
    a0 += simd_shuffle_xor(a0, 1);

    a1 += simd_shuffle_xor(a1, 8);
    a1 += simd_shuffle_xor(a1, 4);
    a1 += simd_shuffle_xor(a1, 2);
    a1 += simd_shuffle_xor(a1, 1);

    if (sl == 0u) {
        device float* out_row = logits_out + ulong(s) * p.vocab_size;
        out_row[r0] = a0;
        if (has1) {
            out_row[r0 + 1u] = a1;
        }
    }
}

// -----------------------------------------------------------------------------
// 9. On-Device GPU Sampling (Rep Penalty + Segmented Greedy + Top-K / Top-P)
// -----------------------------------------------------------------------------
inline void pick_better_max(float v, int i, thread float& best_v, thread int& best_i) {
    if (v > best_v || (v == best_v && (best_i < 0 || i < best_i))) {
        best_v = v;
        best_i = i;
    }
}

kernel void udf_apply_rep_penalty_f32(device float* logits [[buffer(0)]],
                                      device const int* history_tokens [[buffer(1)]],
                                      constant SampleParams& p [[buffer(2)]],
                                      uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) {
        return;
    }
    device float* row = logits + ulong(p.seq_idx) * p.vocab_size;
    for (uint h = 0u; h < p.history_len; ++h) {
        const int tok = history_tokens[h];
        if (tok >= 0 && uint(tok) < p.vocab_size) {
            const float val = row[tok];
            row[tok] = (val > 0.0f) ? (val / p.rep_penalty) : (val * p.rep_penalty);
        }
    }
}

kernel void udf_sample_greedy_stage1_f32(device const float* logits [[buffer(0)]],
                                         device SampleCandidate* partials [[buffer(1)]],
                                         constant SampleParams& p [[buffer(2)]],
                                         uint tg_id [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg_id [[simdgroup_index_in_threadgroup]]) {
    if (tg_id >= p.num_stages) {
        return;
    }
    device const float* row = logits + ulong(p.seq_idx) * p.vocab_size;
    float best_v = -1e38f;
    int best_i = -1;
    const uint stride = p.num_stages * 256u;
    for (uint i = tg_id * 256u + tid; i < p.vocab_size; i += stride) {
        pick_better_max(row[i], int(i), best_v, best_i);
    }

    threadgroup float tg_v[8];
    threadgroup int tg_i[8];

    const float sg_max = simd_max(best_v);
    const bool is_winner = (best_i >= 0 && best_v == sg_max);
    const int winner_idx = is_winner ? best_i : int(p.vocab_size);
    const int min_idx = simd_min(winner_idx);
    if (lane == 0u) {
        tg_v[sg_id] = sg_max;
        tg_i[sg_id] = (min_idx < int(p.vocab_size)) ? min_idx : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float lv = (lane < 8u && tg_i[lane] >= 0) ? tg_v[lane] : -1e38f;
        const int li = (lane < 8u) ? tg_i[lane] : -1;
        const float g_max = simd_max(lv);
        const int g_cand = (li >= 0 && lv == g_max) ? li : int(p.vocab_size);
        const int g_min = simd_min(g_cand);
        if (lane == 0u) {
            partials[tg_id] = SampleCandidate{g_max, (g_min < int(p.vocab_size)) ? g_min : 0};
        }
    }
}

kernel void udf_sample_greedy_stage2_f32(device const SampleCandidate* partials [[buffer(0)]],
                                         device int* out_tokens [[buffer(1)]],
                                         constant SampleParams& p [[buffer(2)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg_id [[simdgroup_index_in_threadgroup]]) {
    float best_v = -1e38f;
    int best_i = -1;
    for (uint i = tid; i < p.num_stages; i += 256u) {
        const SampleCandidate c = partials[i];
        pick_better_max(c.val, c.idx, best_v, best_i);
    }

    threadgroup float tg_v[8];
    threadgroup int tg_i[8];

    const float sg_max = simd_max(best_v);
    const int winner_idx = (best_i >= 0 && best_v == sg_max) ? best_i : int(p.vocab_size);
    const int min_idx = simd_min(winner_idx);
    if (lane == 0u) {
        tg_v[sg_id] = sg_max;
        tg_i[sg_id] = (min_idx < int(p.vocab_size)) ? min_idx : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float lv = (lane < 8u && tg_i[lane] >= 0) ? tg_v[lane] : -1e38f;
        const int li = (lane < 8u) ? tg_i[lane] : -1;
        const float g_max = simd_max(lv);
        const int g_cand = (li >= 0 && lv == g_max) ? li : int(p.vocab_size);
        const int g_min = simd_min(g_cand);
        if (lane == 0u) {
            out_tokens[p.seq_idx] = (g_min < int(p.vocab_size)) ? g_min : 0;
        }
    }
}

kernel void udf_sample_topk_stage1_f32(device const float* logits [[buffer(0)]],
                                       device SampleCandidate* stage_out [[buffer(1)]],
                                       constant SampleParams& p [[buffer(2)]],
                                       uint tg_id [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg_id [[simdgroup_index_in_threadgroup]]) {
    if (tg_id >= p.num_stages) {
        return;
    }
    device const float* row = logits + ulong(p.seq_idx) * p.vocab_size;
    const uint stride = p.num_stages * 256u;

    threadgroup float tg_v[8];
    threadgroup int tg_i[8];
    threadgroup float prev_val;
    threadgroup int prev_idx;

    if (tid == 0u) {
        prev_val = 1e38f;
        prev_idx = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < p.top_k; ++pass) {
        const float ceil_v = prev_val;
        const int ceil_i = prev_idx;

        float best_v = -1e38f;
        int best_i = -1;
        for (uint i = tg_id * 256u + tid; i < p.vocab_size; i += stride) {
            const float v = row[i];
            const bool below_ceil =
                (ceil_i < 0) || (v < ceil_v) || (v == ceil_v && int(i) > ceil_i);
            if (below_ceil) {
                pick_better_max(v, int(i), best_v, best_i);
            }
        }

        const float sg_max = simd_max(best_v);
        const int winner_idx = (best_i >= 0 && best_v == sg_max) ? best_i : int(p.vocab_size);
        const int min_idx = simd_min(winner_idx);
        if (lane == 0u) {
            tg_v[sg_id] = sg_max;
            tg_i[sg_id] = (min_idx < int(p.vocab_size)) ? min_idx : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            const float lv = (lane < 8u && tg_i[lane] >= 0) ? tg_v[lane] : -1e38f;
            const int li = (lane < 8u) ? tg_i[lane] : -1;
            const float g_max = simd_max(lv);
            const int g_cand = (li >= 0 && lv == g_max) ? li : int(p.vocab_size);
            const int g_min = simd_min(g_cand);
            if (lane == 0u) {
                const int sel_i = (g_min < int(p.vocab_size)) ? g_min : -1;
                const float sel_v = (sel_i >= 0) ? g_max : -1e38f;
                prev_val = sel_v;
                prev_idx = sel_i;
                stage_out[ulong(tg_id) * p.top_k + pass] = SampleCandidate{sel_v, sel_i};
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void udf_sample_topk_topp_stage2_f32(device const SampleCandidate* stage_in [[buffer(0)]],
                                            device int* out_tokens [[buffer(1)]],
                                            device ulong* rng_states [[buffer(2)]],
                                            constant SampleParams& p [[buffer(3)]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint total_cands = p.num_stages * p.top_k;

    threadgroup float tg_v[8];
    threadgroup int tg_i[8];
    threadgroup float top_vals[128];
    threadgroup int top_ids[128];
    threadgroup float prev_val;
    threadgroup int prev_idx;

    if (tid == 0u) {
        prev_val = 1e38f;
        prev_idx = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < p.top_k; ++pass) {
        const float ceil_v = prev_val;
        const int ceil_i = prev_idx;

        float best_v = -1e38f;
        int best_i = -1;
        for (uint i = tid; i < total_cands; i += 256u) {
            const SampleCandidate c = stage_in[i];
            if (c.idx >= 0) {
                const bool below_ceil =
                    (ceil_i < 0) || (c.val < ceil_v) || (c.val == ceil_v && c.idx > ceil_i);
                if (below_ceil) {
                    pick_better_max(c.val, c.idx, best_v, best_i);
                }
            }
        }

        const float sg_max = simd_max(best_v);
        const int winner_idx = (best_i >= 0 && best_v == sg_max) ? best_i : int(p.vocab_size);
        const int min_idx = simd_min(winner_idx);
        if (lane == 0u) {
            tg_v[sg_id] = sg_max;
            tg_i[sg_id] = (min_idx < int(p.vocab_size)) ? min_idx : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            const float lv = (lane < 8u && tg_i[lane] >= 0) ? tg_v[lane] : -1e38f;
            const int li = (lane < 8u) ? tg_i[lane] : -1;
            const float g_max = simd_max(lv);
            const int g_cand = (li >= 0 && lv == g_max) ? li : int(p.vocab_size);
            const int g_min = simd_min(g_cand);
            if (lane == 0u) {
                const int sel_i = (g_min < int(p.vocab_size)) ? g_min : -1;
                const float sel_v = (sel_i >= 0) ? g_max : -1e38f;
                prev_val = sel_v;
                prev_idx = sel_i;
                top_vals[pass] = sel_v;
                top_ids[pass] = sel_i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const uint k = p.top_k;
        uint valid_k = 0u;
        while (valid_k < k && top_ids[valid_k] >= 0) {
            ++valid_k;
        }
        if (valid_k == 0u) {
            out_tokens[p.seq_idx] = 0;
            return;
        }

        const float mx = top_vals[0];
        float sum_exp = 0.0f;
        for (uint i = 0u; i < valid_k; ++i) {
            const float prob = exp((top_vals[i] - mx) * p.inv_temp);
            top_vals[i] = prob;
            sum_exp += prob;
        }
        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 1.0f;

        const float top_p_clamped = clamp(p.top_p, 1e-6f, 1.0f);
        float cum = 0.0f;
        uint cutoff = 0u;
        for (; cutoff < valid_k; ++cutoff) {
            cum += top_vals[cutoff] * inv_sum;
            if (cum >= top_p_clamped && cutoff > 0u) {
                ++cutoff;
                break;
            }
        }
        if (cutoff == 0u) {
            cutoff = 1u;
        }

        // SplitMix64 matching core/src/sampler.cpp.
        ulong state = rng_states[p.seq_idx] + 0x9E3779B97F4A7C15ULL;
        rng_states[p.seq_idx] = state;
        ulong z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        const float u = float(z >> 40) * (1.0f / 16777216.0f) * cum;

        float acc = 0.0f;
        int chosen = top_ids[cutoff - 1u];
        for (uint i = 0u; i < cutoff; ++i) {
            acc += top_vals[i] * inv_sum;
            if (u <= acc) {
                chosen = top_ids[i];
                break;
            }
        }
        out_tokens[p.seq_idx] = chosen;
    }
}

// Exact speculative distributions. Sorting stays on the device, including the
// unbounded top-k case; only a token, probability and RNG state reach the host.
struct SpecParams {
    uint vocab, padded, history_len, top_k;
    float inv_temp, top_p, rep_penalty;
    uint greedy, sort_width, sort_stride, proposed, mode;
};
struct SpecResult { ulong rng; int token; uint accepted; float probability; };
inline float spec_uniform(thread ulong& state) {
    state += 0x9E3779B97F4A7C15ULL;
    ulong z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return float(z >> 40) * (1.0f / 16777216.0f);
}
kernel void udf_spec_prepare(device const float* logits [[buffer(0)]],
                             device const int* history [[buffer(1)]],
                             device SampleCandidate* work [[buffer(2)]],
                             constant SpecParams& p [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= p.padded) return;
    float v = -INFINITY;
    if (i < p.vocab) {
        v = logits[i];
        if (p.rep_penalty != 1.0f) {
            for (uint h = 0; h < p.history_len; ++h) {
                if (history[h] == int(i)) {
                    v = v < 0.0f ? v * p.rep_penalty : v / p.rep_penalty;
                }
            }
        }
        if (isnan(v)) v = -INFINITY;
    }
    work[i] = {v, int(i)};
}
inline bool spec_before(SampleCandidate a, SampleCandidate b) {
    return a.val > b.val || (a.val == b.val && a.idx < b.idx);
}
kernel void udf_spec_sort(device SampleCandidate* work [[buffer(0)]],
                          constant SpecParams& p [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    uint j = i ^ p.sort_stride;
    if (i >= p.padded || j <= i || j >= p.padded) return;
    SampleCandidate a = work[i], b = work[j];
    bool descending = (i & p.sort_width) == 0;
    if (spec_before(b, a) == descending) { work[i] = b; work[j] = a; }
}
kernel void udf_spec_distribution(device SampleCandidate* work [[buffer(0)]],
                                  device float* probabilities [[buffer(1)]],
                                  constant SpecParams& p [[buffer(2)]],
                                  device SpecResult* result [[buffer(3)]]) {
    for (uint i = 0; i < p.vocab; ++i) probabilities[i] = 0.0f;
    if (p.greedy) {
        SampleCandidate best = work[0];
        for (uint i = 1; i < p.vocab; ++i)
            if (spec_before(work[i], best)) best = work[i];
        probabilities[best.idx] = 1.0f;
        float confidence_mass = 0.0f;
        for (uint i = 0; i < p.vocab; ++i)
            confidence_mass += isinf(best.val) ? float(work[i].val == best.val) : exp(work[i].val - best.val);
        result->probability = 1.0f / confidence_mass;
        return;
    }
    uint count = p.top_k ? min(p.top_k, p.vocab) : p.vocab;
    float maximum = work[0].val, sum = 0.0f;
    for (uint i = 0; i < count; ++i) {
        // Handle equal infinite logits without generating NaNs.
        float w = isinf(maximum) ? float(work[i].val == maximum) : exp((work[i].val - maximum) * p.inv_temp);
        work[i].val = w;
        sum += w;
    }
    uint keep = count;
    if (p.top_p < 1.0f) {
        float cumulative = 0.0f;
        float top_p = clamp(p.top_p, 1e-6f, 1.0f);
        for (uint i = 0; i < count; ++i) {
            cumulative += work[i].val;
            if (i > 0 && cumulative >= top_p * sum) { keep = i + 1; break; }
        }
    }
    float kept_sum = 0.0f;
    for (uint i = 0; i < keep; ++i) kept_sum += work[i].val;
    for (uint i = 0; i < keep; ++i)
        probabilities[work[i].idx] = work[i].val / kept_sum;
}
kernel void udf_spec_decide(device const float* target [[buffer(0)]],
                            device const float* draft [[buffer(1)]],
                            device SpecResult* result [[buffer(2)]],
                            constant SpecParams& p [[buffer(3)]]) {
    ulong rng = result->rng;
    result->accepted = 0;
    if (p.mode == 1) {
        float q = draft[p.proposed], probability = target[p.proposed];
        bool accept = p.greedy ? probability == 1.0f :
            (q > 0.0f && spec_uniform(rng) < min(1.0f, probability / q));
        if (accept) {
            result->accepted = 1;
            result->token = int(p.proposed);
            result->probability = probability;
            result->rng = rng;
            return;
        }
    }
    float sum = 0.0f;
    for (uint i = 0; i < p.vocab; ++i)
        sum += p.mode == 1 ? max(0.0f, target[i] - draft[i]) : target[i];
    bool residual = p.mode == 1 && sum > 0.0f;
    if (!(sum > 0.0f)) sum = 1.0f;
    float cutoff = p.greedy ? 0.0f : spec_uniform(rng) * sum;
    float cumulative = 0.0f;
    int chosen = 0;
    for (uint i = 0; i < p.vocab; ++i) {
        float w = residual ? max(0.0f, target[i] - draft[i]) : target[i];
        if (w > 0.0f) chosen = int(i);
        cumulative += w;
        if (w > 0.0f && cutoff < cumulative) break;
    }
    result->rng = rng;
    result->token = chosen;
    if (!(p.greedy && p.mode == 0)) result->probability = target[chosen];
}


// -----------------------------------------------------------------------------
// Parallel greedy confidence statistics.
// A verification/draft snapshot must report exp(max)/sum(exp) without a
// single-threaded 151k-element scan. `sort_width` carries the chunk count and
// `sort_stride` the chunk size (these fields are unused on the greedy path).
// -----------------------------------------------------------------------------
kernel void udf_spec_greedy_stats_best(device const SampleCandidate* work [[buffer(0)]],
                                       device SampleCandidate* partials [[buffer(1)]],
                                       device float* probabilities [[buffer(2)]],
                                       constant SpecParams& p [[buffer(3)]],
                                       uint tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup SampleCandidate sh[256];
    const uint begin = tg * p.sort_stride;
    const uint end = min(begin + p.sort_stride, p.vocab);
    SampleCandidate best{-INFINITY, 0x7fffffff};
    for (uint i = begin + tid; i < end; i += 256u) {
        probabilities[i] = 0.0f;
        if (spec_before(work[i], best)) best = work[i];
    }
    sh[tid] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride; stride >>= 1) {
        if (tid < stride && spec_before(sh[tid + stride], sh[tid])) sh[tid] = sh[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) partials[tg] = sh[0];
)UDF_METAL_SRC";
inline constexpr const char* kMetalKernelsSourcePart3 = R"UDF_METAL_SRC(}
kernel void udf_spec_greedy_stats_max(device SampleCandidate* partials [[buffer(0)]],
                                      constant SpecParams& p [[buffer(1)]]) {
    SampleCandidate best{-INFINITY, 0x7fffffff};
    for (uint i = 0u; i < p.sort_width; ++i)
        if (spec_before(partials[i], best)) best = partials[i];
    partials[p.sort_width] = best;
}
kernel void udf_spec_greedy_stats_sum(device const SampleCandidate* work [[buffer(0)]],
                                      device SampleCandidate* partials [[buffer(1)]],
                                      constant SpecParams& p [[buffer(2)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[256];
    const SampleCandidate top = partials[p.sort_width];
    const uint begin = tg * p.sort_stride;
    const uint end = min(begin + p.sort_stride, p.vocab);
    float local = 0.0f;
    for (uint i = begin + tid; i < end; i += 256u) {
        local += isinf(top.val) ? float(work[i].val == top.val) : exp(work[i].val - top.val);
    }
    sh[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride; stride >>= 1) {
        if (tid < stride) sh[tid] += sh[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) partials[tg].val = sh[0];
}
kernel void udf_spec_greedy_stats_final(device SampleCandidate* partials [[buffer(0)]],
                                        device float* probabilities [[buffer(1)]],
                                        device SpecResult* result [[buffer(2)]],
                                        constant SpecParams& p [[buffer(3)]]) {
    const SampleCandidate top = partials[p.sort_width];
    float total = 0.0f;
    for (uint i = 0u; i < p.sort_width; ++i) total += partials[i].val;
    probabilities[top.idx] = 1.0f;
    result->probability = total > 0.0f ? 1.0f / total : 0.0f;
    result->token = top.idx;
}
// Batched greedy verification: all rows reduce on device in one submission.
struct GreedyVerifyParams {
    uint vocab, row_stride, rows, stages;
    uint history_len, draft_count;
    float rep_penalty;
    uint pad;
};

kernel void udf_spec_greedy_verify_stage1(device const float* logits [[buffer(0)]],
                                         device SampleCandidate* partials [[buffer(1)]],
                                         device const int* history [[buffer(2)]],
                                          constant int* drafts [[buffer(3)]],
                                          constant GreedyVerifyParams& p [[buffer(4)]],
                                         uint2 grid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint tg_id = grid.x;
    const uint row_id = grid.y;
    if (tg_id >= p.stages || row_id >= p.rows) {
        return;
    }
    device const float* row = logits + ulong(row_id) * p.row_stride;
    float best_v = -INFINITY;
    int best_i = -1;
    const uint stride = p.stages * 256u;
    for (uint i = tg_id * 256u + tid; i < p.vocab; i += stride) {
        float value = row[i];
        if (p.rep_penalty != 1.0f) {
            for (uint h = 0; h < p.history_len; ++h)
                if (history[h] == int(i)) value = value > 0.0f ? value / p.rep_penalty : value * p.rep_penalty;
            for (uint h = 0; h < min(row_id, p.draft_count); ++h)
                if (drafts[h] == int(i)) value = value > 0.0f ? value / p.rep_penalty : value * p.rep_penalty;
        }
        if (isnan(value)) value = -INFINITY;
        pick_better_max(value, int(i), best_v, best_i);
    }

    threadgroup float tg_v[8];
    threadgroup int tg_i[8];

    const float sg_max = simd_max(best_v);
    const bool is_winner = (best_i >= 0 && best_v == sg_max);
    const int winner_idx = is_winner ? best_i : int(p.vocab);
    const int min_idx = simd_min(winner_idx);
    if (lane == 0u) {
        tg_v[sg_id] = sg_max;
        tg_i[sg_id] = (min_idx < int(p.vocab)) ? min_idx : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float lv = (lane < 8u && tg_i[lane] >= 0) ? tg_v[lane] : -INFINITY;
        const int li = (lane < 8u) ? tg_i[lane] : -1;
        const float g_max = simd_max(lv);
        const int g_cand = (li >= 0 && lv == g_max) ? li : int(p.vocab);
        const int g_min = simd_min(g_cand);
        if (lane == 0u) {
            partials[ulong(row_id) * p.stages + tg_id] = SampleCandidate{g_max, (g_min < int(p.vocab)) ? g_min : 0};
        }
    }
}

kernel void udf_spec_greedy_verify_stage2(device const SampleCandidate* partials [[buffer(0)]],
                                         device int* out_tokens [[buffer(1)]],
                                         constant GreedyVerifyParams& p [[buffer(2)]],
                                          uint row_id [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg_id [[simdgroup_index_in_threadgroup]]) {
    float best_v = -INFINITY;
    int best_i = -1;
    for (uint i = tid; i < p.stages; i += 256u) {
        const SampleCandidate c = partials[ulong(row_id) * p.stages + i];
        pick_better_max(c.val, c.idx, best_v, best_i);
    }

    threadgroup float tg_v[8];
    threadgroup int tg_i[8];

    const float sg_max = simd_max(best_v);
    const int winner_idx = (best_i >= 0 && best_v == sg_max) ? best_i : int(p.vocab);
    const int min_idx = simd_min(winner_idx);
    if (lane == 0u) {
        tg_v[sg_id] = sg_max;
        tg_i[sg_id] = (min_idx < int(p.vocab)) ? min_idx : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float lv = (lane < 8u && tg_i[lane] >= 0) ? tg_v[lane] : -INFINITY;
        const int li = (lane < 8u) ? tg_i[lane] : -1;
        const float g_max = simd_max(lv);
        const int g_cand = (li >= 0 && lv == g_max) ? li : int(p.vocab);
        const int g_min = simd_min(g_cand);
        if (lane == 0u) {
            out_tokens[row_id] = (g_min < int(p.vocab)) ? g_min : 0;
        }
    }
}

// -----------------------------------------------------------------------------
// 12. Threshold-adaptive INT8 activation codec (per-token symmetric, FP16 scale)
// -----------------------------------------------------------------------------
struct Int8CodecParams {
    uint rows;
    uint hidden;
    uint pad0;
    uint pad1;
};

kernel void udf_quantize_int8_per_token(device const half* src [[buffer(0)]],
                                        device uchar* wire [[buffer(1)]],
                                        constant Int8CodecParams& p [[buffer(2)]],
                                        uint row [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float smax[256];
    threadgroup float sscale;
    const ulong base = ulong(row) * p.hidden;
    float m = 0.0f;
    for (uint c = tid; c < p.hidden; c += 256) {
        m = max(m, fabs(float(src[base + c])));
    }
    smax[tid] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) smax[tid] = max(smax[tid], smax[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device uchar* out = wire + ulong(row) * (p.hidden + 2);
    if (tid == 0) {
        const half scale = half(smax[0] / 127.0f);
        sscale = float(scale);
        const ushort bits = as_type<ushort>(scale);
        out[0] = uchar(bits & 0xFF);
        out[1] = uchar(bits >> 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = sscale;
    device char* q = (device char*)(out + 2);
    if (!(scale > 0.0f)) {
        for (uint c = tid; c < p.hidden; c += 256) q[c] = 0;
        return;
    }
    const float inv = 1.0f / scale;
    for (uint c = tid; c < p.hidden; c += 256) {
        int v = int(rint(float(src[base + c]) * inv));
        v = clamp(v, -127, 127);
        q[c] = char(v);
    }
}

kernel void udf_dequantize_int8_per_token(device const uchar* wire [[buffer(0)]],
                                          device half* dst_hidden [[buffer(1)]],
                                          device half* dst_residual [[buffer(2)]],
                                          constant Int8CodecParams& p [[buffer(3)]],
                                          uint row [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    const device uchar* in = wire + ulong(row) * (p.hidden + 2);
    const ushort bits = ushort(in[0] | (ushort(in[1]) << 8));
    const float scale = float(as_type<half>(bits));
    const device char* q = (const device char*)(in + 2);
    const ulong off = ulong(row) * p.hidden;
    for (uint c = tid; c < p.hidden; c += 256) {
        const half v = half(float(q[c]) * scale);
        dst_hidden[off + c] = v;
        dst_residual[off + c] = v;
    }
}

// -----------------------------------------------------------------------------
// 9. GGUF block-quantised fused linear / lm_head / embedding
//    Q4_0=2, Q5_0=6, Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14,
//    IQ4_XS=23, F32=0, F16=1, BF16=30.
// -----------------------------------------------------------------------------
struct GgufLinearParams {
    uint in_features;
    uint out_features;
    uint batch_rows;
    uint type;
    uint has_bias;
    uint row_stride_bytes;
    uint block_elems;
    uint block_bytes;
};

struct GgufLmHeadParams {
    uint vocab_size;
    uint hidden_size;
    uint num_seqs;
    uint type;
    uint row_stride_bytes;
    uint block_elems;
    uint block_bytes;
    uint pad0;
};

struct GgufEmbedParams {
    uint num_tokens;
    uint hidden_size;
    uint vocab_size;
    uint type;
    uint row_stride_bytes;
    uint block_elems;
    uint block_bytes;
    uint pad0;
};

inline float gguf_half_bits(device const uchar* p) {
    return float(as_type<half>(*(reinterpret_cast<device const ushort*>(p))));
}
inline float gguf_f32_bits(device const uchar* p) {
    return as_type<float>(*(reinterpret_cast<device const uint*>(p)));
}
inline float gguf_bf16_bits(device const uchar* p) {
    const uint bits = uint(*(reinterpret_cast<device const ushort*>(p))) << 16u;
    return as_type<float>(bits);
}
inline void gguf_q4k_scale_min(int j, device const uchar* q, thread uchar& d, thread uchar& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

constant int kGgufIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline int gguf_iq4nl_value(uint idx) {
    return kGgufIq4NlValues[idx & 15u];
}

inline void gguf_q3k_unpack_scales(device const uchar* raw, thread char out[16]) {
    uint a0 = uint(raw[0]) | (uint(raw[1]) << 8u) | (uint(raw[2]) << 16u) | (uint(raw[3]) << 24u);
    uint a1 = uint(raw[4]) | (uint(raw[5]) << 8u) | (uint(raw[6]) << 16u) | (uint(raw[7]) << 24u);
    uint tmp = uint(raw[8]) | (uint(raw[9]) << 8u) | (uint(raw[10]) << 16u) | (uint(raw[11]) << 24u);
    const uint kmask1 = 0x03030303u;
    const uint kmask2 = 0x0f0f0f0fu;
    uint o2 = ((a0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
    uint o3 = ((a1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);
    uint o0 = (a0 & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
    uint o1 = (a1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
    for (uint i = 0u; i < 4u; ++i) {
        out[i]       = as_type<char>(uchar((o0 >> (i * 8u)) & 0xFFu));
        out[i + 4u]  = as_type<char>(uchar((o1 >> (i * 8u)) & 0xFFu));
        out[i + 8u]  = as_type<char>(uchar((o2 >> (i * 8u)) & 0xFFu));
        out[i + 12u] = as_type<char>(uchar((o3 >> (i * 8u)) & 0xFFu));
    }
}

inline float gguf_block_dot(uint type, device const uchar* b, device const half* x) {
    if (type == 0u) { // F32
        return gguf_f32_bits(b) * float(x[0]);
    }
    if (type == 1u) { // F16
        return gguf_half_bits(b) * float(x[0]);
    }
    if (type == 30u) { // BF16
        return gguf_bf16_bits(b) * float(x[0]);
    }
    if (type == 2u) { // Q4_0
        const float d = gguf_half_bits(b);
        device const uchar* qs = b + 2;
        float acc = 0.0f;
        for (uint j = 0; j < 16u; ++j) {
            acc += (float(int(qs[j] & 0x0Fu) - 8) * float(x[j]));
            acc += (float(int(qs[j] >> 4) - 8) * float(x[j + 16u]));
        }
        return d * acc;
    }
    if (type == 6u) { // Q5_0
        const float d = gguf_half_bits(b);
        device const uchar* qh = b + 2;
        device const uchar* qs = b + 6;
        const uint qhb = uint(qh[0]) | (uint(qh[1]) << 8u) | (uint(qh[2]) << 16u) |
                        (uint(qh[3]) << 24u);
        float acc = 0.0f;
        for (uint j = 0; j < 16u; ++j) {
            const int lo = int((qs[j] & 0x0Fu) | (((qhb >> j) & 1u) << 4)) - 16;
            const int hi = int((qs[j] >> 4) | (((qhb >> (j + 16u)) & 1u) << 4)) - 16;
            acc += float(lo) * float(x[j]);
            acc += float(hi) * float(x[j + 16u]);
        }
        return d * acc;
    }
    if (type == 8u) { // Q8_0
        const float d = gguf_half_bits(b);
        device const uchar* qs = b + 2;
        float acc = 0.0f;
        for (uint j = 0; j < 32u; ++j) {
            acc += float(as_type<char>(qs[j])) * float(x[j]);
        }
        return d * acc;
    }
    if (type == 10u) { // Q2_K
        device const uchar* scales = b;
        device const uchar* q = b + 16;
        const float d = gguf_half_bits(b + 80);
        const float dmin = gguf_half_bits(b + 82);
        float acc = 0.0f;
        uint is = 0u;
        for (uint n = 0u; n < 256u; n += 128u) {
            uint shift = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                uchar sc = scales[is++];
                float dl = d * float(sc & 0x0Fu);
                float ml = dmin * float(sc >> 4u);
                for (uint l = 0u; l < 16u; ++l) {
                    acc += (dl * float((q[l] >> shift) & 3u) - ml) * float(x[n + j * 32u + l]);
                }
                sc = scales[is++];
                dl = d * float(sc & 0x0Fu);
                ml = dmin * float(sc >> 4u);
                for (uint l = 0u; l < 16u; ++l) {
                    acc += (dl * float((q[l + 16u] >> shift) & 3u) - ml) * float(x[n + j * 32u + 16u + l]);
                }
                shift += 2u;
            }
            q += 32;
        }
        return acc;
    }
    if (type == 11u) { // Q3_K
        device const uchar* hm = b;
        device const uchar* q = b + 32;
        char scales[16];
        gguf_q3k_unpack_scales(b + 96, scales);
        const float d_all = gguf_half_bits(b + 108);
        float acc = 0.0f;
        uint m = 1u;
        uint is = 0u;
        for (uint n = 0u; n < 256u; n += 128u) {
            uint shift = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                float dl = d_all * float(int(scales[is++]) - 32);
                for (uint l = 0u; l < 16u; ++l) {
                    const int qv = int((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                    acc += (dl * float(qv)) * float(x[n + j * 32u + l]);
                }
                dl = d_all * float(int(scales[is++]) - 32);
                for (uint l = 0u; l < 16u; ++l) {
                    const int qv = int((q[l + 16u] >> shift) & 3u) - ((hm[l + 16u] & m) ? 0 : 4);
                    acc += (dl * float(qv)) * float(x[n + j * 32u + 16u + l]);
                }
                shift += 2u;
                m <<= 1u;
            }
            q += 32;
        }
        return acc;
    }
    if (type == 23u) { // IQ4_XS
        const float d = gguf_half_bits(b);
        const uint scales_h = uint(b[2]) | (uint(b[3]) << 8u);
        device const uchar* scales_l = b + 4;
        device const uchar* qs = b + 8;
        float acc = 0.0f;
        for (uint ib = 0u; ib < 8u; ++ib) {
            const int ls = int(((scales_l[ib >> 1u] >> (4u * (ib & 1u))) & 0x0Fu) |
                               (((scales_h >> (2u * ib)) & 3u) << 4u));
            const float dl = d * float(ls - 32);
            device const uchar* q = qs + ib * 16u;
            float sub = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                sub += float(gguf_iq4nl_value(q[j] & 0x0Fu)) * float(x[ib * 32u + j]);
                sub += float(gguf_iq4nl_value(q[j] >> 4u)) * float(x[ib * 32u + j + 16u]);
            }
            acc += dl * sub;
        }
        return acc;
    }
    if (type == 12u) { // Q4_K
        const float d = gguf_half_bits(b);
        const float dmin = gguf_half_bits(b + 2);
        device const uchar* sc = b + 4;
        device const uchar* qs = b + 16;
        float acc = 0.0f;
        uint is = 0;
        for (uint g = 0; g < 4u; ++g) {
            uchar s0, m0, s1, m1;
            gguf_q4k_scale_min(int(is), sc, s0, m0);
            gguf_q4k_scale_min(int(is + 1u), sc, s1, m1);
            const float d1 = d * float(s0);
            const float m_1 = dmin * float(m0);
            const float d2 = d * float(s1);
            const float m_2 = dmin * float(m1);
            for (uint l = 0; l < 32u; ++l) {
                acc += (d1 * float(qs[l] & 0x0Fu) - m_1) * float(x[g * 64u + l]);
                acc += (d2 * float(qs[l] >> 4) - m_2) * float(x[g * 64u + 32u + l]);
            }
            qs += 32;
            is += 2;
        }
        return acc;
    }
    if (type == 14u) { // Q6_K
        const float d = gguf_half_bits(b + 208);
        device const uchar* ql = b;
        device const uchar* qh = b + 128;
        device const uchar* sc = b + 192;
        float acc = 0.0f;
        for (uint n = 0; n < 256u; n += 128u) {
            const uint ql_off = n / 2u;
            const uint qh_off = n / 4u;
            const uint sc_off = (n / 128u) * 8u;
            for (uint l = 0; l < 32u; ++l) {
                const int is = int(l / 16u);
                const int q1 = int((ql[ql_off + l] & 0x0Fu) | (((qh[qh_off + l] >> 0u) & 3u) << 4)) - 32;
                const int q2 = int((ql[ql_off + 32u + l] & 0x0Fu) | (((qh[qh_off + l] >> 2u) & 3u) << 4)) - 32;
                const int q3 = int((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4u) & 3u) << 4)) - 32;
                const int q4 = int((ql[ql_off + 32u + l] >> 4) | (((qh[qh_off + l] >> 6u) & 3u) << 4)) - 32;
                acc += d * float(as_type<char>(sc[sc_off + is + 0])) * float(q1) * float(x[n + l]);
                acc += d * float(as_type<char>(sc[sc_off + is + 2])) * float(q2) * float(x[n + 32u + l]);
                acc += d * float(as_type<char>(sc[sc_off + is + 4])) * float(q3) * float(x[n + 64u + l]);
                acc += d * float(as_type<char>(sc[sc_off + is + 6])) * float(q4) * float(x[n + 96u + l]);
            }
        }
        return acc;
    }
    return 0.0f;
}

inline float gguf_reduce_threadgroup(float acc, uint tid, uint lane, uint sg_id,
                                     threadgroup float* partials) {
    const float s = simd_sum(acc);
    if (lane == 0u) partials[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (tid == 0u) {
        for (uint i = 0u; i < 4u; ++i) total += partials[i];
    }
    return total;
}

kernel void udf_linear_gguf(device const uchar* w [[buffer(0)]],
                            device const float* bias [[buffer(1)]],
                            device const half* x [[buffer(2)]],
                            device half* y [[buffer(3)]],
                            constant GgufLinearParams& p [[buffer(4)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x;
    const uint b = tgid.y;
    if (row >= p.out_features || b >= p.batch_rows) return;
    const uint nblocks = p.in_features / p.block_elems;
    device const uchar* row_ptr = w + ulong(row) * p.row_stride_bytes;
    device const half* xb = x + ulong(b) * p.in_features;
    float acc = 0.0f;
    for (uint blk = tid; blk < nblocks; blk += 128u) {
        acc += gguf_block_dot(p.type, row_ptr + ulong(blk) * p.block_bytes,
                               xb + ulong(blk) * p.block_elems);
    }
    threadgroup float partials[4];
    const float total = gguf_reduce_threadgroup(acc, tid, lane, sg_id, partials);
    if (tid == 0u) {
        y[ulong(b) * p.out_features + row] =
            half(total + (p.has_bias ? bias[row] : 0.0f));
    }
}

kernel void udf_lm_head_gguf(device const uchar* w [[buffer(0)]],
                             device const half* hidden [[buffer(1)]],
                             device float* logits [[buffer(2)]],
                             constant GgufLmHeadParams& p [[buffer(3)]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x;
    const uint s = tgid.y;
    if (row >= p.vocab_size || s >= p.num_seqs) return;
    const uint nblocks = p.hidden_size / p.block_elems;
    device const uchar* row_ptr = w + ulong(row) * p.row_stride_bytes;
    device const half* xs = hidden + ulong(s) * p.hidden_size;
    float acc = 0.0f;
    for (uint blk = tid; blk < nblocks; blk += 128u) {
        acc += gguf_block_dot(p.type, row_ptr + ulong(blk) * p.block_bytes,
                               xs + ulong(blk) * p.block_elems);
    }
    threadgroup float partials[4];
    const float total = gguf_reduce_threadgroup(acc, tid, lane, sg_id, partials);
    if (tid == 0u) logits[ulong(s) * p.vocab_size + row] = total;
}

inline float gguf_elem(uint type, device const uchar* b, uint idx) {
    if (type == 0u) return gguf_f32_bits(b + idx * 4u);
    if (type == 1u) return gguf_half_bits(b + idx * 2u);
    if (type == 30u) return gguf_bf16_bits(b + idx * 2u);
    if (type == 2u) {
        const float d = gguf_half_bits(b);
        const uint j = idx & 31u;
        const uchar byte = b[2u + (j & 15u)];
        const uint q = (j < 16u) ? (byte & 0x0Fu) : (byte >> 4);
        return d * float(int(q) - 8);
    }
    if (type == 6u) {
        const float d = gguf_half_bits(b);
        device const uchar* qh = b + 2;
        const uint qhb = uint(qh[0]) | (uint(qh[1]) << 8u) | (uint(qh[2]) << 16u) |
                        (uint(qh[3]) << 24u);
        const uint j = idx & 31u;
        const uchar byte = b[6u + (j & 15u)];
        const uint low = (j < 16u) ? (byte & 0x0Fu) : (byte >> 4);
        const uint q = low | (((qhb >> j) & 1u) << 4);
        return d * float(int(q) - 16);
    }
    if (type == 8u) {
        const float d = gguf_half_bits(b);
        return d * float(as_type<char>(b[2u + idx]));
    }
    if (type == 10u) { // Q2_K
        device const uchar* scales = b;
        device const uchar* qs = b + 16;
        const float d = gguf_half_bits(b + 80);
        const float dmin = gguf_half_bits(b + 82);
        const uint half_idx = idx / 128u;
        const uint within = idx & 127u;
        const uint j = within / 32u;
        const uint l = within & 31u;
        const uint is = half_idx * 8u + j * 2u + (l >= 16u ? 1u : 0u);
        const uchar sc = scales[is];
        const uint qv = (qs[half_idx * 32u + l] >> (j * 2u)) & 3u;
        return d * float(sc & 0x0Fu) * float(qv) - dmin * float(sc >> 4u);
    }
    if (type == 11u) { // Q3_K
        device const uchar* hm = b;
        device const uchar* qs = b + 32;
        char scales[16];
        gguf_q3k_unpack_scales(b + 96, scales);
        const float d_all = gguf_half_bits(b + 108);
        const uint half_idx = idx / 128u;
        const uint within = idx & 127u;
        const uint j = within / 32u;
        const uint l = within & 31u;
        const uint is = half_idx * 8u + j * 2u + (l >= 16u ? 1u : 0u);
        const uint m = 1u << (half_idx * 4u + j);
        const int qv = int((qs[half_idx * 32u + l] >> (j * 2u)) & 3u) - ((hm[l] & m) ? 0 : 4);
        return d_all * float(int(scales[is]) - 32) * float(qv);
    }
    if (type == 23u) { // IQ4_XS
        const float d = gguf_half_bits(b);
        const uint scales_h = uint(b[2]) | (uint(b[3]) << 8u);
        device const uchar* scales_l = b + 4;
        device const uchar* qs = b + 8;
        const uint ib = idx / 32u;
        const uint within = idx & 31u;
        const int ls = int(((scales_l[ib >> 1u] >> (4u * (ib & 1u))) & 0x0Fu) |
                           (((scales_h >> (2u * ib)) & 3u) << 4u));
        const uchar byte = qs[ib * 16u + (within & 15u)];
        const uint q = (within < 16u) ? (byte & 0x0Fu) : (byte >> 4u);
        return d * float(ls - 32) * float(gguf_iq4nl_value(q));
    }
    if (type == 12u) {
        const float d = gguf_half_bits(b);
        const float dmin = gguf_half_bits(b + 2);
        device const uchar* sc = b + 4;
        device const uchar* qs = b + 16;
        const uint g = idx / 64u;
        const uint l = idx & 63u;
        const uint sub = g * 2u + (l >= 32u ? 1u : 0u);
        uchar s, m;
        gguf_q4k_scale_min(int(sub), sc, s, m);
        const uchar byte = qs[g * 32u + (l & 31u)];
        const uint q = (l < 32u) ? (byte & 0x0Fu) : (byte >> 4);
        return d * float(s) * float(q) - dmin * float(m);
    }
    if (type == 14u) {
        const float d = gguf_half_bits(b + 208);
        device const uchar* ql = b;
        device const uchar* qh = b + 128;
        device const uchar* sc = b + 192;
        const uint n = (idx / 128u) * 128u;
        const uint within = idx - n;
        const uint l = within & 31u;
        const uint group = within / 32u; // 0..3
        const uint ql_off = n / 2u + (group & 1u) * 32u;
        const uint qh_off = n / 4u + l;
        uint q6 = 0u;
        if (group == 0u) q6 = (ql[ql_off + l] & 0x0Fu) | (((qh[qh_off] >> 0u) & 3u) << 4);
        else if (group == 1u) q6 = (ql[ql_off + l] & 0x0Fu) | (((qh[qh_off] >> 2u) & 3u) << 4);
        else if (group == 2u) q6 = (ql[ql_off + l] >> 4) | (((qh[qh_off] >> 4u) & 3u) << 4);
        else q6 = (ql[ql_off + l] >> 4) | (((qh[qh_off] >> 6u) & 3u) << 4);
        const int is = int(l / 16u);
        const uint scale_idx = (n / 128u) * 8u + is + group * 2u;
        return d * float(as_type<char>(sc[scale_idx])) * float(int(q6) - 32);
    }
    return 0.0f;
}

kernel void udf_embed_gguf(device const uchar* table [[buffer(0)]],
                           device const int* token_ids [[buffer(1)]],
                           device half* hidden_out [[buffer(2)]],
                           constant GgufEmbedParams& p [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.hidden_size || t >= p.num_tokens) return;
    const int tid = token_ids[t];
    half v = half(0.0h);
    if (tid >= 0 && uint(tid) < p.vocab_size) {
        device const uchar* row = table + ulong(uint(tid)) * p.row_stride_bytes;
        const uint blk = c / p.block_elems;
        const uint sub = c - blk * p.block_elems;
        v = half(gguf_elem(p.type, row + ulong(blk) * p.block_bytes, sub));
    }
    hidden_out[ulong(t) * p.hidden_size + c] = v;
}

// =============================================================================
// Qwen2.5-VL vision tower (ViT + patch merger) and M-RoPE kernels
// =============================================================================
struct VisionGemmParams {
    uint m;
    uint n;
    uint k;
    uint has_bias;
};

kernel void udf_vision_gemm_f32_f16(device const float* a [[buffer(0)]],
                                    device const half* w [[buffer(1)]],
                                    device const float* bias [[buffer(2)]],
                                    device float* c [[buffer(3)]],
                                    constant VisionGemmParams& p [[buffer(4)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint2 ltid [[thread_position_in_threadgroup]],
                                    uint lin [[thread_index_in_threadgroup]]) {
    threadgroup float as[64][16];
    threadgroup float ws[64][16];
    const uint m0 = tg.y * 64u;
    const uint n0 = tg.x * 64u;
    float acc[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }
    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        for (uint step = 0u; step < 4u; ++step) {
            const uint idx = lin + step * 256u;
            const uint r = idx >> 4u;
            const uint kk = idx & 15u;
            const uint gm = m0 + r;
            const uint gk = k0 + kk;
            as[r][kk] = (gm < p.m && gk < p.k) ? a[ulong(gm) * p.k + gk] : 0.0f;
        }
        for (uint step = 0u; step < 4u; ++step) {
            const uint idx = lin + step * 256u;
            const uint col = idx >> 4u;
            const uint kk = idx & 15u;
            const uint gn = n0 + col;
            const uint gk = k0 + kk;
)UDF_METAL_SRC";
inline constexpr const char* kMetalKernelsSourcePart4 = R"UDF_METAL_SRC(            ws[col][kk] = (gn < p.n && gk < p.k) ? float(w[ulong(gn) * p.k + gk]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; ++kk) {
            float av[4];
            float bv[4];
            for (int i = 0; i < 4; ++i) av[i] = as[ltid.x * 4u + uint(i)][kk];
            for (int j = 0; j < 4; ++j) bv[j] = ws[ltid.y * 4u + uint(j)][kk];
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0u; i < 4u; ++i) {
        const uint gm = m0 + ltid.x * 4u + i;
        if (gm >= p.m) continue;
        for (uint j = 0u; j < 4u; ++j) {
            const uint gn = n0 + ltid.y * 4u + j;
            if (gn >= p.n) continue;
            float v = acc[i][j];
            if (p.has_bias != 0u) v += bias[gn];
            c[ulong(gm) * p.n + gn] = v;
        }
    }
}

struct VisionNormParams {
    uint rows;
    uint hidden;
    float eps;
    uint pad0;
};

kernel void udf_vision_rmsnorm(device const float* x [[buffer(0)]],
                               device const float* w [[buffer(1)]],
                               device float* out [[buffer(2)]],
                               constant VisionNormParams& p [[buffer(3)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[128];
    if (row >= p.rows) return;
    device const float* src = x + ulong(row) * p.hidden;
    float ss = 0.0f;
    for (uint d = tid; d < p.hidden; d += 128u) ss += src[d] * src[d];
    red[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) red[tid] += red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(red[0] / float(p.hidden) + p.eps);
    device float* dst = out + ulong(row) * p.hidden;
    for (uint d = tid; d < p.hidden; d += 128u) dst[d] = src[d] * inv * w[d];
}

kernel void udf_vision_swiglu(device const float* gate [[buffer(0)]],
                              device const float* up [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant uint& n [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    const float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

inline float vision_erf(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t -
                          0.284496736f) * t + 0.254829592f) * t);
    return sign * (1.0f - poly * exp(-ax * ax));
}

kernel void udf_vision_gelu(device float* x [[buffer(0)]],
                            constant uint& n [[buffer(1)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    const float v = x[gid];
    x[gid] = 0.5f * v * (1.0f + vision_erf(v * 0.7071067811865475f));
}

kernel void udf_vision_add(device float* a [[buffer(0)]],
                           device const float* b [[buffer(1)]],
                           constant uint& n [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    a[gid] += b[gid];
}

struct VisionRopeParams {
    uint n_tokens;
    uint heads;
    uint head_dim;
    uint pad0;
};

kernel void udf_vision_rope2d(device float* q [[buffer(0)]],
                              device float* k [[buffer(1)]],
                              device const float* freqs [[buffer(2)]],
                              constant VisionRopeParams& p [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint t = tg.y;
    if (t >= p.n_tokens || h >= p.heads) return;
    const uint half_dim = p.head_dim / 2u;
    device float* qh = q + (ulong(t) * p.heads + h) * p.head_dim;
    device float* kh = k + (ulong(t) * p.heads + h) * p.head_dim;
    for (uint d = tid; d < half_dim; d += 64u) {
        const float angle = freqs[ulong(t) * half_dim + d];
        const float c = cos(angle);
        const float s = sin(angle);
        const float q0 = qh[d];
        const float q1 = qh[d + half_dim];
        qh[d] = q0 * c - q1 * s;
        qh[d + half_dim] = q1 * c + q0 * s;
        const float k0 = kh[d];
        const float k1 = kh[d + half_dim];
        kh[d] = k0 * c - k1 * s;
        kh[d + half_dim] = k1 * c + k0 * s;
    }
}

struct VisionReorderParams {
    uint rows;
    uint elems;
    uint unit;
    uint pad0;
};

kernel void udf_vision_reorder_fwd(device const float* src [[buffer(0)]],
                                   device const uint* window_index [[buffer(1)]],
                                   device float* dst [[buffer(2)]],
                                   constant VisionReorderParams& p [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
    const ulong total = ulong(p.rows) * p.elems;
    if (ulong(gid) >= total) return;
    const uint row = gid / p.elems;
    const uint c = gid % p.elems;
    const uint wp = row / p.unit;
    const uint sub = row % p.unit;
    const uint src_row = window_index[wp] * p.unit + sub;
    dst[gid] = src[ulong(src_row) * p.elems + c];
}

kernel void udf_vision_reorder_rev(device const float* src [[buffer(0)]],
                                   device const uint* reverse_index [[buffer(1)]],
                                   device float* dst [[buffer(2)]],
                                   constant VisionReorderParams& p [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
    const ulong total = ulong(p.rows) * p.elems;
    if (ulong(gid) >= total) return;
    const uint row = gid / p.elems;
    const uint c = gid % p.elems;
    const uint src_row = reverse_index[row];
    dst[gid] = src[ulong(src_row) * p.elems + c];
}

struct VisionAttnParams {
    uint n_tokens;
    uint heads;
    uint head_dim;
    uint cu_len;
};

kernel void udf_vision_attention(device const float* q [[buffer(0)]],
                                 device const float* k [[buffer(1)]],
                                 device const float* v [[buffer(2)]],
                                 device const uint* cu_seqlens [[buffer(3)]],
                                 device float* out [[buffer(4)]],
                                 constant VisionAttnParams& p [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float qsh[128];
    threadgroup float sc[128];
    threadgroup float red[128];
    const uint h = tg.x;
    const uint t = tg.y;
    if (h >= p.heads || t >= p.n_tokens) return;
    if (tid < p.head_dim) {
        qsh[tid] = q[(ulong(t) * p.heads + h) * p.head_dim + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint begin = 0u;
    uint end = p.n_tokens;
    for (uint i = 0u; i + 1u < p.cu_len; ++i) {
        const uint a = cu_seqlens[i];
        const uint b = cu_seqlens[i + 1u];
        if (t >= a && t < b) {
            begin = a;
            end = b;
            break;
        }
    }
    const float scale = rsqrt(float(p.head_dim));
    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc = 0.0f;
    for (uint c0 = begin; c0 < end; c0 += 128u) {
        const uint chunk = (end - c0 < 128u) ? (end - c0) : 128u;
        float dot = 0.0f;
        if (tid < chunk) {
            device const float* kh = k + (ulong(c0 + tid) * p.heads + h) * p.head_dim;
            for (uint d = 0u; d < p.head_dim; ++d) dot += qsh[d] * kh[d];
            dot *= scale;
        }
        sc[tid] = (tid < chunk) ? dot : -1e30f;
        red[tid] = sc[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (tid < s) red[tid] = fmax(red[tid], red[tid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float cmax = red[0];
        const float new_m = fmax(m_run, cmax);
        const float alpha = exp(m_run - new_m);
        const float w = (tid < chunk) ? exp(sc[tid] - new_m) : 0.0f;
        sc[tid] = w;
        red[tid] = w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (tid < s) red[tid] += red[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float csum = red[0];
        l_run = l_run * alpha + csum;
        if (tid < p.head_dim) acc *= alpha;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.head_dim) {
            for (uint i = 0u; i < chunk; ++i) {
                const float pv = v[(ulong(c0 + i) * p.heads + h) * p.head_dim + tid];
                acc += sc[i] * pv;
            }
        }
        m_run = new_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < p.head_dim) {
        out[(ulong(t) * p.heads + h) * p.head_dim + tid] = l_run > 0.0f ? acc / l_run : 0.0f;
    }
}

struct QkMropeParams {
    uint num_tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint block_size;
    uint max_blocks_per_seq;
    uint has_q_norm;
    uint has_k_norm;
    float rope_theta;
    float rms_eps;
    uint arena_v_half_elems;
    uint use_arena_kv;
    uint has_inv_freq;
    uint mrope_s0;
    uint mrope_s1;
    uint pad0;
};

kernel void udf_qk_norm_rope_append_kv_mrope_f16(
    device half* q_buf [[buffer(0)]],
    device half* k_buf [[buffer(1)]],
    device const half* v_buf [[buffer(2)]],
    device const float* q_norm_w [[buffer(3)]],
    device const float* k_norm_w [[buffer(4)]],
    device half* kv_cache_k [[buffer(5)]],
    device half* kv_cache_v [[buffer(6)]],
    device const int* positions [[buffer(7)]],
    device const int* token_seq_slots [[buffer(8)]],
    device const int* block_table [[buffer(9)]],
    constant QkMropeParams& p [[buffer(10)]],
    device const uint* arena_kv_off256 [[buffer(11)]],
    device const float* rope_inv_freq [[buffer(12)]],
    device const int* positions_t [[buffer(13)]],
    device const int* positions_h [[buffer(14)]],
    device const int* positions_w [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint h_global = tgid.x;
    const uint t = tgid.y;
    const uint total_heads = p.num_q_heads + p.num_kv_heads;
    if (h_global >= total_heads || t >= p.num_tokens) {
        return;
    }
    const uint half_dim = p.head_dim / 2u;
    const bool is_q = h_global < p.num_q_heads;
    const uint head_idx = is_q ? h_global : (h_global - p.num_q_heads);
    const uint q_dim = p.num_q_heads * p.head_dim;
    const uint kv_dim = p.num_kv_heads * p.head_dim;
    device half* head = is_q ? (q_buf + ulong(t) * q_dim + ulong(head_idx) * p.head_dim)
                             : (k_buf + ulong(t) * kv_dim + ulong(head_idx) * p.head_dim);
    const bool use_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
    device const float* norm_w = is_q ? q_norm_w : k_norm_w;
    threadgroup float sg_sums[4];
    float inv_rms = 1.0f;
    if (use_norm) {
        float local_ss = 0.0f;
        for (uint d = tid; d < half_dim; d += 128u) {
            const float x0 = float(head[d]);
            const float x1 = float(head[d + half_dim]);
            local_ss += x0 * x0 + x1 * x1;
        }
        const float sg_s = simd_sum(local_ss);
        if (lane == 0u) sg_sums[sg_id] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float v = (lane < 4u) ? sg_sums[lane] : 0.0f;
            const float tot = simd_sum(v);
            if (lane == 0u) sg_sums[0] = rsqrt(tot / float(p.head_dim) + p.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms = sg_sums[0];
    }
    const int pos = positions[t];
    ulong kv_dst_base_k = 0;
    ulong kv_dst_base_v = 0;
    device const half* v_src = nullptr;
    if (!is_q) {
        const uint seq_slot = uint(token_seq_slots[t]);
        const uint logical_blk = uint(pos) / p.block_size;
        const uint slot_in_blk = uint(pos) % p.block_size;
        const int phys_blk = block_table[ulong(seq_slot) * p.max_blocks_per_seq + logical_blk];
        const ulong in_blk_off = (ulong(slot_in_blk) * kv_dim) + ulong(head_idx) * p.head_dim;
        if (p.use_arena_kv != 0u) {
            const ulong blk_half_base = ulong(arena_kv_off256[phys_blk]) << 7;
            kv_dst_base_k = blk_half_base + in_blk_off;
            kv_dst_base_v = blk_half_base + ulong(p.arena_v_half_elems) + in_blk_off;
        } else {
            const ulong base = (ulong(uint(phys_blk)) * p.block_size + slot_in_blk) * kv_dim +
                               ulong(head_idx) * p.head_dim;
            kv_dst_base_k = base;
            kv_dst_base_v = base;
        }
        v_src = v_buf + ulong(t) * kv_dim + ulong(head_idx) * p.head_dim;
    }
    const int pt = positions_t[t];
    const int ph = positions_h[t];
    const int pw = positions_w[t];
    for (uint d = tid; d < half_dim; d += 128u) {
        float x0 = float(head[d]);
        float x1 = float(head[d + half_dim]);
        if (use_norm) {
            x0 = x0 * inv_rms * norm_w[d];
            x1 = x1 * inv_rms * norm_w[d + half_dim];
        }
        const float freq = p.has_inv_freq != 0u
                               ? rope_inv_freq[d]
                               : 1.0f / pow(p.rope_theta, float(2u * d) / float(p.head_dim));
        const int use_pos = d < p.mrope_s0 ? pt : (d < p.mrope_s0 + p.mrope_s1 ? ph : pw);
        const float angle = float(use_pos) * freq;
        const float c = cos(angle);
        const float s = sin(angle);
        const half out0 = half(x0 * c - x1 * s);
        const half out1 = half(x1 * c + x0 * s);
        head[d] = out0;
        head[d + half_dim] = out1;
        if (!is_q) {
            kv_cache_k[kv_dst_base_k + d] = out0;
            kv_cache_k[kv_dst_base_k + d + half_dim] = out1;
            kv_cache_v[kv_dst_base_v + d] = v_src[d];
            kv_cache_v[kv_dst_base_v + d + half_dim] = v_src[d + half_dim];
        }
    }
}

// -----------------------------------------------------------------------------
// K8V4 Paged KV Cache Kernels (K = Q8_0 256B-aligned, V = Block-32 Q4_0 18B)
// -----------------------------------------------------------------------------
inline float udf_k8v4_fp16_bits_to_f32(ushort h) {
    return float(as_type<half>(h));
}

inline ushort udf_k8v4_f32_to_fp16_bits(float x) {
    return as_type<ushort>(half(x));
}

inline uint udf_align_up_256(uint v) {
    return (v + 255u) & ~255u;
}

kernel void udf_qk_norm_rope_append_kv_k8v4_f16(device half* q_buf [[buffer(0)]],
                                                device half* k_buf [[buffer(1)]],
                                                device const half* v_buf [[buffer(2)]],
                                                device const float* q_norm_w [[buffer(3)]],
                                                device const float* k_norm_w [[buffer(4)]],
                                                device uchar* kv_cache_k [[buffer(5)]],
                                                device uchar* kv_cache_v [[buffer(6)]],
                                                device const int* positions [[buffer(7)]],
                                                device const int* token_seq_slots [[buffer(8)]],
                                                device const int* block_table [[buffer(9)]],
                                                constant QkNormRopeParams& p [[buffer(10)]],
                                                device const uint* arena_kv_off256 [[buffer(11)]],
                                                device const float* rope_inv_freq [[buffer(12)]],
                                                uint2 tgid [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]],
                                                uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint total_heads = p.num_q_heads + p.num_kv_heads;
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= total_heads || t >= p.num_tokens) {
        return;
    }

    const bool is_q = (h < p.num_q_heads);
    const uint head_idx = is_q ? h : (h - p.num_q_heads);
    const uint q_dim = p.num_q_heads * p.head_dim;
    const uint kv_dim = p.num_kv_heads * p.head_dim;
    const uint half_dim = p.head_dim >> 1;

    device half* head = is_q
                            ? (q_buf + ulong(t) * q_dim + ulong(head_idx) * p.head_dim)
                            : (k_buf + ulong(t) * kv_dim + ulong(head_idx) * p.head_dim);
    device const float* norm_w = is_q ? q_norm_w : k_norm_w;
    const bool use_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);

    threadgroup float sg_sums[4];
    float inv_rms = 1.0f;
    if (use_norm) {
        float ss = 0.0f;
        for (uint d = tid; d < p.head_dim; d += 128u) {
            const float x = float(head[d]);
            ss += x * x;
        }
        const float sg_ss = simd_sum(ss);
        if (lane == 0u) {
            sg_sums[sg_id] = sg_ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float v = (lane < 4u) ? sg_sums[lane] : 0.0f;
            const float tot = simd_sum(v);
            if (lane == 0u) {
                sg_sums[0] = rsqrt(tot / float(p.head_dim) + p.rms_eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms = sg_sums[0];
    }

    const int pos = positions[t];
    threadgroup float k_tmp[256];
    for (uint d = tid; d < half_dim; d += 128u) {
        float x0 = float(head[d]);
        float x1 = float(head[d + half_dim]);
        if (use_norm) {
            x0 = x0 * inv_rms * norm_w[d];
            x1 = x1 * inv_rms * norm_w[d + half_dim];
        }
        const float freq = p.has_inv_freq != 0u
                               ? rope_inv_freq[d]
                               : 1.0f / pow(p.rope_theta, float(2u * d) / float(p.head_dim));
        const float angle = float(pos) * freq;
        const float c = cos(angle);
        const float s = sin(angle);
        const float r0 = x0 * c - x1 * s;
        const float r1 = x1 * c + x0 * s;
        head[d] = half(r0);
        head[d + half_dim] = half(r1);
        if (!is_q && p.head_dim <= 256u) {
            k_tmp[d] = r0;
            k_tmp[d + half_dim] = r1;
        }
    }
    if (is_q) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint seq_slot = uint(token_seq_slots[t]);
    const uint logical_blk = uint(pos) / p.block_size;
    const uint slot_in_blk = uint(pos) % p.block_size;
    const int phys_blk = block_table[ulong(seq_slot) * p.max_blocks_per_seq + logical_blk];
    const ulong blk_byte_base = ulong(arena_kv_off256[phys_blk]) << 8;
    const ulong k_blk_off = blk_byte_base;
    // arena_v_half_elems carries k_block_bytes (in bytes) for K8V4.
    const ulong v_blk_off = blk_byte_base + ulong(p.arena_v_half_elems);
    const uint vec_idx = slot_in_blk * p.num_kv_heads + head_idx;

    // 1. Write K as Q8_0 (scales padded to 256 B + int8 data).
    const uint k_scale_region = udf_align_up_256(p.block_size * p.num_kv_heads * 2u);
    float amax = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        const float val = (p.head_dim <= 256u) ? k_tmp[d] : float(head[d]);
        amax = max(amax, fabs(val));
    }
    const float sg_amax = simd_max(amax);
    if (lane == 0u) {
        sg_sums[sg_id] = sg_amax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < 4u) ? sg_sums[lane] : 0.0f;
        const float tot = simd_max(v);
        if (lane == 0u) {
            sg_sums[0] = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float k_scale = (sg_sums[0] > 0.0f) ? (sg_sums[0] / 127.0f) : 0.0f;
    const ushort k_scale_h = udf_k8v4_f32_to_fp16_bits(k_scale);
    const float k_deff = udf_k8v4_fp16_bits_to_f32(k_scale_h);
    const float k_inv_d = (k_deff > 0.0f) ? (1.0f / k_deff) : 0.0f;
    if (tid == 0u) {
        device ushort* k_scales = (device ushort*)(kv_cache_k + k_blk_off);
        k_scales[vec_idx] = k_scale_h;
    }
    device char* k_qdata = (device char*)(kv_cache_k + k_blk_off + k_scale_region) +
                           ulong(vec_idx) * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        const float val = (p.head_dim <= 256u) ? k_tmp[d] : float(head[d]);
        const int q = clamp(int(rint(val * k_inv_d)), -127, 127);
        k_qdata[d] = char(q);
    }

    // 2. Write V as Block-32 Q4_0 (18 bytes per 32 elems, zero-point -8).
    device const half* v_src = v_buf + ulong(t) * kv_dim + ulong(head_idx) * p.head_dim;
    const uint blocks_per_head = p.head_dim >> 5;
    device uchar* v_dst = kv_cache_v + v_blk_off + ulong(vec_idx) * blocks_per_head * 18u;
    for (uint b = tid; b < blocks_per_head; b += 128u) {
        device const half* x = v_src + b * 32u;
        float vmax = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            vmax = max(vmax, fabs(float(x[i])));
        }
        const float v_scale = (vmax > 0.0f) ? (vmax / 7.0f) : 0.0f;
        const ushort v_scale_h = udf_k8v4_f32_to_fp16_bits(v_scale);
        const float v_deff = udf_k8v4_fp16_bits_to_f32(v_scale_h);
        const float v_inv_d = (v_deff > 0.0f) ? (1.0f / v_deff) : 0.0f;
        device uchar* blk = v_dst + b * 18u;
        blk[0] = uchar(v_scale_h & 0xFFu);
        blk[1] = uchar((v_scale_h >> 8) & 0xFFu);
        for (uint j = 0u; j < 16u; ++j) {
            const int q0 = clamp(int(rint(float(x[j]) * v_inv_d)) + 8, 0, 15);
            const int q1 = clamp(int(rint(float(x[j + 16u]) * v_inv_d)) + 8, 0, 15);
            blk[2u + j] = uchar(q0 | (q1 << 4));
        }
    }
}

kernel void udf_paged_attention_k8v4_f16(device const half* q_buf [[buffer(0)]],
                                         device const uchar* kv_cache_k [[buffer(1)]],
                                         device const uchar* kv_cache_v [[buffer(2)]],
                                         device const int* block_table [[buffer(3)]],
                                         device const int* seq_lens [[buffer(4)]],
                                         device const int* positions [[buffer(5)]],
                                         device const int* token_seq_slots [[buffer(6)]],
                                         device half* attn_out [[buffer(7)]],
                                         constant PagedAttnParams& p [[buffer(8)]],
                                         device const uint* arena_kv_off256 [[buffer(9)]],
                                         device const int* true_seq_lens [[buffer(10)]],
                                         uint2 tgid [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint qh = tgid.x;
    const uint t = tgid.y;
    if (qh >= p.num_q_heads || t >= p.num_tokens) {
        return;
    }

    const uint q_dim = p.num_q_heads * p.head_dim;
    const uint gqa_group = p.num_q_heads / p.num_kv_heads;
    const uint kvh = qh / gqa_group;
    const uint k_scale_region = udf_align_up_256(p.block_size * p.num_kv_heads * 2u);
    const uint blocks_per_head = p.head_dim >> 5;

    const uint seq_slot = uint(token_seq_slots[t]);
    const uint q_pos = uint(positions[t]);
    const uint compact_len = uint(seq_lens[seq_slot]);
    const uint true_len = uint(true_seq_lens[seq_slot]);
    const uint future_suffix = true_len - min(true_len, q_pos + 1u);
    const uint max_kv = p.pad0 ? compact_len - min(compact_len, future_suffix)
                               : min(compact_len, q_pos + 1u);
    device const int* seq_blocks = block_table + ulong(seq_slot) * p.max_blocks_per_seq;
    device const half* q_head = q_buf + ulong(t) * q_dim + ulong(qh) * p.head_dim;
    device half* o_head = attn_out + ulong(t) * q_dim + ulong(qh) * p.head_dim;

    float q_reg[8];
    float o_reg[8];
    uint n_elems = 0u;
    for (uint d = lane; d < p.head_dim && n_elems < 8u; d += 32u) {
        q_reg[n_elems] = float(q_head[d]);
        o_reg[n_elems] = 0.0f;
        ++n_elems;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    for (uint pos = sg_id; pos < max_kv; pos += 8u) {
        const int phys_blk = seq_blocks[pos / p.block_size];
        const uint sb = pos % p.block_size;
        const uint vec_idx = sb * p.num_kv_heads + kvh;
        const ulong blk_byte_base = ulong(arena_kv_off256[phys_blk]) << 8;
        const ulong k_blk_off = blk_byte_base;
        const ulong v_blk_off = blk_byte_base + ulong(p.arena_v_half_elems);

        device const ushort* k_scales = (device const ushort*)(kv_cache_k + k_blk_off);
        const float k_scale = udf_k8v4_fp16_bits_to_f32(k_scales[vec_idx]);
        device const char* k_qdata =
            (device const char*)(kv_cache_k + k_blk_off + k_scale_region) +
            ulong(vec_idx) * p.head_dim;

        float partial_dot = 0.0f;
        for (uint j = 0u; j < n_elems; ++j) {
            partial_dot += q_reg[j] * float(k_qdata[lane + j * 32u]);
        }
        const float dot_val = simd_sum(partial_dot) * k_scale;
        const float score = dot_val * p.inv_sqrt_d;
        const float m_new = max(m_i, score);
        const float alpha = (score > m_i) ? exp(m_i - m_new) : 1.0f;
        const float p_ij = (score > m_i) ? 1.0f : exp(score - m_new);

        device const uchar* v_head =
            kv_cache_v + v_blk_off + ulong(vec_idx) * blocks_per_head * 18u;
        for (uint j = 0u; j < n_elems; ++j) {
            const uint d = lane + j * 32u;
            const uint b = d >> 5;
            const uint r = d & 31u;
            device const uchar* blk = v_head + b * 18u;
            const ushort v_scale_h = ushort(blk[0]) | (ushort(blk[1]) << 8);
            const float v_scale = udf_k8v4_fp16_bits_to_f32(v_scale_h);
            const uchar byte_val = blk[2u + (r & 15u)];
            const int nib = (r < 16u) ? int(byte_val & 0x0Fu) : int((byte_val >> 4) & 0x0Fu);
            const float v_val = v_scale * float(nib - 8);
            o_reg[j] = o_reg[j] * alpha + p_ij * v_val;
        }
        l_i = l_i * alpha + p_ij;
        m_i = m_new;
    }

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8][256];
    if (lane == 0u) {
        sh_m[sg_id] = m_i;
        sh_l[sg_id] = l_i;
    }
    for (uint j = 0u; j < n_elems; ++j) {
        sh_o[sg_id][lane + j * 32u] = o_reg[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float mg = -1e30f;
        for (uint s = 0u; s < 8u; ++s) {
            if (sh_l[s] > 0.0f) {
                mg = max(mg, sh_m[s]);
            }
        }
        float lg = 0.0f;
        float acc[8];
        for (uint j = 0u; j < n_elems; ++j) {
            acc[j] = 0.0f;
        }
        for (uint s = 0u; s < 8u; ++s) {
            if (sh_l[s] > 0.0f) {
                const float w = exp(sh_m[s] - mg);
                lg += sh_l[s] * w;
                for (uint j = 0u; j < n_elems; ++j) {
                    acc[j] += w * sh_o[s][lane + j * 32u];
                }
            }
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        for (uint j = 0u; j < n_elems; ++j) {
            o_head[lane + j * 32u] = half(acc[j] * inv_l);
        }
    }
}

// -----------------------------------------------------------------------------
// Hadamard-Rotated Q4_0 Paged KV Cache Kernels (R = H * D, 18 B / 32 elems)
// -----------------------------------------------------------------------------
inline float udf_q4_rademacher_sign(uint i) {
    ulong z = (ulong(i) + 1ul) * 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z ^= (z >> 31);
    return (z & 1ul) ? -1.0f : 1.0f;
}

inline void udf_q4_fwht_pow2_tg(threadgroup float* x, uint n, uint tid, uint stride) {
    for (uint len = 1u; len < n; len <<= 1) {
        const uint half_total = n >> 1;
        for (uint idx = tid; idx < half_total; idx += stride) {
            const uint block = idx / len;
            const uint off = idx & (len - 1u);
            const uint i0 = block * (len << 1) + off;
            const uint i1 = i0 + len;
            const float u = x[i0];
            const float v = x[i1];
            x[i0] = u + v;
            x[i1] = u - v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float scale = rsqrt(float(n));
    for (uint i = tid; i < n; i += stride) {
        x[i] *= scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void udf_q4_fwht_tg(threadgroup float* x, uint head_dim, uint tid, uint stride) {
    if (head_dim > 0u && (head_dim & (head_dim - 1u)) == 0u) {
        udf_q4_fwht_pow2_tg(x, head_dim, tid, stride);
    } else {
)UDF_METAL_SRC";
inline constexpr const char* kMetalKernelsSourcePart5 = R"UDF_METAL_SRC(        for (uint off = 0u; off + 32u <= head_dim; off += 32u) {
            udf_q4_fwht_pow2_tg(x + off, 32u, tid, stride);
        }
    }
}

inline void udf_q4_apply_r_tg(threadgroup float* x, uint head_dim, uint tid, uint stride) {
    for (uint i = tid; i < head_dim; i += stride) {
        x[i] *= udf_q4_rademacher_sign(i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    udf_q4_fwht_tg(x, head_dim, tid, stride);
}

inline void udf_q4_apply_rt_tg(threadgroup float* x, uint head_dim, uint tid, uint stride) {
    udf_q4_fwht_tg(x, head_dim, tid, stride);
    for (uint i = tid; i < head_dim; i += stride) {
        x[i] *= udf_q4_rademacher_sign(i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void udf_qk_norm_rope_append_kv_q4_f16(device half* q_buf [[buffer(0)]],
                                              device half* k_buf [[buffer(1)]],
                                              device const half* v_buf [[buffer(2)]],
                                              device const float* q_norm_w [[buffer(3)]],
                                              device const float* k_norm_w [[buffer(4)]],
                                              device uchar* kv_cache_k [[buffer(5)]],
                                              device uchar* kv_cache_v [[buffer(6)]],
                                              device const int* positions [[buffer(7)]],
                                              device const int* token_seq_slots [[buffer(8)]],
                                              device const int* block_table [[buffer(9)]],
                                              constant QkNormRopeParams& p [[buffer(10)]],
                                              device const uint* arena_kv_off256 [[buffer(11)]],
                                              device const float* rope_inv_freq [[buffer(12)]],
                                              uint2 tgid [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]],
                                              uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint total_heads = p.num_q_heads + p.num_kv_heads;
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= total_heads || t >= p.num_tokens) {
        return;
    }

    const bool is_q = (h < p.num_q_heads);
    const uint head_idx = is_q ? h : (h - p.num_q_heads);
    const uint q_dim = p.num_q_heads * p.head_dim;
    const uint kv_dim = p.num_kv_heads * p.head_dim;
    const uint half_dim = p.head_dim >> 1;

    device half* head = is_q
                            ? (q_buf + ulong(t) * q_dim + ulong(head_idx) * p.head_dim)
                            : (k_buf + ulong(t) * kv_dim + ulong(head_idx) * p.head_dim);
    device const float* norm_w = is_q ? q_norm_w : k_norm_w;
    const bool use_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);

    threadgroup float sg_sums[4];
    float inv_rms = 1.0f;
    if (use_norm) {
        float ss = 0.0f;
        for (uint d = tid; d < p.head_dim; d += 128u) {
            const float x = float(head[d]);
            ss += x * x;
        }
        const float sg_ss = simd_sum(ss);
        if (lane == 0u) {
            sg_sums[sg_id] = sg_ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float v = (lane < 4u) ? sg_sums[lane] : 0.0f;
            const float tot = simd_sum(v);
            if (lane == 0u) {
                sg_sums[0] = rsqrt(tot / float(p.head_dim) + p.rms_eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms = sg_sums[0];
    }

    const int pos = positions[t];
    threadgroup float rot_buf[256];
    for (uint d = tid; d < half_dim; d += 128u) {
        float x0 = float(head[d]);
        float x1 = float(head[d + half_dim]);
        if (use_norm) {
            x0 = x0 * inv_rms * norm_w[d];
            x1 = x1 * inv_rms * norm_w[d + half_dim];
        }
        const float freq = p.has_inv_freq != 0u
                               ? rope_inv_freq[d]
                               : 1.0f / pow(p.rope_theta, float(2u * d) / float(p.head_dim));
        const float angle = float(pos) * freq;
        const float c = cos(angle);
        const float s = sin(angle);
        const float r0 = x0 * c - x1 * s;
        const float r1 = x1 * c + x0 * s;
        head[d] = half(r0);
        head[d + half_dim] = half(r1);
        if (!is_q) {
            rot_buf[d] = r0;
            rot_buf[d + half_dim] = r1;
        }
    }
    if (is_q) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint seq_slot = uint(token_seq_slots[t]);
    const uint logical_blk = uint(pos) / p.block_size;
    const uint slot_in_blk = uint(pos) % p.block_size;
    const int phys_blk = block_table[ulong(seq_slot) * p.max_blocks_per_seq + logical_blk];
    const ulong blk_byte_base = ulong(arena_kv_off256[phys_blk]) << 8;
    const ulong k_blk_off = blk_byte_base;
    const ulong v_blk_off = blk_byte_base + ulong(p.arena_v_half_elems);
    const uint vec_idx = slot_in_blk * p.num_kv_heads + head_idx;
    const uint blocks_per_head = p.head_dim >> 5;

    // 1. Rotate K_rope and pack into Block-32 Q4_0.
    udf_q4_apply_r_tg(rot_buf, p.head_dim, tid, 128u);
    device uchar* k_dst = kv_cache_k + k_blk_off + ulong(vec_idx) * blocks_per_head * 18u;
    for (uint b = tid; b < blocks_per_head; b += 128u) {
        threadgroup const float* x = rot_buf + b * 32u;
        float kmax = 0.0f;
        for (uint i = 0u; i < 32u; ++i) kmax = max(kmax, fabs(x[i]));
        const float sc = (kmax > 0.0f) ? (kmax / 7.0f) : 0.0f;
        const ushort sc_h = udf_k8v4_f32_to_fp16_bits(sc);
        const float d_eff = udf_k8v4_fp16_bits_to_f32(sc_h);
        const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        device uchar* blk = k_dst + b * 18u;
        blk[0] = uchar(sc_h & 0xFFu);
        blk[1] = uchar((sc_h >> 8) & 0xFFu);
        for (uint j = 0u; j < 16u; ++j) {
            const int q0 = clamp(int(rint(x[j] * inv_d)) + 8, 0, 15);
            const int q1 = clamp(int(rint(x[j + 16u] * inv_d)) + 8, 0, 15);
            blk[2u + j] = uchar(q0 | (q1 << 4));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Load V, rotate, and pack into Block-32 Q4_0.
    device const half* v_src = v_buf + ulong(t) * kv_dim + ulong(head_idx) * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        rot_buf[d] = float(v_src[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    udf_q4_apply_r_tg(rot_buf, p.head_dim, tid, 128u);
    device uchar* v_dst = kv_cache_v + v_blk_off + ulong(vec_idx) * blocks_per_head * 18u;
    for (uint b = tid; b < blocks_per_head; b += 128u) {
        threadgroup const float* x = rot_buf + b * 32u;
        float vmax = 0.0f;
        for (uint i = 0u; i < 32u; ++i) vmax = max(vmax, fabs(x[i]));
        const float sc = (vmax > 0.0f) ? (vmax / 7.0f) : 0.0f;
        const ushort sc_h = udf_k8v4_f32_to_fp16_bits(sc);
        const float d_eff = udf_k8v4_fp16_bits_to_f32(sc_h);
        const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        device uchar* blk = v_dst + b * 18u;
        blk[0] = uchar(sc_h & 0xFFu);
        blk[1] = uchar((sc_h >> 8) & 0xFFu);
        for (uint j = 0u; j < 16u; ++j) {
            const int q0 = clamp(int(rint(x[j] * inv_d)) + 8, 0, 15);
            const int q1 = clamp(int(rint(x[j + 16u] * inv_d)) + 8, 0, 15);
            blk[2u + j] = uchar(q0 | (q1 << 4));
        }
    }
}

kernel void udf_paged_attention_q4_f16(device const half* q_buf [[buffer(0)]],
                                       device const uchar* kv_cache_k [[buffer(1)]],
                                       device const uchar* kv_cache_v [[buffer(2)]],
                                       device const int* block_table [[buffer(3)]],
                                       device const int* seq_lens [[buffer(4)]],
                                       device const int* positions [[buffer(5)]],
                                       device const int* token_seq_slots [[buffer(6)]],
                                       device half* attn_out [[buffer(7)]],
                                       constant PagedAttnParams& p [[buffer(8)]],
                                       device const uint* arena_kv_off256 [[buffer(9)]],
                                       device const int* true_seq_lens [[buffer(10)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint qh = tgid.x;
    const uint t = tgid.y;
    if (qh >= p.num_q_heads || t >= p.num_tokens) {
        return;
    }

    const uint q_dim = p.num_q_heads * p.head_dim;
    const uint gqa_group = p.num_q_heads / p.num_kv_heads;
    const uint kvh = qh / gqa_group;
    const uint blocks_per_head = p.head_dim >> 5;

    const uint seq_slot = uint(token_seq_slots[t]);
    const uint q_pos = uint(positions[t]);
    const uint compact_len = uint(seq_lens[seq_slot]);
    const uint true_len = uint(true_seq_lens[seq_slot]);
    const uint future_suffix = true_len - min(true_len, q_pos + 1u);
    const uint max_kv = p.pad0 ? compact_len - min(compact_len, future_suffix)
                               : min(compact_len, q_pos + 1u);
    device const int* seq_blocks = block_table + ulong(seq_slot) * p.max_blocks_per_seq;
    device const half* q_head = q_buf + ulong(t) * q_dim + ulong(qh) * p.head_dim;
    device half* o_head = attn_out + ulong(t) * q_dim + ulong(qh) * p.head_dim;

    // Rotate Q once per head into Hadamard space (256 threads = 8 simdgroups).
    threadgroup float q_sh[256];
    for (uint d = tid; d < p.head_dim; d += 256u) {
        q_sh[d] = float(q_head[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    udf_q4_apply_r_tg(q_sh, p.head_dim, tid, 256u);

    float q_reg[8];
    float o_reg[8];
    uint n_elems = 0u;
    for (uint d = lane; d < p.head_dim && n_elems < 8u; d += 32u) {
        q_reg[n_elems] = q_sh[d];
        o_reg[n_elems] = 0.0f;
        ++n_elems;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    for (uint pos = sg_id; pos < max_kv; pos += 8u) {
        const int phys_blk = seq_blocks[pos / p.block_size];
        const uint sb = pos % p.block_size;
        const uint vec_idx = sb * p.num_kv_heads + kvh;
        const ulong blk_byte_base = ulong(arena_kv_off256[phys_blk]) << 8;
        const ulong k_blk_off = blk_byte_base;
        const ulong v_blk_off = blk_byte_base + ulong(p.arena_v_half_elems);

        device const uchar* k_head =
            kv_cache_k + k_blk_off + ulong(vec_idx) * blocks_per_head * 18u;
        float partial_dot = 0.0f;
        for (uint j = 0u; j < n_elems; ++j) {
            const uint d = lane + j * 32u;
            const uint b = d >> 5;
            const uint r = d & 31u;
            device const uchar* blk = k_head + b * 18u;
            const ushort k_scale_h = ushort(blk[0]) | (ushort(blk[1]) << 8);
            const float k_scale = udf_k8v4_fp16_bits_to_f32(k_scale_h);
            const uchar byte_val = blk[2u + (r & 15u)];
            const int nib = (r < 16u) ? int(byte_val & 0x0Fu) : int((byte_val >> 4) & 0x0Fu);
            partial_dot += q_reg[j] * (k_scale * float(nib - 8));
        }
        const float dot_val = simd_sum(partial_dot);
        const float score = dot_val * p.inv_sqrt_d;
        const float m_new = max(m_i, score);
        const float alpha = (score > m_i) ? exp(m_i - m_new) : 1.0f;
        const float p_ij = (score > m_i) ? 1.0f : exp(score - m_new);

        device const uchar* v_head =
            kv_cache_v + v_blk_off + ulong(vec_idx) * blocks_per_head * 18u;
        for (uint j = 0u; j < n_elems; ++j) {
            const uint d = lane + j * 32u;
            const uint b = d >> 5;
            const uint r = d & 31u;
            device const uchar* blk = v_head + b * 18u;
            const ushort v_scale_h = ushort(blk[0]) | (ushort(blk[1]) << 8);
            const float v_scale = udf_k8v4_fp16_bits_to_f32(v_scale_h);
            const uchar byte_val = blk[2u + (r & 15u)];
            const int nib = (r < 16u) ? int(byte_val & 0x0Fu) : int((byte_val >> 4) & 0x0Fu);
            o_reg[j] = o_reg[j] * alpha + p_ij * (v_scale * float(nib - 8));
        }
        l_i = l_i * alpha + p_ij;
        m_i = m_new;
    }

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8][256];
    if (lane == 0u) {
        sh_m[sg_id] = m_i;
        sh_l[sg_id] = l_i;
    }
    for (uint j = 0u; j < n_elems; ++j) {
        sh_o[sg_id][lane + j * 32u] = o_reg[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float mg = -1e30f;
        for (uint s = 0u; s < 8u; ++s) {
            if (sh_l[s] > 0.0f) mg = max(mg, sh_m[s]);
        }
        float lg = 0.0f;
        float acc[8];
        for (uint j = 0u; j < n_elems; ++j) acc[j] = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            if (sh_l[s] > 0.0f) {
                const float w = exp(sh_m[s] - mg);
                lg += sh_l[s] * w;
                for (uint j = 0u; j < n_elems; ++j) acc[j] += w * sh_o[s][lane + j * 32u];
            }
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        for (uint j = 0u; j < n_elems; ++j) {
            q_sh[lane + j * 32u] = acc[j] * inv_l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Single inverse Hadamard transform per head after split-KV merge.
    udf_q4_apply_rt_tg(q_sh, p.head_dim, tid, 256u);
    for (uint d = tid; d < p.head_dim; d += 256u) {
        o_head[d] = half(q_sh[d]);
    }
}

// =============================================================================
// v0.3.0 Phase 1D: Gated DeltaNet (LinearRecurrent), Partial IMROPE & Q-Gate
// =============================================================================

struct GdnConv1dParams {
    ulong seq_state_stride;
    ulong layer_conv_off;
    uint num_seqs;
    uint seq_len;
    uint conv_channels;
    uint conv_k;
};

struct GdnRecurrenceParams {
    ulong seq_state_stride;
    ulong layer_ssm_off;
    uint num_seqs;
    uint seq_len;
    uint num_k_heads;
    uint num_v_heads;
    uint v_dim;
    float rms_eps;
};

struct GdnGatedNormParams {
    uint num_tokens;
    uint num_v_heads;
    uint v_dim;
    float rms_eps;
};

struct GdnQGateParams {
    uint num_tokens;
    uint num_q_heads;
    uint head_dim;
    uint count;
};

struct QkNormPartialRopeParams {
    uint num_tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint block_size;
    uint max_blocks_per_seq;
    uint has_q_norm;
    uint has_k_norm;
    uint use_arena_kv;
    uint arena_v_half_elems;
    uint has_inv_freq;
    float rope_theta;
    float rms_eps;
};

inline float udf_silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline float udf_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float udf_softplus_f32(float x) {
    return x > 20.0f ? x : log(1.0f + exp(x));
}

// 1. Causal 1D short convolution + SiLU (per-channel, zero cross-TG race).
kernel void udf_gdn_conv1d_silu_f16(device const half* qkv_in [[buffer(0)]],
                                    device const float* conv_w [[buffer(1)]],
                                    device float* state_pool [[buffer(2)]],
                                    device const int* slot_ids [[buffer(3)]],
                                    device float* qkv_conv_out [[buffer(4)]],
                                    constant GdnConv1dParams& p [[buffer(5)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= p.conv_channels || b >= p.num_seqs) {
        return;
    }
    const uint slot = uint(slot_ids[b]);
    const uint hist_k = p.conv_k - 1u;
    device float* cs = state_pool + ulong(slot) * p.seq_state_stride +
                       p.layer_conv_off + ulong(c) * hist_k;
    device const float* cw = conv_w + ulong(c) * p.conv_k;

    float h[7];
    float w[8];
    for (uint k = 0u; k < hist_k && k < 7u; ++k) {
        h[k] = cs[k];
    }
    for (uint k = 0u; k < p.conv_k && k < 8u; ++k) {
        w[k] = cw[k];
    }

    const ulong tok_base = ulong(b) * p.seq_len;
    for (uint t = 0u; t < p.seq_len; ++t) {
        const ulong idx = (tok_base + t) * p.conv_channels + c;
        const float x = float(qkv_in[idx]);
        float acc = x * w[hist_k];
        if (hist_k == 3u) {
            acc = fma(h[0], w[0], acc);
            acc = fma(h[1], w[1], acc);
            acc = fma(h[2], w[2], acc);
            h[0] = h[1];
            h[1] = h[2];
            h[2] = x;
        } else {
            for (uint k = 0u; k < hist_k; ++k) {
                acc = fma(h[k], w[k], acc);
            }
            for (uint k = 0u; k + 1u < hist_k; ++k) {
                h[k] = h[k + 1u];
            }
            h[hist_k - 1u] = x;
        }
        qkv_conv_out[idx] = udf_silu_f32(acc);
    }

    for (uint k = 0u; k < hist_k && k < 7u; ++k) {
        cs[k] = h[k];
    }
}

// 2. V-Tile (32) Shared-Memory Resident Gated DeltaNet Recurrence.
//    grid = (num_v_heads * (v_dim / 32), num_seqs), tg = (32, 1, 1) (1 simdgroup).
template <uint KDim>
inline void udf_gdn_recurrence_vtile32_impl(device const float* qkv_conv,
                                            device const half* alpha_in,
                                            device const half* beta_in,
                                            device const float* ssm_a,
                                            device const float* dt_bias,
                                            device float* state_pool,
                                            device const int* slot_ids,
                                            device float* attn_out,
                                            constant GdnRecurrenceParams& p,
                                            threadgroup float (&s_tile)[KDim][32],
                                            threadgroup float (&q_s)[KDim],
                                            threadgroup float (&k_s)[KDim],
                                            uint2 tgid,
                                            uint lane) {
    constexpr uint kVTile = 32u;
    const uint tiles_per_head = p.v_dim / kVTile;
    const uint hv = tgid.x / tiles_per_head;
    const uint tile_idx = tgid.x % tiles_per_head;
    const uint b = tgid.y;
    if (hv >= p.num_v_heads || b >= p.num_seqs) {
        return;
    }

    const uint j = tile_idx * kVTile + lane;
    const uint hk = hv % p.num_k_heads;
    const uint slot = uint(slot_ids[b]);

    device float* s_global = state_pool + ulong(slot) * p.seq_state_stride +
                             p.layer_ssm_off + ulong(hv) * p.v_dim * KDim;
    device const float* s_row_g = s_global + ulong(j) * KDim;
    for (uint i = 0u; i < KDim; ++i) {
        s_tile[i][lane] = s_row_g[i];
    }

    const ulong conv_c = ulong(2u * p.num_k_heads * KDim + p.num_v_heads * p.v_dim);
    const ulong k_base_off = ulong(p.num_k_heads) * KDim;
    const ulong v_base_off = 2ul * k_base_off;
    const ulong z_dim = ulong(p.num_v_heads) * p.v_dim;
    const float q_scale = rsqrt(float(KDim));
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const ulong tok_base = ulong(b) * p.seq_len;

    for (uint t = 0u; t < p.seq_len; ++t) {
        const ulong tok = tok_base + t;
        device const float* x_t = qkv_conv + tok * conv_c;
        device const float* q_g = x_t + ulong(hk) * KDim;
        device const float* k_g = x_t + k_base_off + ulong(hk) * KDim;

        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (uint i = lane; i < KDim; i += 32u) {
            const float qv = q_g[i];
            const float kv = k_g[i];
            q_s[i] = qv;
            k_s[i] = kv;
            q_ss = fma(qv, qv, q_ss);
            k_ss = fma(kv, kv, k_ss);
        }
        q_ss = simd_sum(q_ss);
        k_ss = simd_sum(k_ss);
        const float q_inv = rsqrt(q_ss + p.rms_eps);
        const float k_inv = rsqrt(k_ss + p.rms_eps);
        for (uint i = lane; i < KDim; i += 32u) {
            q_s[i] *= q_inv;
            k_s[i] *= k_inv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float beta_val = udf_sigmoid_f32(float(beta_in[tok * p.num_v_heads + hv]));
        const float alpha_val = float(alpha_in[tok * p.num_v_heads + hv]);
        const float decay = exp(udf_softplus_f32(alpha_val + dt_b) * a_val);
        const float v_j = x_t[v_base_off + ulong(hv) * p.v_dim + j];

        float dot_sk = 0.0f;
        for (uint i = 0u; i < KDim; ++i) {
            const float sv = s_tile[i][lane] * decay;
            s_tile[i][lane] = sv;
            dot_sk = fma(sv, k_s[i], dot_sk);
        }
        const float delta_j = (v_j - dot_sk) * beta_val;

        float dot_sq = 0.0f;
        for (uint i = 0u; i < KDim; ++i) {
            const float sv = fma(delta_j, k_s[i], s_tile[i][lane]);
            s_tile[i][lane] = sv;
            dot_sq = fma(sv, q_s[i], dot_sq);
        }

        attn_out[tok * z_dim + ulong(hv) * p.v_dim + j] = dot_sq * q_scale;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* s_row_out = s_global + ulong(j) * KDim;
    for (uint i = 0u; i < KDim; ++i) {
        s_row_out[i] = s_tile[i][lane];
    }
}

kernel void udf_gdn_recurrence_vtile32_k128(device const float* qkv_conv [[buffer(0)]],
                                            device const half* alpha_in [[buffer(1)]],
                                            device const half* beta_in [[buffer(2)]],
                                            device const float* ssm_a [[buffer(3)]],
                                            device const float* dt_bias [[buffer(4)]],
                                            device float* state_pool [[buffer(5)]],
                                            device const int* slot_ids [[buffer(6)]],
                                            device float* attn_out [[buffer(7)]],
                                            constant GdnRecurrenceParams& p [[buffer(8)]],
                                            uint2 tgid [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_tile[128][32];
    threadgroup float q_s[128];
    threadgroup float k_s[128];
    udf_gdn_recurrence_vtile32_impl<128u>(qkv_conv, alpha_in, beta_in, ssm_a, dt_bias,
                                          state_pool, slot_ids, attn_out, p,
                                          s_tile, q_s, k_s, tgid, lane);
}

kernel void udf_gdn_recurrence_vtile32_k64(device const float* qkv_conv [[buffer(0)]],
                                           device const half* alpha_in [[buffer(1)]],
                                           device const half* beta_in [[buffer(2)]],
                                           device const float* ssm_a [[buffer(3)]],
                                           device const float* dt_bias [[buffer(4)]],
                                           device float* state_pool [[buffer(5)]],
                                           device const int* slot_ids [[buffer(6)]],
                                           device float* attn_out [[buffer(7)]],
                                           constant GdnRecurrenceParams& p [[buffer(8)]],
                                           uint2 tgid [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_tile[64][32];
    threadgroup float q_s[64];
    threadgroup float k_s[64];
    udf_gdn_recurrence_vtile32_impl<64u>(qkv_conv, alpha_in, beta_in, ssm_a, dt_bias,
                                         state_pool, slot_ids, attn_out, p,
                                         s_tile, q_s, k_s, tgid, lane);
}

// 3. Fused Gated RMSNorm: RMSNorm(o, ssm_norm, eps) * SiLU(z)
//    grid = (num_v_heads, num_tokens), tg = (128, 1, 1)
kernel void udf_gdn_gated_rmsnorm_f16(device const float* o_in [[buffer(0)]],
                                      device const float* ssm_norm [[buffer(1)]],
                                      device const half* z_in [[buffer(2)]],
                                      device half* out_buf [[buffer(3)]],
                                      constant GdnGatedNormParams& p [[buffer(4)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint hv = tgid.x;
    const uint t = tgid.y;
    if (hv >= p.num_v_heads || t >= p.num_tokens) {
        return;
    }
    const ulong base = (ulong(t) * p.num_v_heads + hv) * p.v_dim;

    float local_ss = 0.0f;
    for (uint d = tid; d < p.v_dim; d += 128u) {
        const float v = o_in[base + d];
        local_ss = fma(v, v, local_ss);
    }
    local_ss = simd_sum(local_ss);

    threadgroup float sg_sums[4];
    if (lane == 0u) {
        sg_sums[sg_id] = local_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float s = (lane < 4u) ? sg_sums[lane] : 0.0f;
        const float tot = simd_sum(s);
        if (lane == 0u) {
            sg_sums[0] = rsqrt(tot / float(p.v_dim) + p.rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    for (uint d = tid; d < p.v_dim; d += 128u) {
        const float normed = o_in[base + d] * inv_rms * ssm_norm[d];
        const float zv = float(z_in[base + d]);
        out_buf[base + d] = half(normed * udf_silu_f32(zv));
    }
}

// 4. Interleaved [Q | gate] de-interleave & output sigmoid gate
kernel void udf_gdn_deinterleave_q_gate_f16(device const half* q_full [[buffer(0)]],
                                            device half* q_out [[buffer(1)]],
                                            device half* gate_out [[buffer(2)]],
                                            constant GdnQGateParams& p [[buffer(3)]],
                                            uint2 tgid [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    const uint h = tgid.x;
    const uint total_heads = p.num_tokens * p.num_q_heads;
    if (h >= total_heads) {
        return;
    }
    const ulong dst_base = ulong(h) * p.head_dim;
    const ulong src_base = ulong(h) * 2ul * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        q_out[dst_base + d] = q_full[src_base + d];
        gate_out[dst_base + d] = q_full[src_base + p.head_dim + d];
    }
}

kernel void udf_apply_attn_output_gate_f16(device half* attn_out [[buffer(0)]],
                                           device const half* gate [[buffer(1)]],
                                           constant GdnQGateParams& p [[buffer(2)]],
                                           uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) {
        return;
    }
    const float g = float(gate[gid]);
    attn_out[gid] = half(float(attn_out[gid]) * udf_sigmoid_f32(g));
}

// 5. QK-norm + split-half Partial IMROPE + KV append (supports head_dim=256, rotary_dim <= head_dim).
kernel void udf_qk_norm_partial_imrope_append_kv_f16(
    device half* q_buf [[buffer(0)]],
    device half* k_buf [[buffer(1)]],
    device const half* v_buf [[buffer(2)]],
    device const float* q_norm_w [[buffer(3)]],
    device const float* k_norm_w [[buffer(4)]],
    device half* kv_cache_k [[buffer(5)]],
    device half* kv_cache_v [[buffer(6)]],
    device const int* positions [[buffer(7)]],
    device const int* token_seq_slots [[buffer(8)]],
    device const int* block_table [[buffer(9)]],
    constant QkNormPartialRopeParams& p [[buffer(10)]],
    device const uint* arena_kv_off256 [[buffer(11)]],
    device const float* rope_inv_freq [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]) {
    const uint h_global = tgid.x;
    const uint t = tgid.y;
    const uint total_heads = p.num_q_heads + p.num_kv_heads;
    if (h_global >= total_heads || t >= p.num_tokens) {
        return;
    }

    const bool is_q = h_global < p.num_q_heads;
    const uint head_idx = is_q ? h_global : (h_global - p.num_q_heads);
    const uint q_dim = p.num_q_heads * p.head_dim;
    const uint kv_dim = p.num_kv_heads * p.head_dim;
    device half* head = is_q
                            ? (q_buf + ulong(t) * q_dim + ulong(head_idx) * p.head_dim)
                            : (k_buf + ulong(t) * kv_dim + ulong(head_idx) * p.head_dim);

    const bool use_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
    device const float* norm_w = is_q ? q_norm_w : k_norm_w;
    if (use_norm) {
        float local_ss = 0.0f;
        for (uint d = tid; d < p.head_dim; d += 128u) {
            const float x = float(head[d]);
            local_ss = fma(x, x, local_ss);
        }
        const float sg_s = simd_sum(local_ss);
        threadgroup float sg_sums[4];
        if (lane == 0u) {
            sg_sums[sg_id] = sg_s;
)UDF_METAL_SRC";
inline constexpr const char* kMetalKernelsSourcePart6 = R"UDF_METAL_SRC(        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float v = (lane < 4u) ? sg_sums[lane] : 0.0f;
            const float tot = simd_sum(v);
            if (lane == 0u) {
                sg_sums[0] = rsqrt(tot / float(p.head_dim) + p.rms_eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sg_sums[0];
        for (uint d = tid; d < p.head_dim; d += 128u) {
            head[d] = half(float(head[d]) * inv_rms * norm_w[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint rdim = (p.rotary_dim > 0u && p.rotary_dim < p.head_dim) ? p.rotary_dim : p.head_dim;
    const uint half_rot = rdim / 2u;
    const float pos_f = float(positions[t]);
    for (uint d = tid; d < half_rot; d += 128u) {
        const float freq = p.has_inv_freq != 0u
                               ? rope_inv_freq[d]
                               : 1.0f / pow(p.rope_theta, float(2u * d) / float(rdim));
        const float angle = pos_f * freq;
        const float c = cos(angle);
        const float s = sin(angle);
        const float x0 = float(head[d]);
        const float x1 = float(head[d + half_rot]);
        head[d] = half(x0 * c - x1 * s);
        head[d + half_rot] = half(x1 * c + x0 * s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!is_q && kv_cache_k != nullptr && kv_cache_v != nullptr && v_buf != nullptr) {
        const uint pos = uint(positions[t]);
        const uint seq_slot = uint(token_seq_slots[t]);
        const uint logical_blk = pos / p.block_size;
        const uint slot_in_blk = pos % p.block_size;
        const int phys_blk = block_table[ulong(seq_slot) * p.max_blocks_per_seq + logical_blk];
        if (phys_blk >= 0) {
            const ulong in_blk_off = ulong(slot_in_blk) * kv_dim + ulong(head_idx) * p.head_dim;
            ulong dst_k = 0ul;
            ulong dst_v = 0ul;
            if (p.use_arena_kv != 0u) {
                const ulong blk_half = ulong(arena_kv_off256[phys_blk]) << 7;
                dst_k = blk_half + in_blk_off;
                dst_v = blk_half + ulong(p.arena_v_half_elems) + in_blk_off;
            } else {
                const ulong base =
                    (ulong(uint(phys_blk)) * p.block_size + slot_in_blk) * kv_dim +
                    ulong(head_idx) * p.head_dim;
                dst_k = base;
                dst_v = base;
            }
            device const half* v_src = v_buf + ulong(t) * kv_dim + ulong(head_idx) * p.head_dim;
            for (uint d = tid; d < p.head_dim; d += 128u) {
                kv_cache_k[dst_k + d] = head[d];
                kv_cache_v[dst_v + d] = v_src[d];
            }
        }
    }
}
)UDF_METAL_SRC";

inline const std::string kMetalKernelsSourceStorage = std::string(kMetalKernelsSourcePart1) + std::string(kMetalKernelsSourcePart2) + std::string(kMetalKernelsSourcePart3) + std::string(kMetalKernelsSourcePart4) + std::string(kMetalKernelsSourcePart5) + std::string(kMetalKernelsSourcePart6);
inline const char* const kMetalKernelsSource = kMetalKernelsSourceStorage.c_str();

} // namespace udf::backends::detail
