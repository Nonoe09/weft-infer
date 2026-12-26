#include "cuda_gdn_kernels.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace udf::backends::cuda_kernels {

namespace {

__device__ __forceinline__ float silu_f32(float x) noexcept {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) noexcept {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// -----------------------------------------------------------------------------
// 1. Causal 1D short convolution + SiLU (in-place conv_state update)
// -----------------------------------------------------------------------------
__global__ void gdn_conv1d_silu_f16_kernel(
    const half* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ state_pool,
    std::size_t seq_state_stride,
    std::size_t layer_conv_off,
    const std::int32_t* __restrict__ d_slot_ids,
    float* __restrict__ qkv_conv_out,
    std::uint32_t num_seqs,
    std::uint32_t seq_len,
    std::uint32_t conv_channels,
    std::uint32_t conv_k) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (c >= conv_channels || b >= num_seqs) {
        return;
    }
    const std::uint32_t slot = static_cast<std::uint32_t>(d_slot_ids[b]);
    const std::uint32_t hist_k = conv_k - 1U;
    float* cs = state_pool + static_cast<std::size_t>(slot) * seq_state_stride +
                layer_conv_off + static_cast<std::size_t>(c) * hist_k;
    const float* cw = conv_w + static_cast<std::size_t>(c) * conv_k;

    // Support k <= 8 in registers with zero local-memory spill.
    float h[7];
    float w[8];
#pragma unroll
    for (std::uint32_t k = 0; k < hist_k && k < 7U; ++k) {
        h[k] = cs[k];
    }
#pragma unroll
    for (std::uint32_t k = 0; k < conv_k && k < 8U; ++k) {
        w[k] = cw[k];
    }

    const std::size_t tok_base = static_cast<std::size_t>(b) * seq_len;
    for (std::uint32_t t = 0; t < seq_len; ++t) {
        const std::size_t idx = (tok_base + t) * conv_channels + c;
        const float x = __half2float(qkv_in[idx]);
        float acc = x * w[hist_k];
        if (hist_k == 3U) {
            acc = fmaf(h[0], w[0], acc);
            acc = fmaf(h[1], w[1], acc);
            acc = fmaf(h[2], w[2], acc);
            h[0] = h[1];
            h[1] = h[2];
            h[2] = x;
        } else {
            for (std::uint32_t k = 0; k < hist_k; ++k) {
                acc = fmaf(h[k], w[k], acc);
            }
            for (std::uint32_t k = 0; k + 1U < hist_k; ++k) {
                h[k] = h[k + 1U];
            }
            h[hist_k - 1U] = x;
        }
        qkv_conv_out[idx] = silu_f32(acc);
    }

#pragma unroll
    for (std::uint32_t k = 0; k < hist_k && k < 7U; ++k) {
        cs[k] = h[k];
    }
}

// -----------------------------------------------------------------------------
// 2. V-Tile Shared-Memory Resident Gated DeltaNet Recurrence
//    grid  = (num_v_heads * (v_dim / 32), num_seqs)
//    block = 32 (1 warp per tile)
//    smem  = S_tile[128][32] (16 KiB, bank-conflict-free) + q[128] + k[128] (1 KiB)
// -----------------------------------------------------------------------------
template <std::uint32_t KDim>
__global__ void gdn_recurrence_vtile32_kernel(
    const float* __restrict__ qkv_conv,
    const half* __restrict__ alpha_in,
    const half* __restrict__ beta_in,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ state_pool,
    std::size_t seq_state_stride,
    std::size_t layer_ssm_off,
    const std::int32_t* __restrict__ d_slot_ids,
    float* __restrict__ attn_out,
    std::uint32_t num_seqs,
    std::uint32_t seq_len,
    std::uint32_t num_k_heads,
    std::uint32_t num_v_heads,
    std::uint32_t v_dim,
    float rms_eps) {
    constexpr std::uint32_t kVTile = 32U;
    const std::uint32_t tiles_per_head = v_dim / kVTile;
    const std::uint32_t hv = blockIdx.x / tiles_per_head;
    const std::uint32_t tile_idx = blockIdx.x % tiles_per_head;
    const std::uint32_t b = blockIdx.y;
    if (hv >= num_v_heads || b >= num_seqs) {
        return;
    }

    const std::uint32_t lane = threadIdx.x; // 0..31
    const std::uint32_t j = tile_idx * kVTile + lane; // output dim owned by this lane
    const std::uint32_t hk = hv % num_k_heads;
    const std::uint32_t slot = static_cast<std::uint32_t>(d_slot_ids[b]);

    // Bank-conflict-free layout: lane `tx` owns column `tx` across all i in [0, KDim).
    __shared__ float s_tile[KDim][kVTile];
    __shared__ float q_s[KDim];
    __shared__ float k_s[KDim];

    float* s_global = state_pool + static_cast<std::size_t>(slot) * seq_state_stride +
                      layer_ssm_off + static_cast<std::size_t>(hv) * v_dim * KDim;

    // Load initial S_tile[j, i] into s_tile[i][lane].
    const float* s_row_g = s_global + static_cast<std::size_t>(j) * KDim;
    for (std::uint32_t i = 0; i < KDim; ++i) {
        s_tile[i][lane] = s_row_g[i];
    }

    const std::size_t conv_c = static_cast<std::size_t>(2U * num_k_heads * KDim + num_v_heads * v_dim);
    const std::size_t k_base_off = static_cast<std::size_t>(num_k_heads) * KDim;
    const std::size_t v_base_off = 2ULL * k_base_off;
    const std::size_t z_dim = static_cast<std::size_t>(num_v_heads) * v_dim;
    const float q_scale = rsqrtf(static_cast<float>(KDim));
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const std::size_t tok_base = static_cast<std::size_t>(b) * seq_len;

    for (std::uint32_t t = 0; t < seq_len; ++t) {
        const std::size_t tok = tok_base + t;
        const float* x_t = qkv_conv + tok * conv_c;
        const float* q_g = x_t + static_cast<std::size_t>(hk) * KDim;
        const float* k_g = x_t + k_base_off + static_cast<std::size_t>(hk) * KDim;

        // Cooperative load + L2 norm for Q and K.
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (std::uint32_t i = lane; i < KDim; i += 32U) {
            const float qv = q_g[i];
            const float kv = k_g[i];
            q_s[i] = qv;
            k_s[i] = kv;
            q_ss = fmaf(qv, qv, q_ss);
            k_ss = fmaf(kv, kv, k_ss);
        }
        q_ss = warp_reduce_sum(q_ss);
        k_ss = warp_reduce_sum(k_ss);
        const float q_inv = rsqrtf(q_ss + rms_eps);
        const float k_inv = rsqrtf(k_ss + rms_eps);
        for (std::uint32_t i = lane; i < KDim; i += 32U) {
            q_s[i] *= q_inv;
            k_s[i] *= k_inv;
        }
        __syncwarp();

        const float beta_val = sigmoid_f32(__half2float(beta_in[tok * num_v_heads + hv]));
        const float alpha_val = __half2float(alpha_in[tok * num_v_heads + hv]);
        const float decay = expf(softplus_f32(alpha_val + dt_b) * a_val);
        const float v_j = x_t[v_base_off + static_cast<std::size_t>(hv) * v_dim + j];

        // 1. Decay S_tile & dot(S_tile[j,:], k)
        float dot_sk = 0.0f;
        for (std::uint32_t i = 0; i < KDim; ++i) {
            const float sv = s_tile[i][lane] * decay;
            s_tile[i][lane] = sv;
            dot_sk = fmaf(sv, k_s[i], dot_sk);
        }
        const float delta_j = (v_j - dot_sk) * beta_val;

        // 2. Outer product update S_tile[j,i] += delta_j * k[i] & dot(S_tile[j,:], q)
        float dot_sq = 0.0f;
        for (std::uint32_t i = 0; i < KDim; ++i) {
            const float sv = fmaf(delta_j, k_s[i], s_tile[i][lane]);
            s_tile[i][lane] = sv;
            dot_sq = fmaf(sv, q_s[i], dot_sq);
        }

        attn_out[tok * z_dim + static_cast<std::size_t>(hv) * v_dim + j] = dot_sq * q_scale;
        __syncwarp();
    }

    // Write back final S_tile to global ssm_state once.
    float* s_row_out = s_global + static_cast<std::size_t>(j) * KDim;
    for (std::uint32_t i = 0; i < KDim; ++i) {
        s_row_out[i] = s_tile[i][lane];
    }
}

// -----------------------------------------------------------------------------
// 3. Fused Gated RMSNorm: RMSNorm(o, ssm_norm, eps) * SiLU(z)
//    grid = (num_v_heads, num_tokens), block = 128
// -----------------------------------------------------------------------------
__global__ void gdn_gated_rmsnorm_f16_kernel(
    const float* __restrict__ o_in,
    const float* __restrict__ ssm_norm,
    const half* __restrict__ z_in,
    half* __restrict__ out_buf,
    std::uint32_t num_v_heads,
    std::uint32_t v_dim,
    float rms_eps) {
    const std::uint32_t hv = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (hv >= num_v_heads) {
        return;
    }
    const std::size_t base =
        (static_cast<std::size_t>(t) * num_v_heads + hv) * v_dim;

    float local_ss = 0.0f;
    for (std::uint32_t d = threadIdx.x; d < v_dim; d += blockDim.x) {
        const float v = o_in[base + d];
        local_ss = fmaf(v, v, local_ss);
    }
    local_ss = warp_reduce_sum(local_ss);

    __shared__ float warp_sums[4];
    const std::uint32_t wid = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    if (lane == 0U) {
        warp_sums[wid] = local_ss;
    }
    __syncthreads();
    if (wid == 0U) {
        const float s = lane < (blockDim.x >> 5U) ? warp_sums[lane] : 0.0f;
        warp_sums[0] = rsqrtf(warp_reduce_sum(s) / static_cast<float>(v_dim) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = warp_sums[0];

    for (std::uint32_t d = threadIdx.x; d < v_dim; d += blockDim.x) {
        const float normed = o_in[base + d] * inv_rms * ssm_norm[d];
        const float zv = __half2float(z_in[base + d]);
        out_buf[base + d] = __float2half_rn(normed * silu_f32(zv));
    }
}

// -----------------------------------------------------------------------------
// 4. Interleaved [Q | gate] de-interleave & output sigmoid gate
// -----------------------------------------------------------------------------
__global__ void gdn_deinterleave_q_gate_f16_kernel(
    const half* __restrict__ q_full,
    half* __restrict__ q_out,
    half* __restrict__ gate_out,
    std::uint32_t total_heads,
    std::uint32_t head_dim) {
    const std::uint32_t h = blockIdx.x;
    if (h >= total_heads) {
        return;
    }
    const std::size_t dst_base = static_cast<std::size_t>(h) * head_dim;
    const std::size_t src_base = static_cast<std::size_t>(h) * 2ULL * head_dim;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_out[dst_base + d] = q_full[src_base + d];
        gate_out[dst_base + d] = q_full[src_base + head_dim + d];
    }
}

__global__ void apply_attn_output_gate_f16_kernel(
    half* __restrict__ attn_out,
    const half* __restrict__ gate,
    std::uint32_t count) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        const float o = __half2float(attn_out[idx]);
        const float g = __half2float(gate[idx]);
        attn_out[idx] = __float2half_rn(o * sigmoid_f32(g));
    }
}

// -----------------------------------------------------------------------------
// 5. QK-Norm + Partial split-half IMROPE + Paged KV append helpers
// -----------------------------------------------------------------------------
__global__ void qk_norm_partial_imrope_f16_kernel(
    half* __restrict__ q_buf,
    half* __restrict__ k_buf,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const std::int32_t* __restrict__ positions,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t rotary_dim,
    bool has_q_norm,
    bool has_k_norm,
    float rope_theta,
    float rms_eps) {
    const std::uint32_t h_idx = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t total_heads = num_q_heads + num_kv_heads;
    if (h_idx >= total_heads || t >= num_tokens) {
        return;
    }
    const bool is_q = h_idx < num_q_heads;
    const std::uint32_t h = is_q ? h_idx : (h_idx - num_q_heads);
    const std::uint32_t row_heads = is_q ? num_q_heads : num_kv_heads;
    half* head = (is_q ? q_buf : k_buf) +
                 (static_cast<std::size_t>(t) * row_heads + h) * head_dim;
    const float* nw = is_q ? (has_q_norm ? q_norm_w : nullptr)
                           : (has_k_norm ? k_norm_w : nullptr);

    __shared__ float sh[256];
    float local_ss = 0.0f;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = __half2float(head[d]);
        sh[d] = v;
        local_ss = fmaf(v, v, local_ss);
    }
    if (nw != nullptr) {
        local_ss = warp_reduce_sum(local_ss);
        __shared__ float wsum[8];
        const std::uint32_t wid = threadIdx.x >> 5U;
        const std::uint32_t lane = threadIdx.x & 31U;
        if (lane == 0U) wsum[wid] = local_ss;
        __syncthreads();
        if (wid == 0U) {
            const float s = lane < (blockDim.x >> 5U) ? wsum[lane] : 0.0f;
            wsum[0] = rsqrtf(warp_reduce_sum(s) / static_cast<float>(head_dim) + rms_eps);
        }
        __syncthreads();
        const float inv = wsum[0];
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            sh[d] = sh[d] * inv * nw[d];
        }
    }
    __syncthreads();

    const std::uint32_t half_rot = rotary_dim >> 1U;
    const float pos = static_cast<float>(positions[t]);
    for (std::uint32_t d = threadIdx.x; d < half_rot; d += blockDim.x) {
        const float freq =
            1.0f / powf(rope_theta, static_cast<float>(2U * d) / static_cast<float>(rotary_dim));
        const float angle = pos * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float x0 = sh[d];
        const float x1 = sh[d + half_rot];
        head[d] = __float2half_rn(x0 * c - x1 * s);
        head[d + half_rot] = __float2half_rn(x1 * c + x0 * s);
    }
    for (std::uint32_t d = rotary_dim + threadIdx.x; d < head_dim; d += blockDim.x) {
        head[d] = __float2half_rn(sh[d]);
    }
}

__global__ void append_kv_f16_kernel(
    const half* __restrict__ k_buf,
    const half* __restrict__ v_buf,
    half* __restrict__ kv_k,
    half* __restrict__ kv_v,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ token_seq_slots,
    const std::int32_t* __restrict__ block_table,
    std::uint32_t num_tokens,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    const std::uint32_t* __restrict__ arena_kv_off256,
    std::uint32_t arena_v_half_elems) {
    const std::uint32_t kh = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (kh >= num_kv_heads || t >= num_tokens) {
        return;
    }
    const std::int32_t pos = positions[t];
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::uint32_t lb = static_cast<std::uint32_t>(pos) / block_size;
    const std::uint32_t sib = static_cast<std::uint32_t>(pos) % block_size;
    const std::int32_t phys =
        block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + lb];
    if (phys < 0) return;

    const std::uint32_t kv_dim = num_kv_heads * head_dim;
    const std::size_t src_off = (static_cast<std::size_t>(t) * num_kv_heads + kh) * head_dim;
    half* k_dst_base = arena_kv_off256
                           ? (kv_k + (static_cast<std::size_t>(arena_kv_off256[phys]) << 7))
                           : (kv_k + static_cast<std::size_t>(phys) * block_size * kv_dim);
    half* v_dst_base = arena_kv_off256
                           ? (k_dst_base + arena_v_half_elems)
                           : (kv_v + static_cast<std::size_t>(phys) * block_size * kv_dim);
    // Match cuda_kernels.cu KV block layout: [kv_head][slot_in_block][head_dim].
    const std::size_t dst_off = (static_cast<std::size_t>(kh) * block_size + sib) * head_dim;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_dst_base[dst_off + d] = k_buf[src_off + d];
        v_dst_base[dst_off + d] = v_buf[src_off + d];
    }
}

__device__ __forceinline__ void quantize_head_q8_warp(const half* __restrict__ src,
                                                      half* __restrict__ scale_slot,
                                                      signed char* __restrict__ q_slot,
                                                      std::uint32_t head_dim,
                                                      std::uint32_t lane) {
    float local_max = 0.0f;
    for (std::uint32_t d = lane; d < head_dim; d += 32U) {
        local_max = fmaxf(local_max, fabsf(__half2float(src[d])));
    }
    local_max = warp_reduce_max(local_max);
    const half sh = __float2half_rn(local_max > 0.0f ? (local_max / 127.0f) : 0.0f);
    const float scale = __half2float(sh);
    if (lane == 0U) *scale_slot = sh;
    for (std::uint32_t d = lane; d < head_dim; d += 32U) {
        int q = 0;
        if (scale > 0.0f) {
            q = __float2int_rn(__half2float(src[d]) / scale);
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
        }
        q_slot[d] = static_cast<signed char>(q);
    }
}

__global__ void append_kv_q8_kernel(
    const half* __restrict__ k_buf,
    const half* __restrict__ v_buf,
    unsigned char* __restrict__ kv_base,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ token_seq_slots,
    const std::int32_t* __restrict__ block_table,
    std::uint32_t num_tokens,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    const std::uint32_t* __restrict__ arena_kv_off256,
    std::uint32_t kv_half_bytes,
    std::uint32_t scale_region_bytes) {
    const std::uint32_t kh = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (kh >= num_kv_heads || t >= num_tokens) return;
    const std::int32_t pos = positions[t];
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::uint32_t lb = static_cast<std::uint32_t>(pos) / block_size;
    const std::uint32_t sib = static_cast<std::uint32_t>(pos) % block_size;
    const std::int32_t phys =
        block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + lb];
    if (phys < 0) return;

    const std::size_t blk_base = arena_kv_off256
                                     ? (static_cast<std::size_t>(arena_kv_off256[phys]) << 8)
                                     : (static_cast<std::size_t>(phys) * 2ULL * kv_half_bytes);
    const std::size_t scale_idx = static_cast<std::size_t>(kh) * block_size + sib;
    const std::size_t src_off = (static_cast<std::size_t>(t) * num_kv_heads + kh) * head_dim;
    unsigned char* k_blk = kv_base + blk_base;
    unsigned char* v_blk = k_blk + kv_half_bytes;
    quantize_head_q8_warp(
        k_buf + src_off, reinterpret_cast<half*>(k_blk) + scale_idx,
        reinterpret_cast<signed char*>(k_blk + scale_region_bytes) + scale_idx * head_dim,
        head_dim, threadIdx.x);
    quantize_head_q8_warp(
        v_buf + src_off, reinterpret_cast<half*>(v_blk) + scale_idx,
        reinterpret_cast<signed char*>(v_blk + scale_region_bytes) + scale_idx * head_dim,
        head_dim, threadIdx.x);
}

__global__ void append_kv_k8v4_kernel(
    const half* __restrict__ k_buf,
    const half* __restrict__ v_buf,
    unsigned char* __restrict__ kv_base,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ token_seq_slots,
    const std::int32_t* __restrict__ block_table,
    std::uint32_t num_tokens,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    const std::uint32_t* __restrict__ arena_kv_off256,
    std::uint32_t kv_k_bytes,
    std::uint32_t kv_v_bytes,
    std::uint32_t scale_region_bytes) {
    const std::uint32_t kh = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (kh >= num_kv_heads || t >= num_tokens) return;
    const std::int32_t pos = positions[t];
    const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
    const std::uint32_t lb = static_cast<std::uint32_t>(pos) / block_size;
    const std::uint32_t sib = static_cast<std::uint32_t>(pos) % block_size;
    const std::int32_t phys =
        block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + lb];
    if (phys < 0) return;

    const std::size_t blk_base = arena_kv_off256
                                     ? (static_cast<std::size_t>(arena_kv_off256[phys]) << 8)
                                     : (static_cast<std::size_t>(phys) * (kv_k_bytes + kv_v_bytes));
    const std::size_t scale_idx = static_cast<std::size_t>(kh) * block_size + sib;
    const std::size_t src_off = (static_cast<std::size_t>(t) * num_kv_heads + kh) * head_dim;
    unsigned char* k_blk = kv_base + blk_base;
    quantize_head_q8_warp(
        k_buf + src_off, reinterpret_cast<half*>(k_blk) + scale_idx,
        reinterpret_cast<signed char*>(k_blk + scale_region_bytes) + scale_idx * head_dim,
        head_dim, threadIdx.x);

    // Pack V as block-32 Q4_0 (18 bytes / 32 elems: 2B fp16 scale + 16B packed nibbles).
    unsigned char* v_blk = k_blk + kv_k_bytes;
    const std::uint32_t q4_blocks = head_dim >> 5U;
    const std::size_t v_head_off = scale_idx * q4_blocks * 18ULL;
    const half* v_src = v_buf + src_off;
    for (std::uint32_t b = threadIdx.x; b < q4_blocks; b += 32U) {
        float amax = 0.0f;
        const std::uint32_t base = b * 32U;
        for (std::uint32_t i = 0; i < 32U; ++i) {
            amax = fmaxf(amax, fabsf(__half2float(v_src[base + i])));
        }
        const half dh = __float2half_rn(amax > 0.0f ? (amax / 7.0f) : 0.0f);
        const float d = __half2float(dh);
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        unsigned char* dst = v_blk + v_head_off + b * 18ULL;
        *reinterpret_cast<half*>(dst) = dh;
        for (std::uint32_t i = 0; i < 16U; ++i) {
            int q0 = __float2int_rn(__half2float(v_src[base + i]) * id) + 8;
            int q1 = __float2int_rn(__half2float(v_src[base + i + 16U]) * id) + 8;
            q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            dst[2U + i] = static_cast<unsigned char>((q1 << 4) | q0);
        }
    }
}

} // namespace

void launch_gdn_conv1d_silu_f16(
    const void* qkv_in_f16,
    const float* conv_w_f32,
    float* state_pool_base,
    std::size_t seq_state_stride_floats,
    std::size_t layer_conv_offset_floats,
    const std::int32_t* d_slot_ids,
    float* qkv_conv_out_f32,
    std::uint32_t num_seqs,
    std::uint32_t seq_len,
    std::uint32_t conv_channels,
    std::uint32_t conv_kernel_size,
    cudaStream_t stream) {
    if (num_seqs == 0U || seq_len == 0U || conv_channels == 0U || conv_kernel_size < 2U) {
        return;
    }
    const dim3 block(256U);
    const dim3 grid((conv_channels + 255U) / 256U, num_seqs);
    gdn_conv1d_silu_f16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const half*>(qkv_in_f16), conv_w_f32, state_pool_base,
        seq_state_stride_floats, layer_conv_offset_floats, d_slot_ids,
        qkv_conv_out_f32, num_seqs, seq_len, conv_channels, conv_kernel_size);
}

void launch_gdn_recurrence_f16(
    const float* qkv_conv_f32,
    const void* alpha_f16,
    const void* beta_f16,
    const float* ssm_a_f32,
    const float* dt_bias_f32,
    float* state_pool_base,
    std::size_t seq_state_stride_floats,
    std::size_t layer_ssm_offset_floats,
    const std::int32_t* d_slot_ids,
    float* attn_out_f32,
    std::uint32_t num_seqs,
    std::uint32_t seq_len,
    std::uint32_t num_k_heads,
    std::uint32_t num_v_heads,
    std::uint32_t k_dim,
    std::uint32_t v_dim,
    float rms_eps,
    cudaStream_t stream) {
    if (num_seqs == 0U || seq_len == 0U || num_v_heads == 0U || (v_dim % 32U) != 0U) {
        return;
    }
    const dim3 grid(num_v_heads * (v_dim / 32U), num_seqs);
    const dim3 block(32U);
    if (k_dim == 128U) {
        gdn_recurrence_vtile32_kernel<128U><<<grid, block, 0, stream>>>(
            qkv_conv_f32, static_cast<const half*>(alpha_f16), static_cast<const half*>(beta_f16),
            ssm_a_f32, dt_bias_f32, state_pool_base, seq_state_stride_floats,
            layer_ssm_offset_floats, d_slot_ids, attn_out_f32, num_seqs, seq_len,
            num_k_heads, num_v_heads, v_dim, rms_eps);
    } else if (k_dim == 64U) {
        gdn_recurrence_vtile32_kernel<64U><<<grid, block, 0, stream>>>(
            qkv_conv_f32, static_cast<const half*>(alpha_f16), static_cast<const half*>(beta_f16),
            ssm_a_f32, dt_bias_f32, state_pool_base, seq_state_stride_floats,
            layer_ssm_offset_floats, d_slot_ids, attn_out_f32, num_seqs, seq_len,
            num_k_heads, num_v_heads, v_dim, rms_eps);
    }
}

void launch_gdn_gated_rmsnorm_f16(
    const float* o_f32,
    const float* ssm_norm_f32,
    const void* z_f16,
    void* out_f16,
    std::uint32_t num_tokens,
    std::uint32_t num_v_heads,
    std::uint32_t v_dim,
    float rms_eps,
    cudaStream_t stream) {
    if (num_tokens == 0U || num_v_heads == 0U || v_dim == 0U) {
        return;
    }
    const dim3 grid(num_v_heads, num_tokens);
    const dim3 block(128U);
    gdn_gated_rmsnorm_f16_kernel<<<grid, block, 0, stream>>>(
        o_f32, ssm_norm_f32, static_cast<const half*>(z_f16), static_cast<half*>(out_f16),
        num_v_heads, v_dim, rms_eps);
}

void launch_gdn_deinterleave_q_gate_f16(
    const void* q_full_f16,
    void* q_out_f16,
    void* gate_out_f16,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t head_dim,
    cudaStream_t stream) {
    const std::uint32_t total_heads = num_tokens * num_q_heads;
    if (total_heads == 0U || head_dim == 0U) {
        return;
    }
    const std::uint32_t threads = head_dim <= 128U ? 128U : 256U;
    gdn_deinterleave_q_gate_f16_kernel<<<total_heads, threads, 0, stream>>>(
        static_cast<const half*>(q_full_f16), static_cast<half*>(q_out_f16),
        static_cast<half*>(gate_out_f16), total_heads, head_dim);
}

void launch_apply_attn_output_gate_f16(
    void* attn_out_f16,
    const void* gate_f16,
    std::uint32_t count,
    cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    apply_attn_output_gate_f16_kernel<<<(count + 255U) / 256U, 256U, 0, stream>>>(
        static_cast<half*>(attn_out_f16), static_cast<const half*>(gate_f16), count);
}

void launch_qk_norm_partial_imrope_f16(
    void* q_f16,
    void* k_f16,
    const float* q_norm_w_f32,
    const float* k_norm_w_f32,
    const std::int32_t* positions,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t rotary_dim,
    bool has_q_norm,
    bool has_k_norm,
    float rope_theta,
    float rms_eps,
    cudaStream_t stream) {
    if (num_tokens == 0U || head_dim == 0U) {
        return;
    }
    const dim3 grid(num_q_heads + num_kv_heads, num_tokens);
    const dim3 block(head_dim <= 128U ? 128U : 256U);
    qk_norm_partial_imrope_f16_kernel<<<grid, block, 0, stream>>>(
        static_cast<half*>(q_f16), static_cast<half*>(k_f16), q_norm_w_f32, k_norm_w_f32,
        positions, num_tokens, num_q_heads, num_kv_heads, head_dim, rotary_dim,
        has_q_norm, has_k_norm, rope_theta, rms_eps);
}

void launch_append_kv_f16(
    const void* k_f16,
    const void* v_f16,
    void* kv_k_f16,
    void* kv_v_f16,
    const std::int32_t* positions,
    const std::int32_t* token_seq_slots,
    const std::int32_t* block_table,
    std::uint32_t num_tokens,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    const std::uint32_t* arena_kv_off256,
    std::uint32_t arena_v_half_elems,
    cudaStream_t stream) {
    if (num_tokens == 0U || num_kv_heads == 0U) {
        return;
    }
    const dim3 grid(num_kv_heads, num_tokens);
    const dim3 block(head_dim <= 128U ? 128U : 256U);
    append_kv_f16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const half*>(k_f16), static_cast<const half*>(v_f16),
        static_cast<half*>(kv_k_f16), static_cast<half*>(kv_v_f16),
        positions, token_seq_slots, block_table, num_tokens, num_kv_heads, head_dim,
        block_size, max_blocks_per_seq, arena_kv_off256, arena_v_half_elems);
}

void launch_append_kv_q8(
    const void* k_f16,
    const void* v_f16,
    void* kv_base,
    const std::int32_t* positions,
    const std::int32_t* token_seq_slots,
    const std::int32_t* block_table,
    std::uint32_t num_tokens,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    const std::uint32_t* arena_kv_off256,
    std::uint32_t kv_half_bytes,
    std::uint32_t scale_region_bytes,
    cudaStream_t stream) {
    if (num_tokens == 0U || num_kv_heads == 0U) {
        return;
    }
    const dim3 grid(num_kv_heads, num_tokens);
    append_kv_q8_kernel<<<grid, 32U, 0, stream>>>(
        static_cast<const half*>(k_f16), static_cast<const half*>(v_f16),
        static_cast<unsigned char*>(kv_base), positions, token_seq_slots, block_table,
        num_tokens, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
        arena_kv_off256, kv_half_bytes, scale_region_bytes);
}

void launch_append_kv_k8v4(
    const void* k_f16,
    const void* v_f16,
    void* kv_base,
    const std::int32_t* positions,
    const std::int32_t* token_seq_slots,
    const std::int32_t* block_table,
    std::uint32_t num_tokens,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    const std::uint32_t* arena_kv_off256,
    std::uint32_t kv_k_bytes,
    std::uint32_t kv_v_bytes,
    std::uint32_t scale_region_bytes,
    cudaStream_t stream) {
    if (num_tokens == 0U || num_kv_heads == 0U) {
        return;
    }
    const dim3 grid(num_kv_heads, num_tokens);
    append_kv_k8v4_kernel<<<grid, 32U, 0, stream>>>(
        static_cast<const half*>(k_f16), static_cast<const half*>(v_f16),
        static_cast<unsigned char*>(kv_base), positions, token_seq_slots, block_table,
        num_tokens, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
        arena_kv_off256, kv_k_bytes, kv_v_bytes, scale_region_bytes);
}

} // namespace udf::backends::cuda_kernels
