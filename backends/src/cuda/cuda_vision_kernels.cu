#include "cuda_vision_kernels.cuh"

#include <cuda_fp16.h>

namespace udf::backends::cuda_kernels {

namespace {

__device__ __forceinline__ float vwarp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ float vblock_sum(float v) {
    __shared__ float ws[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = vwarp_sum(v);
    if (lane == 0) ws[wid] = v;
    __syncthreads();
    if (wid == 0) {
        const int nw = (static_cast<int>(blockDim.x) + 31) >> 5;
        float t = (lane < nw) ? ws[lane] : 0.0f;
        t = vwarp_sum(t);
        if (lane == 0) ws[0] = t;
    }
    __syncthreads();
    return ws[0];
}

__global__ void inject_embeddings_f32_to_f16_kernel(const float* __restrict__ features,
                                                    const std::int32_t* __restrict__ rows,
                                                    half* __restrict__ hidden,
                                                    std::uint32_t num_rows,
                                                    std::uint32_t hidden_size) {
    const std::uint32_t r = blockIdx.y;
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_rows || c >= hidden_size) return;
    const std::int32_t row = rows[r];
    if (row < 0) return;
    hidden[static_cast<std::size_t>(row) * hidden_size + c] =
        __float2half_rn(features[static_cast<std::size_t>(r) * hidden_size + c]);
}

__global__ void qk_norm_rope_mrope_kernel(half* __restrict__ q_buf, half* __restrict__ k_buf,
                                          const half* __restrict__ v_buf,
                                          const float* __restrict__ q_norm_w,
                                          const float* __restrict__ k_norm_w,
                                          half* __restrict__ kv_k, half* __restrict__ kv_v,
                                          const std::int32_t* __restrict__ positions,
                                          const std::int32_t* __restrict__ token_seq_slots,
                                          const std::int32_t* __restrict__ block_table,
                                          const std::uint32_t* __restrict__ arena_kv_off256,
                                          std::uint32_t arena_v_half_elems,
                                          std::uint32_t num_tokens, std::uint32_t num_q_heads,
                                          std::uint32_t num_kv_heads, std::uint32_t head_dim,
                                          std::uint32_t block_size, std::uint32_t max_blocks_per_seq,
                                          bool has_q_norm, bool has_k_norm, float rope_theta,
                                          float rms_eps, const float* __restrict__ inv_freq,
                                          const std::int32_t* __restrict__ pos_t,
                                          const std::int32_t* __restrict__ pos_h,
                                          const std::int32_t* __restrict__ pos_w,
                                          std::uint32_t s0, std::uint32_t s1) {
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
        const float total_ss = vblock_sum(local_ss);
        const float inv_rms = rsqrtf(total_ss / static_cast<float>(head_dim) + rms_eps);
        for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            vec[d] = __float2half_rn(__half2float(vec[d]) * inv_rms * nw[d]);
        }
        __syncthreads();
    }
    const std::uint32_t half_dim = head_dim >> 1;
    const float pt = static_cast<float>(pos_t[t]);
    const float ph = static_cast<float>(pos_h[t]);
    const float pw = static_cast<float>(pos_w[t]);
    for (std::uint32_t d = threadIdx.x; d < half_dim; d += blockDim.x) {
        const float freq =
            inv_freq ? inv_freq[d]
                     : 1.0f / powf(rope_theta, static_cast<float>(2U * d) / static_cast<float>(head_dim));
        const float pf = (d < s0) ? pt : ((d < s0 + s1) ? ph : pw);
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

} // namespace

void launch_inject_token_embeddings_f32_to_f16(const float* features,
                                               const std::int32_t* rows,
                                               std::uint32_t num_rows,
                                               void* hidden_f16,
                                               std::uint32_t hidden_size,
                                               cudaStream_t stream) {
    if (num_rows == 0 || hidden_size == 0) return;
    const dim3 grid((hidden_size + 255U) / 256U, num_rows);
    inject_embeddings_f32_to_f16_kernel<<<grid, 256, 0, stream>>>(
        features, rows, static_cast<half*>(hidden_f16), num_rows, hidden_size);
}

void launch_qk_norm_rope_and_append_kv_mrope_f16(
    void* q_f16, void* k_f16, const void* v_f16, const float* q_norm_w_f32,
    const float* k_norm_w_f32, void* kv_k_f16, void* kv_v_f16,
    const std::int32_t* positions, const std::int32_t* token_seq_slots,
    const std::int32_t* block_table, std::uint32_t num_tokens, std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq, bool has_q_norm, bool has_k_norm, float rope_theta,
    float rms_eps, cudaStream_t stream, const std::uint32_t* arena_kv_off256,
    std::uint32_t arena_v_half_elems, const float* inv_freq, const std::int32_t* positions_t,
    const std::int32_t* positions_h, const std::int32_t* positions_w, std::uint32_t mrope_s0,
    std::uint32_t mrope_s1) {
    const dim3 grid(num_q_heads + num_kv_heads, num_tokens);
    qk_norm_rope_mrope_kernel<<<grid, 128, 0, stream>>>(
        static_cast<half*>(q_f16), static_cast<half*>(k_f16), static_cast<const half*>(v_f16),
        q_norm_w_f32, k_norm_w_f32, static_cast<half*>(kv_k_f16), static_cast<half*>(kv_v_f16),
        positions, token_seq_slots, block_table, arena_kv_off256, arena_v_half_elems, num_tokens,
        num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq, has_q_norm,
        has_k_norm, rope_theta, rms_eps, inv_freq, positions_t, positions_h, positions_w,
        mrope_s0, mrope_s1);
}

} // namespace udf::backends::cuda_kernels
