#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace udf::backends::cuda_kernels {

void launch_inject_token_embeddings_f32_to_f16(const float* features,
                                               const std::int32_t* rows,
                                               std::uint32_t num_rows,
                                               void* hidden_f16,
                                               std::uint32_t hidden_size,
                                               cudaStream_t stream);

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
    std::uint32_t mrope_s1);

} // namespace udf::backends::cuda_kernels
