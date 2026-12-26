#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace udf::backends::cuda_kernels {

/// Causal 1-D short convolution + SiLU over `qkv_in` (FP16 `[num_tokens, conv_channels]`).
/// Updates per-sequence FP32 `conv_state` in-place inside `state_pool_base` indexed by
/// `d_slot_ids[b]`, and writes FP32 `qkv_conv_out [num_tokens, conv_channels]`.
///
/// Layout assumption for uniform-length batches (`num_tokens == num_seqs * seq_len`):
///   token index for `(seq b, step t)` is `b * seq_len + t`.
///   - Decode (`B = 1..8`): `num_seqs = B`, `seq_len = 1`.
///   - Prefill (`T = 1..N`): `num_seqs = 1`, `seq_len = T`.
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
    cudaStream_t stream);

/// V-Tile Shared-Memory resident Gated DeltaNet recurrence kernel (`V_TILE = 32`,
/// 1 warp per tile, bank-conflict-free `S_tile[k_dim][32]` in shared memory).
/// Loads `S_tile` once from global `ssm_state`, loops `t = 0..seq_len-1` entirely
/// in shared memory, and writes `S_tile` back once at the end.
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
    cudaStream_t stream);

/// Fused gated RMSNorm: `out_f16 = RMSNorm(o_f32, ssm_norm_f32, eps) * SiLU(z_f16)`.
/// Weight is multiplied directly (no `+1` offset).
void launch_gdn_gated_rmsnorm_f16(
    const float* o_f32,
    const float* ssm_norm_f32,
    const void* z_f16,
    void* out_f16,
    std::uint32_t num_tokens,
    std::uint32_t num_v_heads,
    std::uint32_t v_dim,
    float rms_eps,
    cudaStream_t stream);

/// Splits interleaved `[Q | gate]` (per-head stride `2 * head_dim`) into contiguous
/// `q_out [num_tokens, num_q_heads, head_dim]` and `gate_out [num_tokens, num_q_heads, head_dim]`.
void launch_gdn_deinterleave_q_gate_f16(
    const void* q_full_f16,
    void* q_out_f16,
    void* gate_out_f16,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t head_dim,
    cudaStream_t stream);

/// Element-wise attention output gate: `attn_out[i] *= sigmoid(gate[i])`.
void launch_apply_attn_output_gate_f16(
    void* attn_out_f16,
    const void* gate_f16,
    std::uint32_t count,
    cudaStream_t stream);

/// In-place QK-Norm + Partial split-half IMROPE (`rotary_dim < head_dim`).
/// Leaves dimensions `[rotary_dim, head_dim)` untouched.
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
    cudaStream_t stream);

/// Appends already-normed/rotated FP16 K and raw FP16 V into a paged FP16 KV pool.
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
    cudaStream_t stream);

/// Appends already-normed/rotated FP16 K and raw FP16 V into a paged Q8_0 KV pool.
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
    cudaStream_t stream);

/// Appends already-normed/rotated FP16 K and raw FP16 V into a paged K8V4 KV pool.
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
    cudaStream_t stream);

} // namespace udf::backends::cuda_kernels
