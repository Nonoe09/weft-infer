#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace udf::backends::cuda_kernels {

struct CudaGgufLinearParams {
    std::uint32_t in_features;
    std::uint32_t out_features;
    std::uint32_t batch_rows;
    std::uint32_t type;
    std::uint32_t has_bias;
    std::uint32_t row_stride_bytes;
    std::uint32_t block_elems;
    std::uint32_t block_bytes;
};

struct CudaGgufLmHeadParams {
    std::uint32_t vocab_size;
    std::uint32_t hidden_size;
    std::uint32_t num_seqs;
    std::uint32_t type;
    std::uint32_t row_stride_bytes;
    std::uint32_t block_elems;
    std::uint32_t block_bytes;
    std::uint32_t pad0;
};

struct alignas(16) CudaQ8Block {
    std::int8_t q1[32];
    std::int8_t q2[32];
    float d1;
    float d2;
    std::int32_t sum1_lo;
    std::int32_t sum1_hi;
    std::int32_t sum2_lo;
    std::int32_t sum2_hi;
    std::uint32_t pad[2];
};
static_assert(sizeof(CudaQ8Block) == 96, "CudaQ8Block layout");

struct CudaGgufEmbedParams {
    std::uint32_t num_tokens;
    std::uint32_t hidden_size;
    std::uint32_t vocab_size;
    std::uint32_t type;
    std::uint32_t row_stride_bytes;
    std::uint32_t block_elems;
    std::uint32_t block_bytes;
    std::uint32_t pad0;
};

void launch_linear_gguf(const void* w, const float* bias, const void* x_f16, void* y_f16,
                        const CudaGgufLinearParams& p, cudaStream_t stream);
bool gguf_mmvq_supported(std::uint32_t type) noexcept;
void launch_quantize_x_q8(const void* x_f16, CudaQ8Block* out, std::uint32_t batch_rows,
                          std::uint32_t in_features, cudaStream_t stream);
void launch_linear_gguf_q8(const void* w, const float* bias, const CudaQ8Block* xq,
                           void* y_f16, const CudaGgufLinearParams& p, cudaStream_t stream);
void launch_lm_head_gguf_q8(const void* w, const CudaQ8Block* xq, float* logits,
                            const CudaGgufLmHeadParams& p, cudaStream_t stream);
void launch_lm_head_gguf(const void* w, const void* hidden_f16, float* logits,
                         const CudaGgufLmHeadParams& p, cudaStream_t stream);
void launch_embed_gguf(const void* table, const std::int32_t* token_ids, void* out_f16,
                       const CudaGgufEmbedParams& p, cudaStream_t stream);
void launch_dequant_gguf_f16(const void* w, void* out_f16, const CudaGgufLinearParams& p,
                             cudaStream_t stream);
void launch_bias_add_f16(void* y_f16, const float* bias, std::uint32_t rows,
                         std::uint32_t cols, cudaStream_t stream);

struct CudaGgufMoeParams {
    std::uint32_t in_features;
    std::uint32_t out_features;
    std::uint32_t active_k;
    std::uint32_t num_experts;
    std::uint32_t type;
    std::uint32_t row_stride_bytes;
    std::uint32_t block_elems;
    std::uint32_t block_bytes;
};

bool gguf_moe_fused_supported(std::uint32_t type) noexcept;

// Fused grouped gate+up+SiLU for Decode batch=1 (active_k experts sharing one xq).
// If expert_ids != nullptr, looks up gate_ptrs[expert_ids[k]] and up_ptrs[expert_ids[k]].
// Grid covers (ceil(out_features / 4), active_k) to saturate SM occupancy.
// Output layout: [active_k, out_features] in FP16. Zero atomicAdd.
void launch_moe_fused_gate_up_silu_q8(const void* const* gate_ptrs,
                                      const void* const* up_ptrs,
                                      const std::int32_t* expert_ids,
                                      const CudaQ8Block* xq,
                                      void* out_f16,
                                      const CudaGgufMoeParams& p,
                                      cudaStream_t stream,
                                      std::uint32_t num_tokens = 1u);

// Grouped down projection for Decode batch=1..8 (each pair slot reads its own xq row).
// Output layout: [num_tokens, active_k, out_features] in FP16. Zero atomicAdd (100% deterministic).
void launch_moe_grouped_down_q8(const void* const* down_ptrs,
                                const std::int32_t* expert_ids,
                                const CudaQ8Block* xq,
                                void* out_f16,
                                const CudaGgufMoeParams& p,
                                cudaStream_t stream,
                                std::uint32_t num_tokens = 1u);

// Deterministic weighted reduction over active_k rows into out_accum (no atomicAdd).
// If add_to_existing is true, adds to out_accum instead of overwriting.
void launch_moe_weighted_reduce_deterministic_f16(const void* expert_outs_f16,
                                                  const float* topk_weights,
                                                  void* out_accum_f16,
                                                  std::uint32_t active_k,
                                                  std::uint32_t hidden_size,
                                                  bool add_to_existing,
                                                  cudaStream_t stream,
                                                  std::uint32_t num_tokens = 1u);

} // namespace udf::backends::cuda_kernels
