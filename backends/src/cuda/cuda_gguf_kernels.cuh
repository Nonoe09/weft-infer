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
void launch_lm_head_gguf(const void* w, const void* hidden_f16, float* logits,
                         const CudaGgufLmHeadParams& p, cudaStream_t stream);
void launch_embed_gguf(const void* table, const std::int32_t* token_ids, void* out_f16,
                       const CudaGgufEmbedParams& p, cudaStream_t stream);
void launch_dequant_gguf_f16(const void* w, void* out_f16, const CudaGgufLinearParams& p,
                             cudaStream_t stream);
void launch_bias_add_f16(void* y_f16, const float* bias, std::uint32_t rows,
                         std::uint32_t cols, cudaStream_t stream);

} // namespace udf::backends::cuda_kernels
