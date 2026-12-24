#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace udf::backends::cuda_kernels {

struct CudaQuantLinearParams {
    std::uint32_t in_features;
    std::uint32_t out_features;
    std::uint32_t group_size;
    std::uint32_t num_groups;
    std::uint32_t batch_rows;
    std::uint32_t asymmetric;
    std::uint32_t has_bias;
    std::uint32_t k_packs;
};

struct CudaFusedMultiLinearParams {
    std::uint32_t in_features;
    std::uint32_t total_out_features;
    std::uint32_t q_out_features;
    std::uint32_t k_out_features; // For Gate+Up, set k_out_features = total_out - q_out, v_out = 0
    std::uint32_t group_size;
    std::uint32_t num_groups;
    std::uint32_t batch_rows;
    std::uint32_t asymmetric;
    std::uint32_t has_bias;
    std::uint32_t k_packs;
};

struct CudaMoeQuantLinearParams {
    std::uint32_t in_features;
    std::uint32_t out_features;
    std::uint32_t group_size;
    std::uint32_t num_groups;
    std::uint32_t total_slots; // num_tokens * top_k
    std::uint32_t top_k;
    std::uint32_t asymmetric;
    std::uint32_t has_bias;
    std::uint32_t k_packs;
    std::uint32_t x_per_slot; // 0 = token-indexed (gate/up), 1 = slot-indexed (down)
    std::uint32_t w_stride_words;
    std::uint32_t sz_stride_elems;
};

struct CudaSampleCandidate {
    float val;
    std::int32_t idx;
};

struct CudaSampleDynamicMeta {
    std::uint32_t is_greedy;
    std::uint32_t top_k;
    std::uint32_t num_stages;
    std::uint32_t vocab_size;
    float inv_temp;
    float top_p;
    float rep_penalty;
    std::uint32_t pad0;
};

// Speculative distributions remain on the device. Only this compact result crosses D2H.
struct CudaSpecResult {
    std::uint64_t rng;
    std::uint32_t accepted;
    std::int32_t token;
    float probability;
};
struct CudaSpecWorkspace {
    float* keys_in;
    float* keys_out;
    std::int32_t* ids_in;
    std::int32_t* ids_out;
    float* conf_sums;   // per-block exp-sum partials for greedy confidence
    void* sort_temp;
    std::size_t sort_bytes;
};
std::size_t speculative_sort_scratch_bytes(std::uint32_t vocab);
void launch_spec_distribution(const float* logits, float* probabilities,
                              std::uint32_t vocab, const std::int32_t* history,
                              std::uint32_t history_len, float temperature,
                              std::uint32_t top_k, float top_p, float repetition_penalty,
                              const CudaSpecWorkspace& scratch, cudaStream_t stream);
void launch_spec_greedy_distribution(const float* logits, float* probabilities,
                                     std::uint32_t vocab, const std::int32_t* history,
                                     std::uint32_t history_len, float repetition_penalty,
                                     const CudaSpecWorkspace& scratch, CudaSpecResult* result,
                                     cudaStream_t stream);
void launch_spec_sample(const float* probabilities, const float* scores, std::uint32_t vocab,
                        bool greedy, std::uint64_t rng, CudaSpecResult* result,
                        cudaStream_t stream);
void launch_sample_greedy(const float* logits, std::uint32_t rows,
                           std::uint32_t vocab, std::uint32_t row_stride,
                           const std::int32_t* history, const std::uint32_t* history_lens,
                           std::uint32_t history_stride, float repetition_penalty,
                           const CudaSpecWorkspace& workspace, std::int32_t* out_ids, cudaStream_t stream);
void launch_spec_verify_greedy(const float* logits, std::uint32_t rows,
                               std::uint32_t vocab, std::uint32_t row_stride,
                               const std::int32_t* history, std::uint32_t history_len,
                               float repetition_penalty, const CudaSpecWorkspace& workspace,
                               std::int32_t* out_ids, cudaStream_t stream);
void launch_spec_verify(const float* target, const float* const* drafts,
                        const std::int32_t* draft_ids, std::uint32_t draft_count,
                        std::uint32_t vocab, std::uint32_t row_stride, bool greedy, std::uint64_t rng,
                        CudaSpecResult* result, cudaStream_t stream);

void launch_embed_tokens_f16(const void* embed_table_f16,
                             const std::int32_t* token_ids,
                             void* hidden_out_f16,
                             std::uint32_t num_tokens,
                             std::uint32_t hidden_size,
                             std::uint32_t vocab_size,
                             cudaStream_t stream);

void launch_quantize_int8_per_token(const void* src_f16, void* dst_wire,
                                   std::uint32_t num_tokens, std::uint32_t hidden_size,
                                   cudaStream_t stream);

void launch_dequantize_int8_per_token(const void* src_wire, void* dst_hidden,
                                      void* dst_residual, std::uint32_t num_tokens,
                                      std::uint32_t hidden_size, cudaStream_t stream);

void launch_rmsnorm_residual_f16(const void* x_f16,
                                 void* residual_f16,
                                 const float* norm_w_f32,
                                 void* out_f16,
                                 std::uint32_t rows,
                                 std::uint32_t hidden_size,
                                 float eps,
                                 std::uint32_t mode,
                                 cudaStream_t stream);

void launch_linear_w4a16(const std::uint32_t* w_u32,
                         const void* scales_f16,
                         const std::uint8_t* qzeros_u8,
                         const float* bias_f32,
                         const void* x_f16,
                         void* y_f16,
                         const CudaQuantLinearParams& p,
                         cudaStream_t stream);

void launch_linear_w4a16_fused_multi(const std::uint32_t* w_u32,
                                     const void* scales_f16,
                                     const std::uint8_t* qzeros_u8,
                                     const float* bias_f32,
                                     const void* x_f16,
                                     void* y0_f16,
                                     void* y1_f16,
                                     void* y2_f16, // nullptr for 2-way Gate+Up
                                     const CudaFusedMultiLinearParams& p,
                                     cudaStream_t stream);


// Deterministic tensor-core 4-bit GEMM for a small query window (2..8 tokens).
struct CudaTcLinearParams {
    std::uint32_t k_packs;     // packed 4-bit words per output row (K / 8)
    std::uint32_t num_groups;  // quant groups per output row
    std::uint32_t group_size;
    std::uint32_t n;           // output features
    std::uint32_t rows;        // active query rows (1..8)
    std::uint32_t asymmetric;  // 1 => AWQ qzeros, 0 => GPTQ zp = 8
    std::uint32_t has_bias;
    std::uint32_t k;           // in features
    std::uint32_t split_k;
};

void launch_linear_w4a16_tc(const std::uint32_t* w_u32,
                            const void* scales_f16,
                            const std::uint8_t* qzeros_u8,
                            const float* bias_f32,
                            const void* x_f16,
                            void* y_f16,
                            float* split_partial,  // [split_k][rows][n] scratch
                            const CudaTcLinearParams& p,
                            cudaStream_t stream);

void launch_qk_norm_rope_and_append_kv_f16(void* q_f16,
                                           void* k_f16,
                                           const void* v_f16,
                                           const float* q_norm_w_f32,
                                           const float* k_norm_w_f32,
                                           void* kv_k_f16,
                                           void* kv_v_f16,
                                           const std::int32_t* positions,
                                           const std::int32_t* token_seq_slots,
                                           const std::int32_t* block_table,
                                           std::uint32_t num_tokens,
                                           std::uint32_t num_q_heads,
                                           std::uint32_t num_kv_heads,
                                           std::uint32_t head_dim,
                                           std::uint32_t block_size,
                                           std::uint32_t max_blocks_per_seq,
                                           bool has_q_norm,
                                           bool has_k_norm,
                                           float rope_theta,
                                           float rms_eps,
                                           cudaStream_t stream,
                                           const std::uint32_t* arena_kv_off256 = nullptr,
                                           std::uint32_t arena_v_half_elems = 0,
                                           const float* inv_freq = nullptr);

void launch_paged_attention_f16(const void* q_f16,
                                const void* kv_k_f16,
                                const void* kv_v_f16,
                                const std::int32_t* block_table,
                                const std::int32_t* seq_lens,
                                const std::int32_t* positions,
                                const std::int32_t* token_seq_slots,
                                void* out_f16,
                                std::uint32_t num_tokens,
                                std::uint32_t num_q_heads,
                                std::uint32_t num_kv_heads,
                                std::uint32_t head_dim,
                                std::uint32_t block_size,
                                std::uint32_t max_blocks_per_seq,
                                float inv_sqrt_d,
                                cudaStream_t stream,
                                const std::uint32_t* arena_kv_off256 = nullptr,
                                std::uint32_t arena_v_half_elems = 0,
                                const std::int32_t* true_seq_lens = nullptr,
                                float* split_partial = nullptr,
                                std::uint32_t split_count = 0,
                                bool single_seq_batch = false);

void launch_qk_norm_rope_and_append_kv_q4(
    void* q_f16,
    void* k_f16,
    const void* v_f16,
    const float* q_norm_w_f32,
    const float* k_norm_w_f32,
    void* kv_base,
    const std::int32_t* positions,
    const std::int32_t* token_seq_slots,
    const std::int32_t* block_table,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    bool has_q_norm,
    bool has_k_norm,
    float rope_theta,
    float rms_eps,
    cudaStream_t stream,
    const std::uint32_t* arena_kv_off256,
    std::uint32_t kv_k_bytes,
    std::uint32_t kv_v_bytes,
    const float* inv_freq = nullptr,
    const std::int32_t* positions_t = nullptr,
    const std::int32_t* positions_h = nullptr,
    const std::int32_t* positions_w = nullptr,
    std::uint32_t mrope_s0 = 0,
    std::uint32_t mrope_s1 = 0);

void launch_paged_attention_q4(const void* q_f16,
                               const void* kv_base,
                               const std::int32_t* block_table,
                               const std::int32_t* seq_lens,
                               const std::int32_t* positions,
                               const std::int32_t* token_seq_slots,
                               void* out_f16,
                               std::uint32_t num_tokens,
                               std::uint32_t num_q_heads,
                               std::uint32_t num_kv_heads,
                               std::uint32_t head_dim,
                               std::uint32_t block_size,
                               std::uint32_t max_blocks_per_seq,
                               float inv_sqrt_d,
                               cudaStream_t stream,
                               const std::uint32_t* arena_kv_off256,
                               std::uint32_t kv_k_bytes,
                               std::uint32_t kv_v_bytes,
                               float* split_partial = nullptr,
                               std::uint32_t split_count = 0,
                               bool single_seq_batch = false);

void launch_qk_norm_rope_and_append_kv_k8v4(
    void* q_f16,
    void* k_f16,
    const void* v_f16,
    const float* q_norm_w_f32,
    const float* k_norm_w_f32,
    void* kv_base,
    const std::int32_t* positions,
    const std::int32_t* token_seq_slots,
    const std::int32_t* block_table,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    bool has_q_norm,
    bool has_k_norm,
    float rope_theta,
    float rms_eps,
    cudaStream_t stream,
    const std::uint32_t* arena_kv_off256,
    std::uint32_t kv_k_bytes,
    std::uint32_t kv_v_bytes,
    std::uint32_t scale_region_bytes,
    const float* inv_freq = nullptr,
    const std::int32_t* positions_t = nullptr,
    const std::int32_t* positions_h = nullptr,
    const std::int32_t* positions_w = nullptr,
    std::uint32_t mrope_s0 = 0,
    std::uint32_t mrope_s1 = 0);

void launch_paged_attention_k8v4(const void* q_f16,
                                 const void* kv_base,
                                 const std::int32_t* block_table,
                                 const std::int32_t* seq_lens,
                                 const std::int32_t* positions,
                                 const std::int32_t* token_seq_slots,
                                 void* out_f16,
                                 std::uint32_t num_tokens,
                                 std::uint32_t num_q_heads,
                                 std::uint32_t num_kv_heads,
                                 std::uint32_t head_dim,
                                 std::uint32_t block_size,
                                 std::uint32_t max_blocks_per_seq,
                                 float inv_sqrt_d,
                                 cudaStream_t stream,
                                 const std::uint32_t* arena_kv_off256,
                                 std::uint32_t kv_k_bytes,
                                 std::uint32_t kv_v_bytes,
                                 std::uint32_t scale_region_bytes,
                                 float* split_partial = nullptr,
                                 std::uint32_t split_count = 0,
                                 bool single_seq_batch = false);

void launch_qk_norm_rope_and_append_kv_q8(
    void* q_f16,
    void* k_f16,
    const void* v_f16,
    const float* q_norm_w_f32,
    const float* k_norm_w_f32,
    void* kv_base,
    const std::int32_t* positions,
    const std::int32_t* token_seq_slots,
    const std::int32_t* block_table,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq,
    bool has_q_norm,
    bool has_k_norm,
    float rope_theta,
    float rms_eps,
    cudaStream_t stream,
    const std::uint32_t* arena_kv_off256,
    std::uint32_t kv_half_bytes,
    std::uint32_t scale_region_bytes,
    const float* inv_freq = nullptr,
    const std::int32_t* positions_t = nullptr,
    const std::int32_t* positions_h = nullptr,
    const std::int32_t* positions_w = nullptr,
    std::uint32_t mrope_s0 = 0,
    std::uint32_t mrope_s1 = 0);

void launch_paged_attention_q8(const void* q_f16,
                               const void* kv_base,
                               const std::int32_t* block_table,
                               const std::int32_t* seq_lens,
                               const std::int32_t* positions,
                               const std::int32_t* token_seq_slots,
                               void* out_f16,
                               std::uint32_t num_tokens,
                               std::uint32_t num_q_heads,
                               std::uint32_t num_kv_heads,
                               std::uint32_t head_dim,
                               std::uint32_t block_size,
                               std::uint32_t max_blocks_per_seq,
                               float inv_sqrt_d,
                               cudaStream_t stream,
                               const std::uint32_t* arena_kv_off256,
                               std::uint32_t kv_half_bytes,
                               std::uint32_t scale_region_bytes,
                               float* split_partial,
                               std::uint32_t split_count,
                               bool single_seq_batch);

void launch_swiglu_f16(const void* gate_f16,
                       const void* up_f16,
                       void* out_f16,
                       std::uint32_t count,
                       cudaStream_t stream);

void launch_add_residual_f16(const void* addend_f16,
                             void* accum_io_f16,
                             std::uint32_t count,
                             cudaStream_t stream);

void launch_gather_rows_f16(const void* src_f16,
                            const std::int32_t* row_indices,
                            void* dst_f16,
                            std::uint32_t num_rows,
                            std::uint32_t row_elems,
                            cudaStream_t stream);

void launch_moe_router_topk_f32(const void* hidden_f16,
                                const float* router_w_f32,
                                std::int32_t* topk_ids_out,
                                float* topk_weights_out,
                                std::uint32_t num_tokens,
                                std::uint32_t hidden_size,
                                std::uint32_t num_experts,
                                std::uint32_t top_k,
                                bool norm_topk_prob,
                                cudaStream_t stream,
                                float* router_logits_scratch = nullptr);

void launch_moe_linear_indirect_w4a16(const std::uint32_t* w_u32,
                                      const void* scales_f16,
                                      const std::uint8_t* qzeros_u8,
                                      const float* bias_f32,
                                      const void* x_f16,
                                      const std::int32_t* topk_ids,
                                      void* y_f16,
                                      const CudaMoeQuantLinearParams& p,
                                      cudaStream_t stream);

void launch_moe_arena_linear_w4a16(const void* arena_base,
                                   const std::uint32_t* slot_base_off256,
                                   std::size_t w_sub_off,
                                   std::size_t sc_sub_off,
                                   std::size_t qz_sub_off,
                                   const void* x_f16,
                                   void* y_f16,
                                   const CudaMoeQuantLinearParams& p,
                                   cudaStream_t stream);

void launch_moe_weighted_reduce_f16(const void* expert_out_f16,
                                    const float* topk_weights,
                                    void* accum_out_f16,
                                    std::uint32_t num_tokens,
                                    std::uint32_t hidden_size,
                                    std::uint32_t top_k,
                                    cudaStream_t stream,
                                    const std::uint32_t* active_slot_off256 = nullptr);

void launch_moe_scatter_weighted_add_f16(const void* expert_out_f16,
                                         const float* slot_weights,
                                         const std::int32_t* dst_tok_indices,
                                         void* accum_io_f16,
                                         std::uint32_t num_rows,
                                         std::uint32_t hidden_size,
                                         cudaStream_t stream);

void launch_moe_shared_gate_combine_f16(const void* hidden_f16,
                                        const float* gate_w_f32,
                                        const void* shared_out_f16,
                                        void* accum_io_f16,
                                        std::uint32_t num_tokens,
                                        std::uint32_t hidden_size,
                                        bool has_gate,
                                        cudaStream_t stream);

void launch_lm_head_fp16(const void* lm_head_w_f16,
                         const void* hidden_f16,
                         float* logits_out_f32,
                         std::uint32_t vocab_size,
                         std::uint32_t hidden_size,
                         std::uint32_t num_seqs,
                         cudaStream_t stream);

void launch_score_mode_b_metadata_f16(const void* q_rep_f16,
                                     const std::uint8_t* layer_meta_base,
                                     float* out_scores_f32,
                                     std::uint32_t end_lb,
                                     std::uint32_t num_q_heads,
                                     std::uint32_t num_kv_heads,
                                     std::uint32_t head_dim,
                                     std::size_t meta_stride_bytes,
                                     cudaStream_t stream);

void launch_sample_unified_f32(float* logits_f32,
                               const CudaSampleDynamicMeta* dyn_meta,
                               const std::int32_t* rep_histories,
                               const std::uint32_t* rep_history_lens,
                               std::uint32_t rep_history_stride,
                               CudaSampleCandidate* partials,
                               std::int32_t* out_tokens,
                               std::uint64_t* rng_states,
                               std::uint32_t num_seqs,
                               std::uint32_t vocab_size,
                               std::uint32_t max_stages,
                               cudaStream_t stream);

} // namespace udf::backends::cuda_kernels
