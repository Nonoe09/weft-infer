#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "udf/core/execution_spec.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/paged_kv_layout.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/scratchpad.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

/// Opaque device-side linear projection handle (backed by CPU W4A8 or GPU Marlin/Metal).
enum class QuantLinearLayout : std::uint8_t {
    W4A8 = 0,      // AWQ/GPTQ packed W4A8 (existing path)
    DenseF16 = 1,  // row-major FP16 dense matrix
    GgufBlocks = 2 // GGUF Q4_0/Q8_0/Q4_K/Q6_K block array
};

struct QuantLinearHandle {
    const void* impl = nullptr;
    std::uint32_t in_features = 0;
    std::uint32_t out_features = 0;
    bool has_bias = false;
    QuantLinearLayout layout = QuantLinearLayout::W4A8;
};

/// Opaque device buffer reference passed between core graph planner and backend kernels.
struct DeviceSlice {
    void* ptr = nullptr;
    std::size_t byte_size = 0;
};

struct ExpertWeightsHandles {
    QuantLinearHandle gate_proj;
    QuantLinearHandle up_proj;
    QuantLinearHandle down_proj;
};

struct LayerWeightHandles {
    DeviceSlice input_layernorm_w;        // [hidden_size] float/f16
    QuantLinearHandle q_proj;
    QuantLinearHandle k_proj;
    QuantLinearHandle v_proj;
    DeviceSlice q_norm_w;                 // Optional (Qwen3 QK-Norm): [head_dim]
    DeviceSlice k_norm_w;                 // Optional (Qwen3 QK-Norm): [head_dim]
    QuantLinearHandle o_proj;
    DeviceSlice post_attn_layernorm_w;    // [hidden_size]

    // Dense MLP weights (used when arch == Dense).
    QuantLinearHandle gate_proj;
    QuantLinearHandle up_proj;
    QuantLinearHandle down_proj;

    // Sparse MoE weights (used when arch == SparseMoE).
    DeviceSlice moe_router_w;             // [num_experts, hidden_size] float
    std::vector<ExpertWeightsHandles> experts;
    ExpertWeightsHandles shared_expert;   // Optional (Qwen1.5-MoE)
    DeviceSlice shared_expert_gate_w;     // Optional [hidden_size] float

    // LinearRecurrent (Gated DeltaNet / SSM) weights (used when attn_kind == LinearRecurrent).
    QuantLinearHandle ssm_qkv_proj;
    QuantLinearHandle ssm_gate_proj;
    QuantLinearHandle ssm_alpha_proj;
    QuantLinearHandle ssm_beta_proj;
    DeviceSlice ssm_conv1d_w;             // [conv_channels, conv_kernel_size] float
    DeviceSlice ssm_a_w;                  // [ssm_num_v_heads] float (-exp(A_log))
    DeviceSlice ssm_dt_bias_w;            // [ssm_num_v_heads] float
    DeviceSlice ssm_norm_w;               // [ssm_v_head_dim] float
    QuantLinearHandle ssm_out_proj;
};

struct ModelWeightHandles {
    DeviceSlice embed_tokens;             // [vocab_size, hidden_size] float/f16
    std::vector<LayerWeightHandles> layers;
    DeviceSlice final_norm_w;             // [hidden_size]
    DeviceSlice lm_head_w;                // [vocab_size, hidden_size] float/f16
};

/// Strictly token_id-based batch input (zero string/tokenizer coupling inside core/).
struct StepBatchInput {
    const std::int32_t* token_ids = nullptr;          // [num_tokens]
    const std::int32_t* positions = nullptr;          // [num_tokens]
    const std::int32_t* token_seq_slots = nullptr;    // [num_tokens]
    std::uint32_t num_tokens = 0;

    const std::int32_t* last_token_indices = nullptr; // [num_seqs]
    const std::int32_t* active_seq_slots = nullptr;   // [num_seqs]
    std::uint32_t num_seqs = 0;

    // Optional history pointer per active sequence for repetition penalty.
    const std::int32_t* const* history_ptrs = nullptr;
    const std::uint32_t* history_lens = nullptr;

    // Return all token rows without sampling; logits remain backend resident.
    bool return_all_logits = false;
    // Pipeline split: Head writes row-major FP16 [num_tokens, hidden_size] here;
    // Tail reads its input activations from the same field.
    void* stage_activation = nullptr;
    std::size_t stage_activation_bytes = 0;

    // Optional vision injection (prefill): replace the embedding rows listed in
    // `vision_token_rows` (indices within this batch) with `vision_features`
    // (row-major FP32 [num_vision_rows, hidden_size]).
    const float* vision_features = nullptr;
    const std::int32_t* vision_token_rows = nullptr;
    std::uint32_t num_vision_rows = 0;

    // Optional 3-D M-RoPE positions (one per token); `positions` stays the
    // sequential KV/attention position. When null the scalar path is used.
    const std::int32_t* positions_t = nullptr;
    const std::int32_t* positions_h = nullptr;
    const std::int32_t* positions_w = nullptr;

};

struct StepBatchOutput {
    std::int32_t* sampled_token_ids = nullptr; // [num_seqs]
    std::uint32_t num_seqs = 0;
    const float* logits = nullptr;
    std::uint32_t logits_rows = 0;
    // Head stage only: destination for row-major FP16 [num_tokens, hidden_size]
    // residual activations, plus its byte capacity / actual size.
    void* stage_activation = nullptr;
    std::size_t stage_activation_bytes = 0;
};

/// Backend-agnostic kernel execution interface implemented by CPU/CUDA/Metal sessions.
class IKernelExecutor {
public:
    virtual ~IKernelExecutor() = default;

    [[nodiscard]] virtual std::size_t activation_elem_bytes() const noexcept = 0;
    [[nodiscard]] virtual bool manages_own_kv_pool() const noexcept { return false; }

    /// The engine's host scratch arena. Backends that map host pointers to device
    /// scratch offsets (CUDA) need the base before any partial-stage export/import,
    /// and a head-only/tail-only stage never goes through embedding_lookup to learn
    /// it. Every other backend ignores this.
    virtual void bind_host_scratch(const void* /*base*/) noexcept {}

    /// Optional scheduling hint: this step is batch-decode shaped with exactly
    /// `num_tokens` query rows (an AR decode token or a speculative verification
    /// window of `m + 1` candidates), so backends may pick a bucketed fast path
    /// (e.g. a captured CUDA Graph). Chunked prefill steps never call this.
    virtual void hint_decode_step(std::uint32_t /*num_tokens*/) noexcept {}

    /// Marks the start of a pipeline step on backends that keep per-step state
    /// (CUDA). A full/head stage reaches this through embedding_lookup; a tail
    /// stage injects activations instead, so the graph calls this explicitly.
    virtual Status begin_step(std::uint32_t /*num_tokens*/, const void* /*host_scratch*/) {
        return Status::Ok();
    }

    /// Pipeline head/tail stages must not enter device graph capture: the split
    /// export/import primitives are host-synchronous, which is illegal while a
    /// stream is capturing. Backends that capture graphs override this.
    virtual void set_partial_stage(bool /*partial*/) noexcept {}

    virtual Status embedding_lookup(const DeviceSlice& embed_table,
                                    const std::int32_t* token_ids,
                                    void* out_hidden,
                                    std::uint32_t num_tokens,
                                    std::uint32_t hidden_size) = 0;

    /// Pipeline split primitives. The head stage exports the residual stream after
    /// its last owned layer (row-major FP16 [num_tokens, hidden]); the tail stage
    /// imports it into both the hidden and residual entry points so layer 0 starts
    /// from exactly the state an embedding_lookup would have produced (never 2x).
    virtual Status export_residual_f16(const void* /*residual*/, void* /*dst_host*/,
                                       std::uint32_t /*num_tokens*/,
                                       std::uint32_t /*hidden_size*/) {
        return Status::NotSupported("Stage split export not implemented on this backend");
    }
    virtual Status import_residual_f16(const void* /*src_host*/, void* /*hidden*/,
                                       void* /*residual*/, std::uint32_t /*num_tokens*/,
                                       std::uint32_t /*hidden_size*/) {
        return Status::NotSupported("Stage split import not implemented on this backend");
    }

    /// Threshold-adaptive INT8 codec for large frames. The wire row is
    /// [u16 FP16 scale][int8 x hidden]; core/activation_codec is the reference and
    /// the device kernels reproduce it element for element.
    [[nodiscard]] virtual bool supports_int8_codec() const noexcept { return false; }
    virtual Status export_residual_int8(const void* /*residual*/, void* /*dst_wire*/,
                                        std::uint32_t /*num_tokens*/,
                                        std::uint32_t /*hidden_size*/) {
        return Status::NotSupported("INT8 stage split not implemented on this backend");
    }
    virtual Status import_residual_int8(const void* /*src_wire*/, void* /*hidden*/,
                                        void* /*residual*/, std::uint32_t /*num_tokens*/,
                                        std::uint32_t /*hidden_size*/) {
        return Status::NotSupported("INT8 stage split import not implemented on this backend");
    }

    virtual Status rmsnorm_residual(const void* x,
                                    void* residual_io,
                                    const DeviceSlice& weight,
                                    void* out,
                                    float eps,
                                    std::uint32_t rows,
                                    std::uint32_t hidden_size) = 0;

    virtual Status linear_quant(const void* x,
                                const QuantLinearHandle& weight,
                                void* out,
                                std::uint32_t batch_rows) = 0;

    virtual Status qk_norm_rope_and_append_kv(
        void* q_buf,
        void* k_buf,
        const void* v_buf,
        const DeviceSlice& q_norm_w,
        const DeviceSlice& k_norm_w,
        void* kv_cache_k,
        void* kv_cache_v,
        const std::int32_t* block_table,
        const std::int32_t* positions,
        const std::int32_t* token_seq_slots,
        std::uint32_t num_tokens,
        std::uint32_t num_q_heads,
        std::uint32_t num_kv_heads,
        std::uint32_t head_dim,
        std::uint32_t block_size,
        std::uint32_t max_blocks_per_seq,
        float rope_theta,
        float rms_eps,
        const float* rope_inv_freq = nullptr) = 0;

    /// Replaces hidden rows with FP32 feature rows (used for image_pad tokens).
    virtual Status inject_token_embeddings(const float* /*features*/,
                                           const std::int32_t* /*rows*/,
                                           std::uint32_t /*num_rows*/,
                                           void* /*hidden*/,
                                           std::uint32_t /*hidden_size*/) {
        return Status::NotSupported("Embedding injection not supported on this backend");
    }

    /// 3-D M-RoPE variant of qk_norm_rope_and_append_kv. `positions` remains the
    /// sequential slot position used for the KV append; `positions_t/h/w` drive the
    /// rotary angles. Sections s0/s1 split pairs [t|h|w].
    virtual Status qk_norm_rope_and_append_kv_mrope(
        void* q_buf, void* k_buf, const void* v_buf,
        const DeviceSlice& q_norm_w, const DeviceSlice& k_norm_w,
        void* kv_cache_k, void* kv_cache_v,
        const std::int32_t* block_table, const std::int32_t* positions,
        const std::int32_t* token_seq_slots, std::uint32_t num_tokens,
        std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
        std::uint32_t block_size, std::uint32_t max_blocks_per_seq,
        float rope_theta, float rms_eps, const float* rope_inv_freq,
        const std::int32_t* positions_t, const std::int32_t* positions_h,
        const std::int32_t* positions_w, std::uint32_t mrope_s0, std::uint32_t mrope_s1) {
        if (!positions_t || !positions_h || !positions_w) {
            return qk_norm_rope_and_append_kv(
                q_buf, k_buf, v_buf, q_norm_w, k_norm_w, kv_cache_k, kv_cache_v, block_table,
                positions, token_seq_slots, num_tokens, num_q_heads, num_kv_heads, head_dim,
                block_size, max_blocks_per_seq, rope_theta, rms_eps, rope_inv_freq);
        }
        (void)mrope_s0;
        (void)mrope_s1;
        return Status::NotSupported("M-RoPE is not supported on this backend");
    }

    virtual Status paged_attention(const void* q_buf,
                                   const void* kv_cache_k,
                                   const void* kv_cache_v,
                                   const std::int32_t* block_table,
                                   const std::int32_t* seq_lens,
                                   const std::int32_t* positions,
                                   const std::int32_t* token_seq_slots,
                                   void* attn_out,
                                   std::uint32_t num_tokens,
                                   std::uint32_t num_q_heads,
                                   std::uint32_t num_kv_heads,
                                   std::uint32_t head_dim,
                                   std::uint32_t block_size,
                                   std::uint32_t max_blocks_per_seq) = 0;

    virtual Status swiglu(const void* gate,
                          const void* up,
                          void* out,
                          std::uint32_t rows,
                          std::uint32_t inter_dim) = 0;

    virtual Status add_residual(const void* addend,
                                void* accum_io,
                                std::uint32_t count) = 0;

    virtual Status moe_router_topk(const void* hidden,
                                   const DeviceSlice& router_w,
                                   std::int32_t* topk_ids_out,
                                   float* topk_weights_out,
                                   std::uint32_t num_tokens,
                                   std::uint32_t hidden_size,
                                   std::uint32_t num_experts,
                                   std::uint32_t top_k,
                                   bool norm_topk_prob) = 0;

    virtual Status moe_grouped_forward_and_combine(
        const void* hidden,
        const std::vector<ExpertWeightsHandles>& experts,
        const std::int32_t* topk_ids,
        const float* topk_weights,
        void* expert_gate_scratch,
        void* expert_up_scratch,
        void* expert_out_scratch,
        void* out_accum,
        std::uint32_t num_tokens,
        std::uint32_t hidden_size,
        std::uint32_t moe_inter_size,
        std::uint32_t top_k) = 0;

    virtual Status moe_shared_expert_add(
        const void* hidden,
        const ExpertWeightsHandles& shared_expert,
        const DeviceSlice& shared_expert_gate_w,
        void* shared_gate_scratch,
        void* shared_up_scratch,
        void* shared_out_scratch,
        void* accum_io,
        std::uint32_t num_tokens,
        std::uint32_t hidden_size,
        std::uint32_t shared_inter_size) = 0;

    virtual Status gather_rows(const void* src,
                               const std::int32_t* row_indices,
                               void* dst,
                               std::uint32_t num_rows,
                               std::uint32_t row_elems) = 0;

    virtual Status lm_head_logits(const void* hidden,
                                  const DeviceSlice& lm_head_w,
                                  float* logits_out,
                                  std::uint32_t num_seqs,
                                  std::uint32_t hidden_size,
                                  std::uint32_t vocab_size) = 0;

    virtual Status sample_batch(const float* logits,
                                std::uint32_t num_seqs,
                                std::uint32_t vocab_size,
                                const std::int32_t* const* history_ptrs,
                                const std::uint32_t* history_lens,
                                const SamplingParams& params,
                                std::uint64_t* rng_states,
                                std::int32_t* sampled_ids_out) = 0;

    /// Snapshot normalized, filtered q on device; slots 0..5 survive subsequent forwards.
    virtual Status snapshot_distribution(const float*, std::uint32_t, std::uint32_t,
        const std::int32_t*, std::uint32_t, const SamplingParams&, std::uint32_t,
        DeviceSlice&, float&, std::int32_t&, std::uint64_t&) {
        return Status::NotSupported("Distribution snapshots unavailable");
    }
    /// Rows [0,M] score proposals [0,M); return accepted prefix plus residual/bonus ID.
    /// history includes pending token; extend it with draft_ids[:row] for penalties.
    virtual Status verify_speculative(const float*, std::uint32_t, std::uint32_t,
        const DeviceSlice*, const std::int32_t*, std::uint32_t, const std::int32_t*,
        std::uint32_t, const SamplingParams&, std::uint64_t&, std::uint32_t&, std::int32_t&) {
        return Status::NotSupported("Speculative rejection unavailable");
    }
    virtual void rollback_kv_sequence(std::uint32_t, std::uint32_t) noexcept {}

    /// Optional refcount hooks for zero-copy Radix prefix KV block sharing across concurrent slots.
    virtual void retain_kv_blocks(const std::int32_t* /*phys_blocks*/,
                                  std::uint32_t /*count*/) noexcept {}
    virtual void release_kv_blocks(const std::int32_t* /*phys_blocks*/,
                                   std::uint32_t /*count*/) noexcept {}
    virtual void rebind_kv_block(std::uint32_t /*seq_slot*/,
                                 std::uint32_t /*logical_blk*/,
                                 std::int32_t /*new_phys_blk*/) noexcept {}
    virtual void unbind_kv_sequence_slot(std::uint32_t /*seq_slot*/) noexcept {}
    /// Notifies backends when a deduplicated duplicate physical block is discarded
    /// without going through the normal release_kv_blocks path (HiRadix cleanup).
    virtual void drop_kv_block_phys(std::int32_t /*phys_blk*/) noexcept {}

    /// Optional LinearRecurrent (Gated DeltaNet) layer executor.
    /// Reads `norm_out [num_tokens, hidden_size]` and writes `out_proj [num_tokens, hidden_size]`,
    /// updating the per-sequence recurrent state in-place for each token's `seq_slot`.
    virtual Status gated_deltanet_layer(const void* /*norm_out*/,
                                        void* /*out_proj*/,
                                        const LayerWeightHandles& /*lw*/,
                                        const LayerSpec& /*ls*/,
                                        const std::int32_t* /*token_seq_slots*/,
                                        std::uint32_t /*num_tokens*/,
                                        std::uint32_t /*hidden_size*/,
                                        float /*rms_eps*/) {
        return Status::NotSupported("LinearRecurrent layer not supported on this backend");
    }

    /// Optional element-wise attention output gate: `attn_out[i] *= sigmoid(gate[i])`.
    virtual Status apply_attn_output_gate(void* /*attn_out*/,
                                          const void* /*gate*/,
                                          std::uint32_t /*count*/) {
        return Status::NotSupported("Attention output gate not supported on this backend");
    }

    /// Optional fused interleaved Q+gate projection and split.
    /// `norm_out` and `q_out` live in the engine scratchpad; `gate_out` is optional
    /// host scratch on CPU (backends that keep gate state on-device may ignore it).
    virtual Status linear_q_gate_deinterleave(const void* /*norm_out*/,
                                              const QuantLinearHandle& /*q_full_proj*/,
                                              void* /*q_full_scratch*/,
                                              void* /*q_out*/,
                                              void* /*gate_out*/,
                                              std::uint32_t /*num_tokens*/,
                                              std::uint32_t /*num_q_heads*/,
                                              std::uint32_t /*head_dim*/) {
        return Status::NotSupported("Gated Q projection not supported on this backend");
    }

    /// Optional partial-RoPE / IMROPE QK-norm + KV append. Falls back to full-head RoPE
    /// when `rotary_dim == 0` or `rotary_dim == head_dim`.
    virtual Status qk_norm_rope_and_append_kv_partial(
        void* q_buf, void* k_buf, const void* v_buf,
        const DeviceSlice& q_norm_w, const DeviceSlice& k_norm_w,
        void* kv_cache_k, void* kv_cache_v,
        const std::int32_t* block_table, const std::int32_t* positions,
        const std::int32_t* token_seq_slots, std::uint32_t num_tokens,
        std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
        std::uint32_t rotary_dim, bool rope_is_imrope,
        std::uint32_t block_size, std::uint32_t max_blocks_per_seq,
        float rope_theta, float rms_eps, const float* rope_inv_freq = nullptr) {
        if (rotary_dim == 0U || rotary_dim == head_dim) {
            return qk_norm_rope_and_append_kv(
                q_buf, k_buf, v_buf, q_norm_w, k_norm_w, kv_cache_k, kv_cache_v,
                block_table, positions, token_seq_slots, num_tokens, num_q_heads,
                num_kv_heads, head_dim, block_size, max_blocks_per_seq, rope_theta,
                rms_eps, rope_inv_freq);
        }
        (void)rope_is_imrope;
        return Status::NotSupported("Partial RoPE is not supported on this backend");
    }

    // -------------------------------------------------------------------------
    // Recurrent state snapshot API (Phase 1C State-Aware HiRadix integration)
    // -------------------------------------------------------------------------
    [[nodiscard]] virtual std::size_t recurrent_state_bytes_per_seq() const noexcept {
        return 0U;
    }
    virtual void reset_recurrent_slot(std::int32_t /*slot_id*/) noexcept {}
    virtual Status export_recurrent_state(std::int32_t /*slot_id*/,
                                          void* /*dst_host*/,
                                          std::size_t /*size*/) const {
        return Status::NotSupported("Recurrent state export not enabled on this backend");
    }
    virtual Status import_recurrent_state(std::int32_t /*slot_id*/,
                                          const void* /*src_host*/,
                                          std::size_t /*size*/) {
        return Status::NotSupported("Recurrent state import not enabled on this backend");
    }
};

/// Pure C++20 single-node MVP forward execution engine (zero dynamic allocations in step()).
class MvpEngine {
public:
    Status initialize(const ModelConfig& cfg,
                      const ModelWeightHandles& weights,
                      IKernelExecutor* executor,
                      std::uint32_t max_batch_tokens,
                      std::uint32_t max_seqs,
                      std::uint32_t max_seq_len,
                      KvCacheQuant kv_quant = KvCacheQuant::Fp16);

    /// Executes one Prefill or Decode step with zero heap allocations.
    /// Pipeline split mode. Full = whole model (default, unchanged behaviour).
    /// Head = embed + layers [0, stage_end) and export the residual stream.
    /// Tail = import the residual stream, run [stage_begin, L) + norm + head.
    enum class StageMode : std::uint8_t { Full = 0, Head = 1, Tail = 2 };
    void set_stage_mode(StageMode mode) noexcept {
        stage_mode_ = mode;
        if (executor_) executor_->set_partial_stage(mode != StageMode::Full);
    }
    [[nodiscard]] StageMode stage_mode() const noexcept { return stage_mode_; }

    /// Activation codec at the stage boundary. FP16 is the lossless default; INT8
    /// is the threshold-adaptive path chosen by `weft pp` for large frames.
    enum class StageActivationCodec : std::uint8_t { Fp16 = 0, Int8 = 1 };
    void set_stage_activation_codec(StageActivationCodec codec) noexcept {
        stage_codec_ = codec;
    }
    [[nodiscard]] StageActivationCodec stage_activation_codec() const noexcept {
        return stage_codec_;
    }

    Status step(const StepBatchInput& input,
                const SamplingParams& sampling,
                StepBatchOutput& output);

    Status rollback_sequence(std::uint32_t seq_slot, std::uint32_t total_tokens);
    Status snapshot_distribution(const StepBatchOutput& output, std::uint32_t row,
        const std::int32_t* history, std::uint32_t history_len, const SamplingParams& sampling,
        std::uint32_t snapshot_slot, DeviceSlice& distribution, float& probability,
        std::int32_t& token, std::uint64_t& rng);
    Status verify_tokens(const StepBatchInput& input, const DeviceSlice* draft_distributions,
        const std::int32_t* draft_ids, std::uint32_t draft_count,
        const std::int32_t* history, std::uint32_t history_len,
        const SamplingParams& sampling, std::uint64_t& rng,
        std::uint32_t& accepted, std::int32_t& correction);

    /// Prefix/Radix KV block coordination (zero dynamic allocation).
    Status attach_shared_prefix_blocks(std::uint32_t seq_slot,
                                       const std::int32_t* phys_blocks,
                                       std::uint32_t num_blocks,
                                       std::uint32_t cached_seq_len);
    Status replace_block_with_shared(std::uint32_t seq_slot,
                                     std::uint32_t logical_blk,
                                     std::int32_t shared_phys_blk);
    void retain_cached_kv_block(std::int32_t phys_blk) noexcept;
    void release_cached_kv_block(std::int32_t phys_blk) noexcept;
    void release_sequence(std::uint32_t seq_slot) noexcept;

    [[nodiscard]] std::uint64_t forward_epoch() const noexcept { return forward_epoch_; }

    /// Per-sequence sampler state. Recovery carries the tail's state over so a
    /// degraded local replay resumes the exact same random stream (RFC-005 §7.1).
    [[nodiscard]] std::uint64_t sequence_rng_state(std::uint32_t seq_slot) const noexcept {
        return seq_slot < rng_states_.size() ? rng_states_[seq_slot] : 0U;
    }
    Status set_sequence_rng_state(std::uint32_t seq_slot, std::uint64_t state) noexcept {
        if (seq_slot >= rng_states_.size()) {
            return Status::InvalidArgument("Sequence slot out of range for the sampler state");
        }
        rng_states_[seq_slot] = state;
        return Status::Ok();
    }


    [[nodiscard]] std::int32_t seq_block_id(std::uint32_t seq_slot,
                                            std::uint32_t logical_blk) const noexcept {
        return kv_allocator_.block_id(seq_slot, logical_blk);
    }
    [[nodiscard]] std::uint32_t seq_len(std::uint32_t seq_slot) const noexcept {
        return kv_allocator_.seq_len(seq_slot);
    }
    [[nodiscard]] std::uint32_t free_kv_block_count() const noexcept {
        return kv_allocator_.free_block_count();
    }
    [[nodiscard]] std::uint32_t total_kv_block_count() const noexcept {
        return kv_allocator_.total_block_count();
    }

    /// Runs full prefill + autoregressive decode loop for sequence slot 0.
    Result<std::vector<std::int32_t>> generate_tokens(
        const std::vector<std::int32_t>& prompt_tokens,
        std::uint32_t max_new_tokens,
        const SamplingParams& sampling,
        std::int32_t eos_token_id = -1);

    [[nodiscard]] const ActivationScratchpadPlan& scratchpad_plan() const noexcept {
        return scratch_plan_;
    }
    [[nodiscard]] const PagedKvPoolPlan& kv_plan() const noexcept { return kv_plan_; }
    [[nodiscard]] const ModelExecutionSpec& execution_spec() const noexcept { return exec_spec_; }

    /// Forwards recurrent state snapshot primitives to the active backend executor.
    [[nodiscard]] std::size_t recurrent_state_bytes_per_seq() const noexcept {
        return executor_ ? executor_->recurrent_state_bytes_per_seq() : 0U;
    }
    void reset_recurrent_slot(std::int32_t slot_id) noexcept {
        if (executor_) executor_->reset_recurrent_slot(slot_id);
    }
    Status export_recurrent_state(std::int32_t slot_id, void* dst_host, std::size_t size) const {
        return executor_ ? executor_->export_recurrent_state(slot_id, dst_host, size)
                         : Status::NotSupported("No executor attached");
    }
    Status import_recurrent_state(std::int32_t slot_id, const void* src_host, std::size_t size) {
        return executor_ ? executor_->import_recurrent_state(slot_id, src_host, size)
                         : Status::NotSupported("No executor attached");
    }

private:
    StageMode stage_mode_ = StageMode::Full;
    StageActivationCodec stage_codec_ = StageActivationCodec::Fp16;
    template <typename T = std::uint8_t>
    [[nodiscard]] T* scratch_ptr(std::size_t offset) noexcept {
        return reinterpret_cast<T*>(scratch_storage_.data() + offset);
    }

    std::uint64_t forward_epoch_ = 0;
    std::vector<std::int32_t> all_row_indices_;
    ModelConfig cfg_;
    ModelExecutionSpec exec_spec_;
    ModelWeightHandles weights_;
    IKernelExecutor* executor_ = nullptr;

    ActivationScratchpadPlan scratch_plan_;
    PagedKvPoolPlan kv_plan_;
    PagedKvBlockAllocator kv_allocator_;

    std::vector<std::uint8_t> scratch_storage_;
    std::vector<std::uint8_t> hybrid_q_full_buf_;
    std::vector<std::uint8_t> hybrid_gate_buf_;
    std::vector<std::uint8_t> kv_cache_k_;
    std::vector<std::uint8_t> kv_cache_v_;
    std::vector<std::uint64_t> rng_states_;
    // Per-pair RoPE frequencies; populated only when the config needs scaling.
    std::vector<float> rope_inv_freq_;

    // Pre-allocated scratch buffers for generate_tokens convenience loop.
    std::vector<std::int32_t> gen_history_;
    std::vector<std::int32_t> gen_positions_;
    std::vector<std::int32_t> gen_seq_slots_;
    std::vector<std::int32_t> release_scratch_blocks_;
    bool initialized_ = false;
};

} // namespace udf::core
