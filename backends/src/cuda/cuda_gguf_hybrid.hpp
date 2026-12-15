#pragma once

// Dense GGUF Hybrid Offload: GPU-resident prefix layers [0, gpu_layers) plus a
// multi-threaded CPU suffix [gpu_layers, L) with host KV cache and host lm_head.
// Only compiled with the CUDA backend; the engine still sees one IKernelExecutor.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/scratchpad.hpp"

namespace udf::backends {

namespace detail {
class PersistentTeam;
}

class CudaGgufHybridWorker {
public:
    enum class LinearRole : std::uint8_t {
        Q = 0, K = 1, V = 2, O = 3, Gate = 4, Up = 5, Down = 6,
    };

    struct CpuLinearEntry {
        CpuGgufLinearWeight weight;
        LinearRole role = LinearRole::Q;
        std::uint32_t layer = 0;
    };

    CudaGgufHybridWorker();
    ~CudaGgufHybridWorker();
    CudaGgufHybridWorker(const CudaGgufHybridWorker&) = delete;
    CudaGgufHybridWorker& operator=(const CudaGgufHybridWorker&) = delete;

    /// Allocates the FP32 shadow scratch, host KV cache and CPU worker pool.
    core::Status prepare(const core::ModelConfig& cfg,
                         std::uint32_t gpu_layers,
                         std::uint32_t max_batch_tokens,
                         std::uint32_t max_seqs,
                         std::size_t scratch_bytes2,
                         const core::ActivationScratchpadPlan& scratch2,
                         const core::PagedKvPoolPlan& kv_plan,
                         std::uint32_t cpu_threads_override);

    /// Loads host views of the embedding table (needed for gpu_layers == 0 or tied lm_head).
    core::Status load_embed(const core::ModelConfig& cfg, const core::GgufModelLoader& loader,
                            core::DeviceSlice& handle_slice);

    /// Loads one suffix layer's LLM weights into host RAM and fills its handles.
    core::Status load_layer(std::uint32_t layer, const core::ModelConfig& cfg,
                            const core::GgufModelLoader& loader,
                            core::LayerWeightHandles& handles, std::uint64_t& out_bytes);

    /// Loads final norm and lm_head into host RAM and fills the head handles.
    core::Status load_head(const core::ModelConfig& cfg, const core::GgufModelLoader& loader,
                           core::ModelWeightHandles& handles, std::uint64_t& out_bytes);
    /// Converts the shadow last_hidden (FP32) rows into FP16 for the GPU head path.
    core::Status export_last_hidden_f16(std::uint16_t* dst, std::uint32_t rows,
                                         std::uint32_t hidden_size) const;

    [[nodiscard]] std::uint32_t gpu_layers() const noexcept { return gpu_layers_; }
    [[nodiscard]] std::uint32_t total_layers() const noexcept { return total_layers_; }
    [[nodiscard]] std::uint32_t suffix_layers() const noexcept { return suffix_layers_; }
    [[nodiscard]] std::uint64_t host_weight_bytes() const noexcept { return host_weight_bytes_; }
    [[nodiscard]] double ram_weights_mb() const noexcept {
        return static_cast<double>(host_weight_bytes_) / (1024.0 * 1024.0);
    }

    [[nodiscard]] bool owns_linear(const void* impl) const noexcept;
    [[nodiscard]] const CpuLinearEntry* find_linear(const void* impl) const noexcept;

    // ---- CPU suffix ops (MvpEngine call order; shadow slots are semantic) ----
    core::Status cpu_embed(const std::int32_t* token_ids, std::uint32_t num_tokens,
                           std::uint32_t hidden_size);
    core::Status cpu_inject_vision(const float* features, const std::int32_t* rows,
                                   std::uint32_t num_rows, std::uint32_t hidden_size);
    core::Status load_residual_f16(const std::uint16_t* src, std::uint32_t rows,
                                   std::uint32_t hidden_size);
    core::Status cpu_rmsnorm_input(std::uint32_t rows, std::uint32_t hidden_size,
                                   const float* weight, float eps);
    core::Status cpu_rmsnorm_post(std::uint32_t rows, std::uint32_t hidden_size,
                                  const float* weight, float eps);
    core::Status cpu_rmsnorm_final(std::uint32_t rows, std::uint32_t hidden_size,
                                   const float* weight, float eps);
    core::Status cpu_linear(const CpuLinearEntry& entry, std::uint32_t batch_rows);

    core::Status cpu_qk_norm_rope(const core::DeviceSlice& q_norm_w,
                                  const core::DeviceSlice& k_norm_w,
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
                                  const float* rope_inv_freq,
                                  std::uint32_t layer_rel,
                                  const std::int32_t* mrope_t = nullptr,
                                  const std::int32_t* mrope_h = nullptr,
                                  const std::int32_t* mrope_w = nullptr,
                                  std::uint32_t mrope_s0 = 0,
                                  std::uint32_t mrope_s1 = 0);

    core::Status cpu_paged_attention(const std::int32_t* block_table,
                                     const std::int32_t* seq_lens,
                                     const std::int32_t* positions,
                                     const std::int32_t* token_seq_slots,
                                     std::uint32_t num_tokens,
                                     std::uint32_t num_q_heads,
                                     std::uint32_t num_kv_heads,
                                     std::uint32_t head_dim,
                                     std::uint32_t block_size,
                                     std::uint32_t max_blocks_per_seq,
                                     std::uint32_t layer_rel);

    core::Status cpu_swiglu(std::uint32_t rows, std::uint32_t inter_dim);
    core::Status cpu_add_residual(std::uint32_t count);
    core::Status cpu_gather_rows(const std::int32_t* row_indices, std::uint32_t num_rows,
                                 std::uint32_t row_elems);
    core::Status cpu_lm_head(float* logits_out, std::uint32_t num_seqs,
                             std::uint32_t hidden_size, std::uint32_t vocab_size);
    core::Status cpu_sample_batch(const float* logits, std::uint32_t num_seqs,
                                  std::uint32_t vocab_size,
                                  const std::int32_t* const* history_ptrs,
                                  const std::uint32_t* history_lens,
                                  const core::SamplingParams& params,
                                  std::uint64_t* rng_states,
                                  std::int32_t* sampled_ids_out);

private:
    float* slot(std::size_t off4) noexcept {
        return reinterpret_cast<float*>(shadow_.data() + off4);
    }
    const float* slot(std::size_t off4) const noexcept {
        return reinterpret_cast<const float*>(shadow_.data() + off4);
    }
    core::Status load_float_vector(const core::GgufModelLoader& loader, const std::string& name,
                                   core::DeviceSlice& out_slice);
    core::Status add_linear(const core::GgufModelLoader& loader, const std::string& prefix,
                            std::uint32_t in_f, std::uint32_t out_f, bool opt_bias,
                            LinearRole role, std::uint32_t layer,
                            core::QuantLinearHandle& handle, std::uint64_t& bytes);

    core::ModelConfig cfg_{};
    std::uint32_t gpu_layers_ = 0;
    std::uint32_t total_layers_ = 0;
    std::uint32_t suffix_layers_ = 0;
    std::uint32_t max_tokens_ = 0;
    std::uint32_t max_seqs_ = 0;
    std::uint32_t head_dim_ = 0;
    std::uint32_t num_kv_heads_ = 0;

    core::ActivationScratchpadPlan scratch4_{};
    std::vector<std::uint8_t> shadow_;

    std::uint32_t kv_num_blocks_ = 0;
    std::uint32_t kv_block_tokens_ = 0;
    std::uint32_t kv_dim_ = 0;
    std::size_t kv_half_block_elems_ = 0;
    std::size_t kv_layer_elems_ = 0;
    std::vector<std::uint16_t> host_kv_k_;
    std::vector<std::uint16_t> host_kv_v_;

    std::unordered_map<const void*, CpuLinearEntry*> linear_map_;
    std::vector<std::unique_ptr<CpuLinearEntry>> linears_;
    std::vector<std::unique_ptr<std::vector<float>>> host_float_buffers_;
    std::vector<float> final_norm_;
    CpuGgufLinearWeight lm_head_weight_;
    bool lm_head_tied_ = false;
    CpuGgufEmbedding embed_{};
    bool has_embed_ = false;
    std::uint64_t host_weight_bytes_ = 0;
    std::uint32_t step_tokens_ = 0;

    std::vector<float> inv_freq_;
    float cached_rope_theta_ = 0.0f;
    core::SamplerScratch sampler_{};
    CpuQ8ActivationBuffer cpu_qact_;
    const void* cpu_qact_src_ = nullptr;
    std::uint32_t cpu_qact_rows_ = 0;
    std::uint32_t cpu_qact_cols_ = 0;

    std::unique_ptr<detail::PersistentTeam> team_;
    std::uint32_t active_threads_ = 1;
};

}  // namespace udf::backends
