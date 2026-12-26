#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "udf/core/forward_graph.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/hetero_planner.hpp"
#include "udf/core/kv_tier_manager.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/core/status.hpp"
#include "udf/core/tensor_layout.hpp"

namespace udf::backends {

/// Runtime quantized linear tensor stored in cache-line-aligned W4A8 row-major layout.
struct CpuQuantLinearWeight {
    std::uint32_t in_features = 0;
    std::uint32_t out_features = 0;
    std::uint32_t group_size = 128;
    std::size_t weight_row_stride_bytes = 0;
    std::size_t scale_row_stride_elems = 0;
    core::QuantZeroMode zero_mode = core::QuantZeroMode::Symmetric8;

    std::vector<std::uint8_t> packed_w;    // [out_features, weight_row_stride_bytes]
    std::vector<std::uint16_t> scales_f16; // [out_features, scale_row_stride_elems]
    std::vector<std::uint8_t> qzeros;      // [out_features, scale_row_stride_elems] if Asymmetric
    std::vector<float> bias;               // Optional [out_features]
};

/// Repacks AWQ/GPTQ Safetensors INT4 linear weights into CPU cache-line aligned layout.
core::Status repack_linear_for_cpu(const core::SafetensorsWeightLoader& loader,
                                   const std::string& prefix,
                                   std::uint32_t in_features,
                                   std::uint32_t out_features,
                                   std::uint32_t group_size,
                                   std::uint32_t cache_line_bytes,
                                   bool load_optional_bias,
                                   CpuQuantLinearWeight& out_weight);

/// A row-major dense-FP16 or GGUF block-quantised CPU linear weight. `data`
/// points either into the mapped GGUF/Safetensors region or into `owned` when a
/// dense F32/BF16 tensor had to be converted once at load time.
struct CpuGgufLinearWeight {
    core::QuantLinearLayout layout = core::QuantLinearLayout::DenseF16;
    core::GgmlType type = core::GgmlType::F16;
    const std::uint8_t* data = nullptr;
    std::vector<std::uint8_t> owned;
    std::uint32_t in_features = 0;
    std::uint32_t out_features = 0;
    std::size_t row_stride_bytes = 0;
    std::vector<float> bias;
};

/// Embedding table kept in its on-disk representation; rows are decoded directly
/// into the activation buffer, so a Q4_K token table never expands to FP16.
struct CpuGgufEmbedding {
    core::GgmlType type = core::GgmlType::F16;
    const std::uint8_t* data = nullptr;
    std::vector<std::uint8_t> owned;
    std::uint32_t vocab = 0;
    std::uint32_t hidden = 0;
    std::size_t row_stride_bytes = 0;
};

/// Loads a dense `.weight` tensor (F16/F32/BF16) from Safetensors as FP16.
core::Status load_dense_f16_linear_for_cpu(const core::SafetensorsWeightLoader& loader,
                                          const std::string& prefix,
                                          std::uint32_t in_features,
                                          std::uint32_t out_features,
                                          bool load_optional_bias,
                                          CpuGgufLinearWeight& out_weight);

/// Loads one GGUF linear tensor (dense or block-quantised) plus its optional bias.
core::Status prepare_gguf_linear_for_cpu(const core::GgufModelLoader& loader,
                                         const std::string& prefix,
                                         std::uint32_t in_features,
                                         std::uint32_t out_features,
                                         bool load_optional_bias,
                                         CpuGgufLinearWeight& out_weight);

/// Loads a GGUF embedding table without expanding it.
core::Status prepare_gguf_embedding(const core::GgufModelLoader& loader,
                                    const std::string& name,
                                    std::uint32_t hidden,
                                    CpuGgufEmbedding& out_embedding);

/// Zero-allocation fused GEMV over output rows [row_begin, row_end) for one or
/// more batch rows of FP32 activations.
[[nodiscard]] bool cpu_gguf_linear_gemv(const CpuGgufLinearWeight& weight,
                                        const float* x,
                                        float* y,
                                        std::uint32_t batch_rows,
                                        std::uint32_t row_begin,
                                        std::uint32_t row_end) noexcept;

/// Pre-quantized Q8 activation matrix ([rows, cols]) matching GGUF's 32-element
/// block granularity. Shared by CPU QKV / Gate+Up calls and batched verification.
struct CpuQ8ActivationBuffer {
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    std::vector<std::int8_t> qs;       // [rows, cols]
    std::vector<float> scales;         // [rows, cols / 32]
    std::vector<std::int32_t> sums;    // [rows, cols / 32] = sum(qs in block)

    void reserve(std::uint32_t max_rows, std::uint32_t max_cols) {
        const std::size_t blocks = static_cast<std::size_t>(max_rows) * (max_cols / 32U);
        qs.reserve(static_cast<std::size_t>(max_rows) * max_cols);
        scales.reserve(blocks);
        sums.reserve(blocks);
    }
};

/// Quantizes FP32 activations [rows, cols] into per-32 Q8 blocks (d = amax/127).
/// `cols` must be a multiple of 32.
void prepare_cpu_q8_activation(const float* x,
                               std::uint32_t rows,
                               std::uint32_t cols,
                               CpuQ8ActivationBuffer& out);

/// Q8_0-activation integer SIMD GEMV covering Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q5_0
/// (plus F16/F32/BF16 fallback). Reads each weight row once for all `act.rows`
/// (up to 8 rows), writing [act.rows, out_features] FP32 activations.
[[nodiscard]] bool cpu_gguf_linear_gemv_q8(const CpuGgufLinearWeight& weight,
                                           const CpuQ8ActivationBuffer& act,
                                           float* y,
                                           std::uint32_t row_begin,
                                           std::uint32_t row_end) noexcept;

/// Copies a quantised GGUF linear weight into 64-byte row-aligned owned storage
/// so hot SIMD rows never straddle cache lines.
[[nodiscard]] core::Status repack_gguf_linear_for_cpu(CpuGgufLinearWeight& weight,
                                                      std::uint32_t row_align = 64U);

struct WeightMemoryStats {
    std::uint64_t total_resident_weight_bytes = 0;
    std::uint64_t active_decode_weight_bytes = 0;
};

/// Dense GGUF Hybrid Offload telemetry: GPU prefix layers + host-RAM suffix.
struct OffloadTelemetry {
    bool active = false;
    std::uint32_t gpu_layers = 0;
    std::uint32_t total_layers = 0;
    double ram_weights_mb = 0.0;
    bool moe_hybrid = false;
    std::uint32_t gpu_experts = 0;
    std::uint32_t total_experts = 0;
    double hot_hit_rate = 0.0;
    std::uint64_t hot_migrations = 0;
    double ram_expert_mb = 0.0;
};

struct KvTierOptions {
    // Protect the two blocks that can contain an in-flight speculative suffix.
    bool speculative_enabled = false;
    std::string kv_cache_dir;
    std::uint64_t ram_kv_budget_bytes = 0;
    core::KvSparseOffloadMode kv_sparse_offload = core::KvSparseOffloadMode::Off;
    std::uint32_t kv_sparse_topk = 64;
    std::uint32_t sink_blocks = 2;
    std::uint32_t recent_window_blocks = 8;
    std::uint32_t tier0_kv_blocks_cap = 0; // 0 = auto from VRAM budget; >0 clamps Tier-0 blocks
    bool radix_prefix_cache = false; // HiRadix: allow Radix-shared global block IDs with tiering
    bool require_direct_io = true;
    std::int32_t disk_policy_override = -1; // -1 auto, 0 HotKvAllowed, 1 SequentialSnapshotOnly
};

struct CpuSessionOptions {
    std::string profile_path;               // Empty = auto-probe profile.json / build/profile.json
    std::uint32_t threads_override = 0;     // 0 = resolve from profile.json or topology fallback
    std::int32_t p_core_only_override = -1; // -1 = auto, 0 = false, 1 = true
    std::uint32_t max_seq_len = 2048;
    std::uint32_t max_seqs = 1;
    core::KvCacheQuant kv_quant = core::KvCacheQuant::Fp16;
    KvTierOptions kv_tier;
};

struct ArenaTelemetry {
    std::uint64_t page_bytes = 0;
    std::uint32_t total_pages = 0;
    std::uint32_t budget_total_pages = 0;
    std::uint32_t kv_blocks_per_page = 0;
    std::uint32_t kv_slab_pages = 0;
    std::uint32_t peak_kv_slab_pages = 0;
    std::uint32_t active_kv_blocks = 0;
    std::uint32_t peak_kv_blocks = 0;
    std::uint32_t hot_expert_capacity_slots = 0;
    std::uint64_t hot_expert_hits = 0;
    std::uint64_t hot_expert_misses = 0;
    std::uint64_t arena_evictions = 0;
    std::uint64_t cpu_cold_expert_evals = 0;
    std::uint64_t pcie_cold_weight_h2d_bytes = 0;
    core::HeteroModePolicy hetero_mode = core::HeteroModePolicy::Auto;
    bool hetero_offload_active = false;

    // Stage 3C KV Tiering telemetry
    std::uint64_t kv_tier_swaps_out = 0;
    std::uint64_t kv_tier_swaps_in = 0;
    double kv_prefetch_hit_rate_pct = 0.0;
    std::uint64_t kv_disk_read_bytes = 0;
    std::uint64_t kv_disk_write_bytes = 0;
    core::TierPolicy kv_disk_policy = core::TierPolicy::HotKvAllowed;
    bool kv_tiering_active = false;
    bool kv_sparse_active = false;
    std::uint64_t kv_vram_stage_hits = 0;
    std::uint64_t kv_ram_warm_hits = 0;
    std::uint64_t kv_mode_b_resolve_calls = 0;
    double kv_prof_q_sync_ms = 0.0;
    double kv_prof_score_ms = 0.0;
    double kv_prof_disk_io_ms = 0.0;
    double kv_prof_dequant_ms = 0.0;
    double kv_prof_h2d_ms = 0.0;
    // Three-tier KV capacity + HiRadix telemetry
    std::uint32_t kv_tier0_blocks = 0;
    std::uint32_t kv_tier1_blocks = 0;
    std::uint32_t kv_tier2_blocks = 0;
    std::uint32_t kv_tier0_capacity_blocks = 0;
    std::uint32_t kv_tier1_capacity_blocks = 0;
    std::uint32_t kv_tier2_capacity_blocks = 0;
    std::uint64_t kv_hiradix_ram_hits = 0;
    std::uint64_t kv_hiradix_disk_hits = 0;
    std::uint64_t kv_hiradix_ram_demotions = 0;
    std::uint64_t kv_hiradix_disk_demotions = 0;
    bool kv_hiradix_active = false;
};

struct MultiGpuStageTelemetry {
    int stage_index = 0;
    int device_id = 0;
    std::uint32_t layer_start = 0;
    std::uint32_t layer_end = 0;
    std::uint64_t allocated_vram_bytes = 0;
    std::uint32_t hot_expert_slots = 0;
    std::uint64_t hot_expert_hits = 0;
    std::uint64_t cold_expert_evals = 0;
    std::uint64_t hot_migrations = 0;
};

struct MultiGpuTelemetry {
    bool active = false;
    bool virtual_multi_stage = false;
    bool lm_head_returns_to_stage0 = false;
    std::string link_mode;
    std::vector<MultiGpuStageTelemetry> stages;
};

struct MetalSessionOptions {
    std::string profile_path;              // Empty = auto-probe profile.json / build/profile.json
    std::uint32_t max_seq_len = 2048;      // Pre-allocated Paged KV capacity per sequence
    std::uint32_t max_seqs = 2;            // Pre-allocated concurrent sequence slots
    std::uint64_t vram_budget_bytes = 0;   // 0 = auto from profile.json; >0 clamps working set
    core::KvCacheQuant kv_quant = core::KvCacheQuant::Fp16;
    KvTierOptions kv_tier;
};

struct CudaSessionOptions {
    std::string profile_path;              // Empty = auto-probe profile.json / build/profile.json
    std::uint32_t device_index = 0;        // Target CUDA device index (legacy single-GPU default)
    std::vector<int> device_indices;       // Optional explicit multi-GPU device list (Phase 2+)
    std::vector<double> tensor_split;      // Optional per-device split proportions
    bool disable_p2p = false;              // Disable CUDA P2P and force PinnedStaging links
    bool allow_virtual_multi_stage = false; // Allow same-GPU virtual multi-stage execution (testing)
    std::uint32_t max_seq_len = 2048;      // Pre-allocated Paged KV capacity per sequence
    std::uint32_t max_seqs = 8;            // Pre-allocated sequence slots (supports B in {1,2,4,8})
    bool enable_cuda_graphs = true;        // Capture/replay bucketed CUDA Graphs for B in {1,2,4,8}
    bool fuse_qkv_gate_up = true;          // Row-concatenate Q/K/V and Gate/Up at load time
    std::uint64_t vram_budget_bytes = 0;   // 0 = auto from profile.json; >0 clamps working set
    core::HeteroModePolicy hetero_mode = core::HeteroModePolicy::Auto;
    std::uint32_t cpu_threads_override = 0; // 0 = auto from profile.json / topology
    std::int32_t gpu_layers = -1;          // -1/full = all layers on GPU; 0..L-1 = hybrid offload
    core::KvCacheQuant kv_quant = core::KvCacheQuant::Fp16; // Paged KV storage precision
    bool gguf_moe_hybrid = false;          // GGUF MoE: full-GPU attention + hot-slot experts, cold experts in host RAM
    std::uint32_t hot_expert_slots = 0;    // VRAM resident expert slot count from the joint planner
    KvTierOptions kv_tier;
};

/// Execution session interface bridging core::IKernelExecutor and backend weight ingestion.
class IExecutionSession : public core::IKernelExecutor {
public:
    ~IExecutionSession() override = default;

    virtual core::Status load_from_safetensors(const core::ModelConfig& cfg,
                                               const core::SafetensorsWeightLoader& loader,
                                               std::uint32_t max_batch_tokens) = 0;

    /// Optional host progress callback (0..100) invoked during weight loading.
    virtual void set_progress_callback(std::function<void(int)> /*cb*/) {}
    /// Loads a single-file GGUF. Backends that do not implement GGUF kernels keep
    /// the default NotSupported so the engine can fall back explicitly.
    virtual core::Status load_from_gguf(const core::ModelConfig& /*cfg*/,
                                        const core::GgufModelLoader& /*loader*/,
                                        std::uint32_t /*max_batch_tokens*/) {
        return core::Status::NotSupported(
            "GGUF weight loading is not implemented on this backend");
    }
    [[nodiscard]] virtual const core::ModelWeightHandles& model_weights() const noexcept = 0;
    [[nodiscard]] virtual WeightMemoryStats weight_stats() const noexcept = 0;
    [[nodiscard]] virtual OffloadTelemetry offload_telemetry() const noexcept { return {}; }
    [[nodiscard]] virtual std::string backend_name() const { return "cpu"; }
    [[nodiscard]] virtual std::uint32_t active_threads() const noexcept { return 1; }
    [[nodiscard]] virtual bool prefer_p_core_only() const noexcept { return false; }
    [[nodiscard]] virtual std::uint64_t wired_budget_bytes() const noexcept { return 0; }
    [[nodiscard]] virtual std::uint64_t allocated_device_bytes() const noexcept { return 0; }
    [[nodiscard]] virtual ArenaTelemetry arena_telemetry() const noexcept { return {}; }
    [[nodiscard]] virtual MultiGpuTelemetry multi_gpu_telemetry() const { return {}; }
    [[nodiscard]] virtual std::string multi_gpu_plan_summary() const { return {}; }
    [[nodiscard]] virtual std::uint64_t graph_replay_count() const noexcept { return 0; }
    /// Flush every queued backend command so wall-clock timing around a burst of
    /// asynchronous steps (_e.g._ benchmark probes) measures real device time.
    virtual core::Status synchronize() { return core::Status::Ok(); }
    [[nodiscard]] virtual core::Status copy_last_step_logits(float* /*dst*/,
                                                             std::size_t /*num_floats*/) const {
        return core::Status::NotSupported("Direct logits snapshot not enabled on this backend");
    }
    virtual core::Status swap_out_kv_blocks(std::uint32_t /*seq_slot*/,
                                            std::uint32_t /*start_block*/,
                                            std::uint32_t /*end_block*/) {
        return core::Status::NotSupported("KV tier swap-out not enabled on this backend");
    }

    // -------------------------------------------------------------------------
    // Recurrent state snapshot API (Phase 1C HiRadix integration points)
    // -------------------------------------------------------------------------
    [[nodiscard]] virtual std::size_t recurrent_state_bytes_per_seq() const noexcept {
        return 0U;
    }
    virtual void reset_recurrent_slot(std::int32_t /*slot_id*/) noexcept {}
    virtual core::Status export_recurrent_state(std::int32_t /*slot_id*/,
                                                void* /*dst_host*/,
                                                std::size_t /*size*/) const {
        return core::Status::NotSupported("Recurrent state export not enabled on this backend");
    }
    virtual core::Status import_recurrent_state(std::int32_t /*slot_id*/,
                                                const void* /*src_host*/,
                                                std::size_t /*size*/) {
        return core::Status::NotSupported("Recurrent state import not enabled on this backend");
    }
};

[[nodiscard]] std::unique_ptr<IExecutionSession> create_cpu_execution_session(
    const CpuSessionOptions& opts = {});

[[nodiscard]] bool is_metal_device_available() noexcept;

[[nodiscard]] std::unique_ptr<IExecutionSession> create_metal_execution_session(
    const MetalSessionOptions& opts = {});

[[nodiscard]] bool is_cuda_device_available() noexcept;

[[nodiscard]] std::unique_ptr<IExecutionSession> create_cuda_execution_session(
    const CudaSessionOptions& opts = {});

} // namespace udf::backends
