#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "udf/core/forward_graph.hpp"
#include "udf/core/hetero_planner.hpp"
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

struct WeightMemoryStats {
    std::uint64_t total_resident_weight_bytes = 0;
    std::uint64_t active_decode_weight_bytes = 0;
};

struct CpuSessionOptions {
    std::string profile_path;               // Empty = auto-probe profile.json / build/profile.json
    std::uint32_t threads_override = 0;     // 0 = resolve from profile.json or topology fallback
    std::int32_t p_core_only_override = -1; // -1 = auto, 0 = false, 1 = true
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
};

struct MetalSessionOptions {
    std::string profile_path;              // Empty = auto-probe profile.json / build/profile.json
    std::uint32_t max_seq_len = 2048;      // Pre-allocated Paged KV capacity per sequence
    std::uint32_t max_seqs = 2;            // Pre-allocated concurrent sequence slots
    std::uint64_t vram_budget_bytes = 0;   // 0 = auto from profile.json; >0 clamps working set
};

struct CudaSessionOptions {
    std::string profile_path;              // Empty = auto-probe profile.json / build/profile.json
    std::uint32_t device_index = 0;        // Target CUDA device index
    std::uint32_t max_seq_len = 2048;      // Pre-allocated Paged KV capacity per sequence
    std::uint32_t max_seqs = 8;            // Pre-allocated sequence slots (supports B in {1,2,4,8})
    bool enable_cuda_graphs = true;        // Capture/replay bucketed CUDA Graphs for B in {1,2,4,8}
    bool fuse_qkv_gate_up = true;          // Row-concatenate Q/K/V and Gate/Up at load time
    std::uint64_t vram_budget_bytes = 0;   // 0 = auto from profile.json; >0 clamps working set
    core::HeteroModePolicy hetero_mode = core::HeteroModePolicy::Auto;
    std::uint32_t cpu_threads_override = 0; // 0 = auto from profile.json / topology
};

/// Execution session interface bridging core::IKernelExecutor and backend weight ingestion.
class IExecutionSession : public core::IKernelExecutor {
public:
    ~IExecutionSession() override = default;

    virtual core::Status load_from_safetensors(const core::ModelConfig& cfg,
                                               const core::SafetensorsWeightLoader& loader,
                                               std::uint32_t max_batch_tokens) = 0;
    [[nodiscard]] virtual const core::ModelWeightHandles& model_weights() const noexcept = 0;
    [[nodiscard]] virtual WeightMemoryStats weight_stats() const noexcept = 0;
    [[nodiscard]] virtual std::string backend_name() const { return "cpu"; }
    [[nodiscard]] virtual std::uint32_t active_threads() const noexcept { return 1; }
    [[nodiscard]] virtual bool prefer_p_core_only() const noexcept { return false; }
    [[nodiscard]] virtual std::uint64_t wired_budget_bytes() const noexcept { return 0; }
    [[nodiscard]] virtual std::uint64_t allocated_device_bytes() const noexcept { return 0; }
    [[nodiscard]] virtual ArenaTelemetry arena_telemetry() const noexcept { return {}; }
    [[nodiscard]] virtual std::uint64_t graph_replay_count() const noexcept { return 0; }
    [[nodiscard]] virtual core::Status copy_last_step_logits(float* /*dst*/,
                                                             std::size_t /*num_floats*/) const {
        return core::Status::NotSupported("Direct logits snapshot not enabled on this backend");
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
