#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "udf/core/execution_spec.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/multi_gpu_topology.hpp"
#include "udf/core/paged_kv_layout.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

/// Execution strategy chosen by or requested from MultiGpuContextPlanner.
enum class MultiGpuRunMode : std::uint8_t {
    Auto = 0,
    PureGpuDense = 1,
    DenseCpuHybrid = 2,
    MoeHybrid = 3,
};

[[nodiscard]] const char* multi_gpu_run_mode_name(MultiGpuRunMode mode) noexcept;

/// Inter-stage transfer link kind derived from topology and policy.
enum class StageLinkKind : std::uint8_t {
    None = 0,
    P2P = 1,
    PinnedStaging = 2,
};

[[nodiscard]] const char* stage_link_kind_name(StageLinkKind kind) noexcept;

/// Model tensor footprint breakdown used as input to MultiGpuContextPlanner.
struct ModelLayoutSpec {
    ModelConfig config;
    std::uint64_t token_embd_bytes = 0;
    std::uint64_t final_norm_bytes = 0;
    std::uint64_t lm_head_bytes = 0;
    bool tied_embeddings = false;

    /// Total weight bytes per transformer layer (including attention, norms, and experts if MoE).
    std::vector<std::uint64_t> layer_total_bytes;
    /// Routed expert weight bytes per transformer layer (0 for Dense; subset of layer_total_bytes[l] for MoE).
    std::vector<std::uint64_t> layer_expert_bytes;
    /// Byte size of one routed expert VRAM arena slot (if 0 for SparseMoE, derived from layer_expert_bytes).
    std::uint64_t expert_slot_bytes = 0;

    /// Maximum single-layer activation scratchpad bytes (if 0, derived from ActivationScratchpadPlan).
    std::uint64_t max_layer_scratchpad_bytes = 0;
    /// Reserved cuBLAS workspace per GPU context.
    std::uint64_t cublas_workspace_bytes = 32ULL * 1024ULL * 1024ULL;

    /// Optional static execution contract. If `layers` is empty, the planner builds
    /// a lossless default via `make_default_execution_spec(config)`.
    ModelExecutionSpec execution_spec;
};

/// Planner request specifying context, batching, KV precision, and host RAM constraints.
struct PlanRequest {
    std::uint32_t target_context_tokens = 8192;
    std::uint32_t max_seqs = 1;
    std::uint32_t max_batch_tokens = 512;
    KvCacheQuant kv_quant = KvCacheQuant::Fp16;
    MultiGpuRunMode mode = MultiGpuRunMode::Auto;

    std::uint64_t host_avail_ram_bytes = 0;
    double host_ram_safety_ratio = 0.85;

    std::uint64_t cuda_context_reserve_bytes = 400ULL * 1024ULL * 1024ULL;
    double fragmentation_reserve_ratio = 0.08;
    /// Optional explicit GPU prefix layer count (-1 = auto). Used when DenseCpuHybrid
    /// is paired with a caller-specified `--gpu-layers` split.
    std::int32_t requested_gpu_layers = -1;
};

/// Per-GPU stage assignment emitted by MultiGpuContextPlanner.
struct StagePlan {
    int stage_index = 0;
    int device_id = 0;
    std::string device_name;
    int sm_major = 0;
    int sm_minor = 0;
    double est_bandwidth_gbps = 0.0;

    std::uint64_t free_vram_bytes = 0;
    std::uint64_t runtime_reserve_bytes = 0;
    std::uint64_t usable_vram_bytes = 0;

    std::uint32_t layer_start = 0;
    std::uint32_t layer_end = 0;

    bool has_token_embd = false;
    bool has_final_norm = false;
    bool has_lm_head = false;

    std::uint64_t anchor_bytes = 0;
    std::uint64_t skeleton_weight_bytes = 0;
    std::uint64_t kv_cache_bytes = 0;
    std::uint64_t recurrent_state_bytes = 0;
    std::uint64_t hot_expert_budget_bytes = 0;
    std::uint32_t hot_expert_slots = 0;

    [[nodiscard]] std::uint32_t layer_count() const noexcept {
        return layer_end >= layer_start ? (layer_end - layer_start) : 0U;
    }

    [[nodiscard]] std::uint64_t total_allocated_vram_bytes() const noexcept {
        return anchor_bytes + skeleton_weight_bytes + kv_cache_bytes +
               recurrent_state_bytes + hot_expert_budget_bytes;
    }

    [[nodiscard]] std::uint64_t slack_vram_bytes() const noexcept {
        const std::uint64_t used = total_allocated_vram_bytes();
        return usable_vram_bytes > used ? (usable_vram_bytes - used) : 0ULL;
    }
};

/// CPU suffix / cold-expert host execution summary.
struct CpuOffloadStagePlan {
    bool active = false;
    std::uint32_t layer_start = 0;
    std::uint32_t layer_end = 0;
    bool has_token_embd = false;
    bool has_final_norm = false;
    bool has_lm_head = false;
    std::uint64_t cpu_weight_bytes = 0;
    std::uint64_t cpu_kv_bytes = 0;
    std::uint64_t cold_expert_bytes = 0;
};

/// Complete heterogeneous multi-GPU + host RAM execution plan.
struct MultiGpuLoadPlan {
    MultiGpuRunMode effective_mode = MultiGpuRunMode::PureGpuDense;
    std::uint32_t total_layers = 0;
    std::uint32_t max_context_tokens = 0;
    std::uint32_t logical_kv_blocks = 0;
    std::uint64_t per_layer_kv_bytes = 0;
    KvCacheQuant kv_quant = KvCacheQuant::Fp16;

    bool tied_embeddings = false;
    bool lm_head_returns_to_stage0 = false;

    StageLinkKind link_mode = StageLinkKind::None;
    std::vector<StageLinkKind> edge_links;
    std::vector<StagePlan> stages;
    CpuOffloadStagePlan cpu_stage;

    std::uint64_t host_avail_ram_bytes = 0;
    std::uint64_t host_safe_ram_budget_bytes = 0;
    std::uint64_t host_cold_expert_bytes = 0;
    std::uint64_t host_kv_tier_budget_bytes = 0;
    std::uint64_t total_recurrent_state_bytes = 0;
    std::uint64_t host_lookup_resident_bytes = 0;
    std::uint64_t nvme_lookup_overflow_bytes = 0;

    std::vector<GpuDeviceInfo> excluded_devices;
    std::vector<std::string> diagnostics;

    [[nodiscard]] std::string format_plan_summary() const;
};

/// Platform-agnostic heterogeneous multi-GPU planner for Pure Dense, Dense+CPU Hybrid,
/// and Bandwidth-Weighted MoE Hybrid workloads.
class MultiGpuContextPlanner {
public:
    [[nodiscard]] static Result<MultiGpuLoadPlan> plan(
        const ModelLayoutSpec& spec,
        const std::vector<GpuDeviceInfo>& devices,
        const MultiGpuPolicy& policy,
        const PlanRequest& request);

    /// Re-plans after a runtime allocation failure on `failed_stage_idx` where actual free
    /// VRAM turned out to be `actual_free_vram_bytes`. Priority:
    ///   1) shrink hot expert budget at the same context (MoE),
    ///   2) step down context length,
    ///   3) offload suffix layers to CPU (Dense).
    [[nodiscard]] static Result<MultiGpuLoadPlan> replan_after_allocation_failure(
        const ModelLayoutSpec& spec,
        const std::vector<GpuDeviceInfo>& devices,
        const MultiGpuPolicy& policy,
        const PlanRequest& request,
        const MultiGpuLoadPlan& previous_plan,
        int failed_stage_idx,
        std::uint64_t actual_free_vram_bytes);
};

/// Computes per-stage VRAM ceilings (bytes) from live free/total VRAM and an optional
/// aggregate `--vram-budget` + `--tensor-split`. Never clamps live free VRAM downward using
/// stale profile history. For a single stage this is min(live_safe, aggregate_budget); for
/// multiple stages `aggregate_budget` is distributed across stages using `tensor_split` (or
/// live shareable free VRAM weights) and capped per stage at `live_safe`.
[[nodiscard]] std::vector<std::uint64_t> compute_multi_gpu_stage_budgets(
    const std::vector<GpuDeviceInfo>& stage_devices,
    std::uint64_t aggregate_vram_budget_bytes,
    const std::vector<double>& tensor_split);

} // namespace udf::core
