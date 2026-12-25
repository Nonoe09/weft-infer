#pragma once

// Static, model-agnostic execution contract consumed by Memory & Cache Fabric
// (`MultiGpuContextPlanner`, KV/State pools, HostLookupTier) and Backend Executors.
//
// Core invariant: planners and executors branch strictly on fields in this spec,
// never on model architecture names.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "udf/core/model_config.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

enum class LayerAttnKind : std::uint8_t {
    FullAttention = 0,
    LinearRecurrent = 1,
    SparseAttention = 2,
};

[[nodiscard]] const char* layer_attn_kind_name(LayerAttnKind kind) noexcept;

enum class KvRole : std::uint8_t {
    None = 0,
    ProduceAndConsume = 1,
    ConsumeOnly = 2,
};

[[nodiscard]] const char* kv_role_name(KvRole role) noexcept;

/// Per-layer static execution descriptor.
struct LayerSpec {
    LayerAttnKind attn_kind = LayerAttnKind::FullAttention;
    KvRole kv_role = KvRole::ProduceAndConsume;

    /// Logical KV sharing group ID (>= 0 for Full/Sparse attention; -1 for LinearRecurrent).
    /// Multiple layers sharing the same `kv_group_id` consist of one `ProduceAndConsume`
    /// layer followed by zero or more `ConsumeOnly` layers.
    std::int32_t kv_group_id = -1;

    /// Compact slot index into `RecurrentStatePool` (0..S-1) for `LinearRecurrent` layers;
    /// -1 for attention layers without recurrent state.
    std::int32_t state_slot_idx = -1;

    /// Fixed recurrent state footprint per active sequence (bytes) for this layer.
    /// Must be 0 when `attn_kind != LayerAttnKind::LinearRecurrent`.
    std::uint64_t state_bytes_per_seq = 0;

    /// Optional index into `ModelExecutionSpec::lookup_tables` (-1 = none).
    std::int32_t lookup_table_idx = -1;

    /// Optional sparse top-K block budget hint (0 = unspecified / full attention).
    std::uint32_t sparse_topk_blocks = 0;

    /// Pure mathematical parameters for `LinearRecurrent` layers (0 for attention layers).
    std::uint32_t conv_kernel_size = 0;
    std::uint32_t conv_channels = 0;
    std::uint32_t ssm_num_k_heads = 0;
    std::uint32_t ssm_num_v_heads = 0;
    std::uint32_t ssm_k_head_dim = 0;
    std::uint32_t ssm_v_head_dim = 0;

    /// Pure mathematical parameters for `FullAttention` / `SparseAttention` layers.
    std::uint32_t rotary_dim = 0; // 0 = full head_dim
    bool rope_is_imrope = false;
    std::array<std::uint32_t, 4> rope_sections{0, 0, 0, 0};
    bool has_attn_output_gate = false;
};

/// Host-pinned / NVMe-backed asynchronous lookup table descriptor (e.g. PLE / Engram).
struct HostLookupSpec {
    std::string name;
    std::uint64_t total_bytes = 0;
    std::uint32_t num_rows = 0;
    std::uint32_t row_bytes = 0;
    bool prefer_host_pinned = true;
    bool allow_nvme_backing = true;
};

/// Complete static execution contract for a model.
struct ModelExecutionSpec {
    std::vector<LayerSpec> layers;
    std::vector<HostLookupSpec> lookup_tables;
    /// Default periodic snapshot stride (tokens) for irreversible recurrent state.
    std::uint32_t state_snapshot_stride = 512U;

    /// Validates all structural invariants of the contract.
    [[nodiscard]] Status validate() const;

    /// Number of layers that produce and own KV cache pages (`KvRole::ProduceAndConsume`).
    [[nodiscard]] std::uint32_t num_kv_producer_layers() const noexcept;

    /// Number of `LinearRecurrent` layers.
    [[nodiscard]] std::uint32_t num_linear_recurrent_layers() const noexcept;

    /// Sum of `state_bytes_per_seq` across all `LinearRecurrent` layers.
    [[nodiscard]] std::uint64_t total_state_bytes_per_seq() const noexcept;

    /// Sum of `total_bytes` across all `lookup_tables`.
    [[nodiscard]] std::uint64_t total_lookup_bytes() const noexcept;

    /// True if any `ConsumeOnly` layer shares a KV group with an earlier producer layer.
    [[nodiscard]] bool has_cross_layer_kv_sharing() const noexcept;

    /// For each layer `i`, returns the inclusive-exclusive end index (`> i`) of the
    /// highest layer sharing any `kv_group_id` produced at or before `i` (at minimum `i + 1`).
    /// Used by `MultiGpuContextPlanner` to avoid silently splitting shared KV groups.
    [[nodiscard]] std::vector<std::uint32_t> kv_group_span_end() const;
};

/// Lossless adapter translating an existing `ModelConfig` (Dense or SparseMoE)
/// into its equivalent default `ModelExecutionSpec`: all layers are `FullAttention`,
/// `ProduceAndConsume`, `kv_group_id = layer`, `state_slot_idx = -1`.
[[nodiscard]] ModelExecutionSpec make_default_execution_spec(const ModelConfig& config);

} // namespace udf::core
