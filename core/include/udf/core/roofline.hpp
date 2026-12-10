#pragma once

#include <cstdint>
#include <vector>

#include "udf/core/profile_schema.hpp"

namespace udf::core {

/// Heterogeneous PP placement policy unified across capacity and throughput goals.
enum class PlacementPolicy {
    Capacity,
    Balanced,
};

/// Minimal node capacity and speed summary consumed by Heterogeneous PP planner.
struct PpNodeSpec {
    std::string node_id;
    std::uint64_t usable_memory_bytes = 0;
    double effective_layer_ms = 1.0;
};

/// Per-node contiguous layer slice assignment.
struct PpStageAssignment {
    std::string node_id;
    std::uint32_t start_layer = 0;
    std::uint32_t layer_count = 0;
};

/// Compute Roofline ridge point (FLOP/Byte or OP/Byte) from peak ops/sec and effective bytes/sec.
[[nodiscard]] double compute_ridge_point(double peak_ops_per_sec,
                                           double effective_bw_bytes_per_sec) noexcept;

/// Compute INT4 group-quantized weight footprint in bytes (packed 4-bit weights + FP16 scales).
[[nodiscard]] std::uint64_t compute_group_int4_weight_bytes(std::uint32_t hidden_dim,
                                                            std::uint32_t intermediate_dim,
                                                            std::uint32_t group_size,
                                                            std::uint32_t num_matrices) noexcept;

/// Evaluate PCIe/CPU crossover curve across batch sizes and resolve the crossover batch size.
[[nodiscard]] PcieCrossoverReport build_pcie_crossover_report(
    const PcieTransferBench& pcie_bench,
    const ExpertShapeReport& expert_spec,
    const std::vector<CrossoverBatchPoint>& measured_points);

/// Determine storage tier policy from media type, direct I/O support, and 64 KiB P99 latency.
[[nodiscard]] TierPolicy evaluate_storage_tier_policy(
    MediaType media_type,
    bool rotational,
    bool direct_io_supported,
    const std::vector<RandomReadSample>& random_reads) noexcept;

/// Model shared DRAM memory-controller bandwidth ceiling under concurrent CPU GEMV + PCIe DMA.
[[nodiscard]] double effective_concurrent_cpu_bw_gbps(double peak_dram_bw_gbps,
                                                      double active_pcie_dma_gbps) noexcept;

/// Derive single-node execution mode and PP hint from a populated HardwareProfile.
[[nodiscard]] RooflineSummary summarize_roofline(const HardwareProfile& profile) noexcept;

/// Plan uneven contiguous PP stages under per-node memory limits and selected policy.
[[nodiscard]] Result<std::vector<PpStageAssignment>> plan_heterogeneous_pp_layers(
    std::uint32_t total_layers,
    std::uint64_t bytes_per_layer,
    const std::vector<PpNodeSpec>& nodes,
    PlacementPolicy policy);

} // namespace udf::core
