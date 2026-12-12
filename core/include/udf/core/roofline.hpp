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

/// Measured link costs for a 2-node pipeline. Decode frames are small (7-16 KiB) and
/// latency bound; prefill chunks are 1-4 MiB and bandwidth bound. Keeping the two
/// separate is what stops a planner from over-penalising per-token traffic.
struct PpLinkCost {
    double decode_rtt_ms = 6.0;              // 5A p50 for 8-16 KiB frames
    double decode_bytes_per_token = 16384.0;
    double decode_bw_bytes_per_ms = 1400.0;  // 8 KiB / 5.5 ms ~= 1.4 MB/s
    double prefill_bytes = 1048576.0;
    double prefill_bw_bytes_per_ms = 18000.0;  // 18 MB/s saturated
    double decode_hmac_ratio = 0.05;           // HMAC share of small-frame RTT
    double prefill_hmac_ratio = 0.13;          // HMAC share of large-frame RTT
    double embed_ms = 0.0;
};

struct PpNodeCost {
    std::string node_id;
    std::uint64_t usable_memory_bytes = 0;
    double layer_ms = 1.0;
    double lm_head_ms = 1.0;      // asymmetric: 3090 ~1.2 ms vs M3 ~16 ms
    std::uint64_t vocab_bytes = 0;  // shared table footprint when tied
};

struct PpPlanCosts {
    std::vector<PpStageAssignment> stages;  // execution order, contiguous layers
    double decode_ms_per_token = 0.0;
    double prefill_ms_per_chunk = 0.0;
    std::uint64_t stage0_bytes = 0;
    std::uint64_t stage1_bytes = 0;
    bool feasible = false;
};

/// Exhaustive 2-node oracle: tries both node orders and every layer cut, costs each
/// with the split decode/prefill model, and keeps the cheapest feasible plan.
/// `forced_split` >= 0 pins the cut for acceptance runs (-1 = search).
[[nodiscard]] PpPlanCosts plan_two_node_pp_exhaustive(std::uint32_t total_layers,
                                                      std::uint64_t bytes_per_layer,
                                                      const PpNodeCost& a,
                                                      const PpNodeCost& b,
                                                      const PpLinkCost& link,
                                                      PlacementPolicy policy,
                                                      int forced_split = -1);

/// Plan uneven contiguous PP stages under per-node memory limits and selected policy.
[[nodiscard]] Result<std::vector<PpStageAssignment>> plan_heterogeneous_pp_layers(
    std::uint32_t total_layers,
    std::uint64_t bytes_per_layer,
    const std::vector<PpNodeSpec>& nodes,
    PlacementPolicy policy);

} // namespace udf::core
