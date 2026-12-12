#include <array>
#include "udf/core/roofline.hpp"

#include <algorithm>
#include <numeric>

namespace udf::core {

double compute_ridge_point(double peak_ops_per_sec,
                           double effective_bw_bytes_per_sec) noexcept {
    if (peak_ops_per_sec <= 0.0 || effective_bw_bytes_per_sec <= 0.0) {
        return 0.0;
    }
    return peak_ops_per_sec / effective_bw_bytes_per_sec;
}

std::uint64_t compute_group_int4_weight_bytes(std::uint32_t hidden_dim,
                                              std::uint32_t intermediate_dim,
                                              std::uint32_t group_size,
                                              std::uint32_t num_matrices) noexcept {
    if (hidden_dim == 0 || intermediate_dim == 0 || group_size == 0 || num_matrices == 0) {
        return 0;
    }
    const std::uint64_t elems_per_matrix =
        static_cast<std::uint64_t>(hidden_dim) * static_cast<std::uint64_t>(intermediate_dim);
    const std::uint64_t packed_int4_bytes = (elems_per_matrix + 1) / 2;
    const std::uint64_t num_groups = (elems_per_matrix + group_size - 1) / group_size;
    const std::uint64_t scale_bytes = num_groups * sizeof(std::uint16_t); // FP16 scales
    return (packed_int4_bytes + scale_bytes) * static_cast<std::uint64_t>(num_matrices);
}

PcieCrossoverReport build_pcie_crossover_report(
    const PcieTransferBench& pcie_bench,
    const ExpertShapeReport& expert_spec,
    const std::vector<CrossoverBatchPoint>& measured_points) {
    PcieCrossoverReport report;
    report.applicable = true;
    report.h2d_pinned_gbps = pcie_bench.h2d_pinned_gbps;
    report.d2h_pinned_gbps = pcie_bench.d2h_pinned_gbps;
    report.h2d_sync_latency_us = pcie_bench.h2d_sync_latency_us;
    report.expert_spec = expert_spec;
    report.batch_curve = measured_points;

    for (auto& pt : report.batch_curve) {
        if (pt.gpu_with_h2d_ms > 0.0 && pt.cpu_in_place_ms > 0.0 &&
            pt.gpu_with_h2d_ms < pt.cpu_in_place_ms) {
            pt.recommended_placement = "gpu_stream_h2d";
            if (!report.crossover_batch_size.has_value()) {
                report.crossover_batch_size = pt.batch_size;
            }
        } else {
            pt.recommended_placement = "cpu_inplace";
        }
    }
    return report;
}

TierPolicy evaluate_storage_tier_policy(
    MediaType media_type,
    bool rotational,
    bool direct_io_supported,
    const std::vector<RandomReadSample>& random_reads) noexcept {
    if (rotational || !direct_io_supported) {
        return TierPolicy::SequentialSnapshotOnly;
    }
    if (media_type != MediaType::Nvme && media_type != MediaType::SataSsd) {
        return TierPolicy::SequentialSnapshotOnly;
    }
    // Require measured 64 KiB random read P99 latency below 2000 us for active hot KV paging.
    for (const auto& sample : random_reads) {
        if (sample.block_bytes == 65536 && sample.p99_latency_us > 0.0 &&
            sample.p99_latency_us <= 2000.0) {
            return TierPolicy::HotKvAllowed;
        }
    }
    // Fallback check when 64 KiB sample was omitted: accept sub-500us 4 KiB P99 SSD reads.
    for (const auto& sample : random_reads) {
        if (sample.block_bytes == 4096 && sample.p99_latency_us > 0.0 &&
            sample.p99_latency_us <= 500.0) {
            return TierPolicy::HotKvAllowed;
        }
    }
    return TierPolicy::SequentialSnapshotOnly;
}

double effective_concurrent_cpu_bw_gbps(double peak_dram_bw_gbps,
                                        double active_pcie_dma_gbps) noexcept {
    if (peak_dram_bw_gbps <= 0.0) {
        return 0.0;
    }
    const double clamped_dma = std::max(0.0, active_pcie_dma_gbps);
    return std::max(0.0, peak_dram_bw_gbps - clamped_dma);
}

RooflineSummary summarize_roofline(const HardwareProfile& profile) noexcept {
    RooflineSummary summary;
    if (profile.host.memory_architecture == MemoryArchitecture::Unified) {
        summary.recommended_single_node_mode = "unified_gpu_resident";
        summary.cpu_cold_expert_offload_enabled = false;
        summary.default_pp_policy_hint = "capacity";
    } else {
        summary.recommended_single_node_mode = "discrete_hybrid_arena";
        summary.cpu_cold_expert_offload_enabled = !profile.gpu_devices.empty();
        summary.default_pp_policy_hint = "balanced";
    }
    return summary;
}


namespace {
struct NodeEval {
    double ms = 0.0;
    std::uint64_t bytes = 0;
    bool ok = true;
};

NodeEval eval_stage(const PpNodeCost& n, std::uint32_t layers, std::uint64_t bytes_per_layer,
                    bool needs_vocab, bool is_last, const PpLinkCost& link,
                    std::uint32_t total_layers) {
    NodeEval e;
    e.bytes = static_cast<std::uint64_t>(layers) * bytes_per_layer +
              (needs_vocab ? n.vocab_bytes : 0ULL);
    e.ok = e.bytes <= n.usable_memory_bytes;
    e.ms = static_cast<double>(layers) * n.layer_ms;
    if (is_last) e.ms += n.lm_head_ms + static_cast<double>(total_layers) * 0.0;
    (void)link;
    return e;
}
}  // namespace

PpPlanCosts plan_two_node_pp_exhaustive(std::uint32_t total_layers,
                                       std::uint64_t bytes_per_layer,
                                       const PpNodeCost& a,
                                       const PpNodeCost& b,
                                       const PpLinkCost& link,
                                       PlacementPolicy policy,
                                       int forced_split) {
    PpPlanCosts best;
    if (total_layers == 0 || bytes_per_layer == 0) return best;
    double best_score = 0.0;

    const std::array<const PpNodeCost*, 2> orderings[2] = {{&a, &b}, {&b, &a}};
    const int split_lo = forced_split >= 0 ? forced_split : 0;
    const int split_hi = forced_split >= 0 ? forced_split
                                          : static_cast<int>(total_layers);

    for (const auto& order : orderings) {
        for (int s = split_lo; s <= split_hi; ++s) {
            const std::uint32_t l0 = static_cast<std::uint32_t>(s);
            const std::uint32_t l1 = total_layers - l0;
            // Both stages must own at least one layer: an empty head would just
            // be a local model with extra framing.
            if (l0 == 0U || l1 == 0U) continue;

            const bool tied = order[1]->vocab_bytes > 0 || order[0]->vocab_bytes > 0;
            auto e0 = eval_stage(*order[0], l0, bytes_per_layer, tied, false, link, total_layers);
            auto e1 = eval_stage(*order[1], l1, bytes_per_layer, tied, true, link, total_layers);
            if (!e0.ok || !e1.ok) continue;

            const double stage_ms = link.embed_ms + e0.ms + e1.ms;
            const double decode_comm =
                (link.decode_rtt_ms + link.decode_bytes_per_token / link.decode_bw_bytes_per_ms) *
                (1.0 + link.decode_hmac_ratio);
            const double prefill_comm =
                (link.decode_rtt_ms + link.prefill_bytes / link.prefill_bw_bytes_per_ms) *
                (1.0 + link.prefill_hmac_ratio);

            const double decode_total = stage_ms + decode_comm;
            const double prefill_total = stage_ms + prefill_comm;
            // `balanced` prefers plans whose heaviest stage is small once the wire is
            // already accounted for; `capacity` simply minimises total decode time.
            const double score = policy == PlacementPolicy::Balanced
                                     ? decode_total + 0.15 * std::max(e0.ms, e1.ms)
                                     : decode_total;

            if (!best.feasible || score < best_score) {
                best.feasible = true;
                best_score = score;
                best.decode_ms_per_token = decode_total;
                best.prefill_ms_per_chunk = prefill_total;
                best.stage0_bytes = e0.bytes;
                best.stage1_bytes = e1.bytes;
                best.stages.clear();
                best.stages.push_back({order[0]->node_id, 0U, l0});
                best.stages.push_back({order[1]->node_id, l0, l1});
            }
        }
    }
    return best;
}

Result<std::vector<PpStageAssignment>> plan_heterogeneous_pp_layers(
    std::uint32_t total_layers,
    std::uint64_t bytes_per_layer,
    const std::vector<PpNodeSpec>& nodes,
    PlacementPolicy policy) {
    if (total_layers == 0 || bytes_per_layer == 0 || nodes.empty()) {
        return Status::InvalidArgument("total_layers, bytes_per_layer, and nodes must be non-empty");
    }

    std::vector<std::uint32_t> cap_layers(nodes.size(), 0);
    std::uint64_t total_cap = 0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].effective_layer_ms <= 0.0) {
            return Status::InvalidArgument("effective_layer_ms must be > 0");
        }
        const std::uint64_t max_for_node = nodes[i].usable_memory_bytes / bytes_per_layer;
        cap_layers[i] = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(max_for_node, total_layers));
        total_cap += cap_layers[i];
    }

    if (total_cap < total_layers) {
        return Status::InvalidArgument("Insufficient aggregate cluster memory for requested layers");
    }

    std::vector<std::size_t> order(nodes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return nodes[a].effective_layer_ms < nodes[b].effective_layer_ms;
    });

    std::vector<std::uint32_t> assigned(nodes.size(), 0);

    if (policy == PlacementPolicy::Capacity) {
        std::uint32_t remaining = total_layers;
        for (std::size_t idx : order) {
            const std::uint32_t take = std::min(remaining, cap_layers[idx]);
            assigned[idx] = take;
            remaining -= take;
        }
    } else {
        // Balanced minimax latency greedy allocation under per-node memory caps.
        for (std::uint32_t l = 0; l < total_layers; ++l) {
            std::size_t best_idx = order.front();
            double best_projected_ms = 1e30;
            bool found = false;
            for (std::size_t idx : order) {
                if (assigned[idx] >= cap_layers[idx]) {
                    continue;
                }
                const double projected =
                    static_cast<double>(assigned[idx] + 1) * nodes[idx].effective_layer_ms;
                if (!found || projected < best_projected_ms) {
                    best_projected_ms = projected;
                    best_idx = idx;
                    found = true;
                }
            }
            if (!found) {
                return Status::InternalError("Unexpected capacity exhaustion during balanced planning");
            }
            assigned[best_idx] += 1;
        }
    }

    std::vector<PpStageAssignment> stages;
    stages.reserve(nodes.size());
    std::uint32_t cursor = 0;
    for (std::size_t idx : order) {
        if (assigned[idx] == 0) {
            continue;
        }
        stages.push_back(PpStageAssignment{
            nodes[idx].node_id,
            cursor,
            assigned[idx],
        });
        cursor += assigned[idx];
    }
    return stages;
}

} // namespace udf::core
