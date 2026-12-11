#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "udf/core/model_config.hpp"
#include "udf/core/profile_schema.hpp"
#include "udf/core/status.hpp"
#include "udf/core/tensor_layout.hpp"

namespace udf::core {

enum class HeteroModePolicy : std::uint8_t {
    Auto = 0,     // Use crossover_batch_size to switch Track A (CPU in-place) vs Track B (DMA)
    CpuCold = 1,  // Force CPU in-place computation for all cold experts
    PcieOnly = 2, // Force PCIe double-buffered DMA for all cold experts (benchmark baseline)
};

[[nodiscard]] Result<HeteroModePolicy> parse_hetero_mode_string(const std::string& raw);
[[nodiscard]] const char* hetero_mode_name(HeteroModePolicy mode) noexcept;

enum class HeteroStepTrack : std::uint8_t {
    FullGpuResident = 0,
    TrackA_CpuInPlace = 1,
    TrackB_DoubleBufDma = 2,
};

/// Single unified binary layout for 1 Sparse MoE expert shared between Host RAM (CPU W4A8
/// in-place, row-major [N, K/2] with >=64B row stride) and GPU Arena pages (CUDA W4A16).
/// Every sub-tensor offset is 256-byte aligned inside a single contiguous expert blob.
struct ExpertBlobLayout {
    std::uint32_t hidden_size = 0;
    std::uint32_t moe_inter_size = 0;
    std::uint32_t group_size = 128;
    QuantZeroMode zero_mode = QuantZeroMode::Symmetric8;

    std::size_t gate_w_off = 0;
    std::size_t up_w_off = 0;
    std::size_t down_w_off = 0;

    std::size_t gate_s_off = 0;
    std::size_t up_s_off = 0;
    std::size_t down_s_off = 0;

    std::size_t gate_qz_off = 0;
    std::size_t up_qz_off = 0;
    std::size_t down_qz_off = 0;

    std::size_t gate_w_bytes = 0;
    std::size_t up_w_bytes = 0;
    std::size_t down_w_bytes = 0;
    std::size_t gate_s_bytes = 0;
    std::size_t up_s_bytes = 0;
    std::size_t down_s_bytes = 0;
    std::size_t gate_qz_bytes = 0;
    std::size_t up_qz_bytes = 0;
    std::size_t down_qz_bytes = 0;

    std::size_t total_bytes = 0;

    [[nodiscard]] static ExpertBlobLayout compute(std::uint32_t hidden_size,
                                                    std::uint32_t moe_inter_size,
                                                    std::uint32_t group_size,
                                                    QuantZeroMode zero_mode) noexcept;
};

struct HeteroPlannerInput {
    MemoryArchitecture memory_arch = MemoryArchitecture::Discrete;
    ModelArchKind model_arch = ModelArchKind::Dense;
    HeteroModePolicy policy = HeteroModePolicy::Auto;

    std::uint64_t effective_vram_budget_bytes = 0;
    std::uint64_t resident_skeleton_bytes = 0; // Attention, Router, SharedExpert, Embed/Head, Scratch, Meta
    std::uint64_t required_kv_bytes = 0;
    std::uint64_t kv_block_bytes = 0;
    std::uint64_t expert_slot_bytes = 0;
    std::uint32_t total_moe_experts = 0;
    std::uint32_t crossover_batch_size = 4;
};

struct HeteroPlan {
    bool cpu_cold_expert_offload = false;
    bool full_gpu_resident = true;
    HeteroModePolicy effective_policy = HeteroModePolicy::Auto;
    std::uint32_t crossover_batch_size = 4;

    std::uint64_t arena_page_bytes = 2ULL * 1024ULL * 1024ULL;
    std::uint32_t kv_blocks_per_page = 0;
    std::uint32_t min_kv_pages = 0;
    std::uint32_t budget_total_pages = 0;
    std::uint32_t hot_expert_slots = 0;
    std::uint32_t trackb_staging_pages = 0;
    std::uint32_t arena_pages = 0;

    [[nodiscard]] std::uint64_t arena_bytes() const noexcept {
        return static_cast<std::uint64_t>(arena_pages) * arena_page_bytes;
    }

    [[nodiscard]] std::uint64_t trackb_staging_bytes() const noexcept {
        return static_cast<std::uint64_t>(trackb_staging_pages) * arena_page_bytes;
    }

    [[nodiscard]] static Result<HeteroPlan> build(const HeteroPlannerInput& input);

    [[nodiscard]] HeteroStepTrack select_step_track(std::uint32_t batch_tokens,
                                                    bool all_experts_hit_vram) const noexcept;
};

} // namespace udf::core
