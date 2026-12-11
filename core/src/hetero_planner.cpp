#include "udf/core/hetero_planner.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

#include "udf/core/vram_arena.hpp"

namespace udf::core {

namespace {

constexpr std::size_t align_up_sz(std::size_t v, std::size_t align) noexcept {
    return (align == 0) ? v : ((v + align - 1ULL) & ~(align - 1ULL));
}

constexpr std::uint64_t align_up_u64(std::uint64_t v, std::uint64_t align) noexcept {
    if (align == 0) {
        return v;
    }
    const std::uint64_t rem = v % align;
    return (rem == 0) ? v : (v + (align - rem));
}

} // namespace

Result<HeteroModePolicy> parse_hetero_mode_string(const std::string& raw) {
    std::string lower;
    lower.reserve(raw.size());
    for (char ch : raw) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lower == "auto") {
        return HeteroModePolicy::Auto;
    }
    if (lower == "cpu_cold" || lower == "cpu-cold") {
        return HeteroModePolicy::CpuCold;
    }
    if (lower == "pcie_only" || lower == "pcie-only") {
        return HeteroModePolicy::PcieOnly;
    }
    return Status::InvalidArgument("Invalid --hetero-mode '" + raw +
                                   "' (expected auto, cpu_cold, or pcie_only)");
}

const char* hetero_mode_name(HeteroModePolicy mode) noexcept {
    switch (mode) {
    case HeteroModePolicy::Auto: return "auto";
    case HeteroModePolicy::CpuCold: return "cpu_cold";
    case HeteroModePolicy::PcieOnly: return "pcie_only";
    }
    return "auto";
}

ExpertBlobLayout ExpertBlobLayout::compute(std::uint32_t hidden_size,
                                           std::uint32_t moe_inter_size,
                                           std::uint32_t group_size,
                                           QuantZeroMode zero_mode) noexcept {
    ExpertBlobLayout l;
    l.hidden_size = hidden_size;
    l.moe_inter_size = moe_inter_size;
    l.group_size = std::max<std::uint32_t>(1U, group_size);
    l.zero_mode = zero_mode;

    const std::uint32_t g_h = hidden_size / l.group_size;
    const std::uint32_t g_i = moe_inter_size / l.group_size;
    const bool asym = (zero_mode == QuantZeroMode::AsymmetricPerGroup);

    l.gate_w_bytes = static_cast<std::size_t>(moe_inter_size) * (hidden_size / 2U);
    l.up_w_bytes = l.gate_w_bytes;
    l.down_w_bytes = static_cast<std::size_t>(hidden_size) * (moe_inter_size / 2U);

    l.gate_s_bytes = static_cast<std::size_t>(moe_inter_size) * g_h * sizeof(std::uint16_t);
    l.up_s_bytes = l.gate_s_bytes;
    l.down_s_bytes = static_cast<std::size_t>(hidden_size) * g_i * sizeof(std::uint16_t);

    l.gate_qz_bytes = asym ? (static_cast<std::size_t>(moe_inter_size) * g_h) : 0U;
    l.up_qz_bytes = l.gate_qz_bytes;
    l.down_qz_bytes = asym ? (static_cast<std::size_t>(hidden_size) * g_i) : 0U;

    std::size_t cur = 0;
    auto alloc_part = [&](std::size_t bytes) -> std::size_t {
        if (bytes == 0) {
            return cur;
        }
        cur = align_up_sz(cur, 256U);
        const std::size_t off = cur;
        cur += bytes;
        return off;
    };

    l.gate_w_off = alloc_part(l.gate_w_bytes);
    l.up_w_off = alloc_part(l.up_w_bytes);
    l.down_w_off = alloc_part(l.down_w_bytes);
    l.gate_s_off = alloc_part(l.gate_s_bytes);
    l.up_s_off = alloc_part(l.up_s_bytes);
    l.down_s_off = alloc_part(l.down_s_bytes);
    l.gate_qz_off = alloc_part(l.gate_qz_bytes);
    l.up_qz_off = alloc_part(l.up_qz_bytes);
    l.down_qz_off = alloc_part(l.down_qz_bytes);
    l.total_bytes = align_up_sz(cur, 256U);
    return l;
}

Result<HeteroPlan> HeteroPlan::build(const HeteroPlannerInput& input) {
    if (input.kv_block_bytes == 0) {
        return Status::InvalidArgument("HeteroPlannerInput::kv_block_bytes must be > 0");
    }

    HeteroPlan plan;
    plan.effective_policy = input.policy;
    plan.crossover_batch_size = std::max<std::uint32_t>(1U, input.crossover_batch_size);

    // Unified memory (Apple Silicon) or Dense models never run CPU cold-expert offload.
    if (input.memory_arch == MemoryArchitecture::Unified || input.model_arch == ModelArchKind::Dense ||
        input.expert_slot_bytes == 0 || input.total_moe_experts == 0) {
        ArenaBudgetInput abi;
        abi.hardware_safe_limit_bytes = input.effective_vram_budget_bytes;
        abi.user_vram_budget_bytes = input.effective_vram_budget_bytes;
        abi.resident_static_bytes = input.resident_skeleton_bytes;
        abi.required_kv_bytes = input.required_kv_bytes;
        abi.kv_block_bytes = input.kv_block_bytes;
        abi.expert_slot_bytes = 0;
        abi.total_moe_experts = 0;
        auto ab_res = ArenaBudgetPlan::compute(abi);
        if (!ab_res.ok()) {
            return ab_res.status();
        }
        const auto& ab = ab_res.value();
        plan.cpu_cold_expert_offload = false;
        plan.full_gpu_resident = true;
        plan.arena_page_bytes = ab.arena_page_bytes;
        plan.kv_blocks_per_page = ab.kv_blocks_per_page;
        plan.min_kv_pages = ab.min_kv_pages;
        plan.budget_total_pages = ab.budget_total_pages;
        plan.hot_expert_slots = 0;
        plan.trackb_staging_pages = 0;
        plan.arena_pages = ab.prealloc_arena_pages;
        return plan;
    }

    // Discrete SparseMoE: lock P_arena = align_up(S_expert, 256 KiB) -> strict 1 expert = 1 page.
    plan.arena_page_bytes =
        std::max(align_up_u64(input.expert_slot_bytes, kArenaExpertAlignBytes), input.kv_block_bytes);
    plan.kv_blocks_per_page = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1ULL, plan.arena_page_bytes / input.kv_block_bytes));

    const std::uint64_t needed_kv_blocks =
        (input.required_kv_bytes + input.kv_block_bytes - 1ULL) / input.kv_block_bytes;
    plan.min_kv_pages = static_cast<std::uint32_t>(
        (needed_kv_blocks + plan.kv_blocks_per_page - 1ULL) / plan.kv_blocks_per_page);
    if (plan.min_kv_pages == 0) {
        plan.min_kv_pages = 1;
    }

    const std::uint64_t min_kv_bytes =
        static_cast<std::uint64_t>(plan.min_kv_pages) * plan.arena_page_bytes;

    if (input.effective_vram_budget_bytes > 0) {
        if (input.resident_skeleton_bytes > input.effective_vram_budget_bytes ||
            input.resident_skeleton_bytes + min_kv_bytes > input.effective_vram_budget_bytes) {
            std::ostringstream oss;
            oss << "MoE skeleton + KV ("
                << ((input.resident_skeleton_bytes + min_kv_bytes) / (1024ULL * 1024ULL))
                << " MiB) exceeds effective VRAM budget ("
                << (input.effective_vram_budget_bytes / (1024ULL * 1024ULL)) << " MiB)";
            return Status::InvalidArgument(oss.str());
        }
        const std::uint64_t headroom =
            input.effective_vram_budget_bytes - input.resident_skeleton_bytes;
        plan.budget_total_pages = static_cast<std::uint32_t>(headroom / plan.arena_page_bytes);
    } else {
        plan.budget_total_pages = plan.min_kv_pages + input.total_moe_experts;
    }

    if (plan.budget_total_pages >= plan.min_kv_pages + input.total_moe_experts) {
        // Every routed expert fits statically in VRAM alongside KV: keep full-resident CUDA Graph
        // fast path enabled with zero hetero overhead.
        plan.cpu_cold_expert_offload = false;
        plan.full_gpu_resident = true;
        plan.hot_expert_slots = input.total_moe_experts;
        plan.trackb_staging_pages = 0;
        plan.arena_pages = plan.min_kv_pages;
        return plan;
    }

    // VRAM cannot hold all MoE experts -> activate CPU/GPU Dual-Track Hetero Offload!
    plan.cpu_cold_expert_offload = true;
    plan.full_gpu_resident = false;

    const std::uint32_t spare_pages =
        (plan.budget_total_pages > plan.min_kv_pages)
            ? (plan.budget_total_pages - plan.min_kv_pages)
            : 0U;

    const std::uint32_t needed_trackb = (input.policy == HeteroModePolicy::CpuCold) ? 0U : 2U;
    if (spare_pages >= needed_trackb) {
        plan.trackb_staging_pages = needed_trackb;
        plan.hot_expert_slots = std::min(spare_pages - needed_trackb, input.total_moe_experts);
    } else if (input.policy == HeteroModePolicy::Auto) {
        // Ultra-tight budget (< 2 spare pages for DMA double buffer): allow CPU cold track cleanly.
        plan.trackb_staging_pages = 0U;
        plan.hot_expert_slots = spare_pages;
    } else {
        return Status::InvalidArgument(
            "Insufficient VRAM budget headroom for Track B double-buffer staging under pcie_only");
    }

    plan.arena_pages = plan.min_kv_pages + plan.hot_expert_slots;
    return plan;
}

HeteroStepTrack HeteroPlan::select_step_track(std::uint32_t batch_tokens,
                                                bool all_experts_hit_vram) const noexcept {
    if (full_gpu_resident || !cpu_cold_expert_offload || all_experts_hit_vram) {
        return HeteroStepTrack::FullGpuResident;
    }
    if (effective_policy == HeteroModePolicy::PcieOnly) {
        return HeteroStepTrack::TrackB_DoubleBufDma;
    }
    if (effective_policy == HeteroModePolicy::CpuCold) {
        return HeteroStepTrack::TrackA_CpuInPlace;
    }
    return (batch_tokens < crossover_batch_size) ? HeteroStepTrack::TrackA_CpuInPlace
                                                 : HeteroStepTrack::TrackB_DoubleBufDma;
}

} // namespace udf::core
