#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "udf/backends/execution_context.hpp"
#include "udf/backends/kv_disk_adapter.hpp"
#include "udf/core/kv_tier_manager.hpp"

namespace udf::backends {

/// Shared pre-allocated Tier-0 <-> Tier-1 <-> Tier-2 runtime state used by CPU/Metal/CUDA sessions.
/// All buffers/vectors are sized once in initialize(); step() performs zero heap allocations.
struct TieredKvRuntime {
    static constexpr std::size_t align_up(std::size_t v, std::size_t a) noexcept {
        return (a == 0U) ? v : ((v + a - 1ULL) & ~(a - 1ULL));
    }

    bool active = false;
    bool hiradix = false;
    core::KvTierConfig cfg{};
    PalKvDiskAdapter disk_adapter;
    core::KvTierManager mgr;

    TieredKvRuntime() = default;
    ~TieredKvRuntime() {
        // Stop and join disk worker threads while `mgr` and its staging buffers
        // are still alive; otherwise completed async reads could write into freed
        // memory after manager destruction.
        disk_adapter.close_and_cleanup();
    }
    TieredKvRuntime(const TieredKvRuntime&) = delete;
    TieredKvRuntime& operator=(const TieredKvRuntime&) = delete;

    std::uint32_t tier0_pool_slots = 0;   // Active seq physical KV block slots (excluding stage)
    std::uint32_t stage_slots_total = 0;  // 2 * stage_cap physical staging slots for Mode A/B
    std::uint32_t total_phys_slots = 0;   // tier0_pool_slots + stage_slots_total
    std::uint32_t stage_cap_per_bank = 0; // <= sparse_topk (or max_blocks_per_seq in Mode A)

    std::vector<std::int32_t> logical_to_phys;   // [max_seqs * max_blocks_per_seq] -> -1 or [0..tier0_pool_slots-1]
    std::vector<std::int32_t> free_phys_stack;   // [tier0_pool_slots]
    std::uint32_t free_phys_top = 0;
    std::vector<std::uint32_t> sequence_block_highwater;

    // Staging physical slot IDs appended after tier0_pool_slots: [2][stage_cap_per_bank].
    std::vector<std::int32_t> stage_phys_slots;

    // Per-step scratch buffers (zero malloc in step()).
    std::uint64_t step_id = 0;
    std::uint64_t prof_q_sync_ns = 0;
    std::uint64_t prof_h2d_ns = 0;
    std::vector<std::int32_t> append_block_table;  // [max_seqs * max_blocks_per_seq]
    std::vector<std::int32_t> compact_block_table; // [max_seqs * (sink + stage + recent)]
    std::vector<std::int32_t> compact_seq_lens;    // [max_seqs]
    std::uint32_t compact_max_blocks = 0;

    std::vector<std::uint32_t> restore_lbs_tmp;
    std::vector<std::uint32_t> selected_lbs_tmp;
    std::vector<std::uint32_t> dirty_stage_slots_tmp;
    std::vector<float> mode_b_lb_scores_tmp;
    std::vector<std::uint8_t> offload_kv_raw_buf;  // [num_layers * (k_block_bytes + v_block_bytes)]
    std::vector<void*> k_ptrs_tmp;
    std::vector<void*> v_ptrs_tmp;
    std::vector<std::uint8_t> stage_kv_raw_buf;    // [stage_slots_total * (k_block_bytes + v_block_bytes)]
    std::vector<void*> stage_k_ptrs_tmp;
    std::vector<void*> stage_v_ptrs_tmp;
    std::vector<float> q_f32_tmp;

    core::Status initialize(const KvTierOptions& opts,
                            std::uint32_t num_layers,
                            std::uint32_t num_kv_heads,
                            std::uint32_t num_q_heads,
                            std::uint32_t head_dim,
                            std::uint32_t block_size,
                            std::uint32_t max_seqs,
                            std::uint32_t max_blocks_per_seq,
                            std::size_t elem_bytes,
                            std::uint32_t computed_tier0_pool_slots,
                            core::KvCacheQuant kv_quant = core::KvCacheQuant::Fp16,
                            bool hiradix_mode = false) {
        reset();
        hiradix = hiradix_mode;
        const bool explicit_tiering =
            !opts.kv_cache_dir.empty() || opts.ram_kv_budget_bytes > 0 ||
            opts.kv_sparse_offload != core::KvSparseOffloadMode::Off ||
            opts.tier0_kv_blocks_cap > 0 || opts.disk_policy_override >= 0;

        active = explicit_tiering || (computed_tier0_pool_slots < max_seqs * max_blocks_per_seq);
        if (!active) {
            return core::Status::Ok();
        }

        if (auto st = disk_adapter.open_for_directory(
                opts.kv_cache_dir, opts.require_direct_io, opts.disk_policy_override, 32U);
            !st.ok()) {
            return st;
        }

        const std::uint32_t recent_blocks = opts.speculative_enabled
            ? std::max(2U, opts.recent_window_blocks) : opts.recent_window_blocks;
        const std::uint32_t min_pinned = opts.sink_blocks + recent_blocks + 1U;
        tier0_pool_slots = std::max(min_pinned, computed_tier0_pool_slots);
        if (hiradix) {
            stage_cap_per_bank = 0;
            stage_slots_total = 0;
        } else {
            stage_cap_per_bank = std::max<std::uint32_t>(
                1U, (opts.kv_sparse_offload == core::KvSparseOffloadMode::Int8)
                        ? std::min(opts.kv_sparse_topk, max_blocks_per_seq)
                        : std::min<std::uint32_t>(max_blocks_per_seq, 256U));
            stage_slots_total = 2U * stage_cap_per_bank;
        }
        total_phys_slots = tier0_pool_slots + stage_slots_total;

        cfg = core::KvTierConfig{};
        cfg.num_layers = num_layers;
        cfg.num_kv_heads = num_kv_heads;
        cfg.head_dim = head_dim;
        cfg.block_size = block_size;
        cfg.max_seqs = max_seqs;
        cfg.max_blocks_per_seq = max_blocks_per_seq;
        cfg.elem_bytes = elem_bytes;
        cfg.kv_quant = kv_quant;
        cfg.global_ids = hiradix;
        cfg.tier0_capacity_blocks = tier0_pool_slots;
        cfg.tier0_stage_slots_per_layer = stage_slots_total;
        cfg.ram_kv_budget_bytes = opts.ram_kv_budget_bytes;
        cfg.sparse_mode = opts.kv_sparse_offload;
        cfg.sparse_topk_blocks = opts.kv_sparse_topk;
        cfg.sink_blocks = opts.sink_blocks;
        cfg.recent_window_blocks = recent_blocks;
        cfg.disk_tier_policy = disk_adapter.disk_tier_policy();

        if (auto st = mgr.initialize(cfg, &disk_adapter); !st.ok()) {
            return st;
        }

        const std::size_t total_logical =
            static_cast<std::size_t>(max_seqs) * max_blocks_per_seq;
        logical_to_phys.assign(total_logical, -1);
        sequence_block_highwater.assign(max_seqs, 0U);
        append_block_table.assign(total_logical, -1);

        free_phys_stack.resize(tier0_pool_slots);
        for (std::uint32_t i = 0; i < tier0_pool_slots; ++i) {
            free_phys_stack[i] = static_cast<std::int32_t>(tier0_pool_slots - 1U - i);
        }
        free_phys_top = tier0_pool_slots;

        stage_phys_slots.resize(stage_slots_total);
        for (std::uint32_t i = 0; i < stage_slots_total; ++i) {
            stage_phys_slots[i] = static_cast<std::int32_t>(tier0_pool_slots + i);
        }

        compact_max_blocks = std::max(
            max_blocks_per_seq,
            opts.sink_blocks + stage_cap_per_bank + opts.recent_window_blocks + 4U);
        compact_block_table.assign(static_cast<std::size_t>(max_seqs) * compact_max_blocks, 0);
        compact_seq_lens.assign(max_seqs, 0);

        restore_lbs_tmp.reserve(stage_slots_total);
        selected_lbs_tmp.resize(stage_slots_total, 0U);
        dirty_stage_slots_tmp.resize(stage_slots_total, 0U);
        mode_b_lb_scores_tmp.assign(max_blocks_per_seq, 0.0f);

        const std::size_t k_b = mgr.raw_k_block_bytes();
        const std::size_t v_b = mgr.raw_v_block_bytes();
        const std::size_t pair_b = k_b + v_b;
        offload_kv_raw_buf.assign(static_cast<std::size_t>(num_layers) * pair_b, 0U);
        k_ptrs_tmp.resize(num_layers);
        v_ptrs_tmp.resize(num_layers);
        for (std::uint32_t l = 0; l < num_layers; ++l) {
            k_ptrs_tmp[l] = offload_kv_raw_buf.data() + l * pair_b;
            v_ptrs_tmp[l] = offload_kv_raw_buf.data() + l * pair_b + k_b;
        }

        stage_kv_raw_buf.assign(static_cast<std::size_t>(stage_slots_total) * pair_b, 0U);
        stage_k_ptrs_tmp.resize(stage_slots_total);
        stage_v_ptrs_tmp.resize(stage_slots_total);
        for (std::uint32_t s = 0; s < stage_slots_total; ++s) {
            stage_k_ptrs_tmp[s] = stage_kv_raw_buf.data() + s * pair_b;
            stage_v_ptrs_tmp[s] = stage_kv_raw_buf.data() + s * pair_b + k_b;
        }

        q_f32_tmp.assign(static_cast<std::size_t>(8U) * num_q_heads * head_dim, 0.0f);
        step_id = 0;
        prof_q_sync_ns = 0;
        prof_h2d_ns = 0;
        return core::Status::Ok();
    }

    void reset() noexcept {
        active = false;
        hiradix = false;
        mgr.reset();
        disk_adapter.close_and_cleanup();
        logical_to_phys.clear();
        sequence_block_highwater.clear();
        free_phys_stack.clear();
        free_phys_top = 0;
        stage_phys_slots.clear();
        append_block_table.clear();
        compact_block_table.clear();
        compact_seq_lens.clear();
        offload_kv_raw_buf.clear();
        k_ptrs_tmp.clear();
        v_ptrs_tmp.clear();
        stage_kv_raw_buf.clear();
        stage_k_ptrs_tmp.clear();
        stage_v_ptrs_tmp.clear();
        q_f32_tmp.clear();
        step_id = 0;
    }

    void reset_all_sequences() noexcept {
        if (!active) {
            return;
        }
        std::fill(sequence_block_highwater.begin(), sequence_block_highwater.end(), 0U);
        std::fill(logical_to_phys.begin(), logical_to_phys.end(), -1);
        std::fill(append_block_table.begin(), append_block_table.end(), -1);
        for (std::uint32_t i = 0; i < tier0_pool_slots; ++i) {
            free_phys_stack[i] = static_cast<std::int32_t>(tier0_pool_slots - 1U - i);
        }
        free_phys_top = tier0_pool_slots;
        mgr.reset();
    }

    template <typename FreePhysFn>
    void free_sequence(std::uint32_t seq_slot, FreePhysFn&& on_free_phys) noexcept {
        if (!active || seq_slot >= cfg.max_seqs) {
            return;
        }
        const std::size_t row = static_cast<std::size_t>(seq_slot) * cfg.max_blocks_per_seq;
        for (std::uint32_t lb = 0; lb < cfg.max_blocks_per_seq; ++lb) {
            const std::int32_t phys = logical_to_phys[row + lb];
            if (phys >= 0) {
                on_free_phys(phys);
                free_phys_stack[free_phys_top++] = phys;
                logical_to_phys[row + lb] = -1;
            }
            append_block_table[row + lb] = -1;
        }
        sequence_block_highwater[seq_slot] = 0;
        mgr.free_sequence(seq_slot);
    }

    void register_tier0_block(std::uint32_t slot, std::uint32_t block,
                             std::int32_t physical, std::uint64_t step) noexcept {
        if (slot < sequence_block_highwater.size())
            sequence_block_highwater[slot] = std::max(sequence_block_highwater[slot], block + 1U);
        mgr.register_tier0_block(slot, block, physical, step);
    }

    // Drop speculative suffix ownership without offloading rejected KV to disk.
    template <typename FreePhysFn>
    void rollback_sequence(std::uint32_t seq_slot, std::uint32_t total_tokens,
                           FreePhysFn&& on_free_phys) noexcept {
        if (!active || seq_slot >= cfg.max_seqs) return;
        const std::uint32_t keep = (total_tokens + cfg.block_size - 1U) / cfg.block_size;
        const std::size_t row = static_cast<std::size_t>(seq_slot) * cfg.max_blocks_per_seq;
        const std::uint32_t end = std::min(sequence_block_highwater[seq_slot], cfg.max_blocks_per_seq);
        for (std::uint32_t lb = keep; lb < end; ++lb) {
            const std::int32_t phys = logical_to_phys[row + lb];
            if (phys >= 0) {
                on_free_phys(phys);
                free_phys_stack[free_phys_top++] = phys;
                logical_to_phys[row + lb] = -1;
            }
            append_block_table[row + lb] = -1;
        }
        sequence_block_highwater[seq_slot] = std::min(keep, end);
        compact_seq_lens[seq_slot] = 0;
        // The compact table is rebuilt before use; invalidate its length without
        // scanning context-sized storage on every speculative rollback.
        mgr.rollback_seq_to(seq_slot, total_tokens);
    }

    std::uint32_t build_mode_b_compact_table_from_slots(std::uint32_t seq_slot,
                                                        std::uint32_t true_seq_len,
                                                        std::uint32_t block_size,
                                                        const std::uint32_t* selected_stage_slots,
                                                        std::uint32_t topk_cnt) noexcept {
        const std::uint32_t total_blks = (true_seq_len + block_size - 1U) / block_size;
        const std::size_t row_l = static_cast<std::size_t>(seq_slot) * cfg.max_blocks_per_seq;
        const std::size_t row_c = static_cast<std::size_t>(seq_slot) * compact_max_blocks;
        std::uint32_t out_n = 0;
        if (total_blks == 0U) {
            compact_seq_lens[seq_slot] = 0;
            return 0;
        }
        const std::uint32_t last_lb = total_blks - 1U;
        for (std::uint32_t lb = 0; lb < last_lb; ++lb) {
            const std::int32_t p = logical_to_phys[row_l + lb];
            if (p >= 0) {
                compact_block_table[row_c + out_n++] = p;
            }
        }
        for (std::uint32_t k = 0; k < topk_cnt; ++k) {
            compact_block_table[row_c + out_n++] =
                stage_phys_slots[selected_stage_slots[k]];
        }
        const std::int32_t p_tail = logical_to_phys[row_l + last_lb];
        if (p_tail >= 0) {
            compact_block_table[row_c + out_n++] = p_tail;
        }
        const std::uint32_t tail_valid = ((true_seq_len - 1U) % block_size) + 1U;
        compact_seq_lens[seq_slot] =
            static_cast<std::int32_t>((out_n > 0U) ? ((out_n - 1U) * block_size + tail_valid) : 0U);
        return out_n;
    }

    std::uint32_t build_mode_b_compact_table(std::uint32_t seq_slot,
                                             std::uint32_t true_seq_len,
                                             std::uint32_t block_size,
                                             std::size_t bank_base,
                                             std::uint32_t topk_cnt) noexcept {
        const std::uint32_t total_blks = (true_seq_len + block_size - 1U) / block_size;
        const std::size_t row_l = static_cast<std::size_t>(seq_slot) * cfg.max_blocks_per_seq;
        const std::size_t row_c = static_cast<std::size_t>(seq_slot) * compact_max_blocks;
        std::uint32_t out_n = 0;
        if (total_blks == 0U) {
            compact_seq_lens[seq_slot] = 0;
            return 0;
        }
        const std::uint32_t last_lb = total_blks - 1U;
        for (std::uint32_t lb = 0; lb < last_lb; ++lb) {
            const std::int32_t p = logical_to_phys[row_l + lb];
            if (p >= 0) {
                compact_block_table[row_c + out_n++] = p;
            }
        }
        for (std::uint32_t k = 0; k < topk_cnt; ++k) {
            compact_block_table[row_c + out_n++] = stage_phys_slots[bank_base + k];
        }
        const std::int32_t p_tail = logical_to_phys[row_l + last_lb];
        if (p_tail >= 0) {
            compact_block_table[row_c + out_n++] = p_tail;
        }
        const std::uint32_t tail_valid = ((true_seq_len - 1U) % block_size) + 1U;
        compact_seq_lens[seq_slot] =
            static_cast<std::int32_t>((out_n > 0U) ? ((out_n - 1U) * block_size + tail_valid) : 0U);
        return out_n;
    }

    [[nodiscard]] bool has_offloaded_blocks() const noexcept {
        if (!active) {
            return false;
        }
        const auto s = mgr.telemetry();
        return (s.tier1_ram_blocks + s.tier2_disk_blocks) > 0;
    }

    void fill_telemetry(ArenaTelemetry& t) const noexcept {
        if (!active) {
            return;
        }
        const auto s = mgr.telemetry();
        t.kv_tier_swaps_out = s.swaps_out;
        t.kv_tier_swaps_in = s.swaps_in;
        t.kv_prefetch_hit_rate_pct = s.prefetch_hit_rate_pct();
        t.kv_disk_read_bytes = s.disk_read_bytes;
        t.kv_disk_write_bytes = s.disk_write_bytes;
        t.kv_disk_policy = disk_adapter.disk_tier_policy();
        t.kv_tiering_active = true;
        t.kv_sparse_active = s.sparse_active;
        t.kv_vram_stage_hits = s.vram_stage_hits;
        t.kv_ram_warm_hits = s.ram_warm_hits;
        t.kv_mode_b_resolve_calls = s.mode_b_resolve_calls;
        t.kv_prof_q_sync_ms = static_cast<double>(prof_q_sync_ns) / 1e6;
        t.kv_prof_score_ms = static_cast<double>(s.prof_score_ns) / 1e6;
        t.kv_prof_disk_io_ms = static_cast<double>(s.prof_disk_io_ns) / 1e6;
        t.kv_prof_dequant_ms = static_cast<double>(s.prof_dequant_ns) / 1e6;
        t.kv_prof_h2d_ms = static_cast<double>(prof_h2d_ns) / 1e6;
        t.kv_tier0_blocks = s.tier0_resident_blocks;
        t.kv_tier1_blocks = s.tier1_ram_blocks;
        t.kv_tier2_blocks = s.tier2_disk_blocks;
        t.kv_tier0_capacity_blocks = mgr.tier0_capacity_blocks();
        t.kv_tier1_capacity_blocks = mgr.ram_capacity_slots();
        t.kv_tier2_capacity_blocks = mgr.disk_capacity_slots();
        t.kv_hiradix_ram_hits = s.hiradix_ram_promotions;
        t.kv_hiradix_disk_hits = s.hiradix_disk_promotions;
        t.kv_hiradix_ram_demotions = s.hiradix_ram_demotions;
        t.kv_hiradix_disk_demotions = s.hiradix_disk_demotions;
        t.kv_hiradix_active = hiradix;
    }

};

} // namespace udf::backends
