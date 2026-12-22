#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "udf/core/paged_kv_layout.hpp"
#include "udf/core/profile_schema.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

enum class KvSparseOffloadMode : std::uint8_t {
    Off = 0,
    Int8 = 1,
};

[[nodiscard]] Result<KvSparseOffloadMode> parse_kv_sparse_offload_string(const std::string& raw);
[[nodiscard]] const char* kv_sparse_offload_name(KvSparseOffloadMode mode) noexcept;

enum class KvResidencyTier : std::uint8_t {
    Unallocated = 0,
    Tier0_Vram = 1,
    Tier1_Ram = 2,
    Tier2_Disk = 3,
};

enum class KvDiskOp : std::uint8_t {
    Read = 0,
    Write = 1,
};

struct KvDiskIoReq {
    std::uint64_t request_id = 0;
    KvDiskOp op = KvDiskOp::Read;
    std::uint64_t file_offset = 0;
    std::size_t length = 0;
    void* aligned_buffer = nullptr;
};

struct KvDiskBatchHandle {
    std::uint64_t batch_id = 0;
    std::uint32_t expected_count = 0;

    [[nodiscard]] bool valid() const noexcept { return batch_id != 0; }
};

/// Pure C++20 disk I/O bridge implemented by pal::IAsyncBlockStore adapter.
class IKvDiskStore {
public:
    virtual ~IKvDiskStore() = default;

    [[nodiscard]] virtual Result<KvDiskBatchHandle> submit_batch(const KvDiskIoReq* reqs,
                                                                 std::size_t count) = 0;
    [[nodiscard]] virtual Status wait_batch(KvDiskBatchHandle handle,
                                            std::uint32_t timeout_ms = 30000) = 0;
};

struct KvTierConfig {
    std::uint32_t num_layers = 0;
    std::uint32_t num_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t block_size = kKvBlockTokens;
    std::uint32_t max_seqs = 1;
    std::uint32_t max_blocks_per_seq = 0;
    std::size_t elem_bytes = sizeof(std::uint16_t); // 2 (FP16) or 4 (FP32)
    /// Paged KV storage precision. Q8_0 swaps raw aligned Q8 blocks losslessly.
    KvCacheQuant kv_quant = KvCacheQuant::Fp16;
    /// HiRadix global block-ID mode: uid == physical KV block ID (shared prefixes).
    bool global_ids = false;

    std::uint32_t tier0_capacity_blocks = 0; // Total logical KV blocks keepable in Tier-0 VRAM
    std::uint32_t tier0_stage_slots_per_layer = 0; // Persistent per-layer Mode B staging slots
    std::uint64_t ram_kv_budget_bytes = 0;   // 0 = auto/unconstrained, >0 caps Tier-1 Host RAM KV
    KvSparseOffloadMode sparse_mode = KvSparseOffloadMode::Off;
    std::uint32_t sparse_topk_blocks = 64;
    std::uint32_t sink_blocks = 2;
    std::uint32_t recent_window_blocks = 8;

    TierPolicy disk_tier_policy = TierPolicy::HotKvAllowed;
};

struct KvTierTelemetry {
    std::uint64_t swaps_out = 0;
    std::uint64_t swaps_in = 0;
    std::uint64_t ram_evictions_to_disk = 0;
    std::uint64_t prefetch_hits = 0;
    std::uint64_t prefetch_misses = 0;
    std::uint64_t disk_read_bytes = 0;
    std::uint64_t disk_write_bytes = 0;
    std::uint32_t tier0_resident_blocks = 0;
    std::uint32_t tier1_ram_blocks = 0;
    std::uint32_t tier2_disk_blocks = 0;
    std::uint32_t peak_tier0_blocks = 0;
    std::uint64_t page_metadata_bytes = 0;
    bool sparse_active = false;

    std::uint64_t vram_stage_hits = 0;
    std::uint64_t ram_warm_hits = 0;
    std::uint64_t mode_b_resolve_calls = 0;
    std::uint64_t hiradix_ram_promotions = 0;
    std::uint64_t hiradix_disk_promotions = 0;
    std::uint64_t hiradix_ram_demotions = 0;
    std::uint64_t hiradix_disk_demotions = 0;
    std::uint64_t prof_score_ns = 0;
    std::uint64_t prof_disk_io_ns = 0;
    std::uint64_t prof_dequant_ns = 0;

    [[nodiscard]] double prefetch_hit_rate_pct() const noexcept {
        const std::uint64_t total = prefetch_hits + prefetch_misses;
        return (total > 0) ? (100.0 * static_cast<double>(prefetch_hits) / total) : 0.0;
    }
};

enum class SnapshotAction : std::uint8_t {
    RestoreSnapshot = 0,
    RecomputePrefill = 1,
};

struct SnapshotCostInput {
    std::uint32_t prefix_tokens = 0;
    std::uint64_t prefix_kv_bytes = 0;
    double disk_seq_read_mbps = 0.0;
    double h2d_pinned_gbps = 0.0;
    double open_seek_latency_ms = 8.0;
    double measured_prefill_tps = 0.0;
    TierPolicy tier_policy = TierPolicy::HotKvAllowed;
};

struct SnapshotCostDecision {
    SnapshotAction action = SnapshotAction::RecomputePrefill;
    double t_restore_ms = 0.0;
    double t_recompute_ms = 0.0;
    bool meets_min_archive_size = false;
};

[[nodiscard]] const char* snapshot_action_name(SnapshotAction action) noexcept;

/// Evaluates `T_restore < 0.8 * T_recompute` for rotational HDD sequential prefix snapshots
/// (>= 4 MiB contiguous archives). Never performs I/O.
[[nodiscard]] SnapshotCostDecision evaluate_snapshot_restore_cost(
    const SnapshotCostInput& input) noexcept;

/// Pure C++20 3-Tier KV Cache Manager (Tier-0 VRAM Arena <-> Tier-1 Host RAM <-> Tier-2 Disk).
/// Supports Mode A (lossless prefix swap + layer-ahead prefetch) and Mode B (INT8 cold blocks +
/// k_min/k_max bounding-box PageMetadata + cross-layer speculative Top-K prefetch).
/// Performs ZERO dynamic heap allocations after initialize().
class KvTierManager {
public:
    static constexpr std::size_t kDiskAlignBytes = 4096;
    static constexpr std::uint64_t kMinSnapshotBytes = 4ULL * 1024ULL * 1024ULL;

    KvTierManager() = default;

    Status initialize(const KvTierConfig& cfg, IKvDiskStore* disk_store = nullptr);
    void reset() noexcept;

    [[nodiscard]] bool initialized() const noexcept { return initialized_; }
    [[nodiscard]] const KvTierConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] KvTierTelemetry telemetry() const noexcept { return stats_; }

    [[nodiscard]] std::size_t raw_k_block_bytes() const noexcept { return kv_k_block_bytes_; }
    [[nodiscard]] std::size_t raw_v_block_bytes() const noexcept { return kv_v_block_bytes_; }
    [[nodiscard]] std::size_t raw_k_or_v_block_bytes() const noexcept { return kv_half_block_bytes_; }
    [[nodiscard]] std::size_t raw_kv_block_bytes() const noexcept { return kv_pair_block_bytes_; }
    [[nodiscard]] std::size_t disk_slot_bytes() const noexcept { return disk_slot_bytes_; }
    [[nodiscard]] std::uint32_t tier0_capacity_blocks() const noexcept {
        return cfg_.tier0_capacity_blocks;
    }
    [[nodiscard]] std::uint32_t ram_capacity_slots() const noexcept { return ram_capacity_slots_; }
    [[nodiscard]] std::uint32_t disk_capacity_slots() const noexcept { return total_uids_; }
    [[nodiscard]] std::size_t meta_bytes_per_layer_block() const noexcept {
        return meta_bytes_per_blk_;
    }

    /// Quantizes raw FP16/FP32 [block_size * kv_dim] K and V into `dst_4k_aligned` (INT8 + FP16
    /// scales), and extracts outward-rounded uint8 k_min/k_max bounding box into resident
    /// PageMetadata for `(seq_slot, lb, layer)`.
    void compress_block_int8_and_update_meta(std::uint32_t seq_slot,
                                             std::uint32_t lb,
                                             std::uint32_t layer,
                                             const void* raw_k,
                                             const void* raw_v,
                                             std::uint8_t* dst_4k_aligned) noexcept;

    /// Dequantizes an INT8 disk/RAM payload from `src_4k_aligned` back into raw FP16/FP32 K and V.
    void decompress_block_int8(const std::uint8_t* src_4k_aligned,
                               void* out_raw_k,
                               void* out_raw_v) const noexcept;

    /// Computes exact upper-bound attention score S_upper(b) across all GQA query heads mapped to
    /// KV heads for a single cold candidate block `(seq_slot, lb, layer)`.
    [[nodiscard]] float score_block_upper_bound(std::uint32_t seq_slot,
                                                std::uint32_t lb,
                                                std::uint32_t layer,
                                                const float* q_heads_f32,
                                                std::uint32_t num_q_heads) const noexcept;

    /// Queries current residency tier of `(seq_slot, lb)`.
    [[nodiscard]] KvResidencyTier block_tier(std::uint32_t seq_slot,
                                             std::uint32_t lb) const noexcept;

    /// Returns true if `(seq_slot, lb)` is pinned in Tier-0 VRAM by Sink or Recent Window.
    [[nodiscard]] bool is_block_pinned_in_tier0(std::uint32_t seq_slot,
                                                std::uint32_t lb,
                                                std::uint32_t active_seq_blocks) const noexcept;

    /// Updates sequence residency bookkeeping when a block `(seq_slot, lb)` becomes Tier-0
    /// resident with Tier-0 physical slot `phys_slot` (e.g., logical block index in Tier-0 pool).
    void register_tier0_block(std::uint32_t seq_slot,
                              std::uint32_t lb,
                              std::int32_t phys_slot,
                              std::uint64_t step_id) noexcept;

    /// Selects the oldest unpinned middle block of `seq_slot` eligible for eviction from Tier-0
    /// VRAM (respects Sink + Recent Window). Returns -1 if none eligible.
    [[nodiscard]] std::int32_t select_eviction_victim_block(
        std::uint32_t seq_slot, std::uint32_t active_seq_blocks) const noexcept;

    /// Mode A / Mode B: Evicts one block `(seq_slot, lb)` out of Tier-0 using caller-provided
    /// per-layer K/V pointers (`layer_raw_k[l]`, `layer_raw_v[l]`).
    /// Under Mode A, stores lossless payload to Tier-1 RAM (spilling oldest Tier-1 to Tier-2
    /// Disk if over `ram_kv_budget_bytes`).
    /// Under Mode B, quantizes to INT8 + updates PageMetadata and stores to Tier-1 RAM or Disk.
    /// Rejects Disk spill immediately if `disk_tier_policy == SequentialSnapshotOnly`.
    Status offload_block_from_tier0(std::uint32_t seq_slot,
                                    std::uint32_t lb,
                                    const void* const* layer_raw_k,
                                    const void* const* layer_raw_v,
                                    std::uint64_t step_id);

    /// Explicit Mode A: submits async disk batch reads for layer `layer` across `lbs` into
    /// pre-allocated 4 KiB-aligned staging bank `stage_bank_idx` (0 or 1).
    Status submit_layer_restore_prefetch(std::uint32_t seq_slot,
                                         std::uint32_t layer,
                                         const std::uint32_t* lbs,
                                         std::size_t count,
                                         std::uint32_t stage_bank_idx);

    /// Waits for Mode A prefetched layer batch `layer` and writes restored lossless K/V into
    /// caller buffers `layer_dst_k[i]`, `layer_dst_v[i]` (one per block `lbs[i]`).
    Status wait_and_materialize_layer_restore(std::uint32_t seq_slot,
                                              std::uint32_t layer,
                                              const std::uint32_t* lbs,
                                              std::size_t count,
                                              void* const* dst_k_per_blk,
                                              void* const* dst_v_per_blk,
                                              std::uint32_t stage_bank_idx);

    /// Frees all Tier-0/Tier-1/Tier-2 state tracked for `seq_slot` (zero leak).
    void free_sequence(std::uint32_t seq_slot) noexcept;

    /// Discards speculative suffix blocks without writing them to disk. The partial retained
    /// block stays resident and is overwritten by the next append. Work is proportional to
    /// discarded blocks (at most one for a <=7-token speculative transaction), not context length.
    void rollback_seq_to(std::uint32_t seq_slot, std::uint32_t total_tokens) noexcept;

    // -------------------------------------------------------------------------
    // Mode B Cross-Layer Speculative Prefetch & Exact Top-K Assembly
    // -------------------------------------------------------------------------
    /// Submits async speculative disk reads for `layer` using previous step's Top-K list into
    /// ping-pong staging bank `stage_bank_idx = layer & 1U`. No-op if `prev_topk[layer]` empty.
    Status submit_mode_b_speculative_prefetch(std::uint32_t seq_slot, std::uint32_t layer);

    /// Completes any pending speculative prefetch for `layer`, scores all cold candidate blocks
    /// against `q_heads_f32`, selects exact Top-K blocks, triggers `layer + 1` speculative prefetch
    /// BEFORE reading misses, reads only delta missing blocks, and populates `out_cold_blocks` +
    /// materializes dequantized K/V into caller `dst_k_per_topk[i]` / `dst_v_per_topk[i]`.
    Status resolve_mode_b_layer(std::uint32_t seq_slot,
                                std::uint32_t layer,
                                std::uint32_t active_seq_blocks,
                                const float* q_heads_f32,
                                std::uint32_t num_q_heads,
                                void* const* dst_k_per_topk,
                                void* const* dst_v_per_topk,
                                std::uint32_t* out_topk_lbs,
                                std::uint32_t& out_topk_count);

    /// Cached Mode B resolver: checks persistent per-layer Tier-0 Staging LRU cache and Tier-1 RAM
    /// Warm Cache BEFORE reading disk, returning staging slot indices `out_topk_stage_slots` in
    /// `[0, tier0_stage_slots_per_layer)` and only newly-materialized `out_dirty_stage_slots`
    /// needing H2D upload. Optionally accepts `external_lb_scores` [0..active_seq_blocks-1].
    Status resolve_mode_b_layer_cached(std::uint32_t seq_slot,
                                       std::uint32_t layer,
                                       std::uint32_t active_seq_blocks,
                                       const float* q_heads_f32,
                                       std::uint32_t num_q_heads,
                                       void* const* stage_slot_k_ptrs,
                                       void* const* stage_slot_v_ptrs,
                                       std::uint32_t* out_topk_stage_slots,
                                       std::uint32_t& out_topk_count,
                                       std::uint32_t* out_dirty_stage_slots,
                                       std::uint32_t& out_dirty_count,
                                       const float* external_lb_scores = nullptr,
                                       std::uint32_t num_query_rows = 1);

    /// Contiguous `[layer][uid]` Mode B PageMetadata inspection helpers for SIMD / GPU scoring.
    [[nodiscard]] const std::uint8_t* layer_page_meta_ptr(std::uint32_t layer) const noexcept;
    [[nodiscard]] std::size_t layer_page_meta_bytes() const noexcept;
    [[nodiscard]] std::size_t page_meta_bytes_per_block() const noexcept {
        return meta_bytes_per_blk_;
    }
    void record_external_score_ns(std::uint64_t ns) noexcept { stats_.prof_score_ns += ns; }
    [[nodiscard]] std::uint32_t total_uids() const noexcept { return total_uids_; }
    [[nodiscard]] bool is_block_cold_candidate(std::uint32_t seq_slot,
                                               std::uint32_t lb,
                                               std::uint32_t active_seq_blocks) const noexcept;

    /// Writes a contiguous `>= 4 MiB` 4 KiB-aligned sequential prefix snapshot (permitted on HDD).
    Status write_sequential_snapshot(const void* payload, std::size_t payload_bytes,
                                     std::uint64_t disk_offset = 0);

    /// Reads back a contiguous `>= 4 MiB` sequential prefix snapshot after cost verification.
    Status read_sequential_snapshot(void* dst_payload, std::size_t payload_bytes,
                                    std::uint64_t disk_offset = 0);

    /// Returns the number of staging IO slots in each ping-pong bank.
    [[nodiscard]] std::uint32_t stage_bank_capacity() const noexcept { return stage_bank_cap_; }

    /// Returns `tier0_phys_slot` currently associated with `(seq_slot, lb)` (`-1` if not in T0).
    [[nodiscard]] std::int32_t tier0_phys_slot(std::uint32_t seq_slot,
                                               std::uint32_t lb) const noexcept;

    // -------------------------------------------------------------------------
    // HiRadix global block-ID APIs (shared radix prefixes across sequences).
    // Valid when config().global_ids is true; `uid` is the engine physical block ID.
    // -------------------------------------------------------------------------
    [[nodiscard]] KvResidencyTier block_tier_global(std::uint32_t uid) const noexcept;
    void register_tier0_block_global(std::uint32_t uid,
                                     std::int32_t phys_slot,
                                     std::uint64_t step_id) noexcept;
    Status offload_block_global(std::uint32_t uid,
                                const void* const* layer_raw_k,
                                const void* const* layer_raw_v,
                                std::uint64_t step_id);
    /// Restores a Tier-1/Tier-2 block's raw payload for all layers without changing residency.
    Status restore_block_global(std::uint32_t uid,
                                void* const* layer_k,
                                void* const* layer_v);
    /// Batched HiRadix restore: reads up to kGlobalRestoreBatchBlocks Tier-1/Tier-2 blocks
    /// with one disk batch into a manager-owned contiguous staging buffer. Caller copies
    /// each block's layers out via restored_global_layer_ptr() and then registers Tier-0.
    static constexpr std::uint32_t kGlobalRestoreBatchBlocks = 16;
    Status restore_blocks_global_batch(const std::uint32_t* uids, std::size_t count);
    [[nodiscard]] const std::uint8_t* restored_global_layer_ptr(
        std::uint32_t batch_index, std::uint32_t layer) const noexcept;
    /// Batched HiRadix offload (Tier-0 -> Tier-1 RAM / Tier-2 NVMe). Caller writes each
    /// block's layer payload into offload_global_stage_ptr() first; all NVMe writes in the
    /// batch (including RAM victims spilled by LRU) are issued as one async batch.
    static constexpr std::uint32_t kGlobalOffloadBatchBlocks = 16;
    [[nodiscard]] std::uint8_t* offload_global_stage_ptr(
        std::uint32_t batch_index, std::uint32_t layer) noexcept;
    Status offload_blocks_global_batch(const std::uint32_t* uids, std::size_t count,
                                       std::uint64_t step_id);
    void release_block_global(std::uint32_t uid) noexcept;

private:
    struct BlockRecord {
        KvResidencyTier tier = KvResidencyTier::Unallocated;
        std::int32_t tier0_phys_slot = -1;
        std::int32_t tier1_ram_slot = -1;
        std::int32_t tier2_disk_slot = -1;
        std::uint64_t last_access_step = 0;
        bool has_page_meta = false;
    };

    struct PendingIoBatch {
        KvDiskBatchHandle handle{};
        std::uint32_t count = 0;
        std::uint32_t bank_idx = 0;
        std::vector<std::uint32_t> lbs; // pre-reserved
    };

    [[nodiscard]] std::size_t block_uid(std::uint32_t seq_slot, std::uint32_t lb) const noexcept {
        return static_cast<std::size_t>(seq_slot) * cfg_.max_blocks_per_seq + lb;
    }

    Status ensure_tier1_slot_or_spill(std::uint32_t seq_slot, std::uint32_t lb,
                                      std::int32_t& out_ram_slot);
    Status spill_ram_slot_to_disk(std::size_t uid);
    void release_ram_slot(std::int32_t ram_slot) noexcept;
    void release_disk_slot(std::int32_t disk_slot) noexcept;

    [[nodiscard]] std::int32_t stage_cache_find(std::uint32_t layer,
                                                std::size_t uid) const noexcept;
    void stage_cache_touch(std::uint32_t layer, std::uint32_t slot_idx) noexcept;
    std::uint32_t stage_cache_alloc_lru(std::uint32_t layer,
                                        std::size_t uid,
                                        std::uint64_t protect_mark) noexcept;
    void invalidate_caches_for_seq(std::uint32_t seq_slot) noexcept;

    [[nodiscard]] std::int32_t ram_warm_find(std::uint32_t layer, std::size_t uid) const noexcept;
    void ram_warm_insert(std::uint32_t layer, std::size_t uid, const std::uint8_t* src_payload) noexcept;
    void ram_warm_erase_uid(std::size_t uid) noexcept;

    void prepare_q_split(const float* q_heads_f32, std::uint32_t num_q_heads,
                         std::uint32_t query_row = 0) const noexcept;
    [[nodiscard]] float score_uid_prepared(std::size_t uid,
                                             std::uint32_t layer,
                                             std::uint32_t num_q_heads,
                                             std::uint32_t query_row = 0) const noexcept;
    void decompress_payload(const std::uint8_t* src,
                            void* out_k,
                            void* out_v) const noexcept;

    [[nodiscard]] std::uint8_t* ram_slot_layer_ptr(std::int32_t ram_slot,
                                                   std::uint32_t layer) noexcept {
        const std::size_t idx =
            static_cast<std::size_t>(ram_slot) * cfg_.num_layers + layer;
        return aligned_ram_base_ + idx * disk_slot_bytes_;
    }
    [[nodiscard]] const std::uint8_t* ram_slot_layer_ptr(std::int32_t ram_slot,
                                                         std::uint32_t layer) const noexcept {
        const std::size_t idx =
            static_cast<std::size_t>(ram_slot) * cfg_.num_layers + layer;
        return aligned_ram_base_ + idx * disk_slot_bytes_;
    }
    [[nodiscard]] std::uint8_t* stage_bank_slot_ptr(std::uint32_t bank_idx,
                                                      std::uint32_t slot_idx) noexcept {
        const std::size_t idx =
            static_cast<std::size_t>(bank_idx & 1U) * stage_bank_cap_ + slot_idx;
        return aligned_stage_base_ + idx * disk_slot_bytes_;
    }

    bool initialized_ = false;
    KvTierConfig cfg_{};
    IKvDiskStore* disk_store_ = nullptr;

    std::size_t kv_k_block_bytes_ = 0;
    std::size_t kv_v_block_bytes_ = 0;
    std::size_t kv_half_block_bytes_ = 0;
    std::size_t kv_pair_block_bytes_ = 0;
    std::size_t disk_slot_bytes_ = 0; // align_up(payload, 4096)
    std::size_t meta_bytes_per_blk_ = 0;
    std::size_t quant_half_bytes_ = 0;
    std::uint32_t total_uids_ = 0;

    std::vector<BlockRecord> records_; // [max_seqs * max_blocks_per_seq]
    std::vector<std::uint32_t> sequence_block_highwater_; // bounds suffix-only rollback

    // Pre-allocated 4 KiB-aligned Tier-1 RAM slab & free list.
    std::uint32_t ram_capacity_slots_ = 0;
    std::vector<std::uint8_t> ram_raw_buf_;
    std::uint8_t* aligned_ram_base_ = nullptr;
    std::vector<std::int32_t> free_ram_slots_;
    std::uint32_t free_ram_top_ = 0;
    std::vector<std::int64_t> ram_slot_owner_uid_; // -1 if free

    // Free-list for Tier-2 Disk logical slots.
    std::vector<std::int32_t> free_disk_slots_;
    std::uint32_t free_disk_top_ = 0;

    // Pre-allocated 4 KiB-aligned Ping-Pong IO Staging (2 banks * stage_bank_cap_ slots) +
    // write staging (num_layers * disk_slot_bytes_).
    std::uint32_t stage_bank_cap_ = 0;
    std::vector<std::uint8_t> stage_raw_buf_;
    std::uint8_t* aligned_stage_base_ = nullptr;
    std::uint8_t* aligned_write_stage_base_ = nullptr;
    std::uint8_t* aligned_snap_stage_base_ = nullptr;
    std::size_t snap_stage_bytes_ = 0;
    // HiRadix batched global restore/offload staging [batch][num_layers][disk_slot].
    std::vector<std::uint8_t> global_restore_raw_buf_;
    std::uint8_t* aligned_global_restore_base_ = nullptr;
    std::vector<std::uint8_t> global_offload_raw_buf_;
    std::uint8_t* aligned_global_offload_base_ = nullptr;
    std::vector<std::uint8_t> global_spill_raw_buf_;
    std::uint8_t* aligned_global_spill_base_ = nullptr;

    // Mode B resident quantized PageMetadata [num_layers][total_uids_] (contiguous per layer).
    // Per layer-block: [k_offset_f16 (num_kv_heads), k_scale_f16 (num_kv_heads),
    //                   k_min_q (kv_dim uint8), k_max_q (kv_dim uint8)].
    std::vector<std::uint8_t> page_meta_buf_;

    // Mode B Tier-0 Staging LRU Cache [num_layers * stage_cache_slots_per_layer_].
    std::uint32_t stage_cache_slots_ = 0;
    std::uint64_t stage_lru_clock_ = 0;
    std::vector<std::int64_t> stage_slot_uid_;
    std::vector<std::uint64_t> stage_slot_stamp_;

    // Mode B Tier-1 RAM Warm Cache (per-(layer, uid) LRU cache of Disk-read INT8 blocks).
    std::uint32_t ram_warm_cap_ = 0;
    std::uint32_t ram_warm_hash_mask_ = 0;
    std::uint64_t ram_warm_clock_ = 0;
    std::uint32_t ram_warm_hand_ = 0;
    std::vector<std::uint8_t> ram_warm_raw_buf_;
    std::uint8_t* aligned_ram_warm_base_ = nullptr;
    std::vector<std::uint64_t> ram_warm_keys_; // (layer << 32) | uid; UINT64_MAX = free
    std::vector<std::uint64_t> ram_warm_stamp_;
    std::vector<std::uint64_t> ram_warm_hash_keys_;
    std::vector<std::int32_t> ram_warm_hash_slots_;

    // Pre-allocated step scratch buffers (ZERO malloc during step).
    std::vector<PendingIoBatch> pending_layer_batches_; // [num_layers]
    std::vector<std::vector<std::uint32_t>> prev_topk_; // [num_layers][sparse_topk]
    std::vector<std::pair<float, std::uint32_t>> cand_scores_;
    std::vector<std::uint32_t> exact_topk_tmp_;
    std::vector<std::uint32_t> miss_topk_idx_tmp_;
    std::vector<std::uint32_t> miss_stage_slots_tmp_;
    std::vector<std::uint32_t> delta_indices_tmp_;
    std::vector<std::uint32_t> delta_lbs_tmp_;
    std::vector<KvDiskIoReq> io_reqs_tmp_;
    std::vector<float> tmp_k_f32_;
    std::vector<float> tmp_v_f32_;
    mutable std::vector<float> q_sum_tmp_;
    mutable std::vector<float> q_pos_tmp_;
    mutable std::vector<float> q_neg_tmp_;

    KvTierTelemetry stats_{};
};

} // namespace udf::core
