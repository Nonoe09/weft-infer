#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "udf/core/status.hpp"

namespace udf::core {

inline constexpr std::uint64_t kArenaExpertAlignBytes = 256ULL * 1024ULL;       // 256 KiB
inline constexpr std::uint64_t kArenaDefaultDensePageBytes = 2ULL * 1024ULL * 1024ULL; // 2 MiB

/// Parses human-readable VRAM budget specs like "8G", "6144MiB", "6.5GiB", or raw byte integers.
/// Uses binary multiples (KiB=1024, MiB=1024^2, GiB=1024^3) matching GPU memory accounting.
[[nodiscard]] Result<std::uint64_t> parse_vram_budget_string(const std::string& raw);

/// Clamps a requested VRAM budget to the memory actually available right now, keeping
/// `reserve_bytes` free for driver/CUDA-context overhead. Planned KV arenas must use this
/// effective budget because cudaMalloc rounds hundreds of weight allocations and untracked
/// driver memory can make the nominal budget slightly optimistic on a full GPU.
[[nodiscard]] inline std::uint64_t effective_budget_with_live_free(
    std::uint64_t requested_budget_bytes, std::uint64_t allocated_bytes,
    std::uint64_t live_free_bytes, std::uint64_t reserve_bytes) noexcept {
    std::uint64_t effective = requested_budget_bytes;
    if (live_free_bytes > 0) {
        const std::uint64_t usable_free =
            live_free_bytes > reserve_bytes ? live_free_bytes - reserve_bytes : 0ULL;
        const std::uint64_t ceiling = allocated_bytes + usable_free;
        if (effective == 0 || ceiling < effective) effective = ceiling;
    }
    return effective;
}

/// Input constraints for computing the Unified VRAM Arena budget and page geometry.
struct ArenaBudgetInput {
    std::uint64_t hardware_safe_limit_bytes = 0; // From profile.json safe_working_set / wired_limit
    std::uint64_t user_vram_budget_bytes = 0;    // 0 = unconstrained (use hardware_safe_limit)
    std::uint64_t resident_static_bytes = 0;     // Non-evictable static weights + scratch + meta
    std::uint64_t required_kv_bytes = 0;         // PagedKvPoolPlan::total_kv_bytes
    std::uint64_t kv_block_bytes = 0;            // Paired K+V bytes for 1 Block=16 per layer
    std::uint64_t expert_slot_bytes = 0;         // 0 for Dense/Unified; >0 for discrete MoE expert
    std::uint32_t total_moe_experts = 0;         // Total routed experts across all layers
};

/// Computed Unified VRAM Arena sizing and budget check result.
struct ArenaBudgetPlan {
    std::uint64_t effective_budget_bytes = 0;
    std::uint64_t arena_page_bytes = kArenaDefaultDensePageBytes;
    std::uint32_t kv_blocks_per_page = 0;
    std::uint32_t min_kv_pages = 0;
    std::uint32_t budget_total_pages = 0;
    std::uint32_t prealloc_arena_pages = 0;
    std::uint32_t hot_expert_capacity_slots = 0;

    [[nodiscard]] std::uint64_t prealloc_arena_bytes() const noexcept {
        return static_cast<std::uint64_t>(prealloc_arena_pages) * arena_page_bytes;
    }

    [[nodiscard]] static Result<ArenaBudgetPlan> compute(const ArenaBudgetInput& input);
};

enum class ArenaPageState : std::uint8_t {
    Free = 0,
    HotExpert = 1,
    KvSlab = 2,
};

struct ArenaPageInfo {
    ArenaPageState state = ArenaPageState::Free;
    bool promoting = false; // STATE_PROMOTING: protected from eviction while H2D is in flight
    std::uint16_t pin_refcount = 0;
    std::int32_t expert_key = -1;
    std::uint64_t last_access_step[2] = {0, 0}; // LRU-2 timestamps (last[0] = 2nd most recent)
    float decayed_freq = 0.0f;
    std::uint32_t active_kv_blocks = 0;
    std::uint64_t byte_offset = 0;
};

struct ArenaStats {
    std::uint64_t page_bytes = 0;
    std::uint32_t total_pages = 0;
    std::uint32_t kv_blocks_per_page = 0;
    std::uint32_t free_pages = 0;
    std::uint32_t hot_expert_pages = 0;
    std::uint32_t kv_slab_pages = 0;
    std::uint32_t active_kv_blocks = 0;
    std::uint32_t peak_kv_slab_pages = 0;
    std::uint32_t peak_active_kv_blocks = 0;
    std::uint64_t expert_hits = 0;
    std::uint64_t expert_misses = 0;
    std::uint64_t evictions = 0;
    std::uint64_t external_fragmentation_bytes = 0; // Strictly 0 under 1-expert = 1-page uniform pool
};

/// Pure C++20 Unified VRAM Arena state machine.
/// Manages fixed-size pages (`page_bytes`) shared dynamically between Hot Expert slots and
/// linearly sub-allocated Block=16 KV Slabs (`active_kv_blocks` refcounted, O(1) whole-page return).
/// Performs ZERO dynamic heap allocations after initialize().
class UnifiedVramArena {
public:
    UnifiedVramArena() = default;

    Status initialize(std::uint32_t total_pages,
                      std::uint64_t page_bytes,
                      std::uint64_t kv_block_bytes,
                      float freq_decay = 0.9f);

    /// Resets all pages to Free without performing any heap allocations or deallocations.
    void reset() noexcept;

    /// Allocates one Block=16 KV sub-block handle in O(1), borrowing a Free page or evicting the
    /// coldest unpinned/non-promoting LRU-2 HotExpert page if needed.
    [[nodiscard]] Result<std::uint32_t> alloc_kv_block();

    /// Frees one KV sub-block handle in O(1); returns the parent KvSlab to Free in 0 us when
    /// active_kv_blocks reaches 0.
    Status free_kv_block(std::uint32_t kv_block_handle) noexcept;

    /// Byte offset inside the single contiguous Arena buffer for a KV sub-block handle.
    [[nodiscard]] std::uint64_t kv_block_offset_bytes(std::uint32_t kv_block_handle) const noexcept;

    /// Byte offset inside the single contiguous Arena buffer for a whole Arena page.
    [[nodiscard]] std::uint64_t page_offset_bytes(std::uint32_t page_id) const noexcept;

    /// Acquires (hit) or admits (miss) a Hot Expert page using scan-resistant LRU-2.
    /// When `out_hit == false`, sets STATE_PROMOTING on the admitted page until caller clears it
    /// via `set_promoting(page_id, false)` once H2D transfer completes.
    [[nodiscard]] Result<std::uint32_t> acquire_expert_slot(std::int32_t expert_key,
                                                            std::uint64_t step_id,
                                                            bool& out_hit);

    /// O(1) lookup of an existing HotExpert page (-1 if not resident).
    [[nodiscard]] std::int32_t find_expert_page(std::int32_t expert_key) const noexcept;

    /// Marks or clears STATE_PROMOTING protection on an Arena page.
    void set_promoting(std::uint32_t page_id, bool promoting) noexcept;

    /// Pins/unpins an Arena page so it cannot be evicted while active in a stream.
    void pin_page(std::uint32_t page_id) noexcept;
    void unpin_page(std::uint32_t page_id) noexcept;

    /// Applies exponential decay to decayed_freq of all resident HotExpert pages.
    void decay_frequencies() noexcept;

    [[nodiscard]] ArenaPageInfo page_info(std::uint32_t page_id) const noexcept;
    [[nodiscard]] ArenaStats stats() const noexcept;
    [[nodiscard]] bool initialized() const noexcept { return total_pages_ > 0; }

private:
    struct HotEntry {
        std::int32_t expert_key = -1;
        std::uint32_t page_id = 0;
        std::uint64_t last_access_step[2] = {0, 0};
        float decayed_freq = 0.0f;
        std::uint32_t active_pos = 0; // Index inside active_hot_pages_
    };

    [[nodiscard]] Result<std::uint32_t> obtain_free_or_evict_page();
    [[nodiscard]] Result<std::uint32_t> evict_lru2_expert_page();
    void remove_kv_partial(std::uint32_t page_id) noexcept;
    void push_kv_partial(std::uint32_t page_id) noexcept;

    void hash_insert(std::int32_t key, std::uint32_t page_id) noexcept;
    void hash_erase(std::int32_t key) noexcept;
    [[nodiscard]] std::int32_t hash_find(std::int32_t key) const noexcept;

    std::uint32_t total_pages_ = 0;
    std::uint64_t page_bytes_ = 0;
    std::uint64_t kv_block_bytes_ = 0;
    std::uint32_t kv_blocks_per_page_ = 0;
    float freq_decay_ = 0.9f;

    std::vector<ArenaPageState> states_;
    std::vector<std::uint8_t> promoting_;
    std::vector<std::uint16_t> pin_counts_;

    // Free page stack (O(1)).
    std::vector<std::uint32_t> free_stack_;
    std::uint32_t free_top_ = 0;

    // KV slab metadata & O(1) sub-block allocator.
    std::vector<std::uint32_t> kv_active_blocks_;
    std::vector<std::uint32_t> kv_sub_bump_;
    std::vector<std::int32_t> kv_sub_free_head_;
    std::vector<std::int32_t> kv_partial_prev_;
    std::vector<std::int32_t> kv_partial_next_;
    std::int32_t kv_partial_head_ = -1;
    std::vector<std::int32_t> kv_sub_next_;
    std::vector<std::uint8_t> kv_sub_allocated_;

    // Hot expert metadata & pre-allocated flat open-addressed hash index.
    std::vector<HotEntry> hot_meta_;
    std::vector<std::uint32_t> active_hot_pages_;
    std::vector<std::int32_t> hash_keys_;
    std::vector<std::uint32_t> hash_pages_;
    std::uint32_t hash_mask_ = 0;

    // Counters / peaks.
    std::uint32_t kv_slab_count_ = 0;
    std::uint32_t hot_expert_count_ = 0;
    std::uint32_t active_kv_blocks_ = 0;
    std::uint32_t peak_kv_slab_pages_ = 0;
    std::uint32_t peak_active_kv_blocks_ = 0;
    std::uint64_t expert_hits_ = 0;
    std::uint64_t expert_misses_ = 0;
    std::uint64_t evictions_ = 0;
};

} // namespace udf::core
