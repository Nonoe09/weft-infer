#pragma once

// Model-agnostic recurrent state layout, fixed-concurrency slot pool, and Tier-1 Host RAM
// snapshot store for hybrid linear-recurrent + attention architectures.
//
// Invariant: all behavior is driven strictly by `ModelExecutionSpec` fields
// (`num_linear_recurrent_layers()`, `total_state_bytes_per_seq()`, `state_slot_idx`),
// never by model architecture names.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "udf/core/execution_spec.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

/// Immutable handle identifying a stored recurrent state snapshot (`0` = empty/invalid).
using StateSnapshotId = std::uint64_t;
inline constexpr StateSnapshotId kInvalidStateSnapshotId = 0ULL;

/// Per-linear-layer byte offsets and sizes within one sequence's recurrent state buffer.
struct RecurrentLayerStateLayout {
    std::uint32_t layer_index = 0;
    std::int32_t state_slot_idx = -1;
    std::uint64_t conv_offset = 0;
    std::uint64_t conv_bytes = 0;
    std::uint64_t ssm_offset = 0;
    std::uint64_t ssm_bytes = 0;
    std::uint64_t total_bytes = 0;
};

/// Contiguous single-sequence recurrent state memory layout derived from `ModelExecutionSpec`.
struct RecurrentStateLayout {
    static constexpr std::uint64_t kDefaultAlignmentBytes = 256ULL;

    std::uint64_t alignment_bytes = kDefaultAlignmentBytes;
    std::uint64_t total_bytes_per_seq = 0;
    std::vector<RecurrentLayerStateLayout> layers;

    /// Derives the aligned recurrent state layout strictly from `ModelExecutionSpec`.
    /// When `per_slot_conv_bytes` is non-empty, its size must equal
    /// `spec.num_linear_recurrent_layers()`, splitting each layer's `state_bytes_per_seq`
    /// into `conv_bytes` and `ssm_bytes = state_bytes_per_seq - conv_bytes`.
    [[nodiscard]] static Result<RecurrentStateLayout> from_execution_spec(
        const ModelExecutionSpec& spec,
        std::uint64_t alignment_bytes = kDefaultAlignmentBytes,
        const std::vector<std::uint64_t>& per_slot_conv_bytes = {});

    [[nodiscard]] std::uint32_t num_state_layers() const noexcept {
        return static_cast<std::uint32_t>(layers.size());
    }

    [[nodiscard]] std::uint64_t total_pool_bytes(std::uint32_t max_concurrency) const noexcept {
        return total_bytes_per_seq * static_cast<std::uint64_t>(max_concurrency);
    }

    [[nodiscard]] const RecurrentLayerStateLayout* find_by_slot(
        std::int32_t state_slot_idx) const noexcept;
};

/// Logical slot manager holding a fixed `max_concurrency` pool of `slot_id`s.
/// Backends bind fixed-address device buffers to each `slot_id` to preserve CUDA Graph
/// address stability (Invariant 5).
class RecurrentStateSlotPool {
public:
    Status initialize(std::uint32_t max_concurrency);
    void reset() noexcept;

    /// Acquires a free logical slot ID in `[0, capacity)`, or returns `-1` if full.
    [[nodiscard]] std::int32_t acquire_slot() noexcept;

    /// Releases a previously acquired slot ID back to the free stack.
    void release_slot(std::int32_t slot_id) noexcept;

    [[nodiscard]] bool is_active(std::int32_t slot_id) const noexcept;
    [[nodiscard]] std::uint32_t active_count() const noexcept { return active_count_; }
    [[nodiscard]] std::uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint32_t free_count() const noexcept {
        return static_cast<std::uint32_t>(free_stack_.size());
    }

private:
    std::uint32_t capacity_ = 0;
    std::uint32_t active_count_ = 0;
    std::vector<std::int32_t> free_stack_;
    std::vector<std::uint8_t> in_use_;
};

/// Pluggable host memory allocator for `StateSnapshotStore`.
/// CUDA backends may inject a pinned-RAM allocator (`cudaHostAlloc`) for async DMA.
class SnapshotAllocator {
public:
    virtual ~SnapshotAllocator() = default;
    virtual void* allocate(std::size_t bytes, std::size_t alignment) = 0;
    virtual void deallocate(void* ptr, std::size_t bytes) noexcept = 0;
};

/// Read-only view of a stored immutable snapshot.
struct StateSnapshotView {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0;
    std::uint32_t token_pos = 0;
    std::uint32_t pin_count = 0;
};

struct StateSnapshotStoreStats {
    std::uint64_t stores = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t evictions = 0;
    std::uint64_t pinned_evict_skips = 0;
    std::uint64_t used_bytes = 0;
    std::uint64_t budget_bytes = 0;
    std::size_t entry_count = 0;
};

/// Tier-1 Host RAM immutable recurrent state snapshot store.
/// Enforces a strict byte budget with LRU eviction and reference-counted `pin()` protection
/// so snapshots undergoing async H2D restore or shared by concurrent branches are never evicted.
class StateSnapshotStore {
public:
    static constexpr std::size_t kDefaultBufferAlignment = 64ULL;

    explicit StateSnapshotStore(std::uint64_t budget_bytes = 0,
                                SnapshotAllocator* allocator = nullptr);
    ~StateSnapshotStore();

    StateSnapshotStore(const StateSnapshotStore&) = delete;
    StateSnapshotStore& operator=(const StateSnapshotStore&) = delete;

    /// Resets the store and configures the Tier-1 RAM byte ceiling and optional allocator.
    Status initialize(std::uint64_t budget_bytes, SnapshotAllocator* allocator = nullptr);

    /// Frees all stored snapshots (including any pinned ones) and resets counters.
    void clear() noexcept;

    /// Stores an immutable copy of `bytes[0..size)` associated with `token_pos`.
    /// Automatically evicts unpinned LRU entries if needed to fit within `budget_bytes`.
    [[nodiscard]] Result<StateSnapshotId> store(const void* bytes,
                                                std::size_t size,
                                                std::uint32_t token_pos);

    /// Atomically increments the pin count for `id` and marks it MRU.
    /// Returns `false` if `id` is invalid or already evicted.
    bool pin(StateSnapshotId id) noexcept;

    /// Decrements the pin count for `id`. Returns `false` if `id` is invalid or unpinned.
    bool unpin(StateSnapshotId id) noexcept;

    /// Returns a read-only view of `id` if resident, or `std::nullopt` if missing/evicted.
    [[nodiscard]] std::optional<StateSnapshotView> get(StateSnapshotId id) const noexcept;

    /// Evicts unpinned entries in LRU order until `free_bytes() >= required_free_bytes`
    /// or no unpinned entries remain. Optionally appends evicted IDs to `out_evicted_ids`.
    /// Returns the number of bytes reclaimed.
    std::size_t evict_lru_until(std::uint64_t required_free_bytes,
                                std::vector<StateSnapshotId>* out_evicted_ids = nullptr) noexcept;

    /// Removes a specific unpinned snapshot. Returns `false` if missing or still pinned.
    bool remove(StateSnapshotId id) noexcept;

    [[nodiscard]] bool contains(StateSnapshotId id) const noexcept;
    [[nodiscard]] std::uint32_t pin_count(StateSnapshotId id) const noexcept;
    [[nodiscard]] std::uint64_t used_bytes() const noexcept { return used_bytes_; }
    [[nodiscard]] std::uint64_t budget_bytes() const noexcept { return budget_bytes_; }
    [[nodiscard]] std::uint64_t free_bytes() const noexcept {
        return budget_bytes_ > used_bytes_ ? (budget_bytes_ - used_bytes_) : 0ULL;
    }
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] StateSnapshotStoreStats stats() const noexcept;

private:
    struct Entry {
        StateSnapshotId id = kInvalidStateSnapshotId;
        void* buffer = nullptr;
        std::size_t size = 0;
        std::uint32_t token_pos = 0;
        std::uint32_t pin_count = 0;
        StateSnapshotId lru_prev = kInvalidStateSnapshotId;
        StateSnapshotId lru_next = kInvalidStateSnapshotId;
    };

    void lru_push_back(Entry& entry) noexcept;
    void lru_remove(Entry& entry) noexcept;
    void destroy_entry(Entry& entry) noexcept;

    std::uint64_t budget_bytes_ = 0;
    std::uint64_t used_bytes_ = 0;
    SnapshotAllocator* allocator_ = nullptr;
    StateSnapshotId next_id_ = 1ULL;
    StateSnapshotId lru_head_ = kInvalidStateSnapshotId;
    StateSnapshotId lru_tail_ = kInvalidStateSnapshotId;
    std::unordered_map<StateSnapshotId, Entry> entries_;

    std::uint64_t stores_ = 0;
    mutable std::uint64_t hits_ = 0;
    mutable std::uint64_t misses_ = 0;
    std::uint64_t evictions_ = 0;
    std::uint64_t pinned_evict_skips_ = 0;
};

} // namespace udf::core
