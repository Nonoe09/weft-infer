#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "udf/core/paged_kv_layout.hpp"
#include "udf/core/recurrent_state.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

/// Result of `RadixPrefixTree::match_prefix_hybrid()`.
struct HybridPrefixMatch {
    std::uint32_t matched_blocks = 0;
    std::uint32_t reused_tokens = 0;
    std::int32_t tail_node = 0;
    StateSnapshotId snapshot_id = kInvalidStateSnapshotId;
    bool snapshot_pinned = false;
};

enum class SnapshotTriggerReason : std::uint8_t {
    None = 0,
    PeriodicStride = 1,
    TurnBoundary = 2,
    ThinkEntry = 3,
};

struct SnapshotTriggerDecision {
    bool should_snapshot = false;
    SnapshotTriggerReason reason = SnapshotTriggerReason::None;
    /// Always floored to `kKvBlockTokens` (16) per RFC-v0.3.0 Decision 2.1.
    std::uint32_t aligned_token_pos = 0;
    /// False while inside a `<think>` span when `block_persist_inside_think` is enabled.
    bool allow_persistent_snapshot = true;
};

/// Pure state machine deciding when to capture/persist recurrent state snapshots.
/// Enforces Invariant 2: periodic stride (default 512), turn boundary, and pre-`<think>`
/// entry boundary, while optionally suppressing persistent snapshots inside `<think>`.
class SnapshotTriggerPolicy {
public:
    explicit SnapshotTriggerPolicy(std::uint32_t stride = 512U,
                                   bool block_persist_inside_think = true) noexcept;

    void reset(std::uint32_t start_pos = 0U) noexcept;
    void set_last_snapshot_pos(std::uint32_t aligned_pos) noexcept;

    [[nodiscard]] SnapshotTriggerDecision on_prefill_progress(std::uint32_t token_pos) noexcept;
    [[nodiscard]] SnapshotTriggerDecision on_turn_boundary(std::uint32_t token_pos) noexcept;
    [[nodiscard]] SnapshotTriggerDecision on_enter_think(std::uint32_t token_pos) noexcept;
    void on_exit_think(std::uint32_t token_pos) noexcept;

    [[nodiscard]] bool in_thinking() const noexcept { return in_thinking_; }
    [[nodiscard]] bool persist_allowed() const noexcept {
        return !(in_thinking_ && block_persist_inside_think_);
    }
    [[nodiscard]] std::uint32_t stride() const noexcept { return stride_; }
    [[nodiscard]] std::uint32_t last_snapshot_pos() const noexcept { return last_snapshot_pos_; }
    [[nodiscard]] std::uint32_t think_entry_aligned_pos() const noexcept {
        return think_entry_aligned_pos_;
    }

private:
    static constexpr std::uint32_t floor_block_aligned(std::uint32_t token_pos) noexcept {
        return (token_pos / kKvBlockTokens) * kKvBlockTokens;
    }

    std::uint32_t stride_ = 512U;
    bool block_persist_inside_think_ = true;
    bool in_thinking_ = false;
    std::uint32_t last_snapshot_pos_ = 0U;
    std::uint32_t think_entry_aligned_pos_ = 0U;
};

struct RadixCacheStats {
    std::uint64_t prefix_lookups = 0;
    std::uint64_t prefix_hits = 0;
    std::uint64_t cached_tokens_reused = 0;
    std::uint64_t promotions = 0;
    std::uint64_t deduplications = 0;
    std::uint64_t evictions = 0;
    std::uint32_t cached_blocks = 0;
    std::uint32_t evictable_leaf_blocks = 0;
};

/// Pure C++20 Block=16 Radix prefix tree enforcing immutable full-block sharing.
/// Partial tail blocks (< 16 tokens) never enter this tree; they stay exclusively owned
/// by their active sequence until reaching 16 tokens, eliminating Copy-on-Write races.
/// Pre-allocates all nodes/hash buckets/LRU links at initialize() for 0-malloc hot paths.
class RadixPrefixTree {
public:
    Status initialize(std::uint32_t max_nodes);
    void reset() noexcept;

    /// Matches the longest chain of immutable full 16-token blocks for `tokens[0..num_tokens-1]`.
    /// Reserves at least 1 trailing token (`num_tokens - 1` matchable limit) so the caller
    /// always executes a final forward pass to obtain next-token logits.
    /// Pins `active_seq_refcount` along the matched chain; caller must later call detach_sequence().
    std::uint32_t match_prefix(const std::int32_t* tokens,
                               std::uint32_t num_tokens,
                               std::int32_t* out_phys_blocks,
                               std::uint32_t max_out_blocks,
                               std::int32_t& out_tail_node) noexcept;

    /// State-Aware dual-track prefix match:
    /// - When `require_state_snapshot == false` (pure Transformer): behaves identically to
    ///   `match_prefix()` with zero overhead.
    /// - When `require_state_snapshot == true` (hybrid linear-recurrent models): enforces
    ///   Invariant 1: `L_reuse = min(L_kv, P_deepest_valid_state_snapshot)`.
    ///   If `snapshot_store != nullptr`, atomically validates and pins the chosen snapshot
    ///   (caller must `unpin()` after restoring). Stale/evicted snapshot IDs are ignored and
    ///   cleared, safely falling back to an earlier valid snapshot or `L_reuse = 0`.
    HybridPrefixMatch match_prefix_hybrid(const std::int32_t* tokens,
                                          std::uint32_t num_tokens,
                                          std::int32_t* out_phys_blocks,
                                          std::uint32_t max_out_blocks,
                                          bool require_state_snapshot,
                                          StateSnapshotStore* snapshot_store = nullptr) noexcept;

    /// Attaches or clears an optional `StateSnapshotId` on an active tree node.
    void set_node_state_snapshot(std::int32_t node_idx, StateSnapshotId snapshot_id) noexcept;
    [[nodiscard]] StateSnapshotId node_state_snapshot(std::int32_t node_idx) const noexcept;
    /// Clears any node currently referencing `snapshot_id` (e.g. after LRU eviction).
    void clear_state_snapshot(StateSnapshotId snapshot_id) noexcept;

    /// Promotes a newly-completed immutable 16-token block under `parent_node`.
    /// Deduplicates automatically if an identical path already exists (`out_dedup_duplicate=true`).
    Status promote_full_block(std::int32_t parent_node,
                              const std::int32_t* tokens_16,
                              std::int32_t cand_phys_block,
                              std::int32_t& out_node_idx,
                              std::int32_t& out_shared_phys_block,
                              bool& out_need_retain_cache,
                              bool& out_dedup_duplicate) noexcept;

    /// Releases one sequence's active reference chain starting at `tail_node` up to root.
    void detach_sequence(std::int32_t tail_node) noexcept;

    /// Evicts the least-recently-used inactive leaf block (`active_seq_refcount==0 && child_count==0`).
    /// Protected nodes (from a fast-tool retention hint) are skipped while an unprotected leaf exists.
    /// Returns true and writes `out_freed_phys_block` if an evictable leaf existed.
    bool evict_lru_one(std::int32_t& out_freed_phys_block, std::uint64_t now_step = 0) noexcept;

    /// Identity of a node (0 when untouched) used to validate deferred retention hints.
    [[nodiscard]] std::uint64_t node_serial(std::int32_t node_idx) const noexcept;
    [[nodiscard]] bool node_alive(std::int32_t node_idx, std::uint64_t serial) const noexcept;

    /// Fast-tool hint: protects up to `max_blocks` nodes at the tail from LRU eviction
    /// until `until_step` (monotonic scheduler step). Shared ancestors are unchanged.
    void protect_sequence_tail(std::int32_t tail_node,
                               std::uint32_t max_blocks,
                               std::uint64_t until_step) noexcept;

    /// Slow-tool hint: moves up to `max_blocks` evictable tail nodes to the LRU front so
    /// they are reclaimed first while shared prefix ancestors stay resident.
    void demote_sequence_tail(std::int32_t tail_node, std::uint32_t max_blocks) noexcept;

    [[nodiscard]] std::uint32_t free_node_count() const noexcept { return free_top_; }
    [[nodiscard]] RadixCacheStats stats() const noexcept { return stats_; }

private:
    struct Node {
        std::int32_t parent = -1;
        std::int32_t phys_block = -1;
        std::uint64_t edge_hash = 0;
        std::array<std::int32_t, kKvBlockTokens> tokens{};
        std::uint32_t active_seq_refcount = 0;
        std::uint32_t child_count = 0;
        std::int32_t lru_prev = -1;
        std::int32_t lru_next = -1;
        std::int32_t hash_next = -1;
        std::uint64_t serial = 0;
        std::uint64_t protect_until_step = 0;
        StateSnapshotId state_snapshot_id = kInvalidStateSnapshotId;
        bool in_use = false;
        bool in_lru = false;
    };

    [[nodiscard]] static std::uint64_t hash_edge(std::int32_t parent_node,
                                                 const std::int32_t* tokens_16) noexcept;
    [[nodiscard]] std::int32_t find_child(std::int32_t parent_node,
                                          std::uint64_t h,
                                          const std::int32_t* tokens_16) const noexcept;
    void hash_insert(std::int32_t node_idx) noexcept;
    void hash_remove(std::int32_t node_idx) noexcept;
    void lru_push_back(std::int32_t node_idx) noexcept;
    void lru_remove(std::int32_t node_idx) noexcept;
    void lru_move_to_front(std::int32_t node_idx) noexcept;

    std::uint32_t max_nodes_ = 0;
    std::uint32_t hash_mask_ = 0;
    std::uint64_t next_serial_ = 1;
    std::vector<Node> nodes_;         // [0] is permanent Root; [1..max_nodes_] are cached blocks
    std::vector<std::int32_t> free_stack_;
    std::uint32_t free_top_ = 0;
    std::vector<std::int32_t> hash_buckets_;
    std::int32_t lru_head_ = -1;
    std::int32_t lru_tail_ = -1;
    RadixCacheStats stats_{};
};

} // namespace udf::core
