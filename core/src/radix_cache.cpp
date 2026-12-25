#include "udf/core/radix_cache.hpp"

#include <algorithm>
#include <cstring>

namespace udf::core {

// -----------------------------------------------------------------------------
// SnapshotTriggerPolicy
// -----------------------------------------------------------------------------

SnapshotTriggerPolicy::SnapshotTriggerPolicy(std::uint32_t stride,
                                             bool block_persist_inside_think) noexcept
    : stride_(stride), block_persist_inside_think_(block_persist_inside_think) {}

void SnapshotTriggerPolicy::reset(std::uint32_t start_pos) noexcept {
    in_thinking_ = false;
    last_snapshot_pos_ = floor_block_aligned(start_pos);
    think_entry_aligned_pos_ = last_snapshot_pos_;
}

void SnapshotTriggerPolicy::set_last_snapshot_pos(std::uint32_t aligned_pos) noexcept {
    last_snapshot_pos_ = floor_block_aligned(aligned_pos);
}

SnapshotTriggerDecision SnapshotTriggerPolicy::on_prefill_progress(
    std::uint32_t token_pos) noexcept {
    SnapshotTriggerDecision d;
    d.aligned_token_pos = floor_block_aligned(token_pos);
    d.allow_persistent_snapshot = persist_allowed();
    if (!d.allow_persistent_snapshot || stride_ == 0U) {
        return d;
    }
    if (d.aligned_token_pos >= last_snapshot_pos_ + stride_ &&
        d.aligned_token_pos > last_snapshot_pos_) {
        d.should_snapshot = true;
        d.reason = SnapshotTriggerReason::PeriodicStride;
        last_snapshot_pos_ = d.aligned_token_pos;
    }
    return d;
}

SnapshotTriggerDecision SnapshotTriggerPolicy::on_turn_boundary(
    std::uint32_t token_pos) noexcept {
    SnapshotTriggerDecision d;
    d.aligned_token_pos = floor_block_aligned(token_pos);
    d.allow_persistent_snapshot = persist_allowed();
    if (!d.allow_persistent_snapshot) {
        return d;
    }
    if (d.aligned_token_pos > last_snapshot_pos_) {
        d.should_snapshot = true;
        d.reason = SnapshotTriggerReason::TurnBoundary;
        last_snapshot_pos_ = d.aligned_token_pos;
    }
    return d;
}

SnapshotTriggerDecision SnapshotTriggerPolicy::on_enter_think(
    std::uint32_t token_pos) noexcept {
    SnapshotTriggerDecision d;
    // Always capture strictly before `<think>` at the nearest 16-aligned block boundary.
    d.aligned_token_pos = floor_block_aligned(token_pos);
    d.allow_persistent_snapshot = true;
    think_entry_aligned_pos_ = d.aligned_token_pos;
    if (!in_thinking_ && d.aligned_token_pos >= last_snapshot_pos_) {
        if (d.aligned_token_pos > last_snapshot_pos_ || d.aligned_token_pos > 0U) {
            d.should_snapshot = true;
            d.reason = SnapshotTriggerReason::ThinkEntry;
            last_snapshot_pos_ = d.aligned_token_pos;
        }
    }
    in_thinking_ = true;
    return d;
}

void SnapshotTriggerPolicy::on_exit_think(std::uint32_t /*token_pos*/) noexcept {
    in_thinking_ = false;
}

std::uint64_t RadixPrefixTree::hash_edge(std::int32_t parent_node,
                                         const std::int32_t* tokens_16) noexcept {
    std::uint64_t h = 14695981039346656037ULL ^ static_cast<std::uint64_t>(parent_node + 1);
    h *= 1099511628211ULL;
    for (std::uint32_t i = 0; i < kKvBlockTokens; ++i) {
        std::uint64_t x = static_cast<std::uint32_t>(tokens_16[i]);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h ^= x;
        h *= 1099511628211ULL;
    }
    return h;
}

Status RadixPrefixTree::initialize(std::uint32_t max_nodes) {
    if (max_nodes == 0U) {
        return Status::InvalidArgument("RadixPrefixTree max_nodes must be > 0");
    }
    max_nodes_ = max_nodes;
    nodes_.assign(static_cast<std::size_t>(max_nodes) + 1ULL, Node{});
    free_stack_.resize(max_nodes);

    std::uint32_t bcap = 16U;
    while (bcap < max_nodes * 2U) {
        bcap <<= 1U;
    }
    hash_mask_ = bcap - 1U;
    hash_buckets_.assign(bcap, -1);
    reset();
    return Status::Ok();
}

void RadixPrefixTree::reset() noexcept {
    for (auto& n : nodes_) {
        n = Node{};
    }
    if (!nodes_.empty()) {
        nodes_[0].in_use = true;
        nodes_[0].parent = -1;
        nodes_[0].active_seq_refcount = 1U; // Root is immortal
        nodes_[0].serial = next_serial_++;
    }
    next_serial_ = std::max<std::uint64_t>(next_serial_, 2ULL);
    for (std::uint32_t i = 0; i < max_nodes_; ++i) {
        free_stack_[i] = static_cast<std::int32_t>(max_nodes_ - i);
    }
    free_top_ = max_nodes_;
    std::fill(hash_buckets_.begin(), hash_buckets_.end(), -1);
    lru_head_ = -1;
    lru_tail_ = -1;
    stats_ = RadixCacheStats{};
}

std::int32_t RadixPrefixTree::find_child(std::int32_t parent_node,
                                         std::uint64_t h,
                                         const std::int32_t* tokens_16) const noexcept {
    const std::uint32_t b = static_cast<std::uint32_t>(h) & hash_mask_;
    std::int32_t cur = hash_buckets_[b];
    while (cur >= 0) {
        const auto& n = nodes_[static_cast<std::size_t>(cur)];
        if (n.in_use && n.parent == parent_node && n.edge_hash == h &&
            std::memcmp(n.tokens.data(), tokens_16, kKvBlockTokens * sizeof(std::int32_t)) == 0) {
            return cur;
        }
        cur = n.hash_next;
    }
    return -1;
}

void RadixPrefixTree::hash_insert(std::int32_t node_idx) noexcept {
    auto& n = nodes_[static_cast<std::size_t>(node_idx)];
    const std::uint32_t b = static_cast<std::uint32_t>(n.edge_hash) & hash_mask_;
    n.hash_next = hash_buckets_[b];
    hash_buckets_[b] = node_idx;
}

void RadixPrefixTree::hash_remove(std::int32_t node_idx) noexcept {
    const auto& target = nodes_[static_cast<std::size_t>(node_idx)];
    const std::uint32_t b = static_cast<std::uint32_t>(target.edge_hash) & hash_mask_;
    std::int32_t prev = -1;
    std::int32_t cur = hash_buckets_[b];
    while (cur >= 0) {
        if (cur == node_idx) {
            if (prev < 0) {
                hash_buckets_[b] = target.hash_next;
            } else {
                nodes_[static_cast<std::size_t>(prev)].hash_next = target.hash_next;
            }
            nodes_[static_cast<std::size_t>(node_idx)].hash_next = -1;
            return;
        }
        prev = cur;
        cur = nodes_[static_cast<std::size_t>(cur)].hash_next;
    }
}

void RadixPrefixTree::lru_push_back(std::int32_t node_idx) noexcept {
    if (node_idx <= 0) {
        return;
    }
    auto& n = nodes_[static_cast<std::size_t>(node_idx)];
    if (n.in_lru) {
        return;
    }
    n.in_lru = true;
    n.lru_prev = lru_tail_;
    n.lru_next = -1;
    if (lru_tail_ >= 0) {
        nodes_[static_cast<std::size_t>(lru_tail_)].lru_next = node_idx;
    } else {
        lru_head_ = node_idx;
    }
    lru_tail_ = node_idx;
    ++stats_.evictable_leaf_blocks;
}

void RadixPrefixTree::lru_remove(std::int32_t node_idx) noexcept {
    if (node_idx <= 0) {
        return;
    }
    auto& n = nodes_[static_cast<std::size_t>(node_idx)];
    if (!n.in_lru) {
        return;
    }
    if (n.lru_prev >= 0) {
        nodes_[static_cast<std::size_t>(n.lru_prev)].lru_next = n.lru_next;
    } else {
        lru_head_ = n.lru_next;
    }
    if (n.lru_next >= 0) {
        nodes_[static_cast<std::size_t>(n.lru_next)].lru_prev = n.lru_prev;
    } else {
        lru_tail_ = n.lru_prev;
    }
    n.lru_prev = -1;
    n.lru_next = -1;
    n.in_lru = false;
    if (stats_.evictable_leaf_blocks > 0U) {
        --stats_.evictable_leaf_blocks;
    }
}

std::uint32_t RadixPrefixTree::match_prefix(const std::int32_t* tokens,
                                            std::uint32_t num_tokens,
                                            std::int32_t* out_phys_blocks,
                                            std::uint32_t max_out_blocks,
                                            std::int32_t& out_tail_node) noexcept {
    out_tail_node = 0;
    ++stats_.prefix_lookups;
    if (!tokens || num_tokens <= kKvBlockTokens || !out_phys_blocks || max_nodes_ == 0U) {
        return 0U;
    }
    // Always leave >= 1 trailing token for forward pass so logits are produced.
    const std::uint32_t matchable_blocks =
        std::min((num_tokens - 1U) / kKvBlockTokens, max_out_blocks);
    std::int32_t cur = 0;
    std::uint32_t matched = 0;
    for (std::uint32_t lb = 0; lb < matchable_blocks; ++lb) {
        const std::int32_t* blk_toks = tokens + static_cast<std::size_t>(lb) * kKvBlockTokens;
        const std::uint64_t h = hash_edge(cur, blk_toks);
        const std::int32_t child = find_child(cur, h, blk_toks);
        if (child <= 0) {
            break;
        }
        auto& cn = nodes_[static_cast<std::size_t>(child)];
        if (cn.in_lru) {
            lru_remove(child);
        }
        ++cn.active_seq_refcount;
        out_phys_blocks[matched++] = cn.phys_block;
        cur = child;
        out_tail_node = cur;
    }
    if (matched > 0U) {
        ++stats_.prefix_hits;
        stats_.cached_tokens_reused += static_cast<std::uint64_t>(matched) * kKvBlockTokens;
    }
    return matched;
}

HybridPrefixMatch RadixPrefixTree::match_prefix_hybrid(
    const std::int32_t* tokens,
    std::uint32_t num_tokens,
    std::int32_t* out_phys_blocks,
    std::uint32_t max_out_blocks,
    bool require_state_snapshot,
    StateSnapshotStore* snapshot_store) noexcept {
    HybridPrefixMatch result;
    if (!require_state_snapshot) {
        std::int32_t tail = 0;
        const std::uint32_t matched =
            match_prefix(tokens, num_tokens, out_phys_blocks, max_out_blocks, tail);
        result.matched_blocks = matched;
        result.reused_tokens = matched * kKvBlockTokens;
        result.tail_node = tail;
        return result;
    }

    ++stats_.prefix_lookups;
    if (!tokens || num_tokens <= kKvBlockTokens || !out_phys_blocks || max_nodes_ == 0U) {
        return result;
    }

    const std::uint32_t matchable_blocks =
        std::min((num_tokens - 1U) / kKvBlockTokens, max_out_blocks);
    std::int32_t cur = 0;
    std::int32_t kv_tail = 0;
    std::uint32_t kv_matched = 0;
    for (std::uint32_t lb = 0; lb < matchable_blocks; ++lb) {
        const std::int32_t* blk_toks = tokens + static_cast<std::size_t>(lb) * kKvBlockTokens;
        const std::uint64_t h = hash_edge(cur, blk_toks);
        const std::int32_t child = find_child(cur, h, blk_toks);
        if (child <= 0) {
            break;
        }
        auto& cn = nodes_[static_cast<std::size_t>(child)];
        if (cn.in_lru) {
            lru_remove(child);
        }
        ++cn.active_seq_refcount;
        out_phys_blocks[kv_matched++] = cn.phys_block;
        cur = child;
        kv_tail = cur;
    }

    if (kv_matched == 0U) {
        return result;
    }

    // Invariant 1: walk back from deepest matched KV node to locate the deepest valid
    // (and atomically pinned, if a store is attached) state snapshot.
    std::int32_t chosen_node = 0;
    std::uint32_t chosen_depth = 0;
    StateSnapshotId chosen_snap = kInvalidStateSnapshotId;
    bool chosen_pinned = false;

    std::int32_t walk = kv_tail;
    std::uint32_t depth = kv_matched;
    while (walk > 0 && static_cast<std::size_t>(walk) < nodes_.size()) {
        auto& wn = nodes_[static_cast<std::size_t>(walk)];
        if (wn.state_snapshot_id != kInvalidStateSnapshotId) {
            if (snapshot_store == nullptr) {
                chosen_node = walk;
                chosen_depth = depth;
                chosen_snap = wn.state_snapshot_id;
                chosen_pinned = false;
                break;
            }
            if (snapshot_store->pin(wn.state_snapshot_id)) {
                chosen_node = walk;
                chosen_depth = depth;
                chosen_snap = wn.state_snapshot_id;
                chosen_pinned = true;
                break;
            }
            // Snapshot was evicted or invalid; clear stale reference and continue upward.
            wn.state_snapshot_id = kInvalidStateSnapshotId;
        }
        walk = wn.parent;
        if (depth > 0U) {
            --depth;
        }
    }

    // Release active refcounts on excess KV nodes strictly deeper than `chosen_node`.
    std::int32_t trim = kv_tail;
    while (trim != chosen_node && trim > 0 && static_cast<std::size_t>(trim) < nodes_.size()) {
        auto& tn = nodes_[static_cast<std::size_t>(trim)];
        if (tn.active_seq_refcount > 0U) {
            --tn.active_seq_refcount;
        }
        const std::int32_t next_parent = tn.parent;
        if (tn.active_seq_refcount == 0U && tn.child_count == 0U && !tn.in_lru) {
            lru_push_back(trim);
        }
        trim = next_parent;
    }

    if (chosen_node <= 0 || chosen_depth == 0U) {
        return result;
    }

    result.matched_blocks = chosen_depth;
    result.reused_tokens = chosen_depth * kKvBlockTokens;
    result.tail_node = chosen_node;
    result.snapshot_id = chosen_snap;
    result.snapshot_pinned = chosen_pinned;
    ++stats_.prefix_hits;
    stats_.cached_tokens_reused += static_cast<std::uint64_t>(result.reused_tokens);
    return result;
}

void RadixPrefixTree::set_node_state_snapshot(std::int32_t node_idx,
                                              StateSnapshotId snapshot_id) noexcept {
    if (node_idx <= 0 || static_cast<std::size_t>(node_idx) >= nodes_.size()) {
        return;
    }
    auto& n = nodes_[static_cast<std::size_t>(node_idx)];
    if (!n.in_use) {
        return;
    }
    n.state_snapshot_id = snapshot_id;
}

StateSnapshotId RadixPrefixTree::node_state_snapshot(std::int32_t node_idx) const noexcept {
    if (node_idx <= 0 || static_cast<std::size_t>(node_idx) >= nodes_.size()) {
        return kInvalidStateSnapshotId;
    }
    const auto& n = nodes_[static_cast<std::size_t>(node_idx)];
    return n.in_use ? n.state_snapshot_id : kInvalidStateSnapshotId;
}

void RadixPrefixTree::clear_state_snapshot(StateSnapshotId snapshot_id) noexcept {
    if (snapshot_id == kInvalidStateSnapshotId) {
        return;
    }
    for (std::size_t i = 1; i < nodes_.size(); ++i) {
        if (nodes_[i].in_use && nodes_[i].state_snapshot_id == snapshot_id) {
            nodes_[i].state_snapshot_id = kInvalidStateSnapshotId;
        }
    }
}

Status RadixPrefixTree::promote_full_block(std::int32_t parent_node,
                                           const std::int32_t* tokens_16,
                                           std::int32_t cand_phys_block,
                                           std::int32_t& out_node_idx,
                                           std::int32_t& out_shared_phys_block,
                                           bool& out_need_retain_cache,
                                           bool& out_dedup_duplicate) noexcept {
    out_node_idx = parent_node;
    out_shared_phys_block = cand_phys_block;
    out_need_retain_cache = false;
    out_dedup_duplicate = false;

    if (!tokens_16 || parent_node < 0 ||
        static_cast<std::size_t>(parent_node) >= nodes_.size() ||
        !nodes_[static_cast<std::size_t>(parent_node)].in_use) {
        return Status::InvalidArgument("Invalid parent node for RadixPrefixTree::promote_full_block");
    }

    const std::uint64_t h = hash_edge(parent_node, tokens_16);
    const std::int32_t existing = find_child(parent_node, h, tokens_16);
    if (existing > 0) {
        auto& en = nodes_[static_cast<std::size_t>(existing)];
        if (en.in_lru) {
            lru_remove(existing);
        }
        ++en.active_seq_refcount;
        out_node_idx = existing;
        out_shared_phys_block = en.phys_block;
        if (en.phys_block != cand_phys_block) {
            out_dedup_duplicate = true;
            ++stats_.deduplications;
        }
        return Status::Ok();
    }

    if (cand_phys_block < 0) {
        return Status::InvalidArgument("Invalid physical KV block for Radix promotion");
    }
    if (free_top_ == 0U) {
        return Status::NotFound("RadixPrefixTree node pool exhausted");
    }

    const std::int32_t idx = free_stack_[--free_top_];
    auto& pn = nodes_[static_cast<std::size_t>(parent_node)];
    if (parent_node > 0 && pn.in_lru) {
        lru_remove(parent_node);
    }
    ++pn.child_count;

    auto& nn = nodes_[static_cast<std::size_t>(idx)];
    nn = Node{};
    nn.in_use = true;
    nn.parent = parent_node;
    nn.phys_block = cand_phys_block;
    nn.edge_hash = h;
    std::memcpy(nn.tokens.data(), tokens_16, kKvBlockTokens * sizeof(std::int32_t));
    nn.active_seq_refcount = 1U;
    nn.child_count = 0U;
    nn.serial = next_serial_++;
    hash_insert(idx);

    ++stats_.promotions;
    ++stats_.cached_blocks;
    out_node_idx = idx;
    out_shared_phys_block = cand_phys_block;
    out_need_retain_cache = true;
    return Status::Ok();
}

void RadixPrefixTree::detach_sequence(std::int32_t tail_node) noexcept {
    std::int32_t cur = tail_node;
    while (cur > 0 && static_cast<std::size_t>(cur) < nodes_.size()) {
        auto& n = nodes_[static_cast<std::size_t>(cur)];
        if (!n.in_use) {
            break;
        }
        if (n.active_seq_refcount > 0U) {
            --n.active_seq_refcount;
        }
        const std::int32_t next_parent = n.parent;
        if (n.active_seq_refcount == 0U && n.child_count == 0U && !n.in_lru) {
            lru_push_back(cur);
        }
        cur = next_parent;
    }
}

void RadixPrefixTree::lru_move_to_front(std::int32_t node_idx) noexcept {
    if (node_idx <= 0 || node_idx >= static_cast<std::int32_t>(nodes_.size())) {
        return;
    }
    auto& n = nodes_[static_cast<std::size_t>(node_idx)];
    if (!n.in_lru || lru_head_ == node_idx) {
        return;
    }
    if (n.lru_prev >= 0) {
        nodes_[static_cast<std::size_t>(n.lru_prev)].lru_next = n.lru_next;
    }
    if (n.lru_next >= 0) {
        nodes_[static_cast<std::size_t>(n.lru_next)].lru_prev = n.lru_prev;
    } else {
        lru_tail_ = n.lru_prev;
    }
    n.lru_prev = -1;
    n.lru_next = lru_head_;
    if (lru_head_ >= 0) {
        nodes_[static_cast<std::size_t>(lru_head_)].lru_prev = node_idx;
    } else {
        lru_tail_ = node_idx;
    }
    lru_head_ = node_idx;
}

std::uint64_t RadixPrefixTree::node_serial(std::int32_t node_idx) const noexcept {
    if (node_idx < 0 || static_cast<std::size_t>(node_idx) >= nodes_.size()) return 0;
    const auto& n = nodes_[static_cast<std::size_t>(node_idx)];
    return n.in_use ? n.serial : 0;
}

bool RadixPrefixTree::node_alive(std::int32_t node_idx, std::uint64_t serial) const noexcept {
    if (node_idx < 0 || static_cast<std::size_t>(node_idx) >= nodes_.size() || serial == 0) {
        return false;
    }
    const auto& n = nodes_[static_cast<std::size_t>(node_idx)];
    return n.in_use && n.serial == serial;
}

void RadixPrefixTree::protect_sequence_tail(std::int32_t tail_node,
                                            std::uint32_t max_blocks,
                                            std::uint64_t until_step) noexcept {
    std::int32_t cur = tail_node;
    for (std::uint32_t i = 0; i < max_blocks && cur > 0; ++i) {
        if (static_cast<std::size_t>(cur) >= nodes_.size()) break;
        auto& n = nodes_[static_cast<std::size_t>(cur)];
        if (!n.in_use) break;
        if (n.protect_until_step < until_step) n.protect_until_step = until_step;
        cur = n.parent;
    }
}

void RadixPrefixTree::demote_sequence_tail(std::int32_t tail_node,
                                           std::uint32_t max_blocks) noexcept {
    std::int32_t cur = tail_node;
    for (std::uint32_t i = 0; i < max_blocks && cur > 0; ++i) {
        if (static_cast<std::size_t>(cur) >= nodes_.size()) break;
        auto& n = nodes_[static_cast<std::size_t>(cur)];
        if (!n.in_use) break;
        n.protect_until_step = 0;
        if (n.in_lru) lru_move_to_front(cur);
        cur = n.parent;
    }
}

bool RadixPrefixTree::evict_lru_one(std::int32_t& out_freed_phys_block,
                                    std::uint64_t now_step) noexcept {
    out_freed_phys_block = -1;
    if (lru_head_ <= 0) {
        return false;
    }
    std::int32_t victim = -1;
    std::int32_t scan = lru_head_;
    while (scan > 0) {
        const auto& sn = nodes_[static_cast<std::size_t>(scan)];
        if (sn.protect_until_step <= now_step) {
            victim = scan;
            break;
        }
        scan = sn.lru_next;
    }
    if (victim <= 0) victim = lru_head_;
    lru_remove(victim);
    hash_remove(victim);

    auto& vn = nodes_[static_cast<std::size_t>(victim)];
    out_freed_phys_block = vn.phys_block;
    const std::int32_t p = vn.parent;
    vn = Node{};
    free_stack_[free_top_++] = victim;
    if (stats_.cached_blocks > 0U) {
        --stats_.cached_blocks;
    }
    ++stats_.evictions;

    if (p > 0 && static_cast<std::size_t>(p) < nodes_.size()) {
        auto& pn = nodes_[static_cast<std::size_t>(p)];
        if (pn.child_count > 0U) {
            --pn.child_count;
        }
        if (pn.in_use && pn.active_seq_refcount == 0U && pn.child_count == 0U && !pn.in_lru) {
            lru_push_back(p);
        }
    }
    return true;
}

} // namespace udf::core
