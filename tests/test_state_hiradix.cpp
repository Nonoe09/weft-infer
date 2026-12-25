#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "udf/core/execution_spec.hpp"
#include "udf/core/radix_cache.hpp"
#include "udf/core/recurrent_state.hpp"

using namespace udf::core;

namespace {

std::vector<std::int32_t> make_tokens(std::uint32_t count, std::int32_t seed = 100) {
    std::vector<std::int32_t> toks(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        toks[i] = seed + static_cast<std::int32_t>(i);
    }
    return toks;
}

std::vector<std::uint8_t> make_state_bytes(std::size_t size, std::uint8_t tag) {
    std::vector<std::uint8_t> buf(size);
    for (std::size_t i = 0; i < size; ++i) {
        buf[i] = static_cast<std::uint8_t>((tag + i) & 0xFFU);
    }
    return buf;
}

/// Helper: promotes `num_tokens / 16` full blocks into `tree`, returning the node index
/// at the end of every full block (`nodes[lb]` is the node ending at `(lb + 1) * 16`).
std::vector<std::int32_t> promote_chain(RadixPrefixTree& tree,
                                        const std::vector<std::int32_t>& tokens,
                                        std::int32_t phys_base = 1) {
    const std::uint32_t full_blocks =
        static_cast<std::uint32_t>(tokens.size()) / kKvBlockTokens;
    std::vector<std::int32_t> block_nodes;
    block_nodes.reserve(full_blocks);
    std::int32_t parent = 0;
    for (std::uint32_t lb = 0; lb < full_blocks; ++lb) {
        std::int32_t out_node = 0;
        std::int32_t shared_phys = -1;
        bool need_retain = false;
        bool dedup = false;
        const Status st = tree.promote_full_block(
            parent,
            tokens.data() + static_cast<std::size_t>(lb) * kKvBlockTokens,
            phys_base + static_cast<std::int32_t>(lb),
            out_node,
            shared_phys,
            need_retain,
            dedup);
        assert(st.ok());
        block_nodes.push_back(out_node);
        parent = out_node;
    }
    tree.detach_sequence(parent);
    return block_nodes;
}

// Scenario 1: Pure Transformer zero regression (`require_state_snapshot == false`).
void test_pure_transformer_zero_regression() {
    RadixPrefixTree tree;
    assert(tree.initialize(256U).ok());

    const auto tokens = make_tokens(1024U + 1U, 1000);
    const auto nodes = promote_chain(tree, tokens, 10);
    assert(nodes.size() == 64U);

    std::vector<std::int32_t> phys_a(128, -1);
    std::int32_t tail_a = -1;
    const std::uint32_t matched_a = tree.match_prefix(
        tokens.data(), static_cast<std::uint32_t>(tokens.size()),
        phys_a.data(), static_cast<std::uint32_t>(phys_a.size()), tail_a);
    assert(matched_a == 64U);
    assert(tail_a == nodes.back());
    tree.detach_sequence(tail_a);

    std::vector<std::int32_t> phys_b(128, -1);
    const HybridPrefixMatch hm = tree.match_prefix_hybrid(
        tokens.data(), static_cast<std::uint32_t>(tokens.size()),
        phys_b.data(), static_cast<std::uint32_t>(phys_b.size()),
        /*require_state_snapshot=*/false, nullptr);
    assert(hm.matched_blocks == matched_a);
    assert(hm.reused_tokens == 1024U);
    assert(hm.tail_node == tail_a);
    assert(hm.snapshot_id == kInvalidStateSnapshotId);
    assert(!hm.snapshot_pinned);
    for (std::uint32_t i = 0; i < matched_a; ++i) {
        assert(phys_a[i] == phys_b[i]);
    }
    tree.detach_sequence(hm.tail_node);
    std::cout << "[PASS] test_pure_transformer_zero_regression\n";
}

// Scenario 2: Invariant 1 minimum safe truncation (1024 KV, snapshot only at 512).
void test_invariant1_min_safe_truncation() {
    RadixPrefixTree tree;
    assert(tree.initialize(256U).ok());

    StateSnapshotStore store;
    assert(store.initialize(1024U * 1024U).ok());

    const auto tokens = make_tokens(1024U + 1U, 2000);
    const auto nodes = promote_chain(tree, tokens, 100);
    assert(nodes.size() == 64U);

    // Only attach a valid state snapshot at token 512 (block index 31 => 32 full blocks).
    const auto state_512 = make_state_bytes(4096U, 0x5A);
    const auto snap_res = store.store(state_512.data(), state_512.size(), 512U);
    assert(snap_res.ok());
    const StateSnapshotId snap_512 = snap_res.value();
    const std::int32_t node_512 = nodes[31];
    tree.set_node_state_snapshot(node_512, snap_512);

    std::vector<std::int32_t> phys(128, -1);
    const HybridPrefixMatch hm = tree.match_prefix_hybrid(
        tokens.data(), static_cast<std::uint32_t>(tokens.size()),
        phys.data(), static_cast<std::uint32_t>(phys.size()),
        /*require_state_snapshot=*/true, &store);

    assert(hm.matched_blocks == 32U);
    assert(hm.reused_tokens == 512U);
    assert(hm.tail_node == node_512);
    assert(hm.snapshot_id == snap_512);
    assert(hm.snapshot_pinned);
    assert(store.pin_count(snap_512) == 1U);
    assert(tree.stats().cached_tokens_reused == 512U);

    // Verify excess KV block 63 had its refcount rolled back and is evictable while 512 is pinned.
    std::int32_t evicted_phys = -1;
    assert(tree.evict_lru_one(evicted_phys, 1U));
    assert(evicted_phys == 100 + 63);

    assert(store.unpin(snap_512));
    assert(store.pin_count(snap_512) == 0U);
    tree.detach_sequence(hm.tail_node);
    std::cout << "[PASS] test_invariant1_min_safe_truncation\n";
}

class TrackingAllocator final : public SnapshotAllocator {
public:
    std::size_t alloc_calls = 0;
    std::size_t free_calls = 0;
    void* allocate(std::size_t bytes, std::size_t alignment) override {
        ++alloc_calls;
        const std::size_t eff_align = alignment < sizeof(void*) ? sizeof(void*) : alignment;
        return ::operator new(bytes, std::align_val_t{eff_align}, std::nothrow);
    }
    void deallocate(void* ptr, std::size_t /*bytes*/) noexcept override {
        if (ptr != nullptr) {
            ++free_calls;
            ::operator delete(ptr, std::align_val_t{StateSnapshotStore::kDefaultBufferAlignment});
        }
    }
};

// Scenario 3: Safe fallback after LRU eviction + pin protection.
void test_lru_eviction_fallback_and_pin_protection() {
    TrackingAllocator alloc;
    RadixPrefixTree tree;
    assert(tree.initialize(256U).ok());

    constexpr std::size_t kSnapSize = 1024U;
    // Budget fits exactly 2 snapshots (2048 bytes).
    StateSnapshotStore store;
    assert(store.initialize(kSnapSize * 2U, &alloc).ok());

    const auto tokens = make_tokens(1024U + 1U, 3000);
    const auto nodes = promote_chain(tree, tokens, 1);

    const auto s256 = make_state_bytes(kSnapSize, 0x11);
    const auto s512 = make_state_bytes(kSnapSize, 0x22);
    const auto r256 = store.store(s256.data(), s256.size(), 256U);
    const auto r512 = store.store(s512.data(), s512.size(), 512U);
    assert(r256.ok() && r512.ok());
    const StateSnapshotId snap_256 = r256.value();
    const StateSnapshotId snap_512 = r512.value();
    tree.set_node_state_snapshot(nodes[15], snap_256); // 16 * 16 = 256
    tree.set_node_state_snapshot(nodes[31], snap_512); // 32 * 16 = 512

    // Pin 512 and try to evict everything -> 512 MUST survive, only 256 is evicted.
    assert(store.pin(snap_512));
    std::vector<StateSnapshotId> evicted;
    const std::size_t reclaimed = store.evict_lru_until(kSnapSize * 2U, &evicted);
    assert(reclaimed == kSnapSize);
    assert(evicted.size() == 1U && evicted[0] == snap_256);
    assert(store.contains(snap_512));
    assert(!store.contains(snap_256));
    assert(store.stats().pinned_evict_skips >= 1U);

    // Unpin 512 and store a new unrelated snapshot at 768 -> forces eviction of 512.
    assert(store.unpin(snap_512));
    const auto s768 = make_state_bytes(kSnapSize, 0x33);
    const auto s1024 = make_state_bytes(kSnapSize, 0x44);
    assert(store.store(s768.data(), s768.size(), 768U).ok());
    assert(store.store(s1024.data(), s1024.size(), 1024U).ok());
    assert(!store.contains(snap_512));

    // Querying without manual clear_state_snapshot MUST safely skip stale IDs and return 0.
    std::vector<std::int32_t> phys(128, -1);
    const HybridPrefixMatch miss = tree.match_prefix_hybrid(
        tokens.data(), static_cast<std::uint32_t>(tokens.size()),
        phys.data(), static_cast<std::uint32_t>(phys.size()),
        /*require_state_snapshot=*/true, &store);
    assert(miss.matched_blocks == 0U);
    assert(miss.reused_tokens == 0U);
    assert(miss.snapshot_id == kInvalidStateSnapshotId);
    assert(!miss.snapshot_pinned);
    assert(tree.node_state_snapshot(nodes[31]) == kInvalidStateSnapshotId);

    // Re-attach a fresh snapshot at 256 only, keep stale ID at 512 -> must fall back to 256.
    const auto r256_new = store.store(s256.data(), s256.size(), 256U);
    assert(r256_new.ok());
    tree.set_node_state_snapshot(nodes[15], r256_new.value());
    tree.set_node_state_snapshot(nodes[31], snap_512); // intentionally dangling ID
    const HybridPrefixMatch fallback = tree.match_prefix_hybrid(
        tokens.data(), static_cast<std::uint32_t>(tokens.size()),
        phys.data(), static_cast<std::uint32_t>(phys.size()),
        /*require_state_snapshot=*/true, &store);
    assert(fallback.matched_blocks == 16U);
    assert(fallback.reused_tokens == 256U);
    assert(fallback.snapshot_id == r256_new.value());
    assert(fallback.snapshot_pinned);
    assert(store.unpin(fallback.snapshot_id));
    tree.detach_sequence(fallback.tail_node);

    store.clear();
    assert(alloc.alloc_calls == alloc.free_calls);
    std::cout << "[PASS] test_lru_eviction_fallback_and_pin_protection\n";
}

// Scenario 4: <think> stripping multi-turn rollback simulation.
void test_think_strip_multi_turn_rollback() {
    RadixPrefixTree tree;
    assert(tree.initialize(1024U).ok());

    StateSnapshotStore store;
    assert(store.initialize(4ULL * 1024ULL * 1024ULL).ok());

    SnapshotTriggerPolicy policy(512U, /*block_persist_inside_think=*/true);
    policy.reset(0U);

    // Turn 1: 4096-token prefix with periodic stride snapshots every 512 tokens.
    const auto prefix_4096 = make_tokens(4096U, 5000);
    const auto nodes = promote_chain(tree, prefix_4096, 1);
    assert(nodes.size() == 256U);

    std::uint32_t stride_snaps = 0;
    for (std::uint32_t pos = 16U; pos <= 4096U; pos += 16U) {
        const auto d = policy.on_prefill_progress(pos);
        if (d.should_snapshot) {
            assert(d.reason == SnapshotTriggerReason::PeriodicStride);
            assert(d.allow_persistent_snapshot);
            assert(d.aligned_token_pos % kKvBlockTokens == 0U);
            const auto payload = make_state_bytes(512U, static_cast<std::uint8_t>(pos / 16U));
            const auto sr = store.store(payload.data(), payload.size(), d.aligned_token_pos);
            assert(sr.ok());
            tree.set_node_state_snapshot(nodes[d.aligned_token_pos / kKvBlockTokens - 1U],
                                         sr.value());
            ++stride_snaps;
        }
    }
    assert(stride_snaps == 8U); // 512, 1024, ..., 4096

    // Turn 1 emits non-aligned `<think>` at token 4101 -> floors strictly to 4096.
    const auto enter_d = policy.on_enter_think(4101U);
    assert(enter_d.aligned_token_pos == 4096U);
    assert(enter_d.allow_persistent_snapshot);
    assert(policy.in_thinking());
    assert(!policy.persist_allowed());

    // Generate 1024 thinking tokens: NO persistent snapshots allowed inside `<think>`.
    for (std::uint32_t pos = 4112U; pos <= 5120U; pos += 16U) {
        const auto d = policy.on_prefill_progress(pos);
        assert(!d.should_snapshot);
        assert(!d.allow_persistent_snapshot);
    }

    // Exit `</think>` and emit 128 visible answer tokens.
    policy.on_exit_think(5120U);
    assert(!policy.in_thinking());
    assert(policy.persist_allowed());

    // Turn 2: strips `<think>` and sends `4096 + 128 visible + 64 new question`.
    std::vector<std::int32_t> turn2 = prefix_4096;
    const auto visible_128 = make_tokens(128U, 90000);
    const auto new_q_64 = make_tokens(64U, 95000);
    turn2.insert(turn2.end(), visible_128.begin(), visible_128.end());
    turn2.insert(turn2.end(), new_q_64.begin(), new_q_64.end());

    std::vector<std::int32_t> phys(512, -1);
    const HybridPrefixMatch hm = tree.match_prefix_hybrid(
        turn2.data(), static_cast<std::uint32_t>(turn2.size()),
        phys.data(), static_cast<std::uint32_t>(phys.size()),
        /*require_state_snapshot=*/true, &store);

    assert(hm.matched_blocks == 256U);
    assert(hm.reused_tokens == 4096U);
    assert(hm.snapshot_pinned);
    const std::uint32_t remaining_prefill =
        static_cast<std::uint32_t>(turn2.size()) - hm.reused_tokens;
    assert(remaining_prefill == 128U + 64U);

    assert(store.unpin(hm.snapshot_id));
    tree.detach_sequence(hm.tail_node);
    std::cout << "[PASS] test_think_strip_multi_turn_rollback\n";
}

// Scenario 5: 4-concurrent Agent branching sharing the same 2048-token prefix snapshot.
void test_four_concurrent_agent_branches() {
    RadixPrefixTree tree;
    assert(tree.initialize(512U).ok());

    StateSnapshotStore store;
    assert(store.initialize(1024U * 1024U).ok());

    RecurrentStateSlotPool pool;
    assert(pool.initialize(4U).ok());

    const auto shared_2048 = make_tokens(2048U, 7000);
    const auto nodes = promote_chain(tree, shared_2048, 1);
    assert(nodes.size() == 128U);

    const auto snap_bytes = make_state_bytes(2048U, 0xAB);
    const auto snap_res = store.store(snap_bytes.data(), snap_bytes.size(), 2048U);
    assert(snap_res.ok());
    const StateSnapshotId snap_2048 = snap_res.value();
    tree.set_node_state_snapshot(nodes.back(), snap_2048);

    std::vector<std::vector<std::uint8_t>> device_slots(4, std::vector<std::uint8_t>(2048U, 0));
    std::int32_t slot_ids[4] = {-1, -1, -1, -1};
    HybridPrefixMatch matches[4];
    std::vector<std::int32_t> phys(256, -1);

    for (int i = 0; i < 4; ++i) {
        std::vector<std::int32_t> req = shared_2048;
        const auto suffix = make_tokens(64U, 80000 + i * 1000);
        req.insert(req.end(), suffix.begin(), suffix.end());

        matches[i] = tree.match_prefix_hybrid(
            req.data(), static_cast<std::uint32_t>(req.size()),
            phys.data(), static_cast<std::uint32_t>(phys.size()),
            /*require_state_snapshot=*/true, &store);
        assert(matches[i].reused_tokens == 2048U);
        assert(matches[i].snapshot_id == snap_2048);
        assert(matches[i].snapshot_pinned);

        slot_ids[i] = pool.acquire_slot();
        assert(slot_ids[i] >= 0 && slot_ids[i] < 4);
    }

    assert(store.pin_count(snap_2048) == 4U);
    assert(pool.active_count() == 4U);
    assert(pool.acquire_slot() == -1); // Pool full.

    // Restore immutable snapshot into each distinct slot and mutate independently.
    const auto view = store.get(snap_2048);
    assert(view.has_value());
    for (int i = 0; i < 4; ++i) {
        auto& dst = device_slots[static_cast<std::size_t>(slot_ids[i])];
        std::memcpy(dst.data(), view->data, view->size);
        dst[0] = static_cast<std::uint8_t>(0xD0 + i);
        assert(store.unpin(matches[i].snapshot_id));
        tree.detach_sequence(matches[i].tail_node);
    }

    // Verify zero cross-slot corruption and immutable snapshot intact.
    assert(store.pin_count(snap_2048) == 0U);
    const auto check_view = store.get(snap_2048);
    assert(check_view.has_value());
    assert(check_view->data[0] == 0xAB);
    for (int i = 0; i < 4; ++i) {
        assert(device_slots[static_cast<std::size_t>(slot_ids[i])][0] ==
               static_cast<std::uint8_t>(0xD0 + i));
        pool.release_slot(slot_ids[i]);
    }
    assert(pool.active_count() == 0U);
    std::cout << "[PASS] test_four_concurrent_agent_branches\n";
}

// Scenario 6: RecurrentStateLayout & RecurrentStateSlotPool boundaries.
void test_layout_and_slot_pool_boundaries() {
    auto build_hybrid_spec = [](std::uint32_t linear_count,
                                std::uint32_t attn_count,
                                LayerAttnKind attn_kind,
                                std::uint64_t state_bytes_per_layer) {
        ModelExecutionSpec spec;
        std::int32_t slot = 0;
        std::int32_t kv_group = 0;
        const std::uint32_t total = linear_count + attn_count;
        for (std::uint32_t i = 0; i < total; ++i) {
            LayerSpec ls;
            if ((i + 1U) % 4U == 0U && kv_group < static_cast<std::int32_t>(attn_count)) {
                ls.attn_kind = attn_kind;
                ls.kv_role = KvRole::ProduceAndConsume;
                ls.kv_group_id = kv_group++;
                ls.state_slot_idx = -1;
                ls.state_bytes_per_seq = 0ULL;
            } else {
                ls.attn_kind = LayerAttnKind::LinearRecurrent;
                ls.kv_role = KvRole::None;
                ls.kv_group_id = -1;
                ls.state_slot_idx = slot++;
                ls.state_bytes_per_seq = state_bytes_per_layer;
            }
            spec.layers.push_back(ls);
        }
        assert(spec.validate().ok());
        assert(spec.num_linear_recurrent_layers() == linear_count);
        return spec;
    };

    // Qwen3.5-9B shape: 24 linear + 8 full attention.
    const auto spec_24_8 = build_hybrid_spec(24U, 8U, LayerAttnKind::FullAttention,
                                             16ULL * 1024ULL + 128ULL * 1024ULL);
    std::vector<std::uint64_t> conv_24(24U, 16ULL * 1024ULL);
    const auto lay_24_res = RecurrentStateLayout::from_execution_spec(
        spec_24_8, RecurrentStateLayout::kDefaultAlignmentBytes, conv_24);
    assert(lay_24_res.ok());
    const auto& lay_24 = lay_24_res.value();
    assert(lay_24.num_state_layers() == 24U);
    assert(lay_24.total_bytes_per_seq == 24ULL * (16ULL * 1024ULL + 128ULL * 1024ULL));
    assert(lay_24.total_pool_bytes(4U) == 4ULL * lay_24.total_bytes_per_seq);
    const auto* slot0 = lay_24.find_by_slot(0);
    assert(slot0 != nullptr && slot0->conv_offset == 0ULL &&
           slot0->conv_bytes == 16ULL * 1024ULL &&
           slot0->ssm_offset == 16ULL * 1024ULL &&
           slot0->ssm_bytes == 128ULL * 1024ULL);

    // Qwen4-35B-A3B shape: 30 linear + 10 sparse attention.
    const auto spec_30_10 = build_hybrid_spec(30U, 10U, LayerAttnKind::SparseAttention,
                                              20ULL * 1024ULL + 256ULL * 1024ULL);
    std::vector<std::uint64_t> conv_30(30U, 20ULL * 1024ULL);
    const auto lay_30_res = RecurrentStateLayout::from_execution_spec(
        spec_30_10, RecurrentStateLayout::kDefaultAlignmentBytes, conv_30);
    assert(lay_30_res.ok());
    const auto& lay_30 = lay_30_res.value();
    assert(lay_30.num_state_layers() == 30U);
    assert(lay_30.total_bytes_per_seq == 30ULL * (20ULL * 1024ULL + 256ULL * 1024ULL));
    assert(lay_30.find_by_slot(29) != nullptr);
    assert(lay_30.find_by_slot(30) == nullptr);

    // Slot pool boundary checks.
    RecurrentStateSlotPool pool;
    assert(!pool.initialize(0U).ok());
    assert(pool.initialize(3U).ok());
    assert(pool.capacity() == 3U && pool.free_count() == 3U && pool.active_count() == 0U);
    const std::int32_t s0 = pool.acquire_slot();
    const std::int32_t s1 = pool.acquire_slot();
    const std::int32_t s2 = pool.acquire_slot();
    assert(s0 >= 0 && s1 >= 0 && s2 >= 0);
    assert(s0 != s1 && s1 != s2 && s0 != s2);
    assert(pool.acquire_slot() == -1);
    assert(pool.is_active(s1));
    pool.release_slot(s1);
    assert(!pool.is_active(s1));
    assert(pool.active_count() == 2U && pool.free_count() == 1U);
    const std::int32_t s_reused = pool.acquire_slot();
    assert(s_reused == s1);
    pool.release_slot(s0);
    pool.release_slot(s_reused);
    pool.release_slot(s2);
    assert(pool.active_count() == 0U && pool.free_count() == 3U);
    std::cout << "[PASS] test_layout_and_slot_pool_boundaries\n";
}

} // namespace

int main() {
    test_pure_transformer_zero_regression();
    test_invariant1_min_safe_truncation();
    test_lru_eviction_fallback_and_pin_protection();
    test_think_strip_multi_turn_rollback();
    test_four_concurrent_agent_branches();
    test_layout_and_slot_pool_boundaries();
    std::cout << "ALL test_state_hiradix PASSED\n";
    return 0;
}
