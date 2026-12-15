#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <unordered_set>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#  include <dlfcn.h>
#endif

#include "udf/core/vram_arena.hpp"

namespace {

thread_local bool t_track_allocs = false;
std::atomic<std::size_t> g_tracked_alloc_count{0};
const void* g_self_fbase = nullptr;

struct AllocationScopeGuard {
    AllocationScopeGuard() {
#if defined(__unix__) || defined(__APPLE__)
        if (!g_self_fbase) {
            Dl_info info{};
            if (::dladdr(reinterpret_cast<const void*>(&g_tracked_alloc_count), &info) != 0) {
                g_self_fbase = info.dli_fbase;
            }
        }
#endif
        g_tracked_alloc_count.store(0, std::memory_order_relaxed);
        t_track_allocs = true;
    }
    ~AllocationScopeGuard() { t_track_allocs = false; }
    std::size_t count() const noexcept {
        return g_tracked_alloc_count.load(std::memory_order_relaxed);
    }
};

} // namespace

void* operator new(std::size_t sz) {
    if (t_track_allocs) {
#if defined(__unix__) || defined(__APPLE__)
        Dl_info info{};
        if (::dladdr(__builtin_return_address(0), &info) != 0 && info.dli_fbase == g_self_fbase) {
            g_tracked_alloc_count.fetch_add(1, std::memory_order_relaxed);
        }
#else
        g_tracked_alloc_count.fetch_add(1, std::memory_order_relaxed);
#endif
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void* operator new[](std::size_t sz) { return ::operator new(sz); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

void test_budget_parser_and_plan() {
    auto b8g = udf::core::parse_vram_budget_string("8G");
    assert(b8g.ok() && b8g.value() == 8ULL * 1024ULL * 1024ULL * 1024ULL);

    auto b6144 = udf::core::parse_vram_budget_string(" 6144MiB ");
    assert(b6144.ok() && b6144.value() == 6144ULL * 1024ULL * 1024ULL);

    auto bfrac = udf::core::parse_vram_budget_string("6.5GiB");
    assert(bfrac.ok() && bfrac.value() == (13ULL * 1024ULL * 1024ULL * 1024ULL) / 2ULL);

    auto braw = udf::core::parse_vram_budget_string("1048576");
    assert(braw.ok() && braw.value() == 1048576ULL);

    assert(!udf::core::parse_vram_budget_string("").ok());
    assert(!udf::core::parse_vram_budget_string("0M").ok());
    assert(!udf::core::parse_vram_budget_string("12TB").ok());
    assert(!udf::core::parse_vram_budget_string("1.5B").ok());

    // Dense plan uses 2 MiB pages.
    udf::core::ArenaBudgetInput dense_in;
    dense_in.hardware_safe_limit_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    dense_in.user_vram_budget_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    dense_in.resident_static_bytes = 5000ULL * 1024ULL * 1024ULL;
    dense_in.required_kv_bytes = 128ULL * 1024ULL * 1024ULL;
    dense_in.kv_block_bytes = 32ULL * 1024ULL;
    dense_in.expert_slot_bytes = 0;

    auto dplan = udf::core::ArenaBudgetPlan::compute(dense_in);
    assert(dplan.ok());
    assert(dplan.value().effective_budget_bytes == dense_in.user_vram_budget_bytes);
    assert(dplan.value().arena_page_bytes == 2ULL * 1024ULL * 1024ULL);
    assert(dplan.value().kv_blocks_per_page == 64U);
    assert(dplan.value().min_kv_pages == 64U);
    assert(dplan.value().hot_expert_capacity_slots == 0U);

    // MoE plan aligns single expert to 256 KiB (strict 1 expert = 1 ArenaPage, zero external frag).
    udf::core::ArenaBudgetInput moe_in;
    moe_in.hardware_safe_limit_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    moe_in.user_vram_budget_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    moe_in.resident_static_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    moe_in.required_kv_bytes = 256ULL * 1024ULL * 1024ULL;
    moe_in.kv_block_bytes = 32ULL * 1024ULL;
    moe_in.expert_slot_bytes = 4700ULL * 1024ULL; // 4700 KiB -> align_up 256 KiB = 4864 KiB
    moe_in.total_moe_experts = 2048U;

    auto mplan = udf::core::ArenaBudgetPlan::compute(moe_in);
    assert(mplan.ok());
    assert(mplan.value().arena_page_bytes == 4864ULL * 1024ULL);
    assert(mplan.value().kv_blocks_per_page == (4864ULL * 1024ULL) / (32ULL * 1024ULL));
    assert(mplan.value().hot_expert_capacity_slots > 0U);

    // Tight budget error check.
    udf::core::ArenaBudgetInput tight = dense_in;
    tight.user_vram_budget_bytes = 5050ULL * 1024ULL * 1024ULL; // Cannot fit 5000 + 128 MiB KV
    assert(!udf::core::ArenaBudgetPlan::compute(tight).ok());

    // Live-free clamping: untracked driver/CUDA allocations shrink the real ceiling;
    // keep the reserve bytes free so a tight arena cudaMalloc succeeds.
    constexpr std::uint64_t MiB = 1024ULL * 1024ULL;
    assert(udf::core::effective_budget_with_live_free(23486 * MiB, 19465 * MiB,
                                                      3828 * MiB, 256 * MiB) ==
           19465 * MiB + (3828 - 256) * MiB);
    assert(udf::core::effective_budget_with_live_free(7168 * MiB, 4455 * MiB,
                                                      23000 * MiB, 256 * MiB) ==
           7168 * MiB);
    assert(udf::core::effective_budget_with_live_free(8000 * MiB, 7000 * MiB,
                                                      100 * MiB, 256 * MiB) ==
           7000 * MiB);
    assert(udf::core::effective_budget_with_live_free(0, 7000 * MiB, 3000 * MiB,
                                                      256 * MiB) ==
           7000 * MiB + (3000 - 256) * MiB);
}

void test_lru2_scan_resistance_and_pin_protection() {
    udf::core::UnifiedVramArena arena;
    constexpr std::uint32_t kPages = 4;
    constexpr std::uint64_t kPageBytes = 512ULL * 1024ULL;
    constexpr std::uint64_t kKvBlockBytes = 32ULL * 1024ULL;
    assert(arena.initialize(kPages, kPageBytes, kKvBlockBytes).ok());

    bool hit = false;
    // Admit E0, E1, E2, E3. Promote E0 and E1 to K=2 hot status via a 2nd hit!
    auto p0 = arena.acquire_expert_slot(0, 1, hit);
    assert(p0.ok() && !hit);
    arena.set_promoting(p0.value(), false);

    auto p1 = arena.acquire_expert_slot(1, 2, hit);
    assert(p1.ok() && !hit);
    arena.set_promoting(p1.value(), false);

    auto p2 = arena.acquire_expert_slot(2, 3, hit);
    assert(p2.ok() && !hit);
    arena.set_promoting(p2.value(), false);

    auto p3 = arena.acquire_expert_slot(3, 4, hit);
    assert(p3.ok() && !hit);
    arena.set_promoting(p3.value(), false);

    // 2nd accesses for E0 and E1 raise their last_access_step[0] > 0.
    auto h0 = arena.acquire_expert_slot(0, 10, hit);
    assert(h0.ok() && hit);
    auto h1 = arena.acquire_expert_slot(1, 11, hit);
    assert(h1.ok() && hit);

    // Stream 100 one-time cold scan experts (steps 20..119): LRU-2 must keep E0 & E1 safe!
    for (int k = 100; k < 200; ++k) {
        auto s = arena.acquire_expert_slot(k, static_cast<std::uint64_t>(20 + (k - 100)), hit);
        assert(s.ok() && !hit);
        arena.set_promoting(s.value(), false);
        assert(arena.find_expert_page(0) >= 0);
        assert(arena.find_expert_page(1) >= 0);
    }

    // Now test Pin & STATE_PROMOTING eviction immunity: pin all but one page, alloc 1 KV block.
    arena.pin_page(p0.value());
    arena.pin_page(p1.value());
    // Find which page isn't p0, p1 and mark one promoting, leave only 1 evictable.
    std::uint32_t protected_count = 0;
    std::uint32_t evictable_page = 0;
    for (std::uint32_t p = 0; p < kPages; ++p) {
        auto info = arena.page_info(p);
        if (info.pin_refcount > 0) {
            ++protected_count;
            continue;
        }
        if (protected_count < 3) {
            arena.set_promoting(p, true);
            ++protected_count;
        } else {
            evictable_page = p;
        }
    }

    auto kv0 = arena.alloc_kv_block();
    assert(kv0.ok());
    assert(arena.page_info(evictable_page).state == udf::core::ArenaPageState::KvSlab);

    // Remaining 3 HotExpert pages are pinned or STATE_PROMOTING: KV needing another page must fail cleanly.
    for (std::uint32_t i = 1; i < arena.stats().kv_blocks_per_page; ++i) {
        assert(arena.alloc_kv_block().ok());
    }
    assert(!arena.alloc_kv_block().ok()); // All remaining expert pages are protected!

    // Clear promoting on one page -> KV borrow now succeeds by evicting that page.
    for (std::uint32_t p = 0; p < kPages; ++p) {
        if (arena.page_info(p).promoting) {
            arena.set_promoting(p, false);
            break;
        }
    }
    assert(arena.alloc_kv_block().ok());

    arena.unpin_page(p0.value());
    arena.unpin_page(p1.value());
}

void test_100k_stress_zero_alloc_and_zero_fragmentation() {
    udf::core::UnifiedVramArena arena;
    constexpr std::uint32_t kPages = 32;
    constexpr std::uint64_t kPageBytes = 512ULL * 1024ULL; // 16 KV blocks per page
    constexpr std::uint64_t kKvBlockBytes = 32ULL * 1024ULL;
    assert(arena.initialize(kPages, kPageBytes, kKvBlockBytes).ok());

    std::vector<std::uint32_t> live_kv_handles;
    live_kv_handles.reserve(kPages * 16U);
    std::vector<std::uint8_t> offset_seen(kPages * 16U, 0);

    std::uint64_t rng = 0x123456789ABCDEF0ULL;
    auto next_u32 = [&]() -> std::uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rng >> 32);
    };

    std::size_t tracked_allocs = 0;
    {
        AllocationScopeGuard guard;
        for (std::uint32_t step = 1; step <= 100000U; ++step) {
            const std::uint32_t r = next_u32() % 100U;
            if (r < 45U) {
                // Allocate KV block if space exists.
                if (live_kv_handles.size() < 256U) {
                    auto b = arena.alloc_kv_block();
                    if (b.ok()) {
                        const std::uint32_t h = b.value();
                        const std::uint64_t off = arena.kv_block_offset_bytes(h);
                        assert((off % kKvBlockBytes) == 0ULL);
                        const std::size_t slot = static_cast<std::size_t>(off / kKvBlockBytes);
                        assert(slot < offset_seen.size());
                        assert(offset_seen[slot] == 0);
                        offset_seen[slot] = 1;
                        live_kv_handles.push_back(h);
                    }
                }
            } else if (r < 75U) {
                // Free random live KV block -> verify slab returns cleanly when active_kv_blocks hits 0.
                if (!live_kv_handles.empty()) {
                    const std::size_t idx = next_u32() % live_kv_handles.size();
                    const std::uint32_t h = live_kv_handles[idx];
                    const std::uint64_t off = arena.kv_block_offset_bytes(h);
                    offset_seen[static_cast<std::size_t>(off / kKvBlockBytes)] = 0;
                    assert(arena.free_kv_block(h).ok());
                    live_kv_handles[idx] = live_kv_handles.back();
                    live_kv_handles.pop_back();
                }
            } else {
                // Acquire hot/cold expert slot in Arena.
                const std::int32_t exp_key = static_cast<std::int32_t>(next_u32() % 48U);
                bool hit = false;
                auto p = arena.acquire_expert_slot(exp_key, step, hit);
                if (p.ok() && !hit) {
                    arena.set_promoting(p.value(), false);
                }
            }

            if ((step % 500U) == 0U) {
                arena.decay_frequencies();
            }

            const auto st = arena.stats();
            assert(st.external_fragmentation_bytes == 0ULL);
            assert(st.free_pages + st.hot_expert_pages + st.kv_slab_pages == kPages);
            assert(st.active_kv_blocks == live_kv_handles.size());
        }

        // Return all remaining KV blocks and verify 100% slab reclamation in 0 us (no leaks).
        for (std::uint32_t h : live_kv_handles) {
            assert(arena.free_kv_block(h).ok());
        }
        live_kv_handles.clear();

        const auto end_st = arena.stats();
        assert(end_st.active_kv_blocks == 0U);
        assert(end_st.kv_slab_pages == 0U);
        assert(end_st.free_pages + end_st.hot_expert_pages == kPages);
        assert(end_st.evictions > 0ULL);

        tracked_allocs = guard.count();
    }
    assert(tracked_allocs == 0ULL);
}

} // namespace

int main() {
    test_budget_parser_and_plan();
    test_lru2_scan_resistance_and_pin_protection();
    test_100k_stress_zero_alloc_and_zero_fragmentation();
    std::cout << "[PASS] test_vram_arena\n";
    return 0;
}
