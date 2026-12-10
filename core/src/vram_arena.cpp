#include "udf/core/vram_arena.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <sstream>

namespace udf::core {

namespace {

std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t alignment) noexcept {
    if (alignment == 0) {
        return value;
    }
    const std::uint64_t rem = value % alignment;
    return (rem == 0) ? value : (value + (alignment - rem));
}

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

} // namespace

Result<std::uint64_t> parse_vram_budget_string(const std::string& raw) {
    std::size_t begin = 0;
    while (begin < raw.size() && std::isspace(static_cast<unsigned char>(raw[begin]))) {
        ++begin;
    }
    std::size_t end = raw.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(raw[end - 1]))) {
        --end;
    }
    if (begin == end) {
        return Status::InvalidArgument("Empty VRAM budget specification");
    }

    const std::string trimmed = raw.substr(begin, end - begin);
    std::size_t idx = 0;
    bool seen_digit = false;
    bool seen_dot = false;
    while (idx < trimmed.size()) {
        const unsigned char c = static_cast<unsigned char>(trimmed[idx]);
        if (std::isdigit(c)) {
            seen_digit = true;
            ++idx;
        } else if (c == '.' && !seen_dot) {
            seen_dot = true;
            ++idx;
        } else {
            break;
        }
    }
    if (!seen_digit) {
        return Status::InvalidArgument("Invalid VRAM budget number: " + raw);
    }

    const std::string num_str = trimmed.substr(0, idx);
    std::string unit = to_lower_ascii(trimmed.substr(idx));
    // Trim any whitespace between number and unit.
    while (!unit.empty() && std::isspace(static_cast<unsigned char>(unit.front()))) {
        unit.erase(unit.begin());
    }

    std::uint64_t mult = 1ULL;
    if (unit.empty() || unit == "b") {
        mult = 1ULL;
    } else if (unit == "k" || unit == "kb" || unit == "kib") {
        mult = 1024ULL;
    } else if (unit == "m" || unit == "mb" || unit == "mib") {
        mult = 1024ULL * 1024ULL;
    } else if (unit == "g" || unit == "gb" || unit == "gib") {
        mult = 1024ULL * 1024ULL * 1024ULL;
    } else {
        return Status::InvalidArgument("Unknown VRAM budget unit '" + trimmed.substr(idx) +
                                       "' (expected B, KiB/K, MiB/M, or GiB/G)");
    }

    std::uint64_t bytes = 0;
    if (!seen_dot) {
        std::uint64_t val = 0;
        for (char ch : num_str) {
            const std::uint64_t d = static_cast<std::uint64_t>(ch - '0');
            if (val > (std::numeric_limits<std::uint64_t>::max() - d) / 10ULL) {
                return Status::InvalidArgument("VRAM budget overflows uint64: " + raw);
            }
            val = val * 10ULL + d;
        }
        if (val > std::numeric_limits<std::uint64_t>::max() / mult) {
            return Status::InvalidArgument("VRAM budget overflows uint64: " + raw);
        }
        bytes = val * mult;
    } else {
        if (mult == 1ULL) {
            return Status::InvalidArgument("Fractional byte count is invalid: " + raw);
        }
        char* endp = nullptr;
        const double val = std::strtod(num_str.c_str(), &endp);
        if (endp == num_str.c_str() || !std::isfinite(val) || val <= 0.0) {
            return Status::InvalidArgument("Invalid fractional VRAM budget: " + raw);
        }
        const double scaled = val * static_cast<double>(mult);
        if (scaled >= static_cast<double>(std::numeric_limits<std::uint64_t>::max())) {
            return Status::InvalidArgument("VRAM budget overflows uint64: " + raw);
        }
        bytes = static_cast<std::uint64_t>(scaled);
    }

    if (bytes == 0) {
        return Status::InvalidArgument("VRAM budget must be > 0 bytes");
    }
    return bytes;
}

Result<ArenaBudgetPlan> ArenaBudgetPlan::compute(const ArenaBudgetInput& input) {
    if (input.kv_block_bytes == 0) {
        return Status::InvalidArgument("ArenaBudgetInput::kv_block_bytes must be > 0");
    }

    ArenaBudgetPlan plan;
    if (input.hardware_safe_limit_bytes > 0 && input.user_vram_budget_bytes > 0) {
        plan.effective_budget_bytes =
            std::min(input.hardware_safe_limit_bytes, input.user_vram_budget_bytes);
    } else if (input.user_vram_budget_bytes > 0) {
        plan.effective_budget_bytes = input.user_vram_budget_bytes;
    } else {
        plan.effective_budget_bytes = input.hardware_safe_limit_bytes;
    }

    if (input.expert_slot_bytes > 0) {
        // Guarantee strict 1-expert = 1-ArenaPage (no multi-page external fragmentation).
        plan.arena_page_bytes =
            std::max(align_up_u64(input.expert_slot_bytes, kArenaExpertAlignBytes),
                     input.kv_block_bytes);
    } else {
        plan.arena_page_bytes =
            std::max(kArenaDefaultDensePageBytes, align_up_u64(input.kv_block_bytes, 256ULL));
    }

    plan.kv_blocks_per_page = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1ULL, plan.arena_page_bytes / input.kv_block_bytes));

    const std::uint64_t needed_blocks =
        (input.required_kv_bytes + input.kv_block_bytes - 1ULL) / input.kv_block_bytes;
    plan.min_kv_pages = static_cast<std::uint32_t>(
        (needed_blocks + plan.kv_blocks_per_page - 1ULL) / plan.kv_blocks_per_page);
    if (plan.min_kv_pages == 0) {
        plan.min_kv_pages = 1;
    }

    const std::uint64_t min_arena_bytes =
        static_cast<std::uint64_t>(plan.min_kv_pages) * plan.arena_page_bytes;

    if (plan.effective_budget_bytes > 0) {
        if (input.resident_static_bytes > plan.effective_budget_bytes ||
            input.resident_static_bytes + min_arena_bytes > plan.effective_budget_bytes) {
            std::ostringstream oss;
            oss << "Requested static weights+scratch+KV ("
                << ((input.resident_static_bytes + min_arena_bytes) / (1024ULL * 1024ULL))
                << " MiB, resident=" << (input.resident_static_bytes / (1024ULL * 1024ULL))
                << " MiB + arena_min=" << (min_arena_bytes / (1024ULL * 1024ULL))
                << " MiB) exceeds effective VRAM budget ("
                << (plan.effective_budget_bytes / (1024ULL * 1024ULL)) << " MiB)";
            return Status::InvalidArgument(oss.str());
        }
        const std::uint64_t arena_headroom =
            plan.effective_budget_bytes - input.resident_static_bytes;
        plan.budget_total_pages =
            static_cast<std::uint32_t>(arena_headroom / plan.arena_page_bytes);
    } else {
        plan.budget_total_pages = plan.min_kv_pages;
    }

    if (input.expert_slot_bytes > 0 && plan.budget_total_pages > plan.min_kv_pages) {
        const std::uint32_t spare = plan.budget_total_pages - plan.min_kv_pages;
        plan.hot_expert_capacity_slots =
            (input.total_moe_experts > 0) ? std::min(spare, input.total_moe_experts) : spare;
    } else {
        plan.hot_expert_capacity_slots = 0;
    }

    // In 3A, KV Pool uses contiguous Arena backing up to min_kv_pages; when MoE experts are
    // later hosted directly in the same Arena (3B), reserve space bounded by budget_total_pages.
    plan.prealloc_arena_pages = plan.min_kv_pages;
    return plan;
}

Status UnifiedVramArena::initialize(std::uint32_t total_pages,
                                    std::uint64_t page_bytes,
                                    std::uint64_t kv_block_bytes,
                                    float freq_decay) {
    if (total_pages == 0 || page_bytes == 0 || kv_block_bytes == 0) {
        return Status::InvalidArgument("Arena dimensions must be > 0");
    }
    if (kv_block_bytes > page_bytes) {
        return Status::InvalidArgument("kv_block_bytes cannot exceed arena page_bytes");
    }
    if (!(freq_decay > 0.0f && freq_decay <= 1.0f)) {
        return Status::InvalidArgument("freq_decay must be in (0, 1]");
    }

    total_pages_ = total_pages;
    page_bytes_ = page_bytes;
    kv_block_bytes_ = kv_block_bytes;
    kv_blocks_per_page_ = static_cast<std::uint32_t>(page_bytes / kv_block_bytes);
    freq_decay_ = freq_decay;

    states_.assign(total_pages_, ArenaPageState::Free);
    promoting_.assign(total_pages_, 0);
    pin_counts_.assign(total_pages_, 0);
    free_stack_.resize(total_pages_);

    kv_active_blocks_.assign(total_pages_, 0);
    kv_sub_bump_.assign(total_pages_, 0);
    kv_sub_free_head_.assign(total_pages_, -1);
    kv_partial_prev_.assign(total_pages_, -1);
    kv_partial_next_.assign(total_pages_, -1);

    const std::size_t total_sub_slots =
        static_cast<std::size_t>(total_pages_) * kv_blocks_per_page_;
    kv_sub_next_.assign(total_sub_slots, -1);
    kv_sub_allocated_.assign(total_sub_slots, 0);

    hot_meta_.assign(total_pages_, HotEntry{});
    active_hot_pages_.reserve(total_pages_);

    // Power-of-2 open-addressed hash table >= 2 * total_pages (zero dynamic allocs later).
    std::uint32_t cap = 8;
    while (cap < total_pages_ * 2U) {
        cap <<= 1U;
    }
    hash_keys_.assign(cap, -1);
    hash_pages_.assign(cap, 0);
    hash_mask_ = cap - 1U;

    reset();
    return Status::Ok();
}

void UnifiedVramArena::reset() noexcept {
    std::fill(states_.begin(), states_.end(), ArenaPageState::Free);
    std::fill(promoting_.begin(), promoting_.end(), 0);
    std::fill(pin_counts_.begin(), pin_counts_.end(), 0);
    for (std::uint32_t i = 0; i < total_pages_; ++i) {
        free_stack_[i] = total_pages_ - 1U - i;
    }
    free_top_ = total_pages_;

    std::fill(kv_active_blocks_.begin(), kv_active_blocks_.end(), 0);
    std::fill(kv_sub_bump_.begin(), kv_sub_bump_.end(), 0);
    std::fill(kv_sub_free_head_.begin(), kv_sub_free_head_.end(), -1);
    std::fill(kv_partial_prev_.begin(), kv_partial_prev_.end(), -1);
    std::fill(kv_partial_next_.begin(), kv_partial_next_.end(), -1);
    kv_partial_head_ = -1;
    std::fill(kv_sub_next_.begin(), kv_sub_next_.end(), -1);
    std::fill(kv_sub_allocated_.begin(), kv_sub_allocated_.end(), 0);

    std::fill(hot_meta_.begin(), hot_meta_.end(), HotEntry{});
    active_hot_pages_.clear();
    std::fill(hash_keys_.begin(), hash_keys_.end(), -1);
    std::fill(hash_pages_.begin(), hash_pages_.end(), 0);

    kv_slab_count_ = 0;
    hot_expert_count_ = 0;
    active_kv_blocks_ = 0;
    peak_kv_slab_pages_ = 0;
    peak_active_kv_blocks_ = 0;
    expert_hits_ = 0;
    expert_misses_ = 0;
    evictions_ = 0;
}

void UnifiedVramArena::remove_kv_partial(std::uint32_t page_id) noexcept {
    const std::int32_t p = static_cast<std::int32_t>(page_id);
    const std::int32_t prev = kv_partial_prev_[page_id];
    const std::int32_t next = kv_partial_next_[page_id];
    if (prev >= 0) {
        kv_partial_next_[static_cast<std::size_t>(prev)] = next;
    } else if (kv_partial_head_ == p) {
        kv_partial_head_ = next;
    }
    if (next >= 0) {
        kv_partial_prev_[static_cast<std::size_t>(next)] = prev;
    }
    kv_partial_prev_[page_id] = -1;
    kv_partial_next_[page_id] = -1;
}

void UnifiedVramArena::push_kv_partial(std::uint32_t page_id) noexcept {
    const std::int32_t p = static_cast<std::int32_t>(page_id);
    kv_partial_prev_[page_id] = -1;
    kv_partial_next_[page_id] = kv_partial_head_;
    if (kv_partial_head_ >= 0) {
        kv_partial_prev_[static_cast<std::size_t>(kv_partial_head_)] = p;
    }
    kv_partial_head_ = p;
}

void UnifiedVramArena::hash_insert(std::int32_t key, std::uint32_t page_id) noexcept {
    std::uint32_t idx = (static_cast<std::uint32_t>(key) * 2654435761U) & hash_mask_;
    while (hash_keys_[idx] >= 0 && hash_keys_[idx] != key) {
        idx = (idx + 1U) & hash_mask_;
    }
    hash_keys_[idx] = key;
    hash_pages_[idx] = page_id;
}

void UnifiedVramArena::hash_erase(std::int32_t key) noexcept {
    std::uint32_t idx = (static_cast<std::uint32_t>(key) * 2654435761U) & hash_mask_;
    while (hash_keys_[idx] >= 0) {
        if (hash_keys_[idx] == key) {
            break;
        }
        idx = (idx + 1U) & hash_mask_;
    }
    if (hash_keys_[idx] < 0) {
        return;
    }
    // Backward-shift deletion preserves O(1) lookup without tombstones.
    std::uint32_t cur = idx;
    while (true) {
        hash_keys_[cur] = -1;
        std::uint32_t next = (cur + 1U) & hash_mask_;
        while (hash_keys_[next] >= 0) {
            const std::uint32_t ideal =
                (static_cast<std::uint32_t>(hash_keys_[next]) * 2654435761U) & hash_mask_;
            const std::uint32_t d_next = (next - ideal) & hash_mask_;
            const std::uint32_t d_cur = (next - cur) & hash_mask_;
            if (d_next >= d_cur) {
                hash_keys_[cur] = hash_keys_[next];
                hash_pages_[cur] = hash_pages_[next];
                cur = next;
                break;
            }
            next = (next + 1U) & hash_mask_;
        }
        if (hash_keys_[next] < 0) {
            break;
        }
    }
}

std::int32_t UnifiedVramArena::hash_find(std::int32_t key) const noexcept {
    if (key < 0 || hash_keys_.empty()) {
        return -1;
    }
    std::uint32_t idx = (static_cast<std::uint32_t>(key) * 2654435761U) & hash_mask_;
    while (hash_keys_[idx] >= 0) {
        if (hash_keys_[idx] == key) {
            return static_cast<std::int32_t>(hash_pages_[idx]);
        }
        idx = (idx + 1U) & hash_mask_;
    }
    return -1;
}

Result<std::uint32_t> UnifiedVramArena::evict_lru2_expert_page() {
    bool found = false;
    std::uint32_t victim_page = 0;
    std::uint64_t best_k2 = std::numeric_limits<std::uint64_t>::max();
    float best_freq = std::numeric_limits<float>::max();
    std::uint64_t best_k1 = std::numeric_limits<std::uint64_t>::max();

    for (std::uint32_t page_id : active_hot_pages_) {
        if (pin_counts_[page_id] > 0 || promoting_[page_id] != 0) {
            continue;
        }
        const auto& m = hot_meta_[page_id];
        const bool better =
            (!found) || (m.last_access_step[0] < best_k2) ||
            (m.last_access_step[0] == best_k2 && m.decayed_freq < best_freq) ||
            (m.last_access_step[0] == best_k2 && m.decayed_freq == best_freq &&
             m.last_access_step[1] < best_k1) ||
            (m.last_access_step[0] == best_k2 && m.decayed_freq == best_freq &&
             m.last_access_step[1] == best_k1 && page_id < victim_page);
        if (better) {
            found = true;
            victim_page = page_id;
            best_k2 = m.last_access_step[0];
            best_freq = m.decayed_freq;
            best_k1 = m.last_access_step[1];
        }
    }

    if (!found) {
        return Status::NotFound(
            "UnifiedVramArena: no evictable HotExpert page (all pages are KV or pinned/promoting)");
    }

    auto& vm = hot_meta_[victim_page];
    hash_erase(vm.expert_key);
    const std::uint32_t pos = vm.active_pos;
    const std::uint32_t last_page = active_hot_pages_.back();
    active_hot_pages_[pos] = last_page;
    hot_meta_[last_page].active_pos = pos;
    active_hot_pages_.pop_back();

    vm = HotEntry{};
    states_[victim_page] = ArenaPageState::Free;
    --hot_expert_count_;
    ++evictions_;
    return victim_page;
}

Result<std::uint32_t> UnifiedVramArena::obtain_free_or_evict_page() {
    if (free_top_ > 0) {
        return free_stack_[--free_top_];
    }
    return evict_lru2_expert_page();
}

Result<std::uint32_t> UnifiedVramArena::alloc_kv_block() {
    if (total_pages_ == 0) {
        return Status::InternalError("UnifiedVramArena not initialized");
    }

    std::uint32_t slab_page = 0;
    if (kv_partial_head_ >= 0) {
        slab_page = static_cast<std::uint32_t>(kv_partial_head_);
    } else {
        auto page_res = obtain_free_or_evict_page();
        if (!page_res.ok()) {
            return page_res.status();
        }
        slab_page = page_res.value();
        states_[slab_page] = ArenaPageState::KvSlab;
        kv_active_blocks_[slab_page] = 0;
        kv_sub_bump_[slab_page] = 0;
        kv_sub_free_head_[slab_page] = -1;
        ++kv_slab_count_;
        peak_kv_slab_pages_ = std::max(peak_kv_slab_pages_, kv_slab_count_);
        push_kv_partial(slab_page);
    }

    const std::size_t slab_base = static_cast<std::size_t>(slab_page) * kv_blocks_per_page_;
    std::uint32_t sub = 0;
    if (kv_sub_free_head_[slab_page] >= 0) {
        const std::int32_t h = kv_sub_free_head_[slab_page];
        kv_sub_free_head_[slab_page] = kv_sub_next_[static_cast<std::size_t>(h)];
        kv_sub_next_[static_cast<std::size_t>(h)] = -1;
        sub = static_cast<std::uint32_t>(static_cast<std::size_t>(h) - slab_base);
    } else {
        sub = kv_sub_bump_[slab_page]++;
    }

    const std::uint32_t handle = static_cast<std::uint32_t>(slab_base + sub);
    kv_sub_allocated_[handle] = 1;
    ++kv_active_blocks_[slab_page];
    ++active_kv_blocks_;
    peak_active_kv_blocks_ = std::max(peak_active_kv_blocks_, active_kv_blocks_);

    if (kv_active_blocks_[slab_page] == kv_blocks_per_page_) {
        remove_kv_partial(slab_page);
    }
    return handle;
}

Status UnifiedVramArena::free_kv_block(std::uint32_t kv_block_handle) noexcept {
    if (total_pages_ == 0) {
        return Status::InternalError("UnifiedVramArena not initialized");
    }
    if (kv_block_handle >= kv_sub_allocated_.size() || kv_sub_allocated_[kv_block_handle] == 0) {
        return Status::InvalidArgument("Invalid or double-freed KV block handle");
    }
    const std::uint32_t slab_page = kv_block_handle / kv_blocks_per_page_;
    if (states_[slab_page] != ArenaPageState::KvSlab || kv_active_blocks_[slab_page] == 0) {
        return Status::InternalError("Arena state corruption on free_kv_block");
    }

    kv_sub_allocated_[kv_block_handle] = 0;
    const bool was_full = (kv_active_blocks_[slab_page] == kv_blocks_per_page_);
    --kv_active_blocks_[slab_page];
    --active_kv_blocks_;

    if (kv_active_blocks_[slab_page] == 0) {
        if (!was_full) {
            remove_kv_partial(slab_page);
        }
        kv_sub_bump_[slab_page] = 0;
        kv_sub_free_head_[slab_page] = -1;
        states_[slab_page] = ArenaPageState::Free;
        --kv_slab_count_;
        free_stack_[free_top_++] = slab_page;
    } else {
        kv_sub_next_[kv_block_handle] = kv_sub_free_head_[slab_page];
        kv_sub_free_head_[slab_page] = static_cast<std::int32_t>(kv_block_handle);
        if (was_full) {
            push_kv_partial(slab_page);
        }
    }
    return Status::Ok();
}

std::uint64_t UnifiedVramArena::kv_block_offset_bytes(std::uint32_t kv_block_handle) const noexcept {
    const std::uint32_t slab_page = kv_block_handle / kv_blocks_per_page_;
    const std::uint32_t sub = kv_block_handle % kv_blocks_per_page_;
    return static_cast<std::uint64_t>(slab_page) * page_bytes_ +
           static_cast<std::uint64_t>(sub) * kv_block_bytes_;
}

std::uint64_t UnifiedVramArena::page_offset_bytes(std::uint32_t page_id) const noexcept {
    return static_cast<std::uint64_t>(page_id) * page_bytes_;
}

Result<std::uint32_t> UnifiedVramArena::acquire_expert_slot(std::int32_t expert_key,
                                                            std::uint64_t step_id,
                                                            bool& out_hit) {
    if (total_pages_ == 0) {
        return Status::InternalError("UnifiedVramArena not initialized");
    }
    if (expert_key < 0) {
        return Status::InvalidArgument("expert_key must be non-negative");
    }

    const std::int32_t existing = hash_find(expert_key);
    if (existing >= 0) {
        const std::uint32_t page_id = static_cast<std::uint32_t>(existing);
        auto& m = hot_meta_[page_id];
        if (m.last_access_step[1] != step_id) {
            m.last_access_step[0] = m.last_access_step[1];
            m.last_access_step[1] = step_id;
        }
        m.decayed_freq += 1.0f;
        ++expert_hits_;
        out_hit = true;
        return page_id;
    }

    auto page_res = obtain_free_or_evict_page();
    if (!page_res.ok()) {
        return page_res.status();
    }
    const std::uint32_t page_id = page_res.value();
    states_[page_id] = ArenaPageState::HotExpert;
    promoting_[page_id] = 1; // Protected until caller clears after async H2D completes

    auto& m = hot_meta_[page_id];
    m.expert_key = expert_key;
    m.page_id = page_id;
    m.last_access_step[0] = 0; // Scan resistance: 1st hit has K=2 timestamp = 0
    m.last_access_step[1] = step_id;
    m.decayed_freq = 1.0f;
    m.active_pos = static_cast<std::uint32_t>(active_hot_pages_.size());
    active_hot_pages_.push_back(page_id);
    hash_insert(expert_key, page_id);

    ++hot_expert_count_;
    ++expert_misses_;
    out_hit = false;
    return page_id;
}

std::int32_t UnifiedVramArena::find_expert_page(std::int32_t expert_key) const noexcept {
    return hash_find(expert_key);
}

void UnifiedVramArena::set_promoting(std::uint32_t page_id, bool promoting) noexcept {
    if (page_id < total_pages_) {
        promoting_[page_id] = promoting ? 1U : 0U;
    }
}

void UnifiedVramArena::pin_page(std::uint32_t page_id) noexcept {
    if (page_id < total_pages_ && pin_counts_[page_id] < 65535U) {
        ++pin_counts_[page_id];
    }
}

void UnifiedVramArena::unpin_page(std::uint32_t page_id) noexcept {
    if (page_id < total_pages_ && pin_counts_[page_id] > 0U) {
        --pin_counts_[page_id];
    }
}

void UnifiedVramArena::decay_frequencies() noexcept {
    for (std::uint32_t page_id : active_hot_pages_) {
        hot_meta_[page_id].decayed_freq *= freq_decay_;
    }
}

ArenaPageInfo UnifiedVramArena::page_info(std::uint32_t page_id) const noexcept {
    ArenaPageInfo info;
    if (page_id >= total_pages_) {
        return info;
    }
    info.state = states_[page_id];
    info.promoting = (promoting_[page_id] != 0U);
    info.pin_refcount = pin_counts_[page_id];
    info.byte_offset = page_offset_bytes(page_id);
    if (info.state == ArenaPageState::HotExpert) {
        info.expert_key = hot_meta_[page_id].expert_key;
        info.last_access_step[0] = hot_meta_[page_id].last_access_step[0];
        info.last_access_step[1] = hot_meta_[page_id].last_access_step[1];
        info.decayed_freq = hot_meta_[page_id].decayed_freq;
    } else if (info.state == ArenaPageState::KvSlab) {
        info.active_kv_blocks = kv_active_blocks_[page_id];
    }
    return info;
}

ArenaStats UnifiedVramArena::stats() const noexcept {
    ArenaStats s;
    s.page_bytes = page_bytes_;
    s.total_pages = total_pages_;
    s.kv_blocks_per_page = kv_blocks_per_page_;
    s.free_pages = free_top_;
    s.hot_expert_pages = hot_expert_count_;
    s.kv_slab_pages = kv_slab_count_;
    s.active_kv_blocks = active_kv_blocks_;
    s.peak_kv_slab_pages = peak_kv_slab_pages_;
    s.peak_active_kv_blocks = peak_active_kv_blocks_;
    s.expert_hits = expert_hits_;
    s.expert_misses = expert_misses_;
    s.evictions = evictions_;
    s.external_fragmentation_bytes = 0;
    return s;
}

} // namespace udf::core
