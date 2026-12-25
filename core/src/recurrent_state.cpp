#include "udf/core/recurrent_state.hpp"

#include <cstring>
#include <new>

namespace udf::core {

namespace {

[[nodiscard]] std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t alignment) noexcept {
    if (alignment <= 1ULL) {
        return value;
    }
    const std::uint64_t rem = value % alignment;
    return rem == 0ULL ? value : (value + (alignment - rem));
}

class DefaultSnapshotAllocator final : public SnapshotAllocator {
public:
    void* allocate(std::size_t bytes, std::size_t alignment) override {
        if (bytes == 0U) {
            return nullptr;
        }
        const std::size_t eff_align = alignment < sizeof(void*) ? sizeof(void*) : alignment;
        return ::operator new(bytes, std::align_val_t{eff_align}, std::nothrow);
    }

    void deallocate(void* ptr, std::size_t /*bytes*/) noexcept override {
        if (ptr != nullptr) {
            ::operator delete(ptr, std::align_val_t{StateSnapshotStore::kDefaultBufferAlignment});
        }
    }
};

SnapshotAllocator& default_allocator() noexcept {
    static DefaultSnapshotAllocator alloc;
    return alloc;
}

} // namespace

// -----------------------------------------------------------------------------
// RecurrentStateLayout
// -----------------------------------------------------------------------------

Result<RecurrentStateLayout> RecurrentStateLayout::from_execution_spec(
    const ModelExecutionSpec& spec,
    std::uint64_t alignment_bytes,
    const std::vector<std::uint64_t>& per_slot_conv_bytes) {
    if (const Status st = spec.validate(); !st.ok()) {
        return st;
    }
    if (alignment_bytes == 0ULL || (alignment_bytes & (alignment_bytes - 1ULL)) != 0ULL) {
        return Status::InvalidArgument(
            "RecurrentStateLayout alignment_bytes must be a positive power of two");
    }

    const std::uint32_t num_linear = spec.num_linear_recurrent_layers();
    if (!per_slot_conv_bytes.empty() && per_slot_conv_bytes.size() != num_linear) {
        return Status::InvalidArgument(
            "per_slot_conv_bytes size must match num_linear_recurrent_layers()");
    }

    RecurrentStateLayout layout;
    layout.alignment_bytes = alignment_bytes;
    layout.layers.reserve(num_linear);

    std::uint64_t offset = 0ULL;
    for (std::size_t i = 0; i < spec.layers.size(); ++i) {
        const auto& ls = spec.layers[i];
        if (ls.attn_kind != LayerAttnKind::LinearRecurrent) {
            continue;
        }
        std::uint64_t conv_bytes = 0ULL;
        if (!per_slot_conv_bytes.empty()) {
            conv_bytes = per_slot_conv_bytes[static_cast<std::size_t>(ls.state_slot_idx)];
            if (conv_bytes > ls.state_bytes_per_seq) {
                return Status::InvalidArgument(
                    "conv_bytes exceeds state_bytes_per_seq at layer " + std::to_string(i));
            }
        } else if (ls.conv_kernel_size > 1U && ls.conv_channels > 0U) {
            const std::uint64_t derived =
                static_cast<std::uint64_t>(ls.conv_kernel_size - 1U) *
                static_cast<std::uint64_t>(ls.conv_channels) * sizeof(float);
            if (derived <= ls.state_bytes_per_seq) {
                conv_bytes = derived;
            }
        }
        const std::uint64_t ssm_bytes = ls.state_bytes_per_seq - conv_bytes;

        RecurrentLayerStateLayout entry;
        entry.layer_index = static_cast<std::uint32_t>(i);
        entry.state_slot_idx = ls.state_slot_idx;

        const std::uint64_t layer_start = align_up_u64(offset, alignment_bytes);
        offset = layer_start;

        entry.conv_offset = offset;
        entry.conv_bytes = conv_bytes;
        if (conv_bytes > 0ULL) {
            offset = align_up_u64(offset + conv_bytes, alignment_bytes);
        }

        entry.ssm_offset = offset;
        entry.ssm_bytes = ssm_bytes;
        if (ssm_bytes > 0ULL) {
            offset = align_up_u64(offset + ssm_bytes, alignment_bytes);
        }

        entry.total_bytes = offset - layer_start;
        layout.layers.push_back(entry);
    }

    layout.total_bytes_per_seq = align_up_u64(offset, alignment_bytes);
    return layout;
}

const RecurrentLayerStateLayout* RecurrentStateLayout::find_by_slot(
    std::int32_t state_slot_idx) const noexcept {
    if (state_slot_idx < 0) {
        return nullptr;
    }
    const auto idx = static_cast<std::size_t>(state_slot_idx);
    if (idx < layers.size() && layers[idx].state_slot_idx == state_slot_idx) {
        return &layers[idx];
    }
    for (const auto& entry : layers) {
        if (entry.state_slot_idx == state_slot_idx) {
            return &entry;
        }
    }
    return nullptr;
}

// -----------------------------------------------------------------------------
// RecurrentStateSlotPool
// -----------------------------------------------------------------------------

Status RecurrentStateSlotPool::initialize(std::uint32_t max_concurrency) {
    if (max_concurrency == 0U) {
        return Status::InvalidArgument("RecurrentStateSlotPool max_concurrency must be > 0");
    }
    capacity_ = max_concurrency;
    in_use_.assign(max_concurrency, 0U);
    free_stack_.resize(max_concurrency);
    reset();
    return Status::Ok();
}

void RecurrentStateSlotPool::reset() noexcept {
    active_count_ = 0U;
    std::fill(in_use_.begin(), in_use_.end(), 0U);
    free_stack_.resize(capacity_);
    for (std::uint32_t i = 0; i < capacity_; ++i) {
        free_stack_[i] = static_cast<std::int32_t>(capacity_ - 1U - i);
    }
}

std::int32_t RecurrentStateSlotPool::acquire_slot() noexcept {
    if (free_stack_.empty()) {
        return -1;
    }
    const std::int32_t slot = free_stack_.back();
    free_stack_.pop_back();
    in_use_[static_cast<std::size_t>(slot)] = 1U;
    ++active_count_;
    return slot;
}

void RecurrentStateSlotPool::release_slot(std::int32_t slot_id) noexcept {
    if (slot_id < 0 || static_cast<std::uint32_t>(slot_id) >= capacity_) {
        return;
    }
    auto& used = in_use_[static_cast<std::size_t>(slot_id)];
    if (used == 0U) {
        return;
    }
    used = 0U;
    if (active_count_ > 0U) {
        --active_count_;
    }
    free_stack_.push_back(slot_id);
}

bool RecurrentStateSlotPool::is_active(std::int32_t slot_id) const noexcept {
    if (slot_id < 0 || static_cast<std::uint32_t>(slot_id) >= capacity_) {
        return false;
    }
    return in_use_[static_cast<std::size_t>(slot_id)] != 0U;
}

// -----------------------------------------------------------------------------
// StateSnapshotStore
// -----------------------------------------------------------------------------

StateSnapshotStore::StateSnapshotStore(std::uint64_t budget_bytes, SnapshotAllocator* allocator)
    : budget_bytes_(budget_bytes), allocator_(allocator) {}

StateSnapshotStore::~StateSnapshotStore() {
    clear();
}

Status StateSnapshotStore::initialize(std::uint64_t budget_bytes, SnapshotAllocator* allocator) {
    clear();
    budget_bytes_ = budget_bytes;
    allocator_ = allocator;
    return Status::Ok();
}

void StateSnapshotStore::clear() noexcept {
    for (auto& [id, entry] : entries_) {
        (void)id;
        destroy_entry(entry);
    }
    entries_.clear();
    used_bytes_ = 0ULL;
    lru_head_ = kInvalidStateSnapshotId;
    lru_tail_ = kInvalidStateSnapshotId;
    stores_ = 0ULL;
    hits_ = 0ULL;
    misses_ = 0ULL;
    evictions_ = 0ULL;
    pinned_evict_skips_ = 0ULL;
}

void StateSnapshotStore::destroy_entry(Entry& entry) noexcept {
    if (entry.buffer != nullptr) {
        SnapshotAllocator& alloc = allocator_ != nullptr ? *allocator_ : default_allocator();
        alloc.deallocate(entry.buffer, entry.size);
        entry.buffer = nullptr;
    }
    entry.size = 0U;
}

void StateSnapshotStore::lru_push_back(Entry& entry) noexcept {
    entry.lru_prev = lru_tail_;
    entry.lru_next = kInvalidStateSnapshotId;
    if (lru_tail_ != kInvalidStateSnapshotId) {
        auto it = entries_.find(lru_tail_);
        if (it != entries_.end()) {
            it->second.lru_next = entry.id;
        }
    } else {
        lru_head_ = entry.id;
    }
    lru_tail_ = entry.id;
}

void StateSnapshotStore::lru_remove(Entry& entry) noexcept {
    if (entry.lru_prev != kInvalidStateSnapshotId) {
        auto it = entries_.find(entry.lru_prev);
        if (it != entries_.end()) {
            it->second.lru_next = entry.lru_next;
        }
    } else if (lru_head_ == entry.id) {
        lru_head_ = entry.lru_next;
    }

    if (entry.lru_next != kInvalidStateSnapshotId) {
        auto it = entries_.find(entry.lru_next);
        if (it != entries_.end()) {
            it->second.lru_prev = entry.lru_prev;
        }
    } else if (lru_tail_ == entry.id) {
        lru_tail_ = entry.lru_prev;
    }

    entry.lru_prev = kInvalidStateSnapshotId;
    entry.lru_next = kInvalidStateSnapshotId;
}

Result<StateSnapshotId> StateSnapshotStore::store(const void* bytes,
                                                  std::size_t size,
                                                  std::uint32_t token_pos) {
    if (size == 0U || bytes == nullptr) {
        return Status::InvalidArgument("StateSnapshotStore::store requires non-empty payload");
    }
    if (static_cast<std::uint64_t>(size) > budget_bytes_) {
        return Status::ResourceExhausted(
            "State snapshot size exceeds StateSnapshotStore budget_bytes");
    }

    if (free_bytes() < static_cast<std::uint64_t>(size)) {
        (void)evict_lru_until(static_cast<std::uint64_t>(size));
    }
    if (free_bytes() < static_cast<std::uint64_t>(size)) {
        return Status::ResourceExhausted(
            "Insufficient free Tier-1 RAM for snapshot after evicting unpinned entries");
    }

    SnapshotAllocator& alloc = allocator_ != nullptr ? *allocator_ : default_allocator();
    void* buf = alloc.allocate(size, kDefaultBufferAlignment);
    if (buf == nullptr) {
        return Status::ResourceExhausted("SnapshotAllocator failed to allocate buffer");
    }
    std::memcpy(buf, bytes, size);

    const StateSnapshotId id = next_id_++;
    if (next_id_ == kInvalidStateSnapshotId) {
        next_id_ = 1ULL;
    }

    Entry entry;
    entry.id = id;
    entry.buffer = buf;
    entry.size = size;
    entry.token_pos = token_pos;
    entry.pin_count = 0U;

    auto [it, inserted] = entries_.emplace(id, entry);
    if (!inserted) {
        alloc.deallocate(buf, size);
        return Status::InternalError("Duplicate StateSnapshotId generated");
    }
    lru_push_back(it->second);
    used_bytes_ += static_cast<std::uint64_t>(size);
    ++stores_;
    return id;
}

bool StateSnapshotStore::pin(StateSnapshotId id) noexcept {
    if (id == kInvalidStateSnapshotId) {
        return false;
    }
    auto it = entries_.find(id);
    if (it == entries_.end()) {
        ++misses_;
        return false;
    }
    ++it->second.pin_count;
    lru_remove(it->second);
    lru_push_back(it->second);
    ++hits_;
    return true;
}

bool StateSnapshotStore::unpin(StateSnapshotId id) noexcept {
    if (id == kInvalidStateSnapshotId) {
        return false;
    }
    auto it = entries_.find(id);
    if (it == entries_.end() || it->second.pin_count == 0U) {
        return false;
    }
    --it->second.pin_count;
    return true;
}

std::optional<StateSnapshotView> StateSnapshotStore::get(StateSnapshotId id) const noexcept {
    if (id == kInvalidStateSnapshotId) {
        return std::nullopt;
    }
    auto it = entries_.find(id);
    if (it == entries_.end()) {
        ++misses_;
        return std::nullopt;
    }
    StateSnapshotView view;
    view.data = static_cast<const std::uint8_t*>(it->second.buffer);
    view.size = it->second.size;
    view.token_pos = it->second.token_pos;
    view.pin_count = it->second.pin_count;
    return view;
}

std::size_t StateSnapshotStore::evict_lru_until(
    std::uint64_t required_free_bytes,
    std::vector<StateSnapshotId>* out_evicted_ids) noexcept {
    std::size_t reclaimed = 0U;
    StateSnapshotId cur = lru_head_;
    while (cur != kInvalidStateSnapshotId && free_bytes() < required_free_bytes) {
        auto it = entries_.find(cur);
        if (it == entries_.end()) {
            break;
        }
        const StateSnapshotId next = it->second.lru_next;
        if (it->second.pin_count > 0U) {
            ++pinned_evict_skips_;
            cur = next;
            continue;
        }
        const StateSnapshotId victim_id = cur;
        const std::size_t victim_size = it->second.size;
        lru_remove(it->second);
        destroy_entry(it->second);
        entries_.erase(it);
        used_bytes_ -= static_cast<std::uint64_t>(victim_size);
        reclaimed += victim_size;
        ++evictions_;
        if (out_evicted_ids != nullptr) {
            out_evicted_ids->push_back(victim_id);
        }
        cur = next;
    }
    return reclaimed;
}

bool StateSnapshotStore::remove(StateSnapshotId id) noexcept {
    if (id == kInvalidStateSnapshotId) {
        return false;
    }
    auto it = entries_.find(id);
    if (it == entries_.end() || it->second.pin_count > 0U) {
        return false;
    }
    const std::size_t victim_size = it->second.size;
    lru_remove(it->second);
    destroy_entry(it->second);
    entries_.erase(it);
    used_bytes_ -= static_cast<std::uint64_t>(victim_size);
    ++evictions_;
    return true;
}

bool StateSnapshotStore::contains(StateSnapshotId id) const noexcept {
    if (id == kInvalidStateSnapshotId) {
        return false;
    }
    return entries_.find(id) != entries_.end();
}

std::uint32_t StateSnapshotStore::pin_count(StateSnapshotId id) const noexcept {
    if (id == kInvalidStateSnapshotId) {
        return 0U;
    }
    auto it = entries_.find(id);
    return it == entries_.end() ? 0U : it->second.pin_count;
}

StateSnapshotStoreStats StateSnapshotStore::stats() const noexcept {
    StateSnapshotStoreStats s;
    s.stores = stores_;
    s.hits = hits_;
    s.misses = misses_;
    s.evictions = evictions_;
    s.pinned_evict_skips = pinned_evict_skips_;
    s.used_bytes = used_bytes_;
    s.budget_bytes = budget_bytes_;
    s.entry_count = entries_.size();
    return s;
}

} // namespace udf::core
