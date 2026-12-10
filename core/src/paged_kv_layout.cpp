#include "udf/core/paged_kv_layout.hpp"

#include <algorithm>

namespace udf::core {

Result<PagedKvPoolPlan> PagedKvPoolPlan::build(const ModelConfig& cfg,
                                               std::uint32_t max_seq_len,
                                               std::uint32_t max_seqs,
                                               std::uint32_t extra_blocks,
                                               std::size_t elem_bytes) {
    if (auto st = validate_model_config(cfg); !st.ok()) {
        return st;
    }
    if (max_seq_len == 0 || max_seqs == 0 || (elem_bytes != 2 && elem_bytes != 4)) {
        return Status::InvalidArgument("Invalid KV pool max_seq_len, max_seqs, or elem_bytes");
    }

    PagedKvPoolPlan plan;
    plan.num_layers = cfg.num_hidden_layers;
    plan.num_kv_heads = cfg.num_key_value_heads;
    plan.head_dim = cfg.head_dim;
    plan.block_size = kKvBlockTokens;
    plan.max_seqs = max_seqs;
    plan.max_blocks_per_seq = (max_seq_len + kKvBlockTokens - 1) / kKvBlockTokens;
    plan.num_blocks = plan.max_blocks_per_seq * max_seqs + extra_blocks;
    plan.elem_bytes = elem_bytes;

    plan.k_or_v_block_bytes =
        static_cast<std::size_t>(kKvBlockTokens) * cfg.num_key_value_heads * cfg.head_dim * elem_bytes;
    plan.k_or_v_layer_bytes = static_cast<std::size_t>(plan.num_blocks) * plan.k_or_v_block_bytes;
    plan.total_kv_bytes = 2ULL * cfg.num_hidden_layers * plan.k_or_v_layer_bytes;
    return plan;
}

Status PagedKvBlockAllocator::initialize(const PagedKvPoolPlan& plan) {
    if (plan.num_blocks == 0 || plan.max_seqs == 0 || plan.max_blocks_per_seq == 0) {
        return Status::InvalidArgument("Invalid PagedKvPoolPlan");
    }
    max_seqs_ = plan.max_seqs;
    max_blocks_per_seq_ = plan.max_blocks_per_seq;
    block_size_ = plan.block_size;

    free_stack_.resize(plan.num_blocks);
    block_table_.assign(static_cast<std::size_t>(max_seqs_) * max_blocks_per_seq_, -1);
    seq_lens_.assign(max_seqs_, 0);
    allocated_blocks_per_seq_.assign(max_seqs_, 0);
    reset();
    return Status::Ok();
}

void PagedKvBlockAllocator::reset() {
    const std::uint32_t total = static_cast<std::uint32_t>(free_stack_.size());
    for (std::uint32_t i = 0; i < total; ++i) {
        free_stack_[i] = static_cast<std::int32_t>(total - 1 - i);
    }
    free_top_ = total;
    std::fill(block_table_.begin(), block_table_.end(), -1);
    std::fill(seq_lens_.begin(), seq_lens_.end(), 0);
    std::fill(allocated_blocks_per_seq_.begin(), allocated_blocks_per_seq_.end(), 0);
}

Status PagedKvBlockAllocator::ensure_capacity(std::uint32_t seq_slot, std::uint32_t total_tokens) {
    if (seq_slot >= max_seqs_) {
        return Status::InvalidArgument("seq_slot out of range");
    }
    const std::uint32_t needed_blocks = (total_tokens + block_size_ - 1) / block_size_;
    if (needed_blocks > max_blocks_per_seq_) {
        return Status::InvalidArgument("Sequence exceeds max_blocks_per_seq");
    }
    std::uint32_t cur_blocks = allocated_blocks_per_seq_[seq_slot];
    if (needed_blocks <= cur_blocks) {
        return Status::Ok();
    }
    const std::uint32_t add = needed_blocks - cur_blocks;
    if (add > free_top_) {
        return Status::NotFound("Out of paged KV physical blocks");
    }
    std::int32_t* row = block_table_.data() + static_cast<std::size_t>(seq_slot) * max_blocks_per_seq_;
    for (std::uint32_t i = 0; i < add; ++i) {
        row[cur_blocks + i] = free_stack_[--free_top_];
    }
    allocated_blocks_per_seq_[seq_slot] = needed_blocks;
    return Status::Ok();
}

void PagedKvBlockAllocator::set_seq_len(std::uint32_t seq_slot, std::uint32_t seq_len) noexcept {
    if (seq_slot < max_seqs_) {
        seq_lens_[seq_slot] = static_cast<std::int32_t>(seq_len);
    }
}

void PagedKvBlockAllocator::free_sequence(std::uint32_t seq_slot) noexcept {
    if (seq_slot >= max_seqs_) {
        return;
    }
    std::int32_t* row = block_table_.data() + static_cast<std::size_t>(seq_slot) * max_blocks_per_seq_;
    const std::uint32_t count = allocated_blocks_per_seq_[seq_slot];
    for (std::uint32_t i = 0; i < count; ++i) {
        if (row[i] >= 0 && free_top_ < free_stack_.size()) {
            free_stack_[free_top_++] = row[i];
            row[i] = -1;
        }
    }
    allocated_blocks_per_seq_[seq_slot] = 0;
    seq_lens_[seq_slot] = 0;
}

std::uint32_t PagedKvBlockAllocator::seq_len(std::uint32_t seq_slot) const noexcept {
    if (seq_slot >= max_seqs_) {
        return 0;
    }
    return static_cast<std::uint32_t>(seq_lens_[seq_slot]);
}

} // namespace udf::core
