#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "udf/core/model_config.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

/// Fixed token count per paged KV physical block (16 tokens = 16-64 KiB on typical GQA).
inline constexpr std::uint32_t kKvBlockTokens = 16;

/// Memory layout specification for a paged KV cache across all transformer layers.
struct PagedKvPoolPlan {
    std::uint32_t num_layers = 0;
    std::uint32_t num_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t block_size = kKvBlockTokens;
    std::uint32_t num_blocks = 0;
    std::uint32_t max_seqs = 0;
    std::uint32_t max_blocks_per_seq = 0;
    std::size_t elem_bytes = sizeof(float);

    std::size_t k_or_v_block_bytes = 0;
    std::size_t k_or_v_layer_bytes = 0;
    std::size_t total_kv_bytes = 0;

    [[nodiscard]] static Result<PagedKvPoolPlan> build(const ModelConfig& cfg,
                                                       std::uint32_t max_seq_len,
                                                       std::uint32_t max_seqs,
                                                       std::uint32_t extra_blocks = 0,
                                                       std::size_t elem_bytes = sizeof(float));
};

/// Zero-allocation runtime paged KV block table manager (pre-allocated at init).
class PagedKvBlockAllocator {
public:
    Status initialize(const PagedKvPoolPlan& plan);
    void reset();

    /// Ensures sequence slot has enough allocated blocks to hold `total_tokens`.
    Status ensure_capacity(std::uint32_t seq_slot, std::uint32_t total_tokens);
    /// Attaches an immutable shared Radix block to `(seq_slot, logical_blk)` and retains it.
    Status attach_shared_block(std::uint32_t seq_slot,
                               std::uint32_t logical_blk,
                               std::int32_t shared_phys_blk);
    /// Replaces a sequence's exclusive full block with an existing Radix deduplicated shared block.
    Status swap_block_to_shared(std::uint32_t seq_slot,
                                std::uint32_t logical_blk,
                                std::int32_t shared_phys_blk,
                                std::int32_t& out_freed_dup_phys);
    void retain_phys_block(std::int32_t phys_blk) noexcept;
    /// Releases 1 refcount; pushes `phys_blk` to free stack and returns `true` only when refcount==0.
    bool release_phys_block(std::int32_t phys_blk) noexcept;
    void set_seq_len(std::uint32_t seq_slot, std::uint32_t seq_len) noexcept;
    /// Releases only blocks beyond retained length; work is proportional to removed tail.
    Status truncate_sequence(std::uint32_t seq_slot, std::uint32_t total_tokens,
        std::int32_t* freed, std::uint32_t capacity, std::uint32_t& freed_count);
    void free_sequence(std::uint32_t seq_slot) noexcept;
    void free_sequence_releasing(std::uint32_t seq_slot,
                                 std::int32_t* out_freed_zero_ref,
                                 std::uint32_t max_out,
                                 std::uint32_t& out_count) noexcept;

    [[nodiscard]] std::uint32_t free_block_count() const noexcept { return free_top_; }
    [[nodiscard]] std::uint32_t total_block_count() const noexcept {
        return static_cast<std::uint32_t>(free_stack_.size());
    }
    [[nodiscard]] std::int32_t block_id(std::uint32_t seq_slot,
                                        std::uint32_t logical_blk) const noexcept;
    [[nodiscard]] std::uint32_t block_refcount(std::int32_t phys_blk) const noexcept;
    [[nodiscard]] std::uint32_t seq_len(std::uint32_t seq_slot) const noexcept;
    [[nodiscard]] const std::int32_t* block_table_data() const noexcept {
        return block_table_.data();
    }
    [[nodiscard]] const std::int32_t* seq_lens_data() const noexcept {
        return seq_lens_.data();
    }
    [[nodiscard]] std::uint32_t max_blocks_per_seq() const noexcept {
        return max_blocks_per_seq_;
    }

private:
    std::uint32_t max_seqs_ = 0;
    std::uint32_t max_blocks_per_seq_ = 0;
    std::uint32_t block_size_ = kKvBlockTokens;
    std::vector<std::int32_t> free_stack_;
    std::uint32_t free_top_ = 0;
    std::vector<std::uint32_t> block_refcounts_;
    std::vector<std::int32_t> block_table_;
    std::vector<std::int32_t> seq_lens_;
    std::vector<std::uint32_t> allocated_blocks_per_seq_;
};

} // namespace udf::core
