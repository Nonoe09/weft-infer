#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "udf/core/model_config.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

/// Fixed token count per paged KV physical block (16 tokens = 16-64 KiB on typical GQA).
inline constexpr std::uint32_t kKvBlockTokens = 16;
inline constexpr std::size_t kKvQ8ScaleAlignBytes = 256;
inline constexpr std::uint32_t kKvQ4BlockElems = 32;
inline constexpr std::size_t kKvQ4BlockBytes = 18; // 2 B fp16 scale + 16 B packed 4-bit (zero-point -8)

/// KV cache storage precision.
/// - Fp16: dense FP16 (or FP32 on CPU debug) K and V.
/// - Q8_0: symmetric int8 vectors with one FP16 scale per (kv_head, token) in a 256 B-aligned block.
/// - K8V4: asymmetric K=Q8_0 (34 B / 32 elems equiv) + V=Block-32 Q4_0 (18 B / 32 elems).
/// - Q4_0: Hadamard orthogonal-rotated R=H*D K and V packed as Block-32 Q4_0 (18 B / 32 elems).
enum class KvCacheQuant : std::uint8_t {
    Fp16 = 0,
    Q8_0 = 1,
    K8V4 = 2,
    Q4_0 = 3,
};

[[nodiscard]] const char* kv_cache_quant_name(KvCacheQuant quant) noexcept;
[[nodiscard]] Result<KvCacheQuant> parse_kv_cache_quant_string(const std::string& raw);
[[nodiscard]] inline bool kv_cache_uses_q8_k(KvCacheQuant quant) noexcept {
    return quant == KvCacheQuant::Q8_0 || quant == KvCacheQuant::K8V4;
}
[[nodiscard]] inline bool kv_cache_uses_q4_k(KvCacheQuant quant) noexcept {
    return quant == KvCacheQuant::Q4_0;
}
[[nodiscard]] inline bool kv_cache_uses_q4_v(KvCacheQuant quant) noexcept {
    return quant == KvCacheQuant::K8V4 || quant == KvCacheQuant::Q4_0;
}
[[nodiscard]] inline bool kv_cache_is_q4_rotated(KvCacheQuant quant) noexcept {
    return quant == KvCacheQuant::Q4_0;
}

/// Scale region bytes at the start of one Q8_0 K/V half-block (padded to 256 B).
[[nodiscard]] std::size_t kv_q8_scale_region_bytes(std::uint32_t block_size,
                                                   std::uint32_t num_kv_heads) noexcept;

/// Exact byte size of one K half-block for one Block=16 KV block.
[[nodiscard]] std::size_t kv_block_k_bytes(std::uint32_t block_size,
                                             std::uint32_t num_kv_heads,
                                             std::uint32_t head_dim,
                                             std::size_t elem_bytes,
                                             KvCacheQuant quant) noexcept;

/// Exact byte size of one V half-block for one Block=16 KV block.
[[nodiscard]] std::size_t kv_block_v_bytes(std::uint32_t block_size,
                                             std::uint32_t num_kv_heads,
                                             std::uint32_t head_dim,
                                             std::size_t elem_bytes,
                                             KvCacheQuant quant) noexcept;

/// Exact paired byte size (K + V) for one Block=16 KV block.
[[nodiscard]] std::size_t kv_block_pair_bytes(std::uint32_t block_size,
                                                std::uint32_t num_kv_heads,
                                                std::uint32_t head_dim,
                                                std::size_t elem_bytes,
                                                KvCacheQuant quant) noexcept;

/// Exact byte size of one K half for one Block=16 KV block (symmetric alias for `kv_block_k_bytes`).
[[nodiscard]] std::size_t kv_block_half_bytes(std::uint32_t block_size,
                                              std::uint32_t num_kv_heads,
                                              std::uint32_t head_dim,
                                              std::size_t elem_bytes,
                                              KvCacheQuant quant) noexcept;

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
    KvCacheQuant kv_quant = KvCacheQuant::Fp16;
    KvCacheQuant k_dtype = KvCacheQuant::Fp16;
    KvCacheQuant v_dtype = KvCacheQuant::Fp16;

    std::size_t k_block_bytes = 0;
    std::size_t v_block_bytes = 0;
    std::size_t k_layer_bytes = 0;
    std::size_t v_layer_bytes = 0;
    /// Legacy aliases (equal to `k_block_bytes` / `k_layer_bytes`).
    std::size_t k_or_v_block_bytes = 0;
    std::size_t k_or_v_layer_bytes = 0;
    std::size_t total_kv_bytes = 0;

    [[nodiscard]] std::size_t kv_pair_block_bytes() const noexcept {
        return k_block_bytes + v_block_bytes;
    }

    [[nodiscard]] static Result<PagedKvPoolPlan> build(
        const ModelConfig& cfg,
        std::uint32_t max_seq_len,
        std::uint32_t max_seqs,
        std::uint32_t extra_blocks = 0,
        std::size_t elem_bytes = sizeof(float),
        KvCacheQuant kv_quant = KvCacheQuant::Fp16);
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
