#include "udf/core/paged_kv_layout.hpp"

#include <algorithm>
#include <cctype>

namespace udf::core {

namespace {

constexpr std::size_t align_up_size(std::size_t v, std::size_t a) noexcept {
    return (a == 0U) ? v : ((v + a - 1ULL) & ~(a - 1ULL));
}

} // namespace

const char* kv_cache_quant_name(KvCacheQuant quant) noexcept {
    switch (quant) {
        case KvCacheQuant::Fp16: return "fp16";
        case KvCacheQuant::Q8_0: return "q8_0";
        case KvCacheQuant::K8V4: return "k8v4";
        case KvCacheQuant::Q4_0: return "q4_0";
    }
    return "fp16";
}

Result<KvCacheQuant> parse_kv_cache_quant_string(const std::string& raw) {
    std::string s;
    s.reserve(raw.size());
    for (char c : raw) {
        if (c == '_' || c == '-' || std::isspace(static_cast<unsigned char>(c))) continue;
        s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (s == "fp16" || s == "f16" || s == "float16" || s == "half") {
        return KvCacheQuant::Fp16;
    }
    if (s == "q80" || s == "q8" || s == "int8") {
        return KvCacheQuant::Q8_0;
    }
    if (s == "k8v4" || s == "q8q4") {
        return KvCacheQuant::K8V4;
    }
    if (s == "q40" || s == "q4" || s == "int4") {
        return KvCacheQuant::Q4_0;
    }
    return Status::InvalidArgument("Unknown KV quantization type: " + raw);
}

std::size_t kv_q8_scale_region_bytes(std::uint32_t block_size,
                                     std::uint32_t num_kv_heads) noexcept {
    return align_up_size(static_cast<std::size_t>(block_size) * num_kv_heads *
                             sizeof(std::uint16_t),
                         kKvQ8ScaleAlignBytes);
}

std::size_t kv_block_k_bytes(std::uint32_t block_size,
                             std::uint32_t num_kv_heads,
                             std::uint32_t head_dim,
                             std::size_t elem_bytes,
                             KvCacheQuant quant) noexcept {
    if (kv_cache_uses_q4_k(quant)) {
        const std::size_t blocks_per_head = static_cast<std::size_t>(head_dim) / kKvQ4BlockElems;
        const std::size_t raw =
            static_cast<std::size_t>(block_size) * num_kv_heads * blocks_per_head * kKvQ4BlockBytes;
        return align_up_size(raw, kKvQ8ScaleAlignBytes);
    }
    if (kv_cache_uses_q8_k(quant)) {
        const std::size_t scale_region = kv_q8_scale_region_bytes(block_size, num_kv_heads);
        const std::size_t data_region = align_up_size(
            static_cast<std::size_t>(block_size) * num_kv_heads * head_dim,
            kKvQ8ScaleAlignBytes);
        return scale_region + data_region;
    }
    return static_cast<std::size_t>(block_size) * num_kv_heads * head_dim * elem_bytes;
}

std::size_t kv_block_v_bytes(std::uint32_t block_size,
                             std::uint32_t num_kv_heads,
                             std::uint32_t head_dim,
                             std::size_t elem_bytes,
                             KvCacheQuant quant) noexcept {
    if (kv_cache_uses_q4_v(quant)) {
        const std::size_t blocks_per_head = static_cast<std::size_t>(head_dim) / kKvQ4BlockElems;
        const std::size_t raw =
            static_cast<std::size_t>(block_size) * num_kv_heads * blocks_per_head * kKvQ4BlockBytes;
        return align_up_size(raw, kKvQ8ScaleAlignBytes);
    }
    return kv_block_k_bytes(block_size, num_kv_heads, head_dim, elem_bytes, quant);
}

std::size_t kv_block_pair_bytes(std::uint32_t block_size,
                                std::uint32_t num_kv_heads,
                                std::uint32_t head_dim,
                                std::size_t elem_bytes,
                                KvCacheQuant quant) noexcept {
    return kv_block_k_bytes(block_size, num_kv_heads, head_dim, elem_bytes, quant) +
           kv_block_v_bytes(block_size, num_kv_heads, head_dim, elem_bytes, quant);
}

std::size_t kv_block_half_bytes(std::uint32_t block_size,
                                std::uint32_t num_kv_heads,
                                std::uint32_t head_dim,
                                std::size_t elem_bytes,
                                KvCacheQuant quant) noexcept {
    return kv_block_k_bytes(block_size, num_kv_heads, head_dim, elem_bytes, quant);
}

Result<PagedKvPoolPlan> PagedKvPoolPlan::build(const ModelConfig& cfg,
                                               std::uint32_t max_seq_len,
                                               std::uint32_t max_seqs,
                                               std::uint32_t extra_blocks,
                                               std::size_t elem_bytes,
                                               KvCacheQuant kv_quant) {
    if (auto st = validate_model_config(cfg); !st.ok()) {
        return st;
    }
    if (max_seq_len == 0 || max_seqs == 0 || (elem_bytes != 2 && elem_bytes != 4)) {
        return Status::InvalidArgument("Invalid KV pool max_seq_len, max_seqs, or elem_bytes");
    }
    if (kv_cache_uses_q4_v(kv_quant) && (cfg.head_dim % kKvQ4BlockElems) != 0U) {
        return Status::InvalidArgument(
            std::string(kv_cache_quant_name(kv_quant)) +
            " KV cache requires head_dim to be a multiple of 32 (got " +
            std::to_string(cfg.head_dim) + ")");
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
    plan.kv_quant = kv_quant;
    plan.k_dtype = kv_cache_uses_q4_k(kv_quant)
                       ? KvCacheQuant::Q4_0
                       : (kv_cache_uses_q8_k(kv_quant) ? KvCacheQuant::Q8_0 : KvCacheQuant::Fp16);
    plan.v_dtype = kv_quant == KvCacheQuant::Q4_0
                       ? KvCacheQuant::Q4_0
                       : (kv_quant == KvCacheQuant::K8V4
                              ? KvCacheQuant::K8V4
                              : (kv_quant == KvCacheQuant::Q8_0 ? KvCacheQuant::Q8_0
                                                                : KvCacheQuant::Fp16));

    plan.k_block_bytes = kv_block_k_bytes(kKvBlockTokens, cfg.num_key_value_heads,
                                          cfg.head_dim, elem_bytes, kv_quant);
    plan.v_block_bytes = kv_block_v_bytes(kKvBlockTokens, cfg.num_key_value_heads,
                                          cfg.head_dim, elem_bytes, kv_quant);
    plan.k_layer_bytes = static_cast<std::size_t>(plan.num_blocks) * plan.k_block_bytes;
    plan.v_layer_bytes = static_cast<std::size_t>(plan.num_blocks) * plan.v_block_bytes;
    plan.k_or_v_block_bytes = plan.k_block_bytes;
    plan.k_or_v_layer_bytes = plan.k_layer_bytes;
    plan.total_kv_bytes =
        static_cast<std::size_t>(cfg.num_hidden_layers) * (plan.k_layer_bytes + plan.v_layer_bytes);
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
    block_refcounts_.assign(plan.num_blocks, 0U);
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
    std::fill(block_refcounts_.begin(), block_refcounts_.end(), 0U);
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
    std::int32_t* row = block_table_.data() + static_cast<std::size_t>(seq_slot) * max_blocks_per_seq_;
    std::uint32_t missing = 0;
    for (std::uint32_t lb = 0; lb < needed_blocks; ++lb) {
        if (row[lb] < 0) {
            ++missing;
        }
    }
    if (missing > free_top_) {
        return Status::NotFound("Out of paged KV physical blocks");
    }
    for (std::uint32_t lb = 0; lb < needed_blocks; ++lb) {
        if (row[lb] < 0) {
            const std::int32_t phys = free_stack_[--free_top_];
            row[lb] = phys;
            if (phys >= 0 && static_cast<std::size_t>(phys) < block_refcounts_.size()) {
                block_refcounts_[static_cast<std::size_t>(phys)] = 1U;
            }
        }
    }
    allocated_blocks_per_seq_[seq_slot] =
        std::max(allocated_blocks_per_seq_[seq_slot], needed_blocks);
    return Status::Ok();
}

Status PagedKvBlockAllocator::attach_shared_block(std::uint32_t seq_slot,
                                                  std::uint32_t logical_blk,
                                                  std::int32_t shared_phys_blk) {
    if (seq_slot >= max_seqs_ || logical_blk >= max_blocks_per_seq_ || shared_phys_blk < 0 ||
        static_cast<std::size_t>(shared_phys_blk) >= block_refcounts_.size()) {
        return Status::InvalidArgument("Invalid attach_shared_block arguments");
    }
    std::int32_t* row = block_table_.data() + static_cast<std::size_t>(seq_slot) * max_blocks_per_seq_;
    if (row[logical_blk] == shared_phys_blk) {
        return Status::Ok();
    }
    if (row[logical_blk] >= 0) {
        (void)release_phys_block(row[logical_blk]);
    }
    row[logical_blk] = shared_phys_blk;
    ++block_refcounts_[static_cast<std::size_t>(shared_phys_blk)];
    allocated_blocks_per_seq_[seq_slot] =
        std::max(allocated_blocks_per_seq_[seq_slot], logical_blk + 1U);
    return Status::Ok();
}

Status PagedKvBlockAllocator::swap_block_to_shared(std::uint32_t seq_slot,
                                                   std::uint32_t logical_blk,
                                                   std::int32_t shared_phys_blk,
                                                   std::int32_t& out_freed_dup_phys) {
    out_freed_dup_phys = -1;
    if (seq_slot >= max_seqs_ || logical_blk >= max_blocks_per_seq_ || shared_phys_blk < 0 ||
        static_cast<std::size_t>(shared_phys_blk) >= block_refcounts_.size()) {
        return Status::InvalidArgument("Invalid swap_block_to_shared arguments");
    }
    std::int32_t* row = block_table_.data() + static_cast<std::size_t>(seq_slot) * max_blocks_per_seq_;
    const std::int32_t old_blk = row[logical_blk];
    if (old_blk == shared_phys_blk) {
        return Status::Ok();
    }
    if (old_blk >= 0 && release_phys_block(old_blk)) {
        out_freed_dup_phys = old_blk;
    }
    row[logical_blk] = shared_phys_blk;
    ++block_refcounts_[static_cast<std::size_t>(shared_phys_blk)];
    allocated_blocks_per_seq_[seq_slot] =
        std::max(allocated_blocks_per_seq_[seq_slot], logical_blk + 1U);
    return Status::Ok();
}

void PagedKvBlockAllocator::retain_phys_block(std::int32_t phys_blk) noexcept {
    if (phys_blk >= 0 && static_cast<std::size_t>(phys_blk) < block_refcounts_.size()) {
        ++block_refcounts_[static_cast<std::size_t>(phys_blk)];
    }
}

bool PagedKvBlockAllocator::release_phys_block(std::int32_t phys_blk) noexcept {
    if (phys_blk < 0 || static_cast<std::size_t>(phys_blk) >= block_refcounts_.size()) {
        return false;
    }
    auto& rc = block_refcounts_[static_cast<std::size_t>(phys_blk)];
    if (rc == 0U) {
        return false;
    }
    --rc;
    if (rc == 0U) {
        if (free_top_ < free_stack_.size()) {
            free_stack_[free_top_++] = phys_blk;
        }
        return true;
    }
    return false;
}

void PagedKvBlockAllocator::set_seq_len(std::uint32_t seq_slot, std::uint32_t seq_len) noexcept {
    if (seq_slot < max_seqs_) {
        seq_lens_[seq_slot] = static_cast<std::int32_t>(seq_len);
    }
}

Status PagedKvBlockAllocator::truncate_sequence(std::uint32_t seq_slot,
    std::uint32_t total_tokens, std::int32_t* freed, std::uint32_t capacity,
    std::uint32_t& freed_count) {
    freed_count = 0;
    if (seq_slot >= max_seqs_ || total_tokens > seq_len(seq_slot)) {
        return Status::InvalidArgument("Invalid KV rollback length");
    }
    const auto keep = (total_tokens + block_size_ - 1U) / block_size_;
    const auto allocated = allocated_blocks_per_seq_[seq_slot];
    if (allocated - keep > capacity || (allocated > keep && !freed)) {
        return Status::InvalidArgument("Insufficient rollback release storage");
    }
    auto* row = block_table_.data() + static_cast<std::size_t>(seq_slot) * max_blocks_per_seq_;
    for (auto i = keep; i < allocated; ++i) {
        const auto block = row[i];
        row[i] = -1;
        if (release_phys_block(block)) freed[freed_count++] = block;
    }
    allocated_blocks_per_seq_[seq_slot] = keep;
    set_seq_len(seq_slot, total_tokens);
    return Status::Ok();
}

void PagedKvBlockAllocator::free_sequence(std::uint32_t seq_slot) noexcept {
    std::uint32_t dummy_count = 0;
    free_sequence_releasing(seq_slot, nullptr, 0U, dummy_count);
}

void PagedKvBlockAllocator::free_sequence_releasing(std::uint32_t seq_slot,
                                                    std::int32_t* out_freed_zero_ref,
                                                    std::uint32_t max_out,
                                                    std::uint32_t& out_count) noexcept {
    out_count = 0;
    if (seq_slot >= max_seqs_) {
        return;
    }
    std::int32_t* row = block_table_.data() + static_cast<std::size_t>(seq_slot) * max_blocks_per_seq_;
    const std::uint32_t count = allocated_blocks_per_seq_[seq_slot];
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::int32_t blk = row[i];
        row[i] = -1;
        if (blk >= 0 && release_phys_block(blk)) {
            if (out_freed_zero_ref && out_count < max_out) {
                out_freed_zero_ref[out_count++] = blk;
            }
        }
    }
    allocated_blocks_per_seq_[seq_slot] = 0;
    seq_lens_[seq_slot] = 0;
}

std::int32_t PagedKvBlockAllocator::block_id(std::uint32_t seq_slot,
                                             std::uint32_t logical_blk) const noexcept {
    if (seq_slot >= max_seqs_ || logical_blk >= max_blocks_per_seq_) {
        return -1;
    }
    return block_table_[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq_ + logical_blk];
}

std::uint32_t PagedKvBlockAllocator::block_refcount(std::int32_t phys_blk) const noexcept {
    if (phys_blk < 0 || static_cast<std::size_t>(phys_blk) >= block_refcounts_.size()) {
        return 0U;
    }
    return block_refcounts_[static_cast<std::size_t>(phys_blk)];
}

std::uint32_t PagedKvBlockAllocator::seq_len(std::uint32_t seq_slot) const noexcept {
    if (seq_slot >= max_seqs_) {
        return 0;
    }
    return static_cast<std::uint32_t>(seq_lens_[seq_slot]);
}

} // namespace udf::core
