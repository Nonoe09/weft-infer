#include "udf/core/kv_tier_manager.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>

namespace udf::core {

namespace {

constexpr std::size_t align_up_sz(std::size_t val, std::size_t align) noexcept {
    return (align == 0U) ? val : ((val + align - 1ULL) & ~(align - 1ULL));
}

std::uint16_t f32_to_fp16(float f) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000U;
    std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    std::uint32_t mant = bits & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mant = (mant | 0x800000U) >> (1 - exp);
        return static_cast<std::uint16_t>(sign | ((mant + 0x1000U) >> 13));
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) |
                                      ((mant + 0x1000U) >> 13));
}

float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;
    std::uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            std::uint32_t m = mant;
            std::uint32_t e = 127 - 14;
            while ((m & 0x0400U) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            f_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000U | (mant << 13);
    } else {
        f_bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

float read_elem_f32(const void* base, std::size_t idx, std::size_t elem_bytes) noexcept {
    if (elem_bytes == sizeof(std::uint16_t)) {
        return fp16_to_f32(static_cast<const std::uint16_t*>(base)[idx]);
    }
    return static_cast<const float*>(base)[idx];
}

void write_elem_f32(void* base, std::size_t idx, float val, std::size_t elem_bytes) noexcept {
    if (elem_bytes == sizeof(std::uint16_t)) {
        static_cast<std::uint16_t*>(base)[idx] = f32_to_fp16(val);
    } else {
        static_cast<float*>(base)[idx] = val;
    }
}

void quantize_half_block_int8(const void* raw,
                              std::uint32_t vecs,
                              std::uint32_t head_dim,
                              std::size_t elem_bytes,
                              std::uint8_t* dst) noexcept {
    auto* scales = reinterpret_cast<std::uint16_t*>(dst);
    auto* qdata = reinterpret_cast<std::int8_t*>(
        dst + align_up_sz(static_cast<std::size_t>(vecs) * sizeof(std::uint16_t), 16U));
    for (std::uint32_t v = 0; v < vecs; ++v) {
        const std::size_t base = static_cast<std::size_t>(v) * head_dim;
        float mx = 0.0f;
        for (std::uint32_t d = 0; d < head_dim; ++d) {
            mx = std::max(mx, std::abs(read_elem_f32(raw, base + d, elem_bytes)));
        }
        const float sc_raw = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
        const std::uint16_t sc_h = f32_to_fp16(sc_raw);
        scales[v] = sc_h;
        float sc_q = fp16_to_f32(sc_h);
        if (sc_q <= 0.0f) {
            sc_q = 1e-8f;
        }
        const float inv_sc = 1.0f / sc_q;
        for (std::uint32_t d = 0; d < head_dim; ++d) {
            const float val = read_elem_f32(raw, base + d, elem_bytes);
            const int q = std::clamp(static_cast<int>(std::lround(val * inv_sc)), -127, 127);
            qdata[base + d] = static_cast<std::int8_t>(q);
        }
    }
}

void dequantize_half_block_int8(const std::uint8_t* src,
                                std::uint32_t vecs,
                                std::uint32_t head_dim,
                                std::size_t elem_bytes,
                                void* out_raw) noexcept {
    const auto* scales = reinterpret_cast<const std::uint16_t*>(src);
    const auto* qdata = reinterpret_cast<const std::int8_t*>(
        src + align_up_sz(static_cast<std::size_t>(vecs) * sizeof(std::uint16_t), 16U));
    for (std::uint32_t v = 0; v < vecs; ++v) {
        const float sc = fp16_to_f32(scales[v]);
        const std::size_t base = static_cast<std::size_t>(v) * head_dim;
        for (std::uint32_t d = 0; d < head_dim; ++d) {
            const float val = static_cast<float>(qdata[base + d]) * sc;
            write_elem_f32(out_raw, base + d, val, elem_bytes);
        }
    }
}

} // namespace

Result<KvSparseOffloadMode> parse_kv_sparse_offload_string(const std::string& raw) {
    std::string lower;
    lower.reserve(raw.size());
    for (char ch : raw) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lower == "off" || lower == "none" || lower == "false" || lower == "0") {
        return KvSparseOffloadMode::Off;
    }
    if (lower == "int8" || lower == "i8") {
        return KvSparseOffloadMode::Int8;
    }
    return Status::InvalidArgument("Invalid --kv-sparse-offload '" + raw +
                                   "' (expected off or int8)");
}

const char* kv_sparse_offload_name(KvSparseOffloadMode mode) noexcept {
    switch (mode) {
    case KvSparseOffloadMode::Off: return "off";
    case KvSparseOffloadMode::Int8: return "int8";
    }
    return "off";
}

const char* snapshot_action_name(SnapshotAction action) noexcept {
    switch (action) {
    case SnapshotAction::RestoreSnapshot: return "restore_snapshot";
    case SnapshotAction::RecomputePrefill: return "recompute_prefill";
    }
    return "recompute_prefill";
}

SnapshotCostDecision evaluate_snapshot_restore_cost(const SnapshotCostInput& input) noexcept {
    SnapshotCostDecision out;
    out.meets_min_archive_size =
        (input.prefix_kv_bytes >= KvTierManager::kMinSnapshotBytes) || (input.prefix_tokens >= 2048U);

    const double disk_bps =
        (input.disk_seq_read_mbps > 0.0) ? (input.disk_seq_read_mbps * 1e6) : (100.0 * 1e6);
    const double disk_ms = (static_cast<double>(input.prefix_kv_bytes) / disk_bps) * 1000.0;
    const double h2d_ms =
        (input.h2d_pinned_gbps > 0.0)
            ? ((static_cast<double>(input.prefix_kv_bytes) / (input.h2d_pinned_gbps * 1e9)) * 1000.0)
            : 0.0;
    const double seek_ms =
        (input.tier_policy == TierPolicy::SequentialSnapshotOnly) ? input.open_seek_latency_ms : 0.5;
    out.t_restore_ms = disk_ms + h2d_ms + seek_ms;

    if (input.measured_prefill_tps > 0.0 && input.prefix_tokens > 0U) {
        out.t_recompute_ms =
            (static_cast<double>(input.prefix_tokens) / input.measured_prefill_tps) * 1000.0;
    } else {
        out.t_recompute_ms = 1e9;
    }

    if (out.meets_min_archive_size && (out.t_restore_ms < 0.8 * out.t_recompute_ms)) {
        out.action = SnapshotAction::RestoreSnapshot;
    } else {
        out.action = SnapshotAction::RecomputePrefill;
    }
    return out;
}

Status KvTierManager::initialize(const KvTierConfig& cfg, IKvDiskStore* disk_store) {
    if (cfg.num_layers == 0 || cfg.num_kv_heads == 0 || cfg.head_dim == 0 ||
        cfg.block_size == 0 || cfg.max_seqs == 0 || cfg.max_blocks_per_seq == 0 ||
        (cfg.elem_bytes != sizeof(std::uint16_t) && cfg.elem_bytes != sizeof(float))) {
        return Status::InvalidArgument("Invalid KvTierConfig geometry");
    }

    cfg_ = cfg;
    disk_store_ = disk_store;

    if (cfg_.kv_quant != KvCacheQuant::Fp16 &&
        cfg_.sparse_mode == KvSparseOffloadMode::Int8) {
        return Status::NotSupported("Quantized KV tiering cannot be combined with Mode B INT8 sparsity");
    }
    if (kv_cache_uses_q4_v(cfg_.kv_quant) && (cfg_.head_dim % kKvQ4BlockElems) != 0U) {
        return Status::InvalidArgument(
            std::string(kv_cache_quant_name(cfg_.kv_quant)) +
            " KV cache requires head_dim to be a multiple of 32 (got " +
            std::to_string(cfg_.head_dim) + ")");
    }
    const std::uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
    if (cfg_.kv_quant == KvCacheQuant::Fp16) {
        kv_k_block_bytes_ =
            static_cast<std::size_t>(cfg_.block_size) * kv_dim * cfg_.elem_bytes;
        kv_v_block_bytes_ = kv_k_block_bytes_;
    } else {
        kv_k_block_bytes_ = kv_block_k_bytes(
            cfg_.block_size, cfg_.num_kv_heads, cfg_.head_dim, sizeof(std::uint16_t),
            cfg_.kv_quant);
        kv_v_block_bytes_ = kv_block_v_bytes(
            cfg_.block_size, cfg_.num_kv_heads, cfg_.head_dim, sizeof(std::uint16_t),
            cfg_.kv_quant);
    }
    kv_half_block_bytes_ = kv_k_block_bytes_;
    kv_pair_block_bytes_ = kv_k_block_bytes_ + kv_v_block_bytes_;

    const std::uint32_t vecs = cfg_.block_size * cfg_.num_kv_heads;
    quant_half_bytes_ =
        align_up_sz(static_cast<std::size_t>(vecs) * sizeof(std::uint16_t), 16U) +
        static_cast<std::size_t>(vecs) * cfg_.head_dim;

    const std::size_t payload_bytes =
        (cfg_.sparse_mode == KvSparseOffloadMode::Int8) ? (2ULL * quant_half_bytes_)
                                                        : kv_pair_block_bytes_;
    disk_slot_bytes_ = align_up_sz(std::max<std::size_t>(kDiskAlignBytes, payload_bytes),
                                   kDiskAlignBytes);

    // Compact outward-quantized bounding box metadata: [off_f16 (kvh), step_f16 (kvh),
    // k_min_q (kv_dim u8), k_max_q (kv_dim u8)].
    meta_bytes_per_blk_ =
        static_cast<std::size_t>(cfg_.num_kv_heads) * 2ULL * sizeof(std::uint16_t) +
        static_cast<std::size_t>(kv_dim) * 2ULL;

    total_uids_ = cfg_.max_seqs * cfg_.max_blocks_per_seq;
    const std::size_t total_uids = total_uids_;
    records_.assign(total_uids, BlockRecord{});
    sequence_block_highwater_.assign(cfg.max_seqs, 0U);

    const std::uint64_t per_uid_ram_bytes =
        static_cast<std::uint64_t>(cfg_.num_layers) * disk_slot_bytes_;
    std::uint64_t ram_warm_bytes = 0;
    if (cfg_.ram_kv_budget_bytes > 0) {
        if (cfg_.sparse_mode == KvSparseOffloadMode::Int8 &&
            cfg_.ram_kv_budget_bytes >= disk_slot_bytes_) {
            // In Mode B, dedicate 75% of RAM KV budget to per-(layer,uid) hot Warm Cache
            // and 25% to full-block Tier-1 RAM offload.
            const std::uint64_t whole_budget = cfg_.ram_kv_budget_bytes / 4ULL;
            ram_capacity_slots_ =
                static_cast<std::uint32_t>(whole_budget / per_uid_ram_bytes);
            ram_warm_bytes =
                cfg_.ram_kv_budget_bytes -
                static_cast<std::uint64_t>(ram_capacity_slots_) * per_uid_ram_bytes;
        } else {
            ram_capacity_slots_ =
                static_cast<std::uint32_t>(cfg_.ram_kv_budget_bytes / per_uid_ram_bytes);
        }
    } else {
        const std::uint64_t cap_default = 512ULL * 1024ULL * 1024ULL;
        const std::uint32_t auto_slots =
            static_cast<std::uint32_t>(std::max<std::uint64_t>(16ULL, cap_default / per_uid_ram_bytes));
        ram_capacity_slots_ =
            static_cast<std::uint32_t>(std::min<std::size_t>(total_uids, auto_slots));
        if (cfg_.sparse_mode == KvSparseOffloadMode::Int8) {
            ram_warm_bytes = 128ULL * 1024ULL * 1024ULL;
        }
    }

    if (ram_capacity_slots_ > 0) {
        const std::size_t total_ram_bytes =
            static_cast<std::size_t>(ram_capacity_slots_) * cfg_.num_layers * disk_slot_bytes_;
        ram_raw_buf_.assign(total_ram_bytes + kDiskAlignBytes, 0U);
        aligned_ram_base_ = reinterpret_cast<std::uint8_t*>(
            align_up_sz(reinterpret_cast<std::uintptr_t>(ram_raw_buf_.data()), kDiskAlignBytes));
    } else {
        ram_raw_buf_.clear();
        aligned_ram_base_ = nullptr;
    }

    free_ram_slots_.resize(ram_capacity_slots_);
    ram_slot_owner_uid_.assign(ram_capacity_slots_, -1);

    ram_warm_cap_ = static_cast<std::uint32_t>(ram_warm_bytes / disk_slot_bytes_);
    if (ram_warm_cap_ > 0U) {
        const std::size_t warm_total = static_cast<std::size_t>(ram_warm_cap_) * disk_slot_bytes_;
        ram_warm_raw_buf_.assign(warm_total + kDiskAlignBytes, 0U);
        aligned_ram_warm_base_ = reinterpret_cast<std::uint8_t*>(
            align_up_sz(reinterpret_cast<std::uintptr_t>(ram_warm_raw_buf_.data()), kDiskAlignBytes));
        std::uint32_t hcap = 8U;
        while (hcap < ram_warm_cap_ * 2U) {
            hcap <<= 1U;
        }
        ram_warm_hash_mask_ = hcap - 1U;
        ram_warm_keys_.assign(ram_warm_cap_, ~0ULL);
        ram_warm_stamp_.assign(ram_warm_cap_, 0ULL);
        ram_warm_hash_keys_.assign(hcap, ~0ULL);
        ram_warm_hash_slots_.assign(hcap, -1);
    } else {
        ram_warm_raw_buf_.clear();
        aligned_ram_warm_base_ = nullptr;
        ram_warm_hash_mask_ = 0U;
        ram_warm_keys_.clear();
        ram_warm_stamp_.clear();
        ram_warm_hash_keys_.clear();
        ram_warm_hash_slots_.clear();
    }

    stage_cache_slots_ = cfg_.tier0_stage_slots_per_layer;
    if (stage_cache_slots_ > 0U) {
        const std::size_t st_total =
            static_cast<std::size_t>(cfg_.num_layers) * stage_cache_slots_;
        stage_slot_uid_.assign(st_total, -1);
        stage_slot_stamp_.assign(st_total, 0ULL);
    } else {
        stage_slot_uid_.clear();
        stage_slot_stamp_.clear();
    }

    free_disk_slots_.resize(total_uids);

    stage_bank_cap_ = std::max<std::uint32_t>(
        64U, std::max(cfg_.sparse_topk_blocks, static_cast<std::uint32_t>(cfg_.max_blocks_per_seq)));
    // Cap ping-pong IO bank at reasonable preallocated ceiling (256 slots * disk_slot_bytes) when
    // max_blocks_per_seq is huge (e.g., 128K -> 8192 blocks), since active IO batch <= sparse_topk + window.
    stage_bank_cap_ = std::min<std::uint32_t>(
        stage_bank_cap_,
        std::max<std::uint32_t>(64U, std::max(cfg_.sparse_topk_blocks * 2U, 128U)));
    if (cfg_.global_ids) {
        // HiRadix restores whole blocks directly into Tier-0 slots and does not use Mode A/B
        // staging banks; keep a tiny bank to bound host RAM overhead.
        stage_bank_cap_ = 2U;
        const std::size_t restore_bytes =
            static_cast<std::size_t>(kGlobalRestoreBatchBlocks) * cfg_.num_layers *
            disk_slot_bytes_;
        global_restore_raw_buf_.assign(
            restore_bytes + (restore_bytes ? kDiskAlignBytes : 0ULL), 0U);
        aligned_global_restore_base_ =
            restore_bytes ? reinterpret_cast<std::uint8_t*>(
                                align_up_sz(reinterpret_cast<std::uintptr_t>(
                                                global_restore_raw_buf_.data()),
                                            kDiskAlignBytes))
                          : nullptr;
        const std::size_t offload_bytes =
            static_cast<std::size_t>(kGlobalOffloadBatchBlocks) * cfg_.num_layers *
            disk_slot_bytes_;
        global_offload_raw_buf_.assign(offload_bytes + kDiskAlignBytes, 0U);
        aligned_global_offload_base_ = reinterpret_cast<std::uint8_t*>(
            align_up_sz(reinterpret_cast<std::uintptr_t>(global_offload_raw_buf_.data()),
                        kDiskAlignBytes));
        global_spill_raw_buf_.assign(offload_bytes + kDiskAlignBytes, 0U);
        aligned_global_spill_base_ = reinterpret_cast<std::uint8_t*>(
            align_up_sz(reinterpret_cast<std::uintptr_t>(global_spill_raw_buf_.data()),
                        kDiskAlignBytes));
    }

    const std::size_t io_stage_bytes =
        static_cast<std::size_t>(2U) * stage_bank_cap_ * disk_slot_bytes_;
    const std::size_t write_stage_bytes =
        static_cast<std::size_t>(cfg_.num_layers) * disk_slot_bytes_;
    snap_stage_bytes_ =
        (!cfg_.global_ids && disk_store_ != nullptr) ? kMinSnapshotBytes : 0ULL;

    stage_raw_buf_.assign(io_stage_bytes + write_stage_bytes + snap_stage_bytes_ + kDiskAlignBytes,
                          0U);
    aligned_stage_base_ = reinterpret_cast<std::uint8_t*>(
        align_up_sz(reinterpret_cast<std::uintptr_t>(stage_raw_buf_.data()), kDiskAlignBytes));
    aligned_write_stage_base_ = aligned_stage_base_ + io_stage_bytes;
    aligned_snap_stage_base_ = aligned_write_stage_base_ + write_stage_bytes;

    if (cfg_.sparse_mode == KvSparseOffloadMode::Int8) {
        page_meta_buf_.assign(total_uids * cfg_.num_layers * meta_bytes_per_blk_, 0U);
    } else {
        page_meta_buf_.clear();
    }

    pending_layer_batches_.resize(cfg_.num_layers);
    prev_topk_.resize(cfg_.num_layers);
    for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
        pending_layer_batches_[l].lbs.reserve(stage_bank_cap_);
        prev_topk_[l].reserve(stage_bank_cap_);
    }
    cand_scores_.reserve(cfg_.max_blocks_per_seq);
    exact_topk_tmp_.reserve(stage_bank_cap_);
    miss_topk_idx_tmp_.reserve(stage_bank_cap_);
    miss_stage_slots_tmp_.reserve(stage_bank_cap_);
    delta_indices_tmp_.reserve(stage_bank_cap_);
    delta_lbs_tmp_.reserve(stage_bank_cap_);
    io_reqs_tmp_.reserve(std::max<std::uint32_t>(cfg_.num_layers, stage_bank_cap_));
    tmp_k_f32_.assign(static_cast<std::size_t>(cfg_.block_size) * cfg_.head_dim, 0.0f);
    tmp_v_f32_.assign(static_cast<std::size_t>(cfg_.block_size) * cfg_.head_dim, 0.0f);
    q_sum_tmp_.assign(8U * 256U, 0.0f);
    q_pos_tmp_.assign(static_cast<std::size_t>(8U * 256U) * cfg_.head_dim, 0.0f);
    q_neg_tmp_.assign(static_cast<std::size_t>(8U * 256U) * cfg_.head_dim, 0.0f);

    initialized_ = true;
    reset();
    return Status::Ok();
}

void KvTierManager::reset() noexcept {
    if (!initialized_) {
        return;
    }
    std::fill(records_.begin(), records_.end(), BlockRecord{});
    std::fill(sequence_block_highwater_.begin(), sequence_block_highwater_.end(), 0U);
    for (std::uint32_t i = 0; i < ram_capacity_slots_; ++i) {
        free_ram_slots_[i] = static_cast<std::int32_t>(ram_capacity_slots_ - 1U - i);
    }
    free_ram_top_ = ram_capacity_slots_;
    std::fill(ram_slot_owner_uid_.begin(), ram_slot_owner_uid_.end(), -1);

    const std::uint32_t total_uids = static_cast<std::uint32_t>(free_disk_slots_.size());
    for (std::uint32_t i = 0; i < total_uids; ++i) {
        free_disk_slots_[i] = static_cast<std::int32_t>(total_uids - 1U - i);
    }
    free_disk_top_ = total_uids;

    for (auto& b : pending_layer_batches_) {
        if (b.handle.valid() && disk_store_) {
            (void)disk_store_->wait_batch(b.handle);
        }
        b.handle = KvDiskBatchHandle{};
        b.count = 0;
        b.bank_idx = 0;
        b.lbs.clear();
    }
    for (auto& pt : prev_topk_) {
        pt.clear();
    }
    if (stage_cache_slots_ > 0U) {
        std::fill(stage_slot_uid_.begin(), stage_slot_uid_.end(), -1);
        std::fill(stage_slot_stamp_.begin(), stage_slot_stamp_.end(), 0ULL);
        stage_lru_clock_ = 0ULL;
    }
    if (ram_warm_cap_ > 0U) {
        std::fill(ram_warm_keys_.begin(), ram_warm_keys_.end(), ~0ULL);
        std::fill(ram_warm_stamp_.begin(), ram_warm_stamp_.end(), 0ULL);
        std::fill(ram_warm_hash_keys_.begin(), ram_warm_hash_keys_.end(), ~0ULL);
        std::fill(ram_warm_hash_slots_.begin(), ram_warm_hash_slots_.end(), -1);
        ram_warm_clock_ = 0ULL;
        ram_warm_hand_ = 0U;
    }
    stats_ = KvTierTelemetry{};
    stats_.sparse_active = (cfg_.sparse_mode == KvSparseOffloadMode::Int8);
    stats_.page_metadata_bytes = page_meta_buf_.size();
}

void KvTierManager::compress_block_int8_and_update_meta(std::uint32_t seq_slot,
                                                        std::uint32_t lb,
                                                        std::uint32_t layer,
                                                        const void* raw_k,
                                                        const void* raw_v,
                                                        std::uint8_t* dst_4k_aligned) noexcept {
    const std::uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
    const std::uint32_t vecs = cfg_.block_size * cfg_.num_kv_heads;
    quantize_half_block_int8(raw_k, vecs, cfg_.head_dim, cfg_.elem_bytes, dst_4k_aligned);
    quantize_half_block_int8(raw_v, vecs, cfg_.head_dim, cfg_.elem_bytes,
                             dst_4k_aligned + quant_half_bytes_);

    if (page_meta_buf_.empty()) {
        return;
    }

    const std::size_t uid = block_uid(seq_slot, lb);
    const std::size_t meta_idx =
        (static_cast<std::size_t>(layer) * total_uids_ + uid) * meta_bytes_per_blk_;
    std::uint8_t* m = page_meta_buf_.data() + meta_idx;
    auto* off_f16 = reinterpret_cast<std::uint16_t*>(m);
    auto* step_f16 = off_f16 + cfg_.num_kv_heads;
    auto* min_q = m + static_cast<std::size_t>(cfg_.num_kv_heads) * 2ULL * sizeof(std::uint16_t);
    auto* max_q = min_q + kv_dim;

    for (std::uint32_t kh = 0; kh < cfg_.num_kv_heads; ++kh) {
        float g_min = 1e30f;
        float g_max = -1e30f;
        for (std::uint32_t d = 0; d < cfg_.head_dim; ++d) {
            float d_min = 1e30f;
            float d_max = -1e30f;
            for (std::uint32_t t = 0; t < cfg_.block_size; ++t) {
                const std::size_t idx =
                    static_cast<std::size_t>(t) * kv_dim + static_cast<std::size_t>(kh) * cfg_.head_dim + d;
                const float kv = read_elem_f32(raw_k, idx, cfg_.elem_bytes);
                d_min = std::min(d_min, kv);
                d_max = std::max(d_max, kv);
            }
            tmp_k_f32_[d] = d_min;
            tmp_v_f32_[d] = d_max;
            g_min = std::min(g_min, d_min);
            g_max = std::max(g_max, d_max);
        }

        float offset = g_min - 0.002f * std::abs(g_min) - 1e-4f;
        std::uint16_t oh = f32_to_fp16(offset);
        float off_q = fp16_to_f32(oh);
        for (int tries = 0; tries < 8 && off_q > g_min; ++tries) {
            offset -= std::max(1e-4f, std::abs(g_min) * 0.005f);
            oh = f32_to_fp16(offset);
            off_q = fp16_to_f32(oh);
        }

        float step = std::max(1e-6f, ((g_max - off_q) / 254.0f) * 1.004f + 1e-6f);
        std::uint16_t sh = f32_to_fp16(step);
        float step_q = std::max(1e-6f, fp16_to_f32(sh));
        for (int tries = 0; tries < 8 && (off_q + 255.0f * step_q) < g_max; ++tries) {
            step *= 1.02f;
            sh = f32_to_fp16(step);
            step_q = std::max(1e-6f, fp16_to_f32(sh));
        }

        off_f16[kh] = oh;
        step_f16[kh] = sh;

        const float inv_step = 1.0f / step_q;
        for (std::uint32_t d = 0; d < cfg_.head_dim; ++d) {
            const std::size_t col = static_cast<std::size_t>(kh) * cfg_.head_dim + d;
            const int qlo =
                std::clamp(static_cast<int>(std::floor((tmp_k_f32_[d] - off_q) * inv_step)), 0, 255);
            const int qhi =
                std::clamp(static_cast<int>(std::ceil((tmp_v_f32_[d] - off_q) * inv_step)), 0, 255);
            min_q[col] = static_cast<std::uint8_t>(qlo);
            max_q[col] = static_cast<std::uint8_t>(qhi);
        }
    }
    records_[uid].has_page_meta = true;
}

void KvTierManager::decompress_block_int8(const std::uint8_t* src_4k_aligned,
                                          void* out_raw_k,
                                          void* out_raw_v) const noexcept {
    const std::uint32_t vecs = cfg_.block_size * cfg_.num_kv_heads;
    dequantize_half_block_int8(src_4k_aligned, vecs, cfg_.head_dim, cfg_.elem_bytes, out_raw_k);
    dequantize_half_block_int8(src_4k_aligned + quant_half_bytes_, vecs, cfg_.head_dim,
                               cfg_.elem_bytes, out_raw_v);
}

float KvTierManager::score_block_upper_bound(std::uint32_t seq_slot,
                                             std::uint32_t lb,
                                             std::uint32_t layer,
                                             const float* q_heads_f32,
                                             std::uint32_t num_q_heads) const noexcept {
    if (page_meta_buf_.empty() || !q_heads_f32 || num_q_heads == 0U) {
        return 0.0f;
    }
    const std::size_t uid = block_uid(seq_slot, lb);
    if (!records_[uid].has_page_meta) {
        return 0.0f;
    }
    const std::uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
    const std::uint32_t gqa = std::max<std::uint32_t>(1U, num_q_heads / cfg_.num_kv_heads);

    const std::size_t meta_idx =
        (static_cast<std::size_t>(layer) * total_uids_ + uid) * meta_bytes_per_blk_;
    const std::uint8_t* m = page_meta_buf_.data() + meta_idx;
    const auto* off_f16 = reinterpret_cast<const std::uint16_t*>(m);
    const auto* step_f16 = off_f16 + cfg_.num_kv_heads;
    const auto* min_q = m + static_cast<std::size_t>(cfg_.num_kv_heads) * 2ULL * sizeof(std::uint16_t);
    const auto* max_q = min_q + kv_dim;

    float best_head_score = -1e30f;
    for (std::uint32_t qh = 0; qh < num_q_heads; ++qh) {
        const std::uint32_t kh = qh / gqa;
        const float off_q = fp16_to_f32(off_f16[kh]);
        const float step_q = fp16_to_f32(step_f16[kh]);
        const float* qvec = q_heads_f32 + static_cast<std::size_t>(qh) * cfg_.head_dim;
        const std::size_t kh_off = static_cast<std::size_t>(kh) * cfg_.head_dim;

        float acc = 0.0f;
        for (std::uint32_t d = 0; d < cfg_.head_dim; ++d) {
            const float qv = qvec[d];
            const float kmin = off_q + static_cast<float>(min_q[kh_off + d]) * step_q;
            const float kmax = off_q + static_cast<float>(max_q[kh_off + d]) * step_q;
            acc += std::max(qv * kmin, qv * kmax);
        }
        best_head_score = std::max(best_head_score, acc);
    }
    return best_head_score;
}

KvResidencyTier KvTierManager::block_tier(std::uint32_t seq_slot,
                                          std::uint32_t lb) const noexcept {
    if (!initialized_ || seq_slot >= cfg_.max_seqs || lb >= cfg_.max_blocks_per_seq) {
        return KvResidencyTier::Unallocated;
    }
    return records_[block_uid(seq_slot, lb)].tier;
}

std::int32_t KvTierManager::tier0_phys_slot(std::uint32_t seq_slot,
                                            std::uint32_t lb) const noexcept {
    if (!initialized_ || seq_slot >= cfg_.max_seqs || lb >= cfg_.max_blocks_per_seq) {
        return -1;
    }
    const auto& r = records_[block_uid(seq_slot, lb)];
    return (r.tier == KvResidencyTier::Tier0_Vram) ? r.tier0_phys_slot : -1;
}

KvResidencyTier KvTierManager::block_tier_global(std::uint32_t uid) const noexcept {
    if (!initialized_ || !cfg_.global_ids || uid >= total_uids_) {
        return KvResidencyTier::Unallocated;
    }
    return records_[uid].tier;
}

void KvTierManager::register_tier0_block_global(std::uint32_t uid,
                                                std::int32_t phys_slot,
                                                std::uint64_t step_id) noexcept {
    if (!initialized_ || !cfg_.global_ids || uid >= total_uids_) {
        return;
    }
    auto& r = records_[uid];
    if (r.tier == KvResidencyTier::Tier1_Ram) {
        release_ram_slot(r.tier1_ram_slot);
        r.tier1_ram_slot = -1;
        if (stats_.tier1_ram_blocks > 0U) --stats_.tier1_ram_blocks;
    } else if (r.tier == KvResidencyTier::Tier2_Disk) {
        release_disk_slot(r.tier2_disk_slot);
        r.tier2_disk_slot = -1;
        if (stats_.tier2_disk_blocks > 0U) --stats_.tier2_disk_blocks;
    }
    if (r.tier != KvResidencyTier::Tier0_Vram) {
        r.tier = KvResidencyTier::Tier0_Vram;
        ++stats_.tier0_resident_blocks;
        stats_.peak_tier0_blocks = std::max(stats_.peak_tier0_blocks, stats_.tier0_resident_blocks);
    }
    r.tier0_phys_slot = phys_slot;
    r.last_access_step = step_id;
}

Status KvTierManager::offload_block_global(std::uint32_t uid,
                                           const void* const* layer_raw_k,
                                           const void* const* layer_raw_v,
                                           std::uint64_t step_id) {
    if (!initialized_ || !cfg_.global_ids || uid >= total_uids_ ||
        !layer_raw_k || !layer_raw_v) {
        return Status::InvalidArgument("Invalid offload_block_global arguments");
    }
    auto& r = records_[uid];
    if (r.tier == KvResidencyTier::Tier0_Vram) {
        r.tier0_phys_slot = -1;
        if (stats_.tier0_resident_blocks > 0U) --stats_.tier0_resident_blocks;
    }
    r.last_access_step = step_id;

    std::int32_t ram_slot = -1;
    if (auto st = ensure_tier1_slot_or_spill(0U, uid, ram_slot); !st.ok()) {
        return st;
    }
    if (ram_slot >= 0) {
        for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
            std::uint8_t* dst = ram_slot_layer_ptr(ram_slot, l);
            std::memcpy(dst, layer_raw_k[l], kv_k_block_bytes_);
            std::memcpy(dst + kv_k_block_bytes_, layer_raw_v[l], kv_v_block_bytes_);
        }
        r.tier = KvResidencyTier::Tier1_Ram;
        r.tier1_ram_slot = ram_slot;
        ram_slot_owner_uid_[static_cast<std::size_t>(ram_slot)] = static_cast<std::int64_t>(uid);
        ++stats_.tier1_ram_blocks;
        ++stats_.swaps_out;
        ++stats_.hiradix_ram_demotions;
        return Status::Ok();
    }

    if (cfg_.disk_tier_policy == TierPolicy::SequentialSnapshotOnly) {
        return Status::NotSupported(
            "Random Block=16 KV paging disabled on rotational HDD (sequential_snapshot_only)");
    }
    if (!disk_store_) {
        return Status::NotSupported("RAM KV budget exhausted and no disk block store configured");
    }
    if (free_disk_top_ == 0) {
        return Status::IoError("Tier-2 Disk slot pool exhausted");
    }
    const std::int32_t disk_slot = free_disk_slots_[--free_disk_top_];
    io_reqs_tmp_.clear();
    const std::uint64_t base_slot_off =
        static_cast<std::uint64_t>(disk_slot) * cfg_.num_layers * disk_slot_bytes_;
    for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
        std::uint8_t* dst =
            aligned_write_stage_base_ + static_cast<std::size_t>(l) * disk_slot_bytes_;
        std::memcpy(dst, layer_raw_k[l], kv_k_block_bytes_);
        std::memcpy(dst + kv_k_block_bytes_, layer_raw_v[l], kv_v_block_bytes_);
        io_reqs_tmp_.push_back(KvDiskIoReq{
            static_cast<std::uint64_t>(l),
            KvDiskOp::Write,
            base_slot_off + static_cast<std::uint64_t>(l) * disk_slot_bytes_,
            disk_slot_bytes_,
            dst,
        });
    }
    auto bres = disk_store_->submit_batch(io_reqs_tmp_.data(), io_reqs_tmp_.size());
    if (!bres.ok()) {
        free_disk_slots_[free_disk_top_++] = disk_slot;
        return bres.status();
    }
    if (auto st = disk_store_->wait_batch(bres.value()); !st.ok()) {
        free_disk_slots_[free_disk_top_++] = disk_slot;
        return st;
    }
    stats_.disk_write_bytes +=
        static_cast<std::uint64_t>(cfg_.num_layers) * disk_slot_bytes_;
    r.tier = KvResidencyTier::Tier2_Disk;
    r.tier2_disk_slot = disk_slot;
    ++stats_.tier2_disk_blocks;
    ++stats_.swaps_out;
    ++stats_.hiradix_disk_demotions;
    return Status::Ok();
}

Status KvTierManager::restore_block_global(std::uint32_t uid,
                                           void* const* layer_k,
                                           void* const* layer_v) {
    if (!initialized_ || !cfg_.global_ids || uid >= total_uids_ ||
        !layer_k || !layer_v) {
        return Status::InvalidArgument("Invalid restore_block_global arguments");
    }
    const auto& r = records_[uid];
    if (r.tier == KvResidencyTier::Tier1_Ram) {
        const std::int32_t ram_slot = r.tier1_ram_slot;
        for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
            const std::uint8_t* src = ram_slot_layer_ptr(ram_slot, l);
            std::memcpy(layer_k[l], src, kv_k_block_bytes_);
            std::memcpy(layer_v[l], src + kv_k_block_bytes_, kv_v_block_bytes_);
        }
        ++stats_.hiradix_ram_promotions;
        ++stats_.swaps_in;
        return Status::Ok();
    }
    if (r.tier == KvResidencyTier::Tier2_Disk) {
        if (!disk_store_) {
            return Status::NotSupported("Disk store unavailable during HiRadix restore");
        }
        if (cfg_.disk_tier_policy == TierPolicy::SequentialSnapshotOnly) {
            return Status::NotSupported(
                "Random Block=16 read disabled on rotational HDD (sequential_snapshot_only)");
        }
        const std::int32_t disk_slot = r.tier2_disk_slot;
        io_reqs_tmp_.clear();
        const std::uint64_t base_slot_off =
            static_cast<std::uint64_t>(disk_slot) * cfg_.num_layers * disk_slot_bytes_;
        for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
            io_reqs_tmp_.push_back(KvDiskIoReq{
                static_cast<std::uint64_t>(l),
                KvDiskOp::Read,
                base_slot_off + static_cast<std::uint64_t>(l) * disk_slot_bytes_,
                disk_slot_bytes_,
                aligned_write_stage_base_ + static_cast<std::size_t>(l) * disk_slot_bytes_,
            });
        }
        auto bres = disk_store_->submit_batch(io_reqs_tmp_.data(), io_reqs_tmp_.size());
        if (!bres.ok()) return bres.status();
        if (auto st = disk_store_->wait_batch(bres.value()); !st.ok()) return st;
        stats_.disk_read_bytes +=
            static_cast<std::uint64_t>(cfg_.num_layers) * disk_slot_bytes_;
        for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
            const std::uint8_t* src =
                aligned_write_stage_base_ + static_cast<std::size_t>(l) * disk_slot_bytes_;
            std::memcpy(layer_k[l], src, kv_k_block_bytes_);
            std::memcpy(layer_v[l], src + kv_k_block_bytes_, kv_v_block_bytes_);
        }
        ++stats_.hiradix_disk_promotions;
        ++stats_.swaps_in;
        return Status::Ok();
    }
    return Status::Ok();
}

std::uint8_t* KvTierManager::offload_global_stage_ptr(
    std::uint32_t batch_index, std::uint32_t layer) noexcept {
    if (!initialized_ || !cfg_.global_ids || !aligned_global_offload_base_ ||
        batch_index >= kGlobalOffloadBatchBlocks || layer >= cfg_.num_layers) {
        return nullptr;
    }
    return aligned_global_offload_base_ +
           (static_cast<std::size_t>(batch_index) * cfg_.num_layers + layer) * disk_slot_bytes_;
}

Status KvTierManager::offload_blocks_global_batch(const std::uint32_t* uids, std::size_t count,
                                                  std::uint64_t step_id) {
    if (!initialized_ || !cfg_.global_ids || !uids || count == 0U ||
        count > kGlobalOffloadBatchBlocks || !aligned_global_offload_base_ ||
        !aligned_global_spill_base_) {
        return Status::InvalidArgument("Invalid offload_blocks_global_batch arguments");
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (uids[i] >= total_uids_) {
            return Status::InvalidArgument("Global offload uid out of range");
        }
    }
    const std::size_t spill_needed =
        ram_capacity_slots_ == 0U
            ? count
            : (free_ram_top_ >= count ? 0U : count - free_ram_top_);
    if (spill_needed > 0U) {
        if (cfg_.disk_tier_policy == TierPolicy::SequentialSnapshotOnly) {
            return Status::NotSupported(
                "Random Block=16 KV paging disabled on rotational HDD (sequential_snapshot_only)");
        }
        if (!disk_store_) {
            return Status::NotSupported("RAM KV budget exhausted and no disk block store configured");
        }
        if (spill_needed > free_disk_top_) {
            return Status::IoError("Tier-2 Disk slot pool exhausted");
        }
    }
    io_reqs_tmp_.clear();
    std::size_t spill_idx = 0;
    std::size_t disk_writes = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t uid = uids[i];
        auto& r = records_[uid];
        if (r.tier == KvResidencyTier::Tier0_Vram) {
            r.tier0_phys_slot = -1;
            if (stats_.tier0_resident_blocks > 0U) --stats_.tier0_resident_blocks;
        }
        r.last_access_step = step_id;
        const std::uint8_t* src = aligned_global_offload_base_ +
                                  i * static_cast<std::size_t>(cfg_.num_layers) * disk_slot_bytes_;
        if (ram_capacity_slots_ > 0U) {
            std::int32_t ram_slot = -1;
            if (free_ram_top_ > 0U) {
                ram_slot = free_ram_slots_[--free_ram_top_];
            } else {
                std::int64_t victim_uid = -1;
                std::uint64_t victim_step = 0xFFFFFFFFFFFFFFFFULL;
                for (std::uint32_t slot_idx = 0; slot_idx < ram_capacity_slots_; ++slot_idx) {
                    const std::int64_t owner = ram_slot_owner_uid_[slot_idx];
                    if (owner < 0) continue;
                    const auto& vr = records_[static_cast<std::size_t>(owner)];
                    if (vr.tier == KvResidencyTier::Tier1_Ram &&
                        (victim_uid < 0 || vr.last_access_step < victim_step)) {
                        victim_uid = owner;
                        victim_step = vr.last_access_step;
                    }
                }
                if (victim_uid < 0) {
                    return Status::InternalError("Tier-1 RAM pool exhausted with no spill victim");
                }
                auto& vr = records_[static_cast<std::size_t>(victim_uid)];
                const std::int32_t vslot = vr.tier1_ram_slot;
                const std::int32_t dslot = free_disk_slots_[--free_disk_top_];
                std::uint8_t* sdst = aligned_global_spill_base_ +
                                     spill_idx * static_cast<std::size_t>(cfg_.num_layers) *
                                         disk_slot_bytes_;
                const std::uint64_t base_slot_off =
                    static_cast<std::uint64_t>(dslot) * cfg_.num_layers * disk_slot_bytes_;
                for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
                    std::uint8_t* dst_layer =
                        sdst + static_cast<std::size_t>(l) * disk_slot_bytes_;
                    std::memcpy(dst_layer,
                                ram_slot_layer_ptr(vslot, l), kv_pair_block_bytes_);
                }
                io_reqs_tmp_.push_back(KvDiskIoReq{
                    0ULL,
                    KvDiskOp::Write,
                    base_slot_off,
                    static_cast<std::size_t>(cfg_.num_layers) * disk_slot_bytes_,
                    sdst,
                });
                ++spill_idx;
                ++disk_writes;
                vr.tier = KvResidencyTier::Tier2_Disk;
                vr.tier1_ram_slot = -1;
                vr.tier2_disk_slot = dslot;
                if (stats_.tier1_ram_blocks > 0U) --stats_.tier1_ram_blocks;
                ++stats_.tier2_disk_blocks;
                ++stats_.ram_evictions_to_disk;
                ++stats_.hiradix_disk_demotions;
                ram_slot = vslot;
            }
            for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
                std::memcpy(ram_slot_layer_ptr(ram_slot, l),
                            src + static_cast<std::size_t>(l) * disk_slot_bytes_,
                            kv_pair_block_bytes_);
            }
            r.tier = KvResidencyTier::Tier1_Ram;
            r.tier1_ram_slot = ram_slot;
            r.tier2_disk_slot = -1;
            ram_slot_owner_uid_[static_cast<std::size_t>(ram_slot)] =
                static_cast<std::int64_t>(uid);
            ++stats_.tier1_ram_blocks;
            ++stats_.swaps_out;
            ++stats_.hiradix_ram_demotions;
        } else {
            const std::int32_t dslot = free_disk_slots_[--free_disk_top_];
            const std::uint64_t base_slot_off =
                static_cast<std::uint64_t>(dslot) * cfg_.num_layers * disk_slot_bytes_;
            io_reqs_tmp_.push_back(KvDiskIoReq{
                0ULL,
                KvDiskOp::Write,
                base_slot_off,
                static_cast<std::size_t>(cfg_.num_layers) * disk_slot_bytes_,
                const_cast<std::uint8_t*>(src),
            });
            ++disk_writes;
            r.tier = KvResidencyTier::Tier2_Disk;
            r.tier1_ram_slot = -1;
            r.tier2_disk_slot = dslot;
            ++stats_.tier2_disk_blocks;
            ++stats_.swaps_out;
            ++stats_.hiradix_disk_demotions;
        }
    }
    if (disk_writes > 0U) {
        auto bres = disk_store_->submit_batch(io_reqs_tmp_.data(), io_reqs_tmp_.size());
        if (!bres.ok()) return bres.status();
        if (auto st = disk_store_->wait_batch(bres.value()); !st.ok()) return st;
        stats_.disk_write_bytes +=
            static_cast<std::uint64_t>(disk_writes) * cfg_.num_layers * disk_slot_bytes_;
    }
    return Status::Ok();
}

const std::uint8_t* KvTierManager::restored_global_layer_ptr(
    std::uint32_t batch_index, std::uint32_t layer) const noexcept {
    if (!initialized_ || !cfg_.global_ids || !aligned_global_restore_base_ ||
        batch_index >= kGlobalRestoreBatchBlocks || layer >= cfg_.num_layers) {
        return nullptr;
    }
    return aligned_global_restore_base_ +
           (static_cast<std::size_t>(batch_index) * cfg_.num_layers + layer) * disk_slot_bytes_;
}

Status KvTierManager::restore_blocks_global_batch(const std::uint32_t* uids, std::size_t count) {
    if (!initialized_ || !cfg_.global_ids || !uids || count == 0U ||
        count > kGlobalRestoreBatchBlocks || !aligned_global_restore_base_) {
        return Status::InvalidArgument("Invalid restore_blocks_global_batch arguments");
    }
    io_reqs_tmp_.clear();
    std::size_t disk_blocks = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t uid = uids[i];
        if (uid >= total_uids_) {
            return Status::InvalidArgument("Global restore uid out of range");
        }
        const auto& r = records_[uid];
        std::uint8_t* base = aligned_global_restore_base_ +
                             i * static_cast<std::size_t>(cfg_.num_layers) * disk_slot_bytes_;
        if (r.tier == KvResidencyTier::Tier1_Ram) {
            if (r.tier1_ram_slot < 0) {
                return Status::InternalError("Invalid Tier-1 slot during batched restore");
            }
            for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
                const std::uint8_t* src =
                    ram_slot_layer_ptr(static_cast<std::int32_t>(r.tier1_ram_slot), l);
                std::memcpy(base + static_cast<std::size_t>(l) * disk_slot_bytes_,
                            src, kv_pair_block_bytes_);
            }
        } else if (r.tier == KvResidencyTier::Tier2_Disk) {
            if (!disk_store_) {
                return Status::NotSupported("Disk store unavailable during HiRadix batch restore");
            }
            if (cfg_.disk_tier_policy == TierPolicy::SequentialSnapshotOnly) {
                return Status::NotSupported(
                    "Random Block=16 read disabled on rotational HDD (sequential_snapshot_only)");
            }
            const std::uint64_t base_slot_off = static_cast<std::uint64_t>(r.tier2_disk_slot) *
                                                cfg_.num_layers * disk_slot_bytes_;
            // Layers of one block are contiguous on disk and in the staging buffer:
            // issue a single large 4 KiB-aligned transfer instead of per-layer I/O.
            io_reqs_tmp_.push_back(KvDiskIoReq{
                0ULL,
                KvDiskOp::Read,
                base_slot_off,
                static_cast<std::size_t>(cfg_.num_layers) * disk_slot_bytes_,
                base,
            });
            ++disk_blocks;
        }
    }
    if (disk_blocks > 0U) {
        auto bres = disk_store_->submit_batch(io_reqs_tmp_.data(), io_reqs_tmp_.size());
        if (!bres.ok()) return bres.status();
        if (auto st = disk_store_->wait_batch(bres.value()); !st.ok()) return st;
        stats_.disk_read_bytes +=
            static_cast<std::uint64_t>(disk_blocks) * cfg_.num_layers * disk_slot_bytes_;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const auto& r = records_[uids[i]];
        if (r.tier == KvResidencyTier::Tier1_Ram) {
            ++stats_.hiradix_ram_promotions;
            ++stats_.swaps_in;
        } else if (r.tier == KvResidencyTier::Tier2_Disk) {
            ++stats_.hiradix_disk_promotions;
            ++stats_.swaps_in;
        }
    }
    return Status::Ok();
}

void KvTierManager::release_block_global(std::uint32_t uid) noexcept {
    if (!initialized_ || !cfg_.global_ids || uid >= total_uids_) {
        return;
    }
    auto& r = records_[uid];
    if (r.tier == KvResidencyTier::Tier0_Vram) {
        if (stats_.tier0_resident_blocks > 0U) --stats_.tier0_resident_blocks;
    } else if (r.tier == KvResidencyTier::Tier1_Ram) {
        release_ram_slot(r.tier1_ram_slot);
        if (stats_.tier1_ram_blocks > 0U) --stats_.tier1_ram_blocks;
    } else if (r.tier == KvResidencyTier::Tier2_Disk) {
        release_disk_slot(r.tier2_disk_slot);
        if (stats_.tier2_disk_blocks > 0U) --stats_.tier2_disk_blocks;
    }
    r = BlockRecord{};
}

bool KvTierManager::is_block_pinned_in_tier0(std::uint32_t /*seq_slot*/,
                                             std::uint32_t lb,
                                             std::uint32_t active_seq_blocks) const noexcept {
    if (lb < cfg_.sink_blocks) {
        return true;
    }
    if (active_seq_blocks <= cfg_.recent_window_blocks ||
        lb >= (active_seq_blocks - cfg_.recent_window_blocks)) {
        return true;
    }
    return false;
}

void KvTierManager::register_tier0_block(std::uint32_t seq_slot,
                                         std::uint32_t lb,
                                         std::int32_t phys_slot,
                                         std::uint64_t step_id) noexcept {
    if (!initialized_ || seq_slot >= cfg_.max_seqs || lb >= cfg_.max_blocks_per_seq) {
        return;
    }
    auto& r = records_[block_uid(seq_slot, lb)];
    if (r.tier == KvResidencyTier::Tier1_Ram) {
        release_ram_slot(r.tier1_ram_slot);
        r.tier1_ram_slot = -1;
        --stats_.tier1_ram_blocks;
    } else if (r.tier == KvResidencyTier::Tier2_Disk) {
        release_disk_slot(r.tier2_disk_slot);
        r.tier2_disk_slot = -1;
        --stats_.tier2_disk_blocks;
    }
    if (r.tier != KvResidencyTier::Tier0_Vram) {
        ram_warm_erase_uid(block_uid(seq_slot, lb));
        const std::int64_t t_uid = static_cast<std::int64_t>(block_uid(seq_slot, lb));
        if (stage_cache_slots_ > 0U) {
            for (std::size_t i = 0; i < stage_slot_uid_.size(); ++i) {
                if (stage_slot_uid_[i] == t_uid) {
                    stage_slot_uid_[i] = -1;
                    stage_slot_stamp_[i] = 0ULL;
                }
            }
        }
        r.tier = KvResidencyTier::Tier0_Vram;
        ++stats_.tier0_resident_blocks;
        stats_.peak_tier0_blocks = std::max(stats_.peak_tier0_blocks, stats_.tier0_resident_blocks);
    }
    sequence_block_highwater_[seq_slot] = std::max(sequence_block_highwater_[seq_slot], lb + 1U);
    r.tier0_phys_slot = phys_slot;
    r.last_access_step = step_id;
}

std::int32_t KvTierManager::select_eviction_victim_block(
    std::uint32_t seq_slot, std::uint32_t active_seq_blocks) const noexcept {
    if (!initialized_ || seq_slot >= cfg_.max_seqs) {
        return -1;
    }
    const std::uint32_t end_lb = std::min(active_seq_blocks, cfg_.max_blocks_per_seq);
    std::int32_t best_lb = -1;
    std::uint64_t best_step = 0xFFFFFFFFFFFFFFFFULL;
    for (std::uint32_t lb = 0; lb < end_lb; ++lb) {
        if (is_block_pinned_in_tier0(seq_slot, lb, active_seq_blocks)) {
            continue;
        }
        const auto& r = records_[block_uid(seq_slot, lb)];
        if (r.tier != KvResidencyTier::Tier0_Vram) {
            continue;
        }
        if (best_lb < 0 || r.last_access_step < best_step ||
            (r.last_access_step == best_step && static_cast<std::int32_t>(lb) < best_lb)) {
            best_lb = static_cast<std::int32_t>(lb);
            best_step = r.last_access_step;
        }
    }
    return best_lb;
}

Status KvTierManager::ensure_tier1_slot_or_spill(std::uint32_t /*seq_slot*/,
                                                 std::uint32_t /*lb*/,
                                                 std::int32_t& out_ram_slot) {
    out_ram_slot = -1;
    if (ram_capacity_slots_ == 0) {
        return Status::Ok();
    }
    if (free_ram_top_ > 0) {
        out_ram_slot = free_ram_slots_[--free_ram_top_];
        return Status::Ok();
    }

    // Spill oldest unpinned Tier-1 block to Tier-2 Disk to free its RAM slot.
    std::int64_t victim_uid = -1;
    std::uint64_t victim_step = 0xFFFFFFFFFFFFFFFFULL;
    for (std::uint32_t slot = 0; slot < ram_capacity_slots_; ++slot) {
        const std::int64_t owner = ram_slot_owner_uid_[slot];
        if (owner < 0) {
            continue;
        }
        const auto& r = records_[static_cast<std::size_t>(owner)];
        if (r.tier == KvResidencyTier::Tier1_Ram &&
            (victim_uid < 0 || r.last_access_step < victim_step)) {
            victim_uid = owner;
            victim_step = r.last_access_step;
        }
    }
    if (victim_uid < 0) {
        return Status::InternalError("Tier-1 RAM pool exhausted with no spill victim");
    }
    if (auto st = spill_ram_slot_to_disk(static_cast<std::size_t>(victim_uid)); !st.ok()) {
        return st;
    }
    out_ram_slot = free_ram_slots_[--free_ram_top_];
    return Status::Ok();
}

Status KvTierManager::spill_ram_slot_to_disk(std::size_t uid) {
    if (cfg_.disk_tier_policy == TierPolicy::SequentialSnapshotOnly) {
        return Status::NotSupported(
            "Random Block=16 KV paging disabled on rotational HDD (sequential_snapshot_only)");
    }
    if (!disk_store_) {
        return Status::NotSupported("RAM KV budget exceeded and no disk block store configured");
    }
    if (free_disk_top_ == 0) {
        return Status::IoError("Tier-2 Disk slot pool exhausted");
    }
    auto& r = records_[uid];
    const std::int32_t ram_slot = r.tier1_ram_slot;
    const std::int32_t disk_slot = free_disk_slots_[--free_disk_top_];

    io_reqs_tmp_.clear();
    const std::uint64_t base_slot_off =
        static_cast<std::uint64_t>(disk_slot) * cfg_.num_layers * disk_slot_bytes_;
    for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
        io_reqs_tmp_.push_back(KvDiskIoReq{
            static_cast<std::uint64_t>(l),
            KvDiskOp::Write,
            base_slot_off + static_cast<std::uint64_t>(l) * disk_slot_bytes_,
            disk_slot_bytes_,
            ram_slot_layer_ptr(ram_slot, l),
        });
    }
    auto bres = disk_store_->submit_batch(io_reqs_tmp_.data(), io_reqs_tmp_.size());
    if (!bres.ok()) {
        free_disk_slots_[free_disk_top_++] = disk_slot;
        return bres.status();
    }
    if (auto st = disk_store_->wait_batch(bres.value()); !st.ok()) {
        free_disk_slots_[free_disk_top_++] = disk_slot;
        return st;
    }

    stats_.disk_write_bytes +=
        static_cast<std::uint64_t>(cfg_.num_layers) * disk_slot_bytes_;
    release_ram_slot(ram_slot);
    --stats_.tier1_ram_blocks;

    r.tier1_ram_slot = -1;
    r.tier2_disk_slot = disk_slot;
    r.tier = KvResidencyTier::Tier2_Disk;
    ++stats_.tier2_disk_blocks;
    ++stats_.ram_evictions_to_disk;
    return Status::Ok();
}

void KvTierManager::release_ram_slot(std::int32_t ram_slot) noexcept {
    if (ram_slot >= 0 && static_cast<std::uint32_t>(ram_slot) < ram_capacity_slots_) {
        ram_slot_owner_uid_[static_cast<std::size_t>(ram_slot)] = -1;
        free_ram_slots_[free_ram_top_++] = ram_slot;
    }
}

void KvTierManager::release_disk_slot(std::int32_t disk_slot) noexcept {
    if (disk_slot >= 0 && free_disk_top_ < free_disk_slots_.size()) {
        free_disk_slots_[free_disk_top_++] = disk_slot;
    }
}

Status KvTierManager::offload_block_from_tier0(std::uint32_t seq_slot,
                                               std::uint32_t lb,
                                               const void* const* layer_raw_k,
                                               const void* const* layer_raw_v,
                                               std::uint64_t step_id) {
    if (!initialized_ || seq_slot >= cfg_.max_seqs || lb >= cfg_.max_blocks_per_seq ||
        !layer_raw_k || !layer_raw_v) {
        return Status::InvalidArgument("Invalid offload_block_from_tier0 arguments");
    }

    const std::size_t uid = block_uid(seq_slot, lb);
    auto& r = records_[uid];
    if (r.tier == KvResidencyTier::Tier0_Vram) {
        r.tier0_phys_slot = -1;
        --stats_.tier0_resident_blocks;
    }
    r.last_access_step = step_id;

    std::int32_t ram_slot = -1;
    if (auto st = ensure_tier1_slot_or_spill(seq_slot, lb, ram_slot); !st.ok()) {
        return st;
    }

    if (ram_slot >= 0) {
        for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
            std::uint8_t* dst = ram_slot_layer_ptr(ram_slot, l);
            if (cfg_.sparse_mode == KvSparseOffloadMode::Int8) {
                compress_block_int8_and_update_meta(seq_slot, lb, l, layer_raw_k[l],
                                                    layer_raw_v[l], dst);
            } else {
                std::memcpy(dst, layer_raw_k[l], kv_half_block_bytes_);
                std::memcpy(dst + kv_half_block_bytes_, layer_raw_v[l], kv_half_block_bytes_);
            }
        }
        r.tier = KvResidencyTier::Tier1_Ram;
        r.tier1_ram_slot = ram_slot;
        ram_slot_owner_uid_[static_cast<std::size_t>(ram_slot)] = static_cast<std::int64_t>(uid);
        ++stats_.tier1_ram_blocks;
        ++stats_.swaps_out;
        return Status::Ok();
    }

    // RAM budget == 0 slots: write directly through write-staging to Tier-2 Disk.
    if (cfg_.disk_tier_policy == TierPolicy::SequentialSnapshotOnly) {
        return Status::NotSupported(
            "Random Block=16 KV paging disabled on rotational HDD (sequential_snapshot_only)");
    }
    if (!disk_store_) {
        return Status::NotSupported("RAM KV budget exhausted and no disk block store configured");
    }
    if (free_disk_top_ == 0) {
        return Status::IoError("Tier-2 Disk slot pool exhausted");
    }

    const std::int32_t disk_slot = free_disk_slots_[--free_disk_top_];
    io_reqs_tmp_.clear();
    const std::uint64_t base_slot_off =
        static_cast<std::uint64_t>(disk_slot) * cfg_.num_layers * disk_slot_bytes_;

    for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
        std::uint8_t* dst = aligned_write_stage_base_ + static_cast<std::size_t>(l) * disk_slot_bytes_;
        if (cfg_.sparse_mode == KvSparseOffloadMode::Int8) {
            compress_block_int8_and_update_meta(seq_slot, lb, l, layer_raw_k[l], layer_raw_v[l],
                                                dst);
        } else {
            std::memcpy(dst, layer_raw_k[l], kv_k_block_bytes_);
            std::memcpy(dst + kv_k_block_bytes_, layer_raw_v[l], kv_v_block_bytes_);
        }
        io_reqs_tmp_.push_back(KvDiskIoReq{
            static_cast<std::uint64_t>(l),
            KvDiskOp::Write,
            base_slot_off + static_cast<std::uint64_t>(l) * disk_slot_bytes_,
            disk_slot_bytes_,
            dst,
        });
    }
    auto bres = disk_store_->submit_batch(io_reqs_tmp_.data(), io_reqs_tmp_.size());
    if (!bres.ok()) {
        free_disk_slots_[free_disk_top_++] = disk_slot;
        return bres.status();
    }
    if (auto st = disk_store_->wait_batch(bres.value()); !st.ok()) {
        free_disk_slots_[free_disk_top_++] = disk_slot;
        return st;
    }

    stats_.disk_write_bytes +=
        static_cast<std::uint64_t>(cfg_.num_layers) * disk_slot_bytes_;
    r.tier = KvResidencyTier::Tier2_Disk;
    r.tier2_disk_slot = disk_slot;
    ++stats_.tier2_disk_blocks;
    ++stats_.swaps_out;
    return Status::Ok();
}

Status KvTierManager::submit_layer_restore_prefetch(std::uint32_t seq_slot,
                                                    std::uint32_t layer,
                                                    const std::uint32_t* lbs,
                                                    std::size_t count,
                                                    std::uint32_t stage_bank_idx) {
    if (!initialized_ || layer >= cfg_.num_layers) {
        return Status::InvalidArgument("Invalid layer for submit_layer_restore_prefetch");
    }
    if (cfg_.disk_tier_policy == TierPolicy::SequentialSnapshotOnly && ram_capacity_slots_ == 0U) {
        return Status::NotSupported(
            "Random Block=16 read disabled on rotational HDD (sequential_snapshot_only)");
    }
    if (count == 0 || !lbs) {
        return Status::Ok();
    }
    if (count > stage_bank_cap_) {
        return Status::InvalidArgument("Prefetch count exceeds stage bank capacity");
    }

    auto& pb = pending_layer_batches_[layer];
    if (pb.handle.valid()) {
        if (disk_store_) {
            if (auto st = disk_store_->wait_batch(pb.handle); !st.ok()) {
                pb.handle = KvDiskBatchHandle{};
                pb.lbs.clear();
                return st;
            }
        }
        pb.handle = KvDiskBatchHandle{};
        pb.lbs.clear();
    }
    pb.count = static_cast<std::uint32_t>(count);
    pb.bank_idx = stage_bank_idx & 1U;
    pb.lbs.assign(lbs, lbs + count);

    io_reqs_tmp_.clear();
    for (std::size_t i = 0; i < count; ++i) {
        const auto& r = records_[block_uid(seq_slot, lbs[i])];
        if (r.tier == KvResidencyTier::Tier2_Disk) {
            if (!disk_store_) {
                return Status::NotSupported("Disk store unavailable during restore prefetch");
            }
            if (cfg_.disk_tier_policy == TierPolicy::SequentialSnapshotOnly) {
                return Status::NotSupported(
                    "Random Block=16 read disabled on rotational HDD (sequential_snapshot_only)");
            }
            const std::uint64_t off =
                (static_cast<std::uint64_t>(r.tier2_disk_slot) * cfg_.num_layers + layer) *
                disk_slot_bytes_;
            io_reqs_tmp_.push_back(KvDiskIoReq{
                static_cast<std::uint64_t>(i),
                KvDiskOp::Read,
                off,
                disk_slot_bytes_,
                stage_bank_slot_ptr(pb.bank_idx, static_cast<std::uint32_t>(i)),
            });
        }
    }
    if (!io_reqs_tmp_.empty()) {
        auto bres = disk_store_->submit_batch(io_reqs_tmp_.data(), io_reqs_tmp_.size());
        if (!bres.ok()) {
            return bres.status();
        }
        pb.handle = bres.value();
    }
    return Status::Ok();
}

Status KvTierManager::wait_and_materialize_layer_restore(std::uint32_t seq_slot,
                                                         std::uint32_t layer,
                                                         const std::uint32_t* lbs,
                                                         std::size_t count,
                                                         void* const* dst_k_per_blk,
                                                         void* const* dst_v_per_blk,
                                                         std::uint32_t stage_bank_idx) {
    if (!initialized_ || layer >= cfg_.num_layers) {
        return Status::InvalidArgument("Invalid layer for materialize restore");
    }
    if (count == 0 || !lbs || !dst_k_per_blk || !dst_v_per_blk) {
        return Status::Ok();
    }

    auto& pb = pending_layer_batches_[layer];
    if (!pb.handle.valid() && pb.lbs.empty()) {
        // Caller skipped submit_layer_restore_prefetch; submit synchronously now.
        if (auto st = submit_layer_restore_prefetch(seq_slot, layer, lbs, count, stage_bank_idx);
            !st.ok()) {
            return st;
        }
    }
    if (pb.handle.valid()) {
        if (auto st = disk_store_->wait_batch(pb.handle); !st.ok()) {
            return st;
        }
        stats_.disk_read_bytes +=
            static_cast<std::uint64_t>(pb.handle.expected_count) * disk_slot_bytes_;
        pb.handle = KvDiskBatchHandle{};
    }

    for (std::size_t i = 0; i < count; ++i) {
        const auto& r = records_[block_uid(seq_slot, lbs[i])];
        const std::uint8_t* src = nullptr;
        if (r.tier == KvResidencyTier::Tier1_Ram) {
            src = ram_slot_layer_ptr(r.tier1_ram_slot, layer);
        } else if (r.tier == KvResidencyTier::Tier2_Disk) {
            src = stage_bank_slot_ptr(pb.bank_idx, static_cast<std::uint32_t>(i));
        } else {
            continue;
        }
        if (cfg_.sparse_mode == KvSparseOffloadMode::Int8) {
            decompress_block_int8(src, dst_k_per_blk[i], dst_v_per_blk[i]);
        } else {
            std::memcpy(dst_k_per_blk[i], src, kv_k_block_bytes_);
            std::memcpy(dst_v_per_blk[i], src + kv_k_block_bytes_, kv_v_block_bytes_);
        }
        ++stats_.swaps_in;
    }
    pb.lbs.clear();
    return Status::Ok();
}

void KvTierManager::free_sequence(std::uint32_t seq_slot) noexcept {
    if (!initialized_ || seq_slot >= cfg_.max_seqs) {
        return;
    }
    for (std::uint32_t lb = 0; lb < cfg_.max_blocks_per_seq; ++lb) {
        auto& r = records_[block_uid(seq_slot, lb)];
        if (r.tier == KvResidencyTier::Tier0_Vram) {
            --stats_.tier0_resident_blocks;
        } else if (r.tier == KvResidencyTier::Tier1_Ram) {
            release_ram_slot(r.tier1_ram_slot);
            --stats_.tier1_ram_blocks;
        } else if (r.tier == KvResidencyTier::Tier2_Disk) {
            release_disk_slot(r.tier2_disk_slot);
            --stats_.tier2_disk_blocks;
        }
        r = BlockRecord{};
    }
    for (auto& b : pending_layer_batches_) {
        if (b.handle.valid() && disk_store_) {
            (void)disk_store_->wait_batch(b.handle);
        }
        b.handle = KvDiskBatchHandle{};
        b.lbs.clear();
    }
    for (auto& pt : prev_topk_) {
        pt.clear();
    }
    invalidate_caches_for_seq(seq_slot);
    sequence_block_highwater_[seq_slot] = 0U;
}

void KvTierManager::rollback_seq_to(std::uint32_t seq_slot,
                                   std::uint32_t total_tokens) noexcept {
    if (!initialized_ || seq_slot >= cfg_.max_seqs) {
        return;
    }
    const std::uint32_t keep = total_tokens / cfg_.block_size +
                               (total_tokens % cfg_.block_size != 0U ? 1U : 0U);
    const std::uint32_t old = sequence_block_highwater_[seq_slot];
    if (keep >= old) {
        return;
    }
    // Recent speculative blocks cannot be evicted while a verification transaction runs.
    // No I/O is submitted here; retain all prefix cache state, including previous Top-K.
    for (std::uint32_t lb = keep; lb < old; ++lb) {
        const auto uid = block_uid(seq_slot, lb);
        auto& r = records_[uid];
        if (r.tier == KvResidencyTier::Tier0_Vram) {
            --stats_.tier0_resident_blocks;
        } else if (r.tier == KvResidencyTier::Tier1_Ram) {
            release_ram_slot(r.tier1_ram_slot);
            --stats_.tier1_ram_blocks;
        } else if (r.tier == KvResidencyTier::Tier2_Disk) {
            release_disk_slot(r.tier2_disk_slot);
            --stats_.tier2_disk_blocks;
        }
        // Generation keys for these UIDs must not survive physical slot reuse.
        ram_warm_erase_uid(uid);
        for (std::size_t i = 0; i < stage_slot_uid_.size(); ++i) {
            if (stage_slot_uid_[i] == static_cast<std::int64_t>(uid)) {
                stage_slot_uid_[i] = -1;
                stage_slot_stamp_[i] = 0;
            }
        }
        r = BlockRecord{};
    }
    sequence_block_highwater_[seq_slot] = keep;
}

const std::uint8_t* KvTierManager::layer_page_meta_ptr(std::uint32_t layer) const noexcept {
    if (page_meta_buf_.empty() || layer >= cfg_.num_layers) {
        return nullptr;
    }
    return page_meta_buf_.data() +
           static_cast<std::size_t>(layer) * total_uids_ * meta_bytes_per_blk_;
}

std::size_t KvTierManager::layer_page_meta_bytes() const noexcept {
    return page_meta_buf_.empty() ? 0ULL
                                  : (static_cast<std::size_t>(total_uids_) * meta_bytes_per_blk_);
}

bool KvTierManager::is_block_cold_candidate(std::uint32_t seq_slot,
                                            std::uint32_t lb,
                                            std::uint32_t active_seq_blocks) const noexcept {
    if (!initialized_ || seq_slot >= cfg_.max_seqs || lb >= cfg_.max_blocks_per_seq ||
        is_block_pinned_in_tier0(seq_slot, lb, active_seq_blocks)) {
        return false;
    }
    const auto t = records_[block_uid(seq_slot, lb)].tier;
    return (t == KvResidencyTier::Tier1_Ram || t == KvResidencyTier::Tier2_Disk);
}

std::int32_t KvTierManager::stage_cache_find(std::uint32_t layer,
                                             std::size_t uid) const noexcept {
    if (stage_cache_slots_ == 0U || layer >= cfg_.num_layers) {
        return -1;
    }
    const std::size_t base = static_cast<std::size_t>(layer) * stage_cache_slots_;
    const std::int64_t key = static_cast<std::int64_t>(uid);
    for (std::uint32_t s = 0; s < stage_cache_slots_; ++s) {
        if (stage_slot_uid_[base + s] == key) {
            return static_cast<std::int32_t>(s);
        }
    }
    return -1;
}

void KvTierManager::stage_cache_touch(std::uint32_t layer, std::uint32_t slot_idx) noexcept {
    const std::size_t idx = static_cast<std::size_t>(layer) * stage_cache_slots_ + slot_idx;
    stage_slot_stamp_[idx] = ++stage_lru_clock_;
}

std::uint32_t KvTierManager::stage_cache_alloc_lru(std::uint32_t layer,
                                                   std::size_t uid,
                                                   std::uint64_t protect_mark) noexcept {
    const std::size_t base = static_cast<std::size_t>(layer) * stage_cache_slots_;
    std::uint32_t victim = 0U;
    std::uint64_t best_stamp = 0xFFFFFFFFFFFFFFFFULL;
    for (std::uint32_t s = 0; s < stage_cache_slots_; ++s) {
        const std::size_t idx = base + s;
        if (stage_slot_uid_[idx] < 0) {
            victim = s;
            break;
        }
        const std::uint64_t st = stage_slot_stamp_[idx];
        if (st >= protect_mark) {
            continue;
        }
        if (st < best_stamp) {
            best_stamp = st;
            victim = s;
        }
    }
    const std::size_t vidx = base + victim;
    stage_slot_uid_[vidx] = static_cast<std::int64_t>(uid);
    stage_slot_stamp_[vidx] = ++stage_lru_clock_;
    return victim;
}

void KvTierManager::invalidate_caches_for_seq(std::uint32_t seq_slot) noexcept {
    const std::size_t lo = static_cast<std::size_t>(seq_slot) * cfg_.max_blocks_per_seq;
    const std::size_t hi = lo + cfg_.max_blocks_per_seq;
    if (stage_cache_slots_ > 0U) {
        for (std::size_t i = 0; i < stage_slot_uid_.size(); ++i) {
            const std::int64_t u = stage_slot_uid_[i];
            if (u >= static_cast<std::int64_t>(lo) && u < static_cast<std::int64_t>(hi)) {
                stage_slot_uid_[i] = -1;
                stage_slot_stamp_[i] = 0ULL;
            }
        }
    }
    if (ram_warm_cap_ > 0U) {
        for (std::uint32_t s = 0; s < ram_warm_cap_; ++s) {
            const std::uint64_t k = ram_warm_keys_[s];
            if (k != ~0ULL) {
                const std::size_t u = static_cast<std::size_t>(k & 0xFFFFFFFFULL);
                if (u >= lo && u < hi) {
                    // Erase from open-addressed hash table via tombstone-free backward shift.
                    std::uint32_t idx =
                        static_cast<std::uint32_t>((k * 11400714819323198485ULL) >> 32) &
                        ram_warm_hash_mask_;
                    while (ram_warm_hash_keys_[idx] != ~0ULL && ram_warm_hash_keys_[idx] != k) {
                        idx = (idx + 1U) & ram_warm_hash_mask_;
                    }
                    if (ram_warm_hash_keys_[idx] == k) {
                        std::uint32_t cur = idx;
                        for (;;) {
                            std::uint32_t nxt = (cur + 1U) & ram_warm_hash_mask_;
                            if (ram_warm_hash_keys_[nxt] == ~0ULL) {
                                ram_warm_hash_keys_[cur] = ~0ULL;
                                ram_warm_hash_slots_[cur] = -1;
                                break;
                            }
                            const std::uint32_t ideal = static_cast<std::uint32_t>(
                                (ram_warm_hash_keys_[nxt] * 11400714819323198485ULL) >> 32) &
                                ram_warm_hash_mask_;
                            const bool shift = (cur <= nxt) ? (ideal <= cur || ideal > nxt)
                                                            : (ideal <= cur && ideal > nxt);
                            if (shift) {
                                ram_warm_hash_keys_[cur] = ram_warm_hash_keys_[nxt];
                                ram_warm_hash_slots_[cur] = ram_warm_hash_slots_[nxt];
                                cur = nxt;
                            } else {
                                nxt = (nxt + 1U) & ram_warm_hash_mask_;
                                // Find next move or empty.
                                ram_warm_hash_keys_[cur] = ~0ULL;
                                ram_warm_hash_slots_[cur] = -1;
                                break;
                            }
                        }
                    }
                    ram_warm_keys_[s] = ~0ULL;
                    ram_warm_stamp_[s] = 0ULL;
                }
            }
        }
    }
}

std::int32_t KvTierManager::ram_warm_find(std::uint32_t layer,
                                          std::size_t uid) const noexcept {
    if (ram_warm_cap_ == 0U) {
        return -1;
    }
    const std::uint64_t key =
        (static_cast<std::uint64_t>(layer) << 32) | static_cast<std::uint64_t>(uid);
    std::uint32_t idx =
        static_cast<std::uint32_t>((key * 11400714819323198485ULL) >> 32) &
        ram_warm_hash_mask_;
    while (ram_warm_hash_keys_[idx] != ~0ULL) {
        if (ram_warm_hash_keys_[idx] == key) {
            return ram_warm_hash_slots_[idx];
        }
        idx = (idx + 1U) & ram_warm_hash_mask_;
    }
    return -1;
}

void KvTierManager::ram_warm_erase_uid(std::size_t uid) noexcept {
    if (ram_warm_cap_ == 0U) {
        return;
    }
    for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const std::int32_t slot = ram_warm_find(l, uid);
        if (slot < 0) {
            continue;
        }
        const std::uint64_t key = ram_warm_keys_[static_cast<std::size_t>(slot)];
        ram_warm_keys_[static_cast<std::size_t>(slot)] = ~0ULL;
        ram_warm_stamp_[static_cast<std::size_t>(slot)] = 0ULL;
        std::uint32_t idx =
            static_cast<std::uint32_t>((key * 11400714819323198485ULL) >> 32) &
            ram_warm_hash_mask_;
        while (ram_warm_hash_keys_[idx] != ~0ULL && ram_warm_hash_keys_[idx] != key) {
            idx = (idx + 1U) & ram_warm_hash_mask_;
        }
        if (ram_warm_hash_keys_[idx] == key) {
            ram_warm_hash_keys_[idx] = ~0ULL;
            ram_warm_hash_slots_[idx] = -1;
            // Re-insert contiguous cluster after erased slot to preserve linear probing.
            std::uint32_t cur = (idx + 1U) & ram_warm_hash_mask_;
            while (ram_warm_hash_keys_[cur] != ~0ULL) {
                const std::uint64_t rk = ram_warm_hash_keys_[cur];
                const std::int32_t rs = ram_warm_hash_slots_[cur];
                ram_warm_hash_keys_[cur] = ~0ULL;
                ram_warm_hash_slots_[cur] = -1;
                std::uint32_t ins =
                    static_cast<std::uint32_t>((rk * 11400714819323198485ULL) >> 32) &
                    ram_warm_hash_mask_;
                while (ram_warm_hash_keys_[ins] != ~0ULL) {
                    ins = (ins + 1U) & ram_warm_hash_mask_;
                }
                ram_warm_hash_keys_[ins] = rk;
                ram_warm_hash_slots_[ins] = rs;
                cur = (cur + 1U) & ram_warm_hash_mask_;
            }
        }
    }
}

void KvTierManager::ram_warm_insert(std::uint32_t layer,
                                    std::size_t uid,
                                    const std::uint8_t* src_payload) noexcept {
    if (ram_warm_cap_ == 0U || !src_payload) {
        return;
    }
    const std::int32_t existing = ram_warm_find(layer, uid);
    if (existing >= 0) {
        ram_warm_stamp_[static_cast<std::size_t>(existing)] = 1ULL;
        return;
    }
    // Second-chance clock eviction over [0, ram_warm_cap_).
    std::uint32_t victim = ram_warm_hand_;
    for (std::uint32_t tries = 0; tries < ram_warm_cap_ * 2U; ++tries) {
        if (ram_warm_keys_[victim] == ~0ULL || ram_warm_stamp_[victim] == 0ULL) {
            break;
        }
        ram_warm_stamp_[victim] = 0ULL;
        victim = (victim + 1U) % ram_warm_cap_;
    }
    ram_warm_hand_ = (victim + 1U) % ram_warm_cap_;

    const std::uint64_t old_k = ram_warm_keys_[victim];
    if (old_k != ~0ULL) {
        std::uint32_t idx =
            static_cast<std::uint32_t>((old_k * 11400714819323198485ULL) >> 32) &
            ram_warm_hash_mask_;
        while (ram_warm_hash_keys_[idx] != ~0ULL && ram_warm_hash_keys_[idx] != old_k) {
            idx = (idx + 1U) & ram_warm_hash_mask_;
        }
        if (ram_warm_hash_keys_[idx] == old_k) {
            ram_warm_hash_keys_[idx] = ~0ULL;
            ram_warm_hash_slots_[idx] = -1;
            std::uint32_t cur = (idx + 1U) & ram_warm_hash_mask_;
            while (ram_warm_hash_keys_[cur] != ~0ULL) {
                const std::uint64_t rk = ram_warm_hash_keys_[cur];
                const std::int32_t rs = ram_warm_hash_slots_[cur];
                ram_warm_hash_keys_[cur] = ~0ULL;
                ram_warm_hash_slots_[cur] = -1;
                std::uint32_t ins =
                    static_cast<std::uint32_t>((rk * 11400714819323198485ULL) >> 32) &
                    ram_warm_hash_mask_;
                while (ram_warm_hash_keys_[ins] != ~0ULL) {
                    ins = (ins + 1U) & ram_warm_hash_mask_;
                }
                ram_warm_hash_keys_[ins] = rk;
                ram_warm_hash_slots_[ins] = rs;
                cur = (cur + 1U) & ram_warm_hash_mask_;
            }
        }
    }

    const std::uint64_t key =
        (static_cast<std::uint64_t>(layer) << 32) | static_cast<std::uint64_t>(uid);
    ram_warm_keys_[victim] = key;
    ram_warm_stamp_[victim] = 1ULL;
    std::memcpy(aligned_ram_warm_base_ + static_cast<std::size_t>(victim) * disk_slot_bytes_,
                src_payload, disk_slot_bytes_);

    std::uint32_t ins =
        static_cast<std::uint32_t>((key * 11400714819323198485ULL) >> 32) &
        ram_warm_hash_mask_;
    while (ram_warm_hash_keys_[ins] != ~0ULL) {
        ins = (ins + 1U) & ram_warm_hash_mask_;
    }
    ram_warm_hash_keys_[ins] = key;
    ram_warm_hash_slots_[ins] = static_cast<std::int32_t>(victim);
}

void KvTierManager::prepare_q_split(const float* q_heads_f32,
                                    std::uint32_t num_q_heads,
    std::uint32_t query_row) const noexcept {
    if (!q_heads_f32 || num_q_heads == 0U || num_q_heads > 256U || query_row >= 8U) {
        return;
    }
    const std::uint32_t hd = cfg_.head_dim;
    for (std::uint32_t qh = 0; qh < num_q_heads; ++qh) {
        const float* qv =
            q_heads_f32 + (static_cast<std::size_t>(query_row) * num_q_heads + qh) * hd;
        float* qp = q_pos_tmp_.data() + (static_cast<std::size_t>(query_row) * 256U + qh) * hd;
        float* qn = q_neg_tmp_.data() + (static_cast<std::size_t>(query_row) * 256U + qh) * hd;
        float sum = 0.0f;
        for (std::uint32_t d = 0; d < hd; ++d) {
            const float x = qv[d];
            sum += x;
            qp[d] = (x > 0.0f) ? x : 0.0f;
            qn[d] = (x < 0.0f) ? x : 0.0f;
        }
        q_sum_tmp_[query_row * 256U + qh] = sum;
    }
}

float KvTierManager::score_uid_prepared(std::size_t uid,
                                        std::uint32_t layer,
                                        std::uint32_t num_q_heads,
    std::uint32_t query_row) const noexcept {
    if (page_meta_buf_.empty() || !records_[uid].has_page_meta) {
        return 0.0f;
    }
    const std::uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
    const std::uint32_t hd = cfg_.head_dim;
    const std::uint32_t gqa = std::max<std::uint32_t>(1U, num_q_heads / cfg_.num_kv_heads);

    const std::size_t meta_idx =
        (static_cast<std::size_t>(layer) * total_uids_ + uid) * meta_bytes_per_blk_;
    const std::uint8_t* m = page_meta_buf_.data() + meta_idx;
    const auto* off_f16 = reinterpret_cast<const std::uint16_t*>(m);
    const auto* step_f16 = off_f16 + cfg_.num_kv_heads;
    const auto* min_q = m + static_cast<std::size_t>(cfg_.num_kv_heads) * 2ULL * sizeof(std::uint16_t);
    const auto* max_q = min_q + kv_dim;

    float best_head = -1e30f;
    for (std::uint32_t qh = 0; qh < num_q_heads; ++qh) {
        const std::uint32_t kh = qh / gqa;
        const float off_q = fp16_to_f32(off_f16[kh]);
        const float step_q = fp16_to_f32(step_f16[kh]);
        const float* qp = q_pos_tmp_.data() + (static_cast<std::size_t>(query_row) * 256U + qh) * hd;
        const float* qn = q_neg_tmp_.data() + (static_cast<std::size_t>(query_row) * 256U + qh) * hd;
        const std::uint8_t* mn = min_q + static_cast<std::size_t>(kh) * hd;
        const std::uint8_t* mx = max_q + static_cast<std::size_t>(kh) * hd;

        float acc_pos = 0.0f;
        float acc_neg = 0.0f;
        for (std::uint32_t d = 0; d < hd; ++d) {
            acc_pos += qp[d] * static_cast<float>(mx[d]);
            acc_neg += qn[d] * static_cast<float>(mn[d]);
        }
        const float s = off_q * q_sum_tmp_[query_row * 256U + qh] + step_q * (acc_pos + acc_neg);
        if (s > best_head) {
            best_head = s;
        }
    }
    return best_head;
}

void KvTierManager::decompress_payload(const std::uint8_t* src,
                                       void* out_k,
                                       void* out_v) const noexcept {
    if (cfg_.sparse_mode == KvSparseOffloadMode::Int8) {
        decompress_block_int8(src, out_k, out_v);
    } else {
        std::memcpy(out_k, src, kv_k_block_bytes_);
        std::memcpy(out_v, src + kv_k_block_bytes_, kv_v_block_bytes_);
    }
}

Status KvTierManager::submit_mode_b_speculative_prefetch(std::uint32_t seq_slot,
                                                           std::uint32_t layer) {
    if (!initialized_ || layer >= cfg_.num_layers) {
        return Status::Ok();
    }
    auto& pb = pending_layer_batches_[layer];
    if (pb.handle.valid()) {
        return Status::Ok();
    }
    pb.lbs.clear();
    pb.bank_idx = layer & 1U;
    pb.count = 0;

    if (cfg_.disk_tier_policy == TierPolicy::SequentialSnapshotOnly) {
        if (ram_capacity_slots_ == 0U) {
            return Status::NotSupported(
                "Mode B random Block=16 prefetch disabled on rotational HDD (sequential_snapshot_only)");
        }
        return Status::Ok();
    }
    const auto& prev = prev_topk_[layer];
    if (prev.empty() || !disk_store_) {
        return Status::Ok();
    }

    io_reqs_tmp_.clear();
    const std::size_t lim = std::min<std::size_t>(prev.size(), stage_bank_cap_);
    for (std::size_t i = 0; i < lim; ++i) {
        const std::uint32_t lb = prev[i];
        if (lb >= cfg_.max_blocks_per_seq) {
            continue;
        }
        const std::size_t uid = block_uid(seq_slot, lb);
        const auto& r = records_[uid];
        if (r.tier != KvResidencyTier::Tier2_Disk) {
            continue;
        }
        if (stage_cache_find(layer, uid) >= 0 || ram_warm_find(layer, uid) >= 0) {
            continue; // Already cached in VRAM Staging or Tier-1 RAM Warm Cache!
        }
        const std::uint32_t slot_idx = static_cast<std::uint32_t>(io_reqs_tmp_.size());
        pb.lbs.push_back(lb);
        const std::uint64_t off =
            (static_cast<std::uint64_t>(r.tier2_disk_slot) * cfg_.num_layers + layer) *
            disk_slot_bytes_;
        io_reqs_tmp_.push_back(KvDiskIoReq{
            static_cast<std::uint64_t>(slot_idx),
            KvDiskOp::Read,
            off,
            disk_slot_bytes_,
            stage_bank_slot_ptr(pb.bank_idx, slot_idx),
        });
    }
    if (!io_reqs_tmp_.empty()) {
        auto bres = disk_store_->submit_batch(io_reqs_tmp_.data(), io_reqs_tmp_.size());
        if (!bres.ok()) {
            pb.lbs.clear();
            return bres.status();
        }
        pb.handle = bres.value();
        pb.count = static_cast<std::uint32_t>(pb.lbs.size());
    }
    return Status::Ok();
}

Status KvTierManager::resolve_mode_b_layer(std::uint32_t seq_slot,
                                           std::uint32_t layer,
                                           std::uint32_t active_seq_blocks,
                                           const float* q_heads_f32,
                                           std::uint32_t num_q_heads,
                                           void* const* dst_k_per_topk,
                                           void* const* dst_v_per_topk,
                                           std::uint32_t* out_topk_lbs,
                                           std::uint32_t& out_topk_count) {
    if (!initialized_ || layer >= cfg_.num_layers) {
        return Status::InvalidArgument("Invalid Mode B layer resolve call");
    }

    auto& pb = pending_layer_batches_[layer];
    if (pb.handle.valid()) {
        const auto t_wait0 = std::chrono::steady_clock::now();
        if (auto st = disk_store_->wait_batch(pb.handle); !st.ok()) {
            pb.handle = KvDiskBatchHandle{};
            pb.lbs.clear();
            return st;
        }
        stats_.prof_disk_io_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t_wait0)
                .count());
        stats_.disk_read_bytes +=
            static_cast<std::uint64_t>(pb.handle.expected_count) * disk_slot_bytes_;
        pb.handle = KvDiskBatchHandle{};
    }

    // Score all cold (Tier-1 RAM or Tier-2 Disk) candidate middle blocks.
    const auto t_sc0 = std::chrono::steady_clock::now();
    cand_scores_.clear();
    const std::uint32_t end_lb = std::min(active_seq_blocks, cfg_.max_blocks_per_seq);
    for (std::uint32_t lb = 0; lb < end_lb; ++lb) {
        if (is_block_pinned_in_tier0(seq_slot, lb, active_seq_blocks)) {
            continue;
        }
        const auto& r = records_[block_uid(seq_slot, lb)];
        if (r.tier == KvResidencyTier::Tier1_Ram || r.tier == KvResidencyTier::Tier2_Disk) {
            const float s =
                score_block_upper_bound(seq_slot, lb, layer, q_heads_f32, num_q_heads);
            cand_scores_.emplace_back(s, lb);
        }
    }

    const std::uint32_t k_eff = static_cast<std::uint32_t>(std::min<std::size_t>(
        std::min<std::size_t>(cfg_.sparse_topk_blocks, stage_bank_cap_), cand_scores_.size()));
    out_topk_count = k_eff;
    if (k_eff == 0) {
        pb.lbs.clear();
        prev_topk_[layer].clear();
        if (layer + 1U < cfg_.num_layers) {
            (void)submit_mode_b_speculative_prefetch(seq_slot, layer + 1U);
        }
        return Status::Ok();
    }

    std::partial_sort(cand_scores_.begin(), cand_scores_.begin() + k_eff, cand_scores_.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) {
                              return a.first > b.first;
                          }
                          return a.second < b.second;
                      });

    exact_topk_tmp_.clear();
    for (std::uint32_t i = 0; i < k_eff; ++i) {
        const std::uint32_t lb = cand_scores_[i].second;
        exact_topk_tmp_.push_back(lb);
        if (out_topk_lbs) {
            out_topk_lbs[i] = lb;
        }
    }

    // Overlap Layer L+1 speculative NVMe prefetch BEFORE checking/waiting on Layer L deltas.
    if (layer + 1U < cfg_.num_layers) {
        (void)submit_mode_b_speculative_prefetch(seq_slot, layer + 1U);
    }
    stats_.prof_score_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t_sc0)
            .count());

    const std::uint32_t bank = layer & 1U;
    delta_indices_tmp_.clear();
    delta_lbs_tmp_.clear();

    const auto t_dq0 = std::chrono::steady_clock::now();
    for (std::uint32_t k = 0; k < k_eff; ++k) {
        const std::uint32_t lb = exact_topk_tmp_[k];
        const auto& r = records_[block_uid(seq_slot, lb)];
        if (r.tier == KvResidencyTier::Tier1_Ram) {
            const std::uint8_t* src = ram_slot_layer_ptr(r.tier1_ram_slot, layer);
            if (cfg_.sparse_mode == KvSparseOffloadMode::Int8) {
                decompress_block_int8(src, dst_k_per_topk[k], dst_v_per_topk[k]);
            } else {
                std::memcpy(dst_k_per_topk[k], src, kv_k_block_bytes_);
                std::memcpy(dst_v_per_topk[k], src + kv_k_block_bytes_, kv_v_block_bytes_);
            }
            ++stats_.prefetch_hits;
            ++stats_.swaps_in;
            continue;
        }

        // Tier-2 Disk: check if speculatively prefetched into `bank` already.
        std::int32_t found_slot = -1;
        for (std::uint32_t j = 0; j < static_cast<std::uint32_t>(pb.lbs.size()); ++j) {
            if (pb.lbs[j] == lb) {
                found_slot = static_cast<std::int32_t>(j);
                break;
            }
        }
        if (found_slot >= 0) {
            const std::uint8_t* src =
                stage_bank_slot_ptr(bank, static_cast<std::uint32_t>(found_slot));
            if (cfg_.sparse_mode == KvSparseOffloadMode::Int8) {
                decompress_block_int8(src, dst_k_per_topk[k], dst_v_per_topk[k]);
            } else {
                std::memcpy(dst_k_per_topk[k], src, kv_k_block_bytes_);
                std::memcpy(dst_v_per_topk[k], src + kv_k_block_bytes_, kv_v_block_bytes_);
            }
            ++stats_.prefetch_hits;
            ++stats_.swaps_in;
        } else {
            ++stats_.prefetch_misses;
            delta_indices_tmp_.push_back(k);
            delta_lbs_tmp_.push_back(lb);
        }
    }
    stats_.prof_dequant_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t_dq0)
            .count());

    pb.lbs.clear();

    // Read only delta misses from Disk into now-free `bank`.
    if (!delta_lbs_tmp_.empty()) {
        if (!disk_store_ || cfg_.disk_tier_policy == TierPolicy::SequentialSnapshotOnly) {
            return Status::NotSupported("Disk store unavailable or rotational during Mode B delta read");
        }
        io_reqs_tmp_.clear();
        for (std::size_t d = 0; d < delta_lbs_tmp_.size(); ++d) {
            const std::uint32_t lb = delta_lbs_tmp_[d];
            const auto& r = records_[block_uid(seq_slot, lb)];
            const std::uint64_t off =
                (static_cast<std::uint64_t>(r.tier2_disk_slot) * cfg_.num_layers + layer) *
                disk_slot_bytes_;
            io_reqs_tmp_.push_back(KvDiskIoReq{
                static_cast<std::uint64_t>(d),
                KvDiskOp::Read,
                off,
                disk_slot_bytes_,
                stage_bank_slot_ptr(bank, static_cast<std::uint32_t>(d)),
            });
        }
        const auto t_dw0 = std::chrono::steady_clock::now();
        auto bres = disk_store_->submit_batch(io_reqs_tmp_.data(), io_reqs_tmp_.size());
        if (!bres.ok()) {
            return bres.status();
        }
        if (auto st = disk_store_->wait_batch(bres.value()); !st.ok()) {
            return st;
        }
        stats_.prof_disk_io_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t_dw0)
                .count());
        stats_.disk_read_bytes +=
            static_cast<std::uint64_t>(delta_lbs_tmp_.size()) * disk_slot_bytes_;

        const auto t_dq1 = std::chrono::steady_clock::now();
        for (std::size_t d = 0; d < delta_indices_tmp_.size(); ++d) {
            const std::uint32_t k = delta_indices_tmp_[d];
            const std::uint8_t* src = stage_bank_slot_ptr(bank, static_cast<std::uint32_t>(d));
            if (cfg_.sparse_mode == KvSparseOffloadMode::Int8) {
                decompress_block_int8(src, dst_k_per_topk[k], dst_v_per_topk[k]);
            } else {
                std::memcpy(dst_k_per_topk[k], src, kv_k_block_bytes_);
                std::memcpy(dst_v_per_topk[k], src + kv_k_block_bytes_, kv_v_block_bytes_);
            }
            ++stats_.swaps_in;
        }
        stats_.prof_dequant_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t_dq1)
                .count());
    }

    prev_topk_[layer].assign(exact_topk_tmp_.begin(), exact_topk_tmp_.end());
    return Status::Ok();
}

Status KvTierManager::resolve_mode_b_layer_cached(std::uint32_t seq_slot,
                                                   std::uint32_t layer,
                                                   std::uint32_t active_seq_blocks,
                                                   const float* q_heads_f32,
                                                   std::uint32_t num_q_heads,
                                                   void* const* stage_slot_k_ptrs,
                                                   void* const* stage_slot_v_ptrs,
                                                   std::uint32_t* out_topk_stage_slots,
                                                   std::uint32_t& out_topk_count,
                                                   std::uint32_t* out_dirty_stage_slots,
                                                   std::uint32_t& out_dirty_count,
                                                   const float* external_lb_scores,
    std::uint32_t num_query_rows) {
    out_topk_count = 0;
    out_dirty_count = 0;
    if (!initialized_ || layer >= cfg_.num_layers || seq_slot >= cfg_.max_seqs ||
        num_query_rows == 0 || num_query_rows > 8 ||
        (!external_lb_scores && (!q_heads_f32 || num_q_heads == 0 || num_q_heads > 256))) {
        return Status::InvalidArgument("Invalid cached Mode B layer resolve call");
    }

    ++stats_.mode_b_resolve_calls;
    auto& pb = pending_layer_batches_[layer];
    if (pb.handle.valid()) {
        const auto t_wait0 = std::chrono::steady_clock::now();
        if (auto st = disk_store_->wait_batch(pb.handle); !st.ok()) {
            pb.handle = KvDiskBatchHandle{};
            pb.lbs.clear();
            return st;
        }
        stats_.prof_disk_io_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t_wait0)
                .count());
        stats_.disk_read_bytes +=
            static_cast<std::uint64_t>(pb.handle.expected_count) * disk_slot_bytes_;
        pb.handle = KvDiskBatchHandle{};
    }

    const auto t_sc0 = std::chrono::steady_clock::now();
    cand_scores_.clear();
    const std::uint32_t end_lb = std::min(active_seq_blocks, cfg_.max_blocks_per_seq);
    if (!external_lb_scores) {
        // prepare_q_split() indexes the row itself; passing an already-offset pointer
        // would apply row*num_heads*head_dim twice and read past the query buffer.
        for (std::uint32_t row = 0; row < num_query_rows; ++row) {
            prepare_q_split(q_heads_f32, num_q_heads, row);
        }
    }
    for (std::uint32_t lb = 0; lb < end_lb; ++lb) {
        if (is_block_pinned_in_tier0(seq_slot, lb, active_seq_blocks)) {
            continue;
        }
        const std::size_t uid = block_uid(seq_slot, lb);
        const auto& r = records_[uid];
        if (r.tier == KvResidencyTier::Tier1_Ram || r.tier == KvResidencyTier::Tier2_Disk) {
            float s = external_lb_scores ? external_lb_scores[lb]
                                               : score_uid_prepared(uid, layer, num_q_heads);
            if (!external_lb_scores) {
                for (std::uint32_t row = 1; row < num_query_rows; ++row) {
                    s = std::max(s, score_uid_prepared(uid, layer, num_q_heads, row));
                }
            }
            cand_scores_.emplace_back(s, lb);
        }
    }

    const std::uint32_t max_k = std::min(
        cfg_.sparse_topk_blocks,
        (stage_cache_slots_ > 0U) ? stage_cache_slots_ : stage_bank_cap_);
    const std::uint32_t k_eff =
        static_cast<std::uint32_t>(std::min<std::size_t>(max_k, cand_scores_.size()));
    out_topk_count = k_eff;
    if (k_eff == 0) {
        pb.lbs.clear();
        prev_topk_[layer].clear();
        if (layer + 1U < cfg_.num_layers) {
            (void)submit_mode_b_speculative_prefetch(seq_slot, layer + 1U);
        }
        return Status::Ok();
    }

    std::partial_sort(cand_scores_.begin(), cand_scores_.begin() + k_eff, cand_scores_.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) {
                              return a.first > b.first;
                          }
                          return a.second < b.second;
                      });

    exact_topk_tmp_.clear();
    for (std::uint32_t i = 0; i < k_eff; ++i) {
        exact_topk_tmp_.push_back(cand_scores_[i].second);
    }

    // Check which Top-K blocks are already warm in Tier-0 Staging LRU before launching L+1 IO.
    const std::uint64_t protect_mark = stage_lru_clock_ + 1ULL;
    miss_topk_idx_tmp_.clear();
    miss_stage_slots_tmp_.clear();
    if (stage_cache_slots_ > 0U) {
        for (std::uint32_t k = 0; k < k_eff; ++k) {
            const std::size_t uid = block_uid(seq_slot, exact_topk_tmp_[k]);
            const std::int32_t cached_slot = stage_cache_find(layer, uid);
            if (cached_slot >= 0) {
                const std::uint32_t s = static_cast<std::uint32_t>(cached_slot);
                stage_cache_touch(layer, s);
                out_topk_stage_slots[k] = s;
                ++stats_.vram_stage_hits;
                ++stats_.prefetch_hits;
            } else {
                miss_topk_idx_tmp_.push_back(k);
            }
        }
        for (std::uint32_t m = 0; m < static_cast<std::uint32_t>(miss_topk_idx_tmp_.size()); ++m) {
            const std::uint32_t k = miss_topk_idx_tmp_[m];
            const std::size_t uid = block_uid(seq_slot, exact_topk_tmp_[k]);
            const std::uint32_t s = stage_cache_alloc_lru(layer, uid, protect_mark);
            miss_stage_slots_tmp_.push_back(s);
            out_topk_stage_slots[k] = s;
        }
    } else {
        for (std::uint32_t k = 0; k < k_eff; ++k) {
            miss_topk_idx_tmp_.push_back(k);
            miss_stage_slots_tmp_.push_back(k);
            out_topk_stage_slots[k] = k;
        }
    }

    // Overlap Layer L+1 speculative NVMe prefetch BEFORE checking/waiting on Layer L deltas.
    if (layer + 1U < cfg_.num_layers) {
        (void)submit_mode_b_speculative_prefetch(seq_slot, layer + 1U);
    }
    stats_.prof_score_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t_sc0)
            .count());

    const std::uint32_t bank = layer & 1U;
    delta_indices_tmp_.clear();
    delta_lbs_tmp_.clear();

    const auto t_dq0 = std::chrono::steady_clock::now();
    for (std::size_t m = 0; m < miss_topk_idx_tmp_.size(); ++m) {
        const std::uint32_t s = miss_stage_slots_tmp_[m];
        const std::uint32_t lb = exact_topk_tmp_[miss_topk_idx_tmp_[m]];
        const std::size_t uid = block_uid(seq_slot, lb);
        const auto& r = records_[uid];

        if (r.tier == KvResidencyTier::Tier1_Ram) {
            decompress_payload(ram_slot_layer_ptr(r.tier1_ram_slot, layer),
                               stage_slot_k_ptrs[s], stage_slot_v_ptrs[s]);
            if (out_dirty_stage_slots) {
                out_dirty_stage_slots[out_dirty_count++] = s;
            }
            ++stats_.prefetch_hits;
            ++stats_.swaps_in;
            continue;
        }

        const std::int32_t warm_slot = ram_warm_find(layer, uid);
        if (warm_slot >= 0) {
            const std::uint8_t* wsrc =
                aligned_ram_warm_base_ + static_cast<std::size_t>(warm_slot) * disk_slot_bytes_;
            ram_warm_stamp_[static_cast<std::size_t>(warm_slot)] = 1ULL;
            decompress_payload(wsrc, stage_slot_k_ptrs[s], stage_slot_v_ptrs[s]);
            if (out_dirty_stage_slots) {
                out_dirty_stage_slots[out_dirty_count++] = s;
            }
            ++stats_.ram_warm_hits;
            ++stats_.prefetch_hits;
            ++stats_.swaps_in;
            continue;
        }

        std::int32_t found_slot = -1;
        for (std::uint32_t j = 0; j < static_cast<std::uint32_t>(pb.lbs.size()); ++j) {
            if (pb.lbs[j] == lb) {
                found_slot = static_cast<std::int32_t>(j);
                break;
            }
        }
        if (found_slot >= 0) {
            const std::uint8_t* src =
                stage_bank_slot_ptr(bank, static_cast<std::uint32_t>(found_slot));
            ram_warm_insert(layer, uid, src);
            decompress_payload(src, stage_slot_k_ptrs[s], stage_slot_v_ptrs[s]);
            if (out_dirty_stage_slots) {
                out_dirty_stage_slots[out_dirty_count++] = s;
            }
            ++stats_.prefetch_hits;
            ++stats_.swaps_in;
        } else {
            ++stats_.prefetch_misses;
            delta_indices_tmp_.push_back(s);
            delta_lbs_tmp_.push_back(lb);
        }
    }
    stats_.prof_dequant_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t_dq0)
            .count());

    pb.lbs.clear();

    if (!delta_lbs_tmp_.empty()) {
        if (!disk_store_ || cfg_.disk_tier_policy == TierPolicy::SequentialSnapshotOnly) {
            return Status::NotSupported(
                "Disk store unavailable or rotational during Mode B delta read");
        }
        io_reqs_tmp_.clear();
        for (std::size_t d = 0; d < delta_lbs_tmp_.size(); ++d) {
            const std::uint32_t lb = delta_lbs_tmp_[d];
            const auto& r = records_[block_uid(seq_slot, lb)];
            const std::uint64_t off =
                (static_cast<std::uint64_t>(r.tier2_disk_slot) * cfg_.num_layers + layer) *
                disk_slot_bytes_;
            io_reqs_tmp_.push_back(KvDiskIoReq{
                static_cast<std::uint64_t>(d),
                KvDiskOp::Read,
                off,
                disk_slot_bytes_,
                stage_bank_slot_ptr(bank, static_cast<std::uint32_t>(d)),
            });
        }
        const auto t_dw0 = std::chrono::steady_clock::now();
        auto bres = disk_store_->submit_batch(io_reqs_tmp_.data(), io_reqs_tmp_.size());
        if (!bres.ok()) {
            return bres.status();
        }
        if (auto st = disk_store_->wait_batch(bres.value()); !st.ok()) {
            return st;
        }
        stats_.prof_disk_io_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t_dw0)
                .count());
        stats_.disk_read_bytes +=
            static_cast<std::uint64_t>(delta_lbs_tmp_.size()) * disk_slot_bytes_;

        const auto t_dq1 = std::chrono::steady_clock::now();
        for (std::size_t d = 0; d < delta_indices_tmp_.size(); ++d) {
            const std::uint32_t s = delta_indices_tmp_[d];
            const std::size_t uid = block_uid(seq_slot, delta_lbs_tmp_[d]);
            const std::uint8_t* src = stage_bank_slot_ptr(bank, static_cast<std::uint32_t>(d));
            ram_warm_insert(layer, uid, src);
            decompress_payload(src, stage_slot_k_ptrs[s], stage_slot_v_ptrs[s]);
            if (out_dirty_stage_slots) {
                out_dirty_stage_slots[out_dirty_count++] = s;
            }
            ++stats_.swaps_in;
        }
        stats_.prof_dequant_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t_dq1)
                .count());
    }

    prev_topk_[layer].assign(exact_topk_tmp_.begin(), exact_topk_tmp_.end());
    return Status::Ok();
}

Status KvTierManager::write_sequential_snapshot(const void* payload,
                                                std::size_t payload_bytes,
                                                std::uint64_t disk_offset) {
    if (!initialized_ || !disk_store_ || !payload || payload_bytes == 0 ||
        (disk_offset % kDiskAlignBytes) != 0) {
        return Status::InvalidArgument("Invalid sequential snapshot write arguments");
    }
    const auto* src = static_cast<const std::uint8_t*>(payload);
    std::size_t done = 0;
    std::uint64_t cur_off = disk_offset;
    while (done < payload_bytes || cur_off < disk_offset + kMinSnapshotBytes) {
        const std::size_t chunk = std::min(snap_stage_bytes_, payload_bytes - std::min(done, payload_bytes));
        const std::size_t write_len = std::max<std::size_t>(
            kMinSnapshotBytes, align_up_sz(std::max<std::size_t>(chunk, 1ULL), kDiskAlignBytes));
        std::memset(aligned_snap_stage_base_, 0, write_len);
        if (chunk > 0) {
            std::memcpy(aligned_snap_stage_base_, src + done, chunk);
            done += chunk;
        }
        KvDiskIoReq req{0, KvDiskOp::Write, cur_off, write_len, aligned_snap_stage_base_};
        auto bres = disk_store_->submit_batch(&req, 1);
        if (!bres.ok()) {
            return bres.status();
        }
        if (auto st = disk_store_->wait_batch(bres.value()); !st.ok()) {
            return st;
        }
        stats_.disk_write_bytes += write_len;
        cur_off += write_len;
        if (done >= payload_bytes && cur_off >= disk_offset + kMinSnapshotBytes) {
            break;
        }
    }
    return Status::Ok();
}

Status KvTierManager::read_sequential_snapshot(void* dst_payload,
                                               std::size_t payload_bytes,
                                               std::uint64_t disk_offset) {
    if (!initialized_ || !disk_store_ || !dst_payload || payload_bytes == 0 ||
        (disk_offset % kDiskAlignBytes) != 0) {
        return Status::InvalidArgument("Invalid sequential snapshot read arguments");
    }
    auto* dst = static_cast<std::uint8_t*>(dst_payload);
    std::size_t done = 0;
    std::uint64_t cur_off = disk_offset;
    while (done < payload_bytes) {
        const std::size_t chunk = std::min(snap_stage_bytes_, payload_bytes - done);
        const std::size_t read_len = std::max<std::size_t>(
            kMinSnapshotBytes, align_up_sz(chunk, kDiskAlignBytes));
        KvDiskIoReq req{0, KvDiskOp::Read, cur_off, read_len, aligned_snap_stage_base_};
        auto bres = disk_store_->submit_batch(&req, 1);
        if (!bres.ok()) {
            return bres.status();
        }
        if (auto st = disk_store_->wait_batch(bres.value()); !st.ok()) {
            return st;
        }
        stats_.disk_read_bytes += read_len;
        std::memcpy(dst + done, aligned_snap_stage_base_, chunk);
        done += chunk;
        cur_off += read_len;
    }
    return Status::Ok();
}

} // namespace udf::core
