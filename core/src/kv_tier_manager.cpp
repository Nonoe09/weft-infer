#include "udf/core/kv_tier_manager.hpp"

#include <algorithm>
#include <cctype>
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

    const std::uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
    kv_half_block_bytes_ = static_cast<std::size_t>(cfg_.block_size) * kv_dim * cfg_.elem_bytes;
    kv_pair_block_bytes_ = 2ULL * kv_half_block_bytes_;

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

    const std::size_t total_uids =
        static_cast<std::size_t>(cfg_.max_seqs) * cfg_.max_blocks_per_seq;
    records_.assign(total_uids, BlockRecord{});

    const std::uint64_t per_uid_ram_bytes =
        static_cast<std::uint64_t>(cfg_.num_layers) * disk_slot_bytes_;
    if (cfg_.ram_kv_budget_bytes > 0) {
        ram_capacity_slots_ =
            static_cast<std::uint32_t>(cfg_.ram_kv_budget_bytes / per_uid_ram_bytes);
    } else {
        const std::uint64_t cap_default = 512ULL * 1024ULL * 1024ULL;
        const std::uint32_t auto_slots =
            static_cast<std::uint32_t>(std::max<std::uint64_t>(16ULL, cap_default / per_uid_ram_bytes));
        ram_capacity_slots_ =
            static_cast<std::uint32_t>(std::min<std::size_t>(total_uids, auto_slots));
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

    free_disk_slots_.resize(total_uids);

    stage_bank_cap_ = std::max<std::uint32_t>(
        64U, std::max(cfg_.sparse_topk_blocks, static_cast<std::uint32_t>(cfg_.max_blocks_per_seq)));
    // Cap ping-pong IO bank at reasonable preallocated ceiling (256 slots * disk_slot_bytes) when
    // max_blocks_per_seq is huge (e.g., 128K -> 8192 blocks), since active IO batch <= sparse_topk + window.
    stage_bank_cap_ = std::min<std::uint32_t>(
        stage_bank_cap_,
        std::max<std::uint32_t>(64U, std::max(cfg_.sparse_topk_blocks * 2U, 128U)));

    const std::size_t io_stage_bytes =
        static_cast<std::size_t>(2U) * stage_bank_cap_ * disk_slot_bytes_;
    const std::size_t write_stage_bytes =
        static_cast<std::size_t>(cfg_.num_layers) * disk_slot_bytes_;
    snap_stage_bytes_ = (disk_store_ != nullptr) ? kMinSnapshotBytes : 0ULL;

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
    delta_indices_tmp_.reserve(stage_bank_cap_);
    delta_lbs_tmp_.reserve(stage_bank_cap_);
    io_reqs_tmp_.reserve(std::max<std::uint32_t>(cfg_.num_layers, stage_bank_cap_));
    tmp_k_f32_.assign(static_cast<std::size_t>(cfg_.block_size) * cfg_.head_dim, 0.0f);
    tmp_v_f32_.assign(static_cast<std::size_t>(cfg_.block_size) * cfg_.head_dim, 0.0f);

    initialized_ = true;
    reset();
    return Status::Ok();
}

void KvTierManager::reset() noexcept {
    if (!initialized_) {
        return;
    }
    std::fill(records_.begin(), records_.end(), BlockRecord{});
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
        b.handle = KvDiskBatchHandle{};
        b.count = 0;
        b.bank_idx = 0;
        b.lbs.clear();
    }
    for (auto& pt : prev_topk_) {
        pt.clear();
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
    const std::size_t meta_idx = (uid * cfg_.num_layers + layer) * meta_bytes_per_blk_;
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

    const std::size_t meta_idx = (uid * cfg_.num_layers + layer) * meta_bytes_per_blk_;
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
        r.tier = KvResidencyTier::Tier0_Vram;
        ++stats_.tier0_resident_blocks;
        stats_.peak_tier0_blocks = std::max(stats_.peak_tier0_blocks, stats_.tier0_resident_blocks);
    }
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
            std::memcpy(dst, layer_raw_k[l], kv_half_block_bytes_);
            std::memcpy(dst + kv_half_block_bytes_, layer_raw_v[l], kv_half_block_bytes_);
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
    pb.handle = KvDiskBatchHandle{};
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
            std::memcpy(dst_k_per_blk[i], src, kv_half_block_bytes_);
            std::memcpy(dst_v_per_blk[i], src + kv_half_block_bytes_, kv_half_block_bytes_);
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
            (void)disk_store_->wait_batch(b.handle, 1000);
        }
        b.handle = KvDiskBatchHandle{};
        b.lbs.clear();
    }
    for (auto& pt : prev_topk_) {
        pt.clear();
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
        const auto& r = records_[block_uid(seq_slot, lb)];
        if (r.tier != KvResidencyTier::Tier2_Disk) {
            continue;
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
        if (auto st = disk_store_->wait_batch(pb.handle); !st.ok()) {
            pb.handle = KvDiskBatchHandle{};
            pb.lbs.clear();
            return st;
        }
        stats_.disk_read_bytes +=
            static_cast<std::uint64_t>(pb.handle.expected_count) * disk_slot_bytes_;
        pb.handle = KvDiskBatchHandle{};
    }

    // Score all cold (Tier-1 RAM or Tier-2 Disk) candidate middle blocks.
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

    const std::uint32_t bank = layer & 1U;
    delta_indices_tmp_.clear();
    delta_lbs_tmp_.clear();

    for (std::uint32_t k = 0; k < k_eff; ++k) {
        const std::uint32_t lb = exact_topk_tmp_[k];
        const auto& r = records_[block_uid(seq_slot, lb)];
        if (r.tier == KvResidencyTier::Tier1_Ram) {
            const std::uint8_t* src = ram_slot_layer_ptr(r.tier1_ram_slot, layer);
            if (cfg_.sparse_mode == KvSparseOffloadMode::Int8) {
                decompress_block_int8(src, dst_k_per_topk[k], dst_v_per_topk[k]);
            } else {
                std::memcpy(dst_k_per_topk[k], src, kv_half_block_bytes_);
                std::memcpy(dst_v_per_topk[k], src + kv_half_block_bytes_, kv_half_block_bytes_);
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
                std::memcpy(dst_k_per_topk[k], src, kv_half_block_bytes_);
                std::memcpy(dst_v_per_topk[k], src + kv_half_block_bytes_, kv_half_block_bytes_);
            }
            ++stats_.prefetch_hits;
            ++stats_.swaps_in;
        } else {
            ++stats_.prefetch_misses;
            delta_indices_tmp_.push_back(k);
            delta_lbs_tmp_.push_back(lb);
        }
    }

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
        auto bres = disk_store_->submit_batch(io_reqs_tmp_.data(), io_reqs_tmp_.size());
        if (!bres.ok()) {
            return bres.status();
        }
        if (auto st = disk_store_->wait_batch(bres.value()); !st.ok()) {
            return st;
        }
        stats_.disk_read_bytes +=
            static_cast<std::uint64_t>(delta_lbs_tmp_.size()) * disk_slot_bytes_;

        for (std::size_t d = 0; d < delta_indices_tmp_.size(); ++d) {
            const std::uint32_t k = delta_indices_tmp_[d];
            const std::uint8_t* src = stage_bank_slot_ptr(bank, static_cast<std::uint32_t>(d));
            if (cfg_.sparse_mode == KvSparseOffloadMode::Int8) {
                decompress_block_int8(src, dst_k_per_topk[k], dst_v_per_topk[k]);
            } else {
                std::memcpy(dst_k_per_topk[k], src, kv_half_block_bytes_);
                std::memcpy(dst_v_per_topk[k], src + kv_half_block_bytes_, kv_half_block_bytes_);
            }
            ++stats_.swaps_in;
        }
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
