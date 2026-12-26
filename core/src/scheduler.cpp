#include "udf/core/scheduler.hpp"

#include <algorithm>
#include <limits>

namespace udf::core {

namespace {

std::uint32_t round_up_cuda_decode_bucket(std::uint32_t n) noexcept {
    if (n <= 1U) return 1U;
    if (n <= 2U) return 2U;
    if (n <= 4U) return 4U;
    if (n <= 8U) return 8U;
    return n;
}

} // namespace

Status ContinuousScheduler::initialize(const SchedulerConfig& cfg, MvpEngine* engine) {
    if (!engine || cfg.max_active_seqs == 0U || cfg.engine_max_seqs < cfg.max_active_seqs ||
        cfg.max_waiting_requests == 0U || cfg.max_seq_len == 0U ||
        cfg.prefill_chunk_size == 0U) {
        return Status::InvalidArgument("Invalid ContinuousScheduler configuration");
    }
    cfg_ = cfg;
    engine_ = engine;
    draft_engine_ = nullptr;
    spec_proposed_ = spec_accepted_ = spec_verify_steps_ = spec_bypassed_steps_ = 0;
    ngram_rounds_ = ngram_drafted_tokens_ = ngram_accepted_tokens_ = 0;
    dedicated_pad_slot_ =
        (cfg.engine_max_seqs > cfg.max_active_seqs)
            ? static_cast<std::int32_t>(cfg.max_active_seqs)
            : -1;

    const std::uint32_t total_kv_blocks = engine_->total_kv_block_count();
    has_recurrent_state_ = engine_->execution_spec().num_linear_recurrent_layers() > 0U;
    radix_enabled_ = cfg.enable_radix_cache && (total_kv_blocks > 0U);
    state_snapshots_active_ = false;
    state_snapshot_hits_ = 0;
    state_snapshot_stores_ = 0;
    state_snap_tmp_.clear();
    if (radix_enabled_) {
        const std::uint32_t radix_nodes =
            std::max<std::uint32_t>(64U, total_kv_blocks * 2U);
        if (auto st = radix_.initialize(radix_nodes); !st.ok()) {
            return st;
        }
    }
    if (has_recurrent_state_ && cfg_.enable_state_snapshots && radix_enabled_) {
        const std::size_t state_bytes = engine_->recurrent_state_bytes_per_seq();
        if (state_bytes > 0U) {
            const std::uint64_t budget =
                cfg_.state_snapshot_ram_budget_bytes > 0ULL
                    ? cfg_.state_snapshot_ram_budget_bytes
                    : (1024ULL * 1024ULL * 1024ULL);
            if (auto st = state_store_.initialize(budget); !st.ok()) {
                return st;
            }
            state_snap_tmp_.assign(state_bytes, 0U);
            state_snapshots_active_ = true;
        }
    }

    const std::uint32_t max_blk_per_seq = (cfg.max_seq_len + kKvBlockTokens - 1U) / kKvBlockTokens;
    slots_.resize(cfg.max_active_seqs);
    for (auto& sl : slots_) {
        sl = SeqSlotState{};
        sl.all_tokens.reserve(static_cast<std::size_t>(cfg.max_seq_len) + 16ULL);
        sl.stop_tokens.reserve(16U);
        sl.visible_tokens.reserve(static_cast<std::size_t>(cfg.max_seq_len) + 16ULL);
    }

    waiting_pool_.resize(cfg.max_waiting_requests);
    for (auto& w : waiting_pool_) {
        w = WaitingEntry{};
        w.prompt_tokens.reserve(cfg.max_seq_len);
        w.stop_tokens.reserve(16U);
    }
    wait_count_ = 0;
    enqueue_counter_ = 0;
    shadow_pool_.resize(4U);
    for (auto& sj : shadow_pool_) {
        sj = ShadowJob{};
        sj.tokens.reserve(static_cast<std::size_t>(cfg.max_seq_len) + 16ULL);
    }
    next_shadow_index_ = 0;
    finished_radix_.assign(32U, FinishedRadixRecord{});
    next_finished_radix_ = 0;
    delay_hit_waits_ = delay_hit_attaches_ = delay_hit_timeouts_ = 0;
    delay_hit_reused_tokens_ = 0;
    shadow_prefills_started_ = shadow_prefills_completed_ = shadow_prefills_aborted_ = 0;
    thinking_blocks_withheld_ = 0;
    shadow_job_ever = false;

    const std::uint32_t max_tok =
        std::max<std::uint32_t>(cfg.prefill_chunk_size, cfg.engine_max_seqs + 8U);
    matched_phys_tmp_.assign(max_blk_per_seq, -1);
    active_decode_slots_tmp_.reserve(cfg.max_active_seqs);
    batch_tokens_tmp_.assign(max_tok, 0);
    batch_pos_tmp_.assign(max_tok, 0);
    batch_pos_t_tmp_.assign(max_tok, 0);
    batch_pos_h_tmp_.assign(max_tok, 0);
    batch_pos_w_tmp_.assign(max_tok, 0);
    batch_seq_slots_tmp_.assign(max_tok, 0);
    batch_last_idx_tmp_.assign(cfg.engine_max_seqs, 0);
    batch_active_slots_tmp_.assign(cfg.engine_max_seqs, 0);
    batch_hist_ptrs_tmp_.assign(cfg.engine_max_seqs, nullptr);
    batch_hist_lens_tmp_.assign(cfg.engine_max_seqs, 0U);
    batch_sampled_tmp_.assign(cfg.engine_max_seqs, 0);

    consecutive_decode_steps_ = 0;
    rr_prefill_cursor_ = 0;
    total_steps_ = 0;
    total_decode_steps_ = 0;
    total_prefill_steps_ = 0;
    total_bucket_padded_steps_ = 0;
    initialized_ = true;
    return Status::Ok();
}

Status ContinuousScheduler::enable_speculation(MvpEngine* draft_engine,
                                                   const SpeculativeConfig& config) {
    if (!initialized_ || !draft_engine || has_pending_work())
        return Status::InvalidArgument("Enable speculation after initialization and before admission");
    if (auto st = draft_proposer_.initialize(draft_engine); !st.ok()) return st;
    if (auto st = speculative_controller_.initialize(engine_, &draft_proposer_, config); !st.ok()) return st;
    draft_engine_ = draft_engine;
    spec_proposed_ = spec_accepted_ = spec_verify_steps_ = spec_bypassed_steps_ = 0;
    return Status::Ok();
}

void ContinuousScheduler::set_request_drafts(std::uint64_t request_id,
                                            std::vector<DeterministicDraftRule> rules) {
    if (rules.empty()) {
        pending_drafts_.erase(request_id);
        return;
    }
    pending_drafts_[request_id] = std::move(rules);
}

Status ContinuousScheduler::enqueue_request(const ScheduledRequestSpec& spec) {
    if (!initialized_) {
        return Status::InvalidArgument("ContinuousScheduler not initialized");
    }
    std::vector<DeterministicDraftRule> drafts;
    if (auto it = pending_drafts_.find(spec.request_id); it != pending_drafts_.end()) {
        drafts = std::move(it->second);
        pending_drafts_.erase(it);
    }
    if (spec.prompt_tokens.empty()) {
        return Status::InvalidArgument("Prompt tokens must not be empty");
    }
    if (spec.prompt_tokens.size() >= cfg_.max_seq_len) {
        return Status::InvalidArgument("Prompt length exceeds scheduler max_seq_len");
    }
    if (wait_count_ >= cfg_.max_waiting_requests) {
        return Status::NotFound("Waiting queue is full");
    }
    WaitingEntry* target = nullptr;
    for (auto& slot : waiting_pool_) {
        if (!slot.occupied) {
            target = &slot;
            break;
        }
    }
    if (target == nullptr) {
        return Status::NotFound("Waiting queue is full");
    }
    target->occupied = true;
    target->aborted = false;
    target->request_id = spec.request_id;
    target->priority = spec.priority;
    target->enqueue_tick = enqueue_counter_++;
    target->submit_tick = total_steps_;
    target->delay_wait_steps = 0;
    target->delayed_once = false;
    target->max_new_tokens = spec.max_new_tokens;
    target->sampling = spec.sampling;
    target->prompt_tokens.assign(spec.prompt_tokens.begin(), spec.prompt_tokens.end());
    target->stop_tokens.assign(spec.stop_token_ids.begin(), spec.stop_token_ids.end());
    target->radix_tokens.assign(spec.radix_tokens.begin(), spec.radix_tokens.end());
    target->vision_features = spec.vision_features;
    target->vision_feature_dim = spec.vision_feature_dim;
    target->vision_token_positions.assign(spec.vision_token_positions.begin(),
                                          spec.vision_token_positions.end());
    target->mrope_t.assign(spec.mrope_t.begin(), spec.mrope_t.end());
    target->mrope_h.assign(spec.mrope_h.begin(), spec.mrope_h.end());
    target->mrope_w.assign(spec.mrope_w.begin(), spec.mrope_w.end());
    target->mrope_delta = spec.mrope_delta;
    target->max_thinking_tokens = spec.max_thinking_tokens;
    target->max_thinking_tokens_set = spec.max_thinking_tokens_set;
    target->starts_in_thinking = spec.starts_in_thinking;
    target->deterministic_drafts = std::move(drafts);
    ++wait_count_;
    return Status::Ok();
}

bool ContinuousScheduler::abort_request(std::uint64_t request_id) {
    for (auto& sl : slots_) {
        if (sl.phase != SlotPhase::Idle && sl.request_id == request_id) {
            sl.aborted = true;
            return true;
        }
    }
    for (auto& w : waiting_pool_) {
        if (w.occupied && w.request_id == request_id) {
            w.aborted = true;
            return true;
        }
    }
    return false;
}

bool ContinuousScheduler::has_pending_work() const noexcept {
    if (wait_count_ > 0U) {
        return true;
    }
    for (const auto& sl : slots_) {
        if (sl.phase != SlotPhase::Idle) {
            return true;
        }
    }
    for (const auto& job : shadow_pool_) {
        if (job.pending) return true;
    }
    return false;
}

SchedulerStats ContinuousScheduler::stats() const noexcept {
    SchedulerStats s;
    s.spec_proposed = spec_proposed_;
    s.spec_accepted = spec_accepted_;
    s.spec_verify_steps = spec_verify_steps_;
    s.spec_bypassed_steps = spec_bypassed_steps_;
    s.speculative_drafted_tokens = ngram_drafted_tokens_;
    s.speculative_accepted_tokens = ngram_accepted_tokens_;
    s.ngram_spec_rounds = ngram_rounds_;
    s.mean_accept_len =
        ngram_rounds_ ? double(ngram_accepted_tokens_) / double(ngram_rounds_) : 0.0;
    s.delay_hit_waits = delay_hit_waits_;
    s.delay_hit_attaches = delay_hit_attaches_;
    s.delay_hit_timeouts = delay_hit_timeouts_;
    s.delay_hit_reused_tokens = delay_hit_reused_tokens_;
    s.shadow_prefills_started = shadow_prefills_started_;
    s.shadow_prefills_completed = shadow_prefills_completed_;
    s.shadow_prefills_aborted = shadow_prefills_aborted_;
    s.thinking_blocks_withheld = thinking_blocks_withheld_;
    s.mean_accepted = spec_verify_steps_ ? double(spec_accepted_) / spec_verify_steps_ : 0.0;
    s.acceptance = spec_proposed_ ? double(spec_accepted_) / spec_proposed_ : 0.0;
    s.waiting_count = wait_count_;
    for (const auto& w : waiting_pool_) {
        if (!w.occupied) continue;
        switch (w.priority) {
            case RequestPriority::Interactive: ++s.waiting_interactive; break;
            case RequestPriority::Agent: ++s.waiting_agent; break;
            case RequestPriority::Background: ++s.waiting_background; break;
        }
    }
    for (const auto& sl : slots_) {
        if (sl.phase == SlotPhase::PrefillChunk) {
            ++s.prefill_slots;
        } else if (sl.phase == SlotPhase::RunningDecode) {
            ++s.decode_slots;
        }
    }
    s.total_steps = total_steps_;
    s.total_decode_steps = total_decode_steps_;
    s.total_prefill_steps = total_prefill_steps_;
    s.total_bucket_padded_steps = total_bucket_padded_steps_;
    s.state_snapshot_hits = state_snapshot_hits_;
    s.state_snapshot_stores = state_snapshot_stores_;
    if (radix_enabled_) {
        s.radix = radix_.stats();
    }
    return s;
}

bool ContinuousScheduler::is_stop_token(const SeqSlotState& slot,
                                        std::int32_t tok) const noexcept {
    if (cfg_.eos_token_id >= 0 && tok == cfg_.eos_token_id) {
        return true;
    }
    if (cfg_.im_end_token_id >= 0 && tok == cfg_.im_end_token_id) {
        return true;
    }
    for (std::int32_t st : slot.stop_tokens) {
        if (tok == st) {
            return true;
        }
    }
    return false;
}

void ContinuousScheduler::reset_slot(SeqSlotState& sl) noexcept {
    sl.phase = SlotPhase::Idle;
    sl.aborted = false;
    sl.request_id = 0;
    sl.prompt_len = 0;
    sl.prefill_cursor = 0;
    sl.prefix_cached_tokens = 0;
    sl.generated_count = 0;
    sl.max_new_tokens = 0;
    sl.promoted_blocks = 0;
    sl.radix_tail_node = 0;
    sl.pending_token = -1;
    sl.priority = RequestPriority::Agent;
    sl.submit_tick = 0;
    sl.prefill_age_ticks = 0;
    sl.is_shadow = false;
    sl.track_thinking = false;
    sl.think_state = 0;
    sl.think_started = false;
    sl.think_closed = false;
    sl.thinking_clamped = false;
    sl.state_dirty_think = false;
    sl.trigger_policy = SnapshotTriggerPolicy(cfg_.state_snapshot_stride, true);
    sl.trigger_policy.reset(0U);
    sl.max_thinking_tokens = 0;
    sl.thinking_tokens_generated = 0;
    sl.forced_token_queue.clear();
    sl.forced_token_head = 0;
    sl.think_start_pos = 0;
    sl.promotion_block_cap = 0xFFFFFFFFU;
    sl.withheld_counted = 0;
    sl.last_stop_token = -1;
    sl.sampling = SamplingParams{};
    sl.stop_tokens.clear();
    sl.all_tokens.clear();
    sl.radix_tokens.clear();
    sl.visible_tokens.clear();
    sl.vision_features.clear();
    sl.vision_feature_dim = 0;
    sl.vision_token_positions.clear();
    sl.mrope_t.clear();
    sl.mrope_h.clear();
    sl.mrope_w.clear();
    sl.mrope_delta = 0;
    sl.ngram_budget = std::min<std::uint32_t>(4U, std::max<std::uint32_t>(1U, cfg_.ngram_max_draft));
    sl.ngram_cooldown = 0;
    sl.deterministic_drafts.clear();
}

bool ContinuousScheduler::ensure_kv_headroom(std::uint32_t needed_blocks) noexcept {
    if (engine_->free_kv_block_count() >= needed_blocks) {
        return true;
    }
    if (!radix_enabled_) {
        return false;
    }
    while (engine_->free_kv_block_count() < needed_blocks) {
        std::int32_t freed_phys = -1;
        if (!radix_.evict_lru_one(freed_phys, total_steps_)) {
            break;
        }
        if (freed_phys >= 0) {
            engine_->release_cached_kv_block(freed_phys);
        }
    }
    return engine_->free_kv_block_count() >= needed_blocks;
}

void ContinuousScheduler::promote_completed_blocks(std::uint32_t seq_slot) noexcept {
    if (!radix_enabled_) {
        return;
    }
    auto& sl = slots_[seq_slot];
    const std::uint32_t cur_seq_len = engine_->seq_len(seq_slot);
    // Strict immutable full-block rule: only promote blocks holding all 16 tokens.
    const std::uint32_t verified_len =
        draft_engine_ ? std::min(cur_seq_len,
                                 static_cast<std::uint32_t>(sl.all_tokens.size()))
                      : cur_seq_len;
    const std::uint32_t full_blocks = verified_len / kKvBlockTokens;
    // Thinking-aware KV: blocks at/after the first generated <think> token carry RoPE
    // positions that never match the next turn's stripped history, so never pin them in
    // Radix. They are released with the sequence at completion.
    const std::uint32_t promotable_blocks =
        std::min(full_blocks, sl.promotion_block_cap);
    if (full_blocks > promotable_blocks) {
        const std::uint32_t withheld = full_blocks - promotable_blocks;
        if (withheld > sl.withheld_counted) {
            thinking_blocks_withheld_ += withheld - sl.withheld_counted;
            sl.withheld_counted = withheld;
        }
    }
    while (sl.promoted_blocks < promotable_blocks) {
        const std::uint32_t lb = sl.promoted_blocks;
        const std::int32_t cand_phys = engine_->seq_block_id(seq_slot, lb);
        if (cand_phys < 0) {
            break;
        }
        if (radix_.free_node_count() == 0U) {
            std::int32_t evicted_phys = -1;
            if (!radix_.evict_lru_one(evicted_phys, total_steps_)) {
                break;
            }
            if (evicted_phys >= 0) {
                engine_->release_cached_kv_block(evicted_phys);
            }
        }
        std::int32_t new_node = sl.radix_tail_node;
        std::int32_t shared_phys = cand_phys;
        bool need_retain_cache = false;
        bool dedup_dup = false;
        const std::int32_t* rtok =
            sl.radix_tokens.empty() ? sl.all_tokens.data() : sl.radix_tokens.data();
        const Status st = radix_.promote_full_block(
            sl.radix_tail_node,
            rtok + static_cast<std::size_t>(lb) * kKvBlockTokens, cand_phys,
            new_node, shared_phys, need_retain_cache, dedup_dup);
        if (!st.ok()) {
            break;
        }
        sl.radix_tail_node = new_node;
        if (dedup_dup) {
            (void)engine_->replace_block_with_shared(seq_slot, lb, shared_phys);
        } else if (need_retain_cache) {
            engine_->retain_cached_kv_block(cand_phys);
        }
        ++sl.promoted_blocks;
    }
}

void ContinuousScheduler::record_generated_token(std::uint32_t seq_slot,
                                                  std::int32_t tok) noexcept {
    auto& sl = slots_[seq_slot];
    if (sl.is_shadow || sl.generated_count == 0U) return;
    const bool has_think_ids = cfg_.think_open_token_id >= 0 && cfg_.think_close_token_id >= 0;
    if (!has_think_ids) {
        if (sl.track_thinking) sl.visible_tokens.push_back(tok);
        return;
    }
    const bool need_think_track = sl.track_thinking || sl.max_thinking_tokens > 0U;
    if (!need_think_track) return;

    const std::uint32_t pos = sl.prompt_len + sl.generated_count - 1U;
    if (sl.think_state == 0U) {
        if (tok == cfg_.think_open_token_id) {
            sl.think_state = 1U;
            sl.think_started = true;
            sl.think_start_pos = pos;
            sl.state_dirty_think = true;
            if (state_snapshots_active_) {
                (void)sl.trigger_policy.on_enter_think(pos);
            }
            if (sl.track_thinking || has_recurrent_state_) {
                sl.promotion_block_cap = pos / kKvBlockTokens;
                if (sl.promoted_blocks > sl.promotion_block_cap) {
                    sl.promoted_blocks = sl.promotion_block_cap;
                }
                if (sl.track_thinking) sl.visible_tokens.clear();
            }
        } else if (tok == cfg_.think_close_token_id) {
            sl.think_state = 2U;
            sl.think_closed = true;
        } else if (sl.track_thinking) {
            sl.visible_tokens.push_back(tok);
        }
    } else if (sl.think_state == 1U) {
        if (tok == cfg_.think_close_token_id) {
            sl.think_state = 2U;
            sl.think_closed = true;
        } else {
            ++sl.thinking_tokens_generated;
            if (sl.max_thinking_tokens > 0U && !sl.thinking_clamped &&
                sl.forced_token_head >= sl.forced_token_queue.size()) {
                const std::size_t close_len = !cfg_.think_close_token_ids.empty()
                                                  ? cfg_.think_close_token_ids.size()
                                                  : 1U;
                const bool hit_budget = (sl.thinking_tokens_generated >= sl.max_thinking_tokens);
                const bool hit_margin =
                    (sl.max_new_tokens > close_len + 16U) &&
                    (sl.generated_count + static_cast<std::uint32_t>(close_len) + 16U >=
                     sl.max_new_tokens);
                if (hit_budget || hit_margin) {
                    sl.forced_token_queue.clear();
                    sl.forced_token_head = 0;
                    if (!cfg_.think_close_token_ids.empty()) {
                        sl.forced_token_queue.assign(cfg_.think_close_token_ids.begin(),
                                                     cfg_.think_close_token_ids.end());
                    } else {
                        sl.forced_token_queue.push_back(cfg_.think_close_token_id);
                    }
                    sl.thinking_clamped = true;
                }
            }
        }
    } else if (sl.track_thinking) {
        sl.visible_tokens.push_back(tok);
    }
}

void ContinuousScheduler::queue_shadow_from_slot(std::uint32_t seq_slot) noexcept {
    auto& sl = slots_[seq_slot];
    if (!cfg_.enable_shadow_prefill || sl.is_shadow || sl.visible_tokens.empty()) return;
    if (!radix_enabled_) return;
    const std::uint32_t max_vis = cfg_.shadow_max_visible_tokens;
    const std::uint32_t vis = std::min<std::uint32_t>(
        static_cast<std::uint32_t>(sl.visible_tokens.size()), max_vis);
    if (vis == 0U) return;
    const std::uint32_t base_len = sl.prompt_len;
    const bool append_end =
        cfg_.im_end_token_id >= 0 && sl.last_stop_token == cfg_.im_end_token_id;
    const std::uint32_t total = base_len + vis + (append_end ? 1U : 0U);
    if (total < 2U || total >= cfg_.max_seq_len) return;
    if (sl.all_tokens.size() < base_len) return;
    std::size_t idx = shadow_pool_.size();
    for (std::size_t i = 0; i < shadow_pool_.size(); ++i) {
        if (!shadow_pool_[i].pending) {
            idx = i;
            break;
        }
    }
    if (idx >= shadow_pool_.size()) {
        idx = next_shadow_index_ % shadow_pool_.size();
        next_shadow_index_ = static_cast<std::uint32_t>((idx + 1U) % shadow_pool_.size());
    }
    auto& job = shadow_pool_[idx];
    job.pending = true;
    job.origin_request_id = sl.request_id;
    job.tokens.clear();
    for (std::uint32_t i = 0; i < base_len; ++i) job.tokens.push_back(sl.all_tokens[i]);
    for (std::uint32_t i = 0; i < vis; ++i) job.tokens.push_back(sl.visible_tokens[i]);
    if (append_end) job.tokens.push_back(cfg_.im_end_token_id);
    shadow_job_ever = true;
}

bool ContinuousScheduler::try_start_shadow_slot() noexcept {
    int pending_idx = -1;
    for (std::size_t i = 0; i < shadow_pool_.size(); ++i) {
        if (shadow_pool_[i].pending) {
            pending_idx = static_cast<int>(i);
            break;
        }
    }
    if (pending_idx < 0) return false;
    std::int32_t free_slot = -1;
    for (std::uint32_t s = 0; s < cfg_.max_active_seqs; ++s) {
        if (slots_[s].phase == SlotPhase::Idle) {
            free_slot = static_cast<std::int32_t>(s);
            break;
        }
    }
    if (free_slot < 0) return false;

    auto& job = shadow_pool_[static_cast<std::size_t>(pending_idx)];
    const std::uint32_t s = static_cast<std::uint32_t>(free_slot);
    auto& sl = slots_[s];
    reset_slot(sl);
    sl.phase = SlotPhase::PrefillChunk;
    sl.is_shadow = true;
    sl.priority = RequestPriority::Background;
    sl.request_id = 0;
    sl.prompt_len = static_cast<std::uint32_t>(job.tokens.size());
    sl.max_new_tokens = 0;
    sl.promotion_block_cap = std::numeric_limits<std::uint32_t>::max();
    sl.all_tokens.assign(job.tokens.begin(), job.tokens.end());
    job.pending = false;

    if (state_snapshots_active_) {
        const HybridPrefixMatch hm = radix_.match_prefix_hybrid(
            sl.all_tokens.data(), sl.prompt_len, matched_phys_tmp_.data(),
            static_cast<std::uint32_t>(matched_phys_tmp_.size()),
            /*require_state_snapshot=*/true, &state_store_);
        if (hm.matched_blocks > 0U && hm.snapshot_id != kInvalidStateSnapshotId) {
            const auto view = state_store_.get(hm.snapshot_id);
            if (view.has_value() &&
                engine_->attach_shared_prefix_blocks(
                    s, matched_phys_tmp_.data(), hm.matched_blocks, hm.reused_tokens)
                    .ok() &&
                engine_->import_recurrent_state(s, view->data, view->size).ok()) {
                sl.radix_tail_node = hm.tail_node;
                sl.promoted_blocks = hm.matched_blocks;
                sl.prefix_cached_tokens = hm.reused_tokens;
                sl.prefill_cursor = hm.reused_tokens;
                sl.trigger_policy.reset(hm.reused_tokens);
            } else {
                engine_->release_sequence(s);
                radix_.detach_sequence(hm.tail_node);
                engine_->reset_recurrent_slot(s);
            }
            if (hm.snapshot_pinned) {
                (void)state_store_.unpin(hm.snapshot_id);
            }
        } else {
            engine_->reset_recurrent_slot(s);
        }
    } else if (has_recurrent_state_) {
        // Invariant 1: never reuse KV blocks without a matching recurrent state snapshot.
        engine_->reset_recurrent_slot(s);
    } else if (radix_enabled_) {
        std::int32_t tail_node = 0;
        const std::uint32_t matched_blks = radix_.match_prefix(
            sl.all_tokens.data(), sl.prompt_len, matched_phys_tmp_.data(),
            static_cast<std::uint32_t>(matched_phys_tmp_.size()), tail_node);
        if (matched_blks > 0U) {
            const std::uint32_t cached_len = matched_blks * kKvBlockTokens;
            if (engine_->attach_shared_prefix_blocks(
                    s, matched_phys_tmp_.data(), matched_blks, cached_len)
                    .ok()) {
                sl.radix_tail_node = tail_node;
                sl.promoted_blocks = matched_blks;
                sl.prefix_cached_tokens = cached_len;
                sl.prefill_cursor = cached_len;
            } else {
                radix_.detach_sequence(tail_node);
            }
        }
    }
    const std::uint32_t remaining = sl.prompt_len - sl.prefill_cursor;
    const std::uint32_t needed = (remaining + kKvBlockTokens - 1U) / kKvBlockTokens;
    if (engine_->free_kv_block_count() < needed + cfg_.shadow_reserve_blocks) {
        // Skip under VRAM pressure rather than evicting hot prefix cache.
        engine_->release_sequence(s);
        if (radix_enabled_ && sl.radix_tail_node > 0) {
            radix_.detach_sequence(sl.radix_tail_node);
        }
        reset_slot(sl);
        return false;
    }
    ++shadow_prefills_started_;
    return true;
}

void ContinuousScheduler::cancel_shadow_for_real_traffic() noexcept {
    for (auto& job : shadow_pool_) job.pending = false;
    for (std::uint32_t s = 0; s < cfg_.max_active_seqs; ++s) {
        if (slots_[s].phase != SlotPhase::Idle && slots_[s].is_shadow) {
            std::uint32_t dummy = 0;
            release_slot_and_emit(s, StepEventKind::Aborted, false, Status::Ok(), nullptr, 0U,
                                  dummy);
        }
    }
}

bool ContinuousScheduler::waiting_should_delay(const WaitingEntry& w) const noexcept {
    if (!cfg_.enable_delay_hit || !radix_enabled_) return false;
    const std::uint32_t wlen = static_cast<std::uint32_t>(w.prompt_tokens.size());
    if (wlen < cfg_.delay_hit_min_tokens) return false;
    const std::int32_t* wtok =
        w.radix_tokens.empty() ? w.prompt_tokens.data() : w.radix_tokens.data();
    for (const auto& sl : slots_) {
        if (sl.phase != SlotPhase::PrefillChunk || sl.aborted || sl.is_shadow) continue;
        if (sl.request_id == w.request_id) continue;
        const std::uint32_t plen = sl.prompt_len;
        const std::uint32_t limit = std::min(wlen, plen);
        if (limit < cfg_.delay_hit_min_tokens) continue;
        const std::int32_t* stok =
            sl.radix_tokens.empty() ? sl.all_tokens.data() : sl.radix_tokens.data();
        if (!stok) continue;
        std::uint32_t cp = 0;
        while (cp < limit && wtok[cp] == stok[cp]) ++cp;
        if (cp < cfg_.delay_hit_min_tokens) continue;
        const std::uint32_t cp_blocks = cp / kKvBlockTokens;
        if (cp_blocks > sl.promoted_blocks) return true;
    }
    return false;
}

std::int32_t ContinuousScheduler::pick_prefill_slot() const noexcept {
    std::int32_t best = -1;
    std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
    for (std::uint32_t offset = 0; offset < cfg_.max_active_seqs; ++offset) {
        const std::uint32_t s = (rr_prefill_cursor_ + offset) % cfg_.max_active_seqs;
        const auto& sl = slots_[s];
        if (sl.phase != SlotPhase::PrefillChunk || sl.aborted) continue;
        const std::uint32_t rank = admission_rank(sl.priority, sl.prefill_age_ticks);
        if (best < 0 || rank < best_rank) {
            best = static_cast<std::int32_t>(s);
            best_rank = rank;
        }
    }
    return best;
}

void ContinuousScheduler::apply_tool_retention_hint(std::uint64_t request_id,
                                                    ToolRetentionHint hint) noexcept {
    if (!radix_enabled_) return;
    for (const auto& rec : finished_radix_) {
        if (!rec.valid || rec.request_id != request_id) continue;
        if (!radix_.node_alive(rec.tail_node, rec.tail_serial)) return;
        const std::uint32_t blocks = std::min<std::uint32_t>(rec.chain_blocks, 32U);
        if (blocks == 0U) return;
        if (hint == ToolRetentionHint::ProtectFast) {
            radix_.protect_sequence_tail(rec.tail_node, blocks, total_steps_ + 512ULL);
        } else {
            radix_.demote_sequence_tail(rec.tail_node, blocks);
        }
        return;
    }
}

void ContinuousScheduler::release_slot_and_emit(std::uint32_t seq_slot,
                                                StepEventKind kind,
                                                bool stopped_by_eos,
                                                const Status& err,
                                                StepEvent* out_events,
                                                std::uint32_t max_events,
                                                std::uint32_t& out_count) noexcept {
    auto& sl = slots_[seq_slot];
    const bool was_shadow = sl.is_shadow;
    const std::uint64_t req_id = sl.request_id;
    if (!was_shadow && radix_enabled_ && sl.radix_tail_node > 0) {
        const std::size_t slot_i = next_finished_radix_ % finished_radix_.size();
        auto& rec = finished_radix_[slot_i];
        rec.valid = true;
        rec.request_id = sl.request_id;
        rec.tail_node = sl.radix_tail_node;
        rec.tail_serial = radix_.node_serial(sl.radix_tail_node);
        rec.chain_blocks = std::min<std::uint32_t>(sl.promoted_blocks, 32U);
        next_finished_radix_ = static_cast<std::uint32_t>((slot_i + 1U) % finished_radix_.size());
    }
    if (!was_shadow && kind == StepEventKind::Finished && !sl.aborted) {
        queue_shadow_from_slot(seq_slot);
    }
    if (radix_enabled_ && sl.radix_tail_node > 0) {
        radix_.detach_sequence(sl.radix_tail_node);
    }
    engine_->release_sequence(seq_slot);
    if (draft_engine_) draft_engine_->release_sequence(seq_slot);
    if (was_shadow) {
        if (kind == StepEventKind::Finished) {
            ++shadow_prefills_completed_;
        } else {
            ++shadow_prefills_aborted_;
        }
        reset_slot(sl);
        return;
    }
    if (out_events && out_count < max_events) {
        StepEvent ev;
        ev.kind = kind;
        ev.request_id = req_id;
        ev.prompt_tokens_total = sl.prompt_len;
        ev.prefix_cached_tokens = sl.prefix_cached_tokens;
        ev.generated_tokens = sl.generated_count;
        ev.stopped_by_eos = stopped_by_eos;
        ev.thinking_clamped = sl.thinking_clamped;
        ev.error_status = err;
        out_events[out_count++] = ev;
    }
    reset_slot(sl);
}

std::uint32_t admission_rank(RequestPriority priority, std::uint64_t waited_ticks) noexcept {
    std::uint32_t effective = static_cast<std::uint32_t>(priority);
    if (waited_ticks >= kPriorityAgeingTicks && effective > 0U) --effective;
    return effective;
}

std::int32_t ContinuousScheduler::pick_waiting() const noexcept {
    std::int32_t best = -1;
    std::uint32_t best_effective = 0U;
    std::uint64_t best_tick = 0U;
    for (std::size_t i = 0; i < waiting_pool_.size(); ++i) {
        const auto& w = waiting_pool_[i];
        if (!w.occupied) continue;
        // Hold a same-prefix waiter while an active PrefillChunk computes its shared
        // prefix (or until the Delay Hit timeout expires).
        if (cfg_.enable_delay_hit && w.delay_wait_steps < cfg_.delay_hit_timeout_steps &&
            waiting_should_delay(w)) {
            continue;
        }
        const std::uint64_t waited =
            total_steps_ > w.submit_tick ? total_steps_ - w.submit_tick : 0U;
        const std::uint32_t effective = admission_rank(w.priority, waited);
        if (best < 0 || effective < best_effective ||
            (effective == best_effective && w.enqueue_tick < best_tick)) {
            best = static_cast<std::int32_t>(i);
            best_effective = effective;
            best_tick = w.enqueue_tick;
        }
    }
    return best;
}

void ContinuousScheduler::admit_waiting_requests(StepEvent* out_events,
                                                 std::uint32_t max_events,
                                                 std::uint32_t& out_count) noexcept {
    while (wait_count_ > 0U) {
        const std::int32_t picked = pick_waiting();
        if (picked < 0) {
            break;
        }
        auto& w = waiting_pool_[static_cast<std::size_t>(picked)];
        if (w.aborted) {
            if (out_events && out_count < max_events) {
                StepEvent ev;
                ev.kind = StepEventKind::Aborted;
                ev.request_id = w.request_id;
                out_events[out_count++] = ev;
            }
            w.occupied = false;
            w.aborted = false;
            --wait_count_;
            continue;
        }

        std::int32_t free_slot = -1;
        for (std::uint32_t s = 0; s < cfg_.max_active_seqs; ++s) {
            if (slots_[s].phase == SlotPhase::Idle) {
                free_slot = static_cast<std::int32_t>(s);
                break;
            }
        }
        if (free_slot < 0) {
            break;
        }

        const std::uint32_t prompt_len = static_cast<std::uint32_t>(w.prompt_tokens.size());
        const std::uint32_t first_chunk = std::min(prompt_len, cfg_.prefill_chunk_size);
        const std::uint32_t est_blocks = (first_chunk + kKvBlockTokens - 1U) / kKvBlockTokens;
        if (!ensure_kv_headroom(std::max<std::uint32_t>(2U, est_blocks))) {
            break;
        }

        const std::uint32_t s = static_cast<std::uint32_t>(free_slot);
        auto& sl = slots_[s];
        sl.phase = SlotPhase::PrefillChunk;
        sl.aborted = false;
        sl.request_id = w.request_id;
        sl.prompt_len = prompt_len;
        sl.prefill_cursor = 0;
        sl.prefix_cached_tokens = 0;
        sl.generated_count = 0;
        sl.max_new_tokens = w.max_new_tokens;
        sl.promoted_blocks = 0;
        sl.radix_tail_node = 0;
        sl.pending_token = -1;
        sl.priority = w.priority;
        sl.submit_tick = w.submit_tick;
        sl.prefill_age_ticks = 0;
        sl.is_shadow = false;
        sl.track_thinking = cfg_.enable_thinking_kv &&
                            cfg_.think_open_token_id >= 0 && cfg_.think_close_token_id >= 0;
        sl.max_thinking_tokens = w.max_thinking_tokens_set
                                     ? w.max_thinking_tokens
                                     : cfg_.default_max_thinking_tokens;
        sl.thinking_tokens_generated = 0;
        sl.thinking_clamped = false;
        sl.forced_token_queue.clear();
        sl.forced_token_head = 0;
        sl.think_state = 0;
        sl.think_started = false;
        sl.think_closed = false;
        if (w.starts_in_thinking) {
            sl.think_state = 1;
            sl.think_started = true;
        } else if (cfg_.think_open_token_id >= 0 && cfg_.think_close_token_id >= 0) {
            // Detect prompts rendered with a trailing open <think> tag.
            for (auto it = w.prompt_tokens.rbegin(); it != w.prompt_tokens.rend(); ++it) {
                if (*it == cfg_.think_close_token_id) break;
                if (*it == cfg_.think_open_token_id) {
                    sl.think_state = 1;
                    sl.think_started = true;
                    break;
                }
            }
        }
        sl.think_start_pos = 0;
        sl.promotion_block_cap = 0xFFFFFFFFU;
        sl.last_stop_token = -1;
        sl.visible_tokens.clear();
        sl.sampling = w.sampling;
        sl.stop_tokens.assign(w.stop_tokens.begin(), w.stop_tokens.end());
        sl.all_tokens.assign(w.prompt_tokens.begin(), w.prompt_tokens.end());
        sl.radix_tokens.assign(w.radix_tokens.begin(), w.radix_tokens.end());
        sl.vision_features = w.vision_features;
        sl.vision_feature_dim = w.vision_feature_dim;
        sl.vision_token_positions.assign(w.vision_token_positions.begin(),
                                         w.vision_token_positions.end());
        sl.mrope_t.assign(w.mrope_t.begin(), w.mrope_t.end());
        sl.mrope_h.assign(w.mrope_h.begin(), w.mrope_h.end());
        sl.mrope_w.assign(w.mrope_w.begin(), w.mrope_w.end());
        sl.mrope_delta = w.mrope_delta;
        sl.deterministic_drafts = w.deterministic_drafts;

        std::uint32_t reused_len = 0;
        sl.state_dirty_think = (sl.think_state == 1U);
        sl.trigger_policy = SnapshotTriggerPolicy(cfg_.state_snapshot_stride, true);
        sl.trigger_policy.reset(0U);
        if (state_snapshots_active_) {
            const std::int32_t* rtok =
                w.radix_tokens.empty() ? w.prompt_tokens.data() : w.radix_tokens.data();
            const HybridPrefixMatch hm = radix_.match_prefix_hybrid(
                rtok, prompt_len, matched_phys_tmp_.data(),
                static_cast<std::uint32_t>(matched_phys_tmp_.size()),
                /*require_state_snapshot=*/true, &state_store_);
            if (hm.matched_blocks > 0U && hm.snapshot_id != kInvalidStateSnapshotId) {
                const auto view = state_store_.get(hm.snapshot_id);
                if (view.has_value() &&
                    engine_->attach_shared_prefix_blocks(
                        s, matched_phys_tmp_.data(), hm.matched_blocks, hm.reused_tokens).ok() &&
                    engine_->import_recurrent_state(s, view->data, view->size).ok()) {
                    sl.radix_tail_node = hm.tail_node;
                    sl.promoted_blocks = hm.matched_blocks;
                    sl.prefix_cached_tokens = hm.reused_tokens;
                    sl.prefill_cursor = hm.reused_tokens;
                    sl.trigger_policy.reset(hm.reused_tokens);
                    reused_len = hm.reused_tokens;
                    ++state_snapshot_hits_;
                } else {
                    engine_->release_sequence(s);
                    radix_.detach_sequence(hm.tail_node);
                    engine_->reset_recurrent_slot(s);
                }
                if (hm.snapshot_pinned) {
                    (void)state_store_.unpin(hm.snapshot_id);
                }
            } else {
                engine_->reset_recurrent_slot(s);
            }
        } else if (has_recurrent_state_) {
            // Invariant 1: never reuse KV without a matching recurrent state snapshot.
            engine_->reset_recurrent_slot(s);
        } else if (radix_enabled_) {
            std::int32_t tail_node = 0;
            const std::int32_t* rtok =
                w.radix_tokens.empty() ? w.prompt_tokens.data() : w.radix_tokens.data();
            const std::uint32_t matched_blks = radix_.match_prefix(
                rtok, prompt_len, matched_phys_tmp_.data(),
                static_cast<std::uint32_t>(matched_phys_tmp_.size()), tail_node);
            if (matched_blks > 0U) {
                const std::uint32_t cached_len = matched_blks * kKvBlockTokens;
                if (engine_->attach_shared_prefix_blocks(
                        s, matched_phys_tmp_.data(), matched_blks, cached_len)
                        .ok()) {
                    sl.radix_tail_node = tail_node;
                    sl.promoted_blocks = matched_blks;
                    sl.prefix_cached_tokens = cached_len;
                    sl.prefill_cursor = cached_len;
                    reused_len = cached_len;
                } else {
                    radix_.detach_sequence(tail_node);
                }
            }
        }
        if (w.delayed_once) {
            if (w.delay_wait_steps >= cfg_.delay_hit_timeout_steps) {
                ++delay_hit_timeouts_;
            } else {
                ++delay_hit_attaches_;
                delay_hit_reused_tokens_ += reused_len;
            }
        }
        w.occupied = false;
        w.aborted = false;
        w.delayed_once = false;
        w.delay_wait_steps = 0;
        --wait_count_;
    }
}

Status ContinuousScheduler::run_prefill_chunk(std::uint32_t seq_slot,
                                              std::uint32_t max_chunk_tokens,
                                              StepEvent* out_events,
                                              std::uint32_t max_events,
                                              std::uint32_t& out_count) {
    auto& sl = slots_[seq_slot];
    sl.prefill_age_ticks = 0;
    const std::uint32_t remaining = sl.prompt_len - sl.prefill_cursor;
    const std::uint32_t limit = max_chunk_tokens == 0U ? cfg_.prefill_chunk_size : max_chunk_tokens;
    std::uint32_t chunk = std::min(remaining, limit);
    std::uint32_t new_end = sl.prefill_cursor + chunk;
    // RFC-v0.3.0 §4 Prefill Tail Split: for hybrid models with irreversible recurrent
    // state, stop at `floor(new_end / 16) * 16` first so the snapshot captures exact
    // block-aligned state before advancing the remaining 1..15 tail tokens.
    if (has_recurrent_state_) {
        const std::uint32_t aligned_end = (new_end / kKvBlockTokens) * kKvBlockTokens;
        if (sl.prefill_cursor < aligned_end && aligned_end < new_end) {
            chunk = aligned_end - sl.prefill_cursor;
            new_end = aligned_end;
        }
    }
    const std::uint32_t prev_blks =
        (sl.prefill_cursor + kKvBlockTokens - 1U) / kKvBlockTokens;
    const std::uint32_t end_blks = (new_end + kKvBlockTokens - 1U) / kKvBlockTokens;
    const std::uint32_t delta_blks = (end_blks > prev_blks) ? (end_blks - prev_blks) : 0U;

    if (delta_blks > 0U && !ensure_kv_headroom(delta_blks)) {
        release_slot_and_emit(
            seq_slot, StepEventKind::Error, false,
            Status::NotFound("Out of paged KV physical blocks during prefill"),
            out_events, max_events, out_count);
        return Status::Ok();
    }

    for (std::uint32_t i = 0; i < chunk; ++i) {
        const std::uint32_t p = sl.prefill_cursor + i;
        batch_tokens_tmp_[i] = sl.all_tokens[p];
        batch_pos_tmp_[i] = static_cast<std::int32_t>(p);
        batch_seq_slots_tmp_[i] = static_cast<std::int32_t>(seq_slot);
    }
    const std::int32_t last_idx = static_cast<std::int32_t>(chunk - 1U);
    const std::int32_t s_i32 = static_cast<std::int32_t>(seq_slot);
    batch_hist_ptrs_tmp_[0] = sl.all_tokens.data();
    batch_hist_lens_tmp_[0] = new_end;

    StepBatchInput in;
    in.token_ids = batch_tokens_tmp_.data();
    in.positions = batch_pos_tmp_.data();
    in.token_seq_slots = batch_seq_slots_tmp_.data();
    in.num_tokens = chunk;
    in.last_token_indices = &last_idx;
    in.active_seq_slots = &s_i32;
    in.num_seqs = 1;
    in.history_ptrs = batch_hist_ptrs_tmp_.data();
    in.history_lens = batch_hist_lens_tmp_.data();
    if (sl.mrope_t.size() >= static_cast<std::size_t>(new_end)) {
        in.positions_t = sl.mrope_t.data() + sl.prefill_cursor;
        in.positions_h = sl.mrope_h.data() + sl.prefill_cursor;
        in.positions_w = sl.mrope_w.data() + sl.prefill_cursor;
    }
    std::vector<std::int32_t> vision_rows;
    std::vector<float> vision_slice;
    if (sl.vision_feature_dim > 0U && !sl.vision_token_positions.empty()) {
        auto it = std::lower_bound(sl.vision_token_positions.begin(),
                                   sl.vision_token_positions.end(),
                                   static_cast<std::int32_t>(sl.prefill_cursor));
        for (; it != sl.vision_token_positions.end() && *it < static_cast<std::int32_t>(new_end);
             ++it) {
            const std::size_t row =
                static_cast<std::size_t>(it - sl.vision_token_positions.begin());
            vision_rows.push_back(*it - static_cast<std::int32_t>(sl.prefill_cursor));
            const float* src = sl.vision_features.data() + row * sl.vision_feature_dim;
            vision_slice.insert(vision_slice.end(), src, src + sl.vision_feature_dim);
        }
    }
    if (!vision_rows.empty()) {
        in.vision_features = vision_slice.data();
        in.vision_token_rows = vision_rows.data();
        in.num_vision_rows = static_cast<std::uint32_t>(vision_rows.size());
    }

    StepBatchOutput out{batch_sampled_tmp_.data(), 1U};
    if (auto st = engine_->step(in, sl.sampling, out); !st.ok()) {
        release_slot_and_emit(seq_slot, StepEventKind::Error, false, st, out_events, max_events,
                              out_count);
        return Status::Ok();
    }

    sl.prefill_cursor = new_end;
    promote_completed_blocks(seq_slot);
    if (state_snapshots_active_ && !sl.state_dirty_think && sl.prefill_cursor > 0U &&
        (sl.prefill_cursor % kKvBlockTokens) == 0U && sl.radix_tail_node > 0 &&
        sl.promoted_blocks == (sl.prefill_cursor / kKvBlockTokens) &&
        radix_.node_state_snapshot(sl.radix_tail_node) == kInvalidStateSnapshotId) {
        const std::uint32_t prompt_aligned = (sl.prompt_len / kKvBlockTokens) * kKvBlockTokens;
        const bool at_turn_boundary = (sl.prefill_cursor == prompt_aligned);
        const SnapshotTriggerDecision dec =
            at_turn_boundary ? sl.trigger_policy.on_turn_boundary(sl.prefill_cursor)
                             : sl.trigger_policy.on_prefill_progress(sl.prefill_cursor);
        if ((dec.should_snapshot || at_turn_boundary) && dec.allow_persistent_snapshot) {
            if (engine_->export_recurrent_state(
                    static_cast<std::int32_t>(seq_slot),
                    state_snap_tmp_.data(), state_snap_tmp_.size()).ok()) {
                auto sr = state_store_.store(
                    state_snap_tmp_.data(), state_snap_tmp_.size(), sl.prefill_cursor);
                if (sr.ok()) {
                    radix_.set_node_state_snapshot(sl.radix_tail_node, sr.value());
                    ++state_snapshot_stores_;
                }
            }
        }
    }
    ++total_steps_;
    ++total_prefill_steps_;
    consecutive_decode_steps_ = 0;

    if (sl.prefill_cursor >= sl.prompt_len) {
        const std::int32_t first_tok = batch_sampled_tmp_[0];
        if (sl.max_new_tokens == 0U) {
            release_slot_and_emit(seq_slot, StepEventKind::Finished, false, Status::Ok(),
                                  out_events, max_events, out_count);
            return Status::Ok();
        }
        if (is_stop_token(sl, first_tok)) {
            sl.last_stop_token = first_tok;
            release_slot_and_emit(seq_slot, StepEventKind::Finished, true, Status::Ok(),
                                  out_events, max_events, out_count);
            return Status::Ok();
        }
        ++sl.generated_count;
        record_generated_token(seq_slot, first_tok);
        sl.pending_token = first_tok;
        if (out_events && out_count < max_events) {
            StepEvent ev;
            ev.kind = StepEventKind::Token;
            ev.request_id = sl.request_id;
            ev.token_id = first_tok;
            ev.prompt_tokens_total = sl.prompt_len;
            ev.prefix_cached_tokens = sl.prefix_cached_tokens;
            ev.generated_tokens = sl.generated_count;
            out_events[out_count++] = ev;
        }
        if (sl.generated_count >= sl.max_new_tokens) {
            release_slot_and_emit(seq_slot, StepEventKind::Finished, false, Status::Ok(),
                                  out_events, max_events, out_count);
            return Status::Ok();
        }
        sl.phase = SlotPhase::RunningDecode;
    }
    return Status::Ok();
}

// Draft KV is never borrowed from the target Radix tree. Replay every missing token,
// including cached target prefixes and tokens generated while speculation was bypassed.
Status ContinuousScheduler::sync_draft(std::uint32_t seq_slot) {
    const auto& sl = slots_[seq_slot];
    const std::uint32_t desired = static_cast<std::uint32_t>(sl.all_tokens.size());
    std::uint32_t cursor = draft_engine_->seq_len(seq_slot);
    // Full acceptance eagerly consumes the new pending token in Draft and retains logits.
    if (cursor == desired + 1U) return Status::Ok();
    if (cursor > desired) return Status::InternalError("Draft KV exceeds committed history");
    while (cursor < desired) {
        const auto count = std::min(cfg_.prefill_chunk_size, desired - cursor);
        for (std::uint32_t j = 0; j < count; ++j) {
            batch_tokens_tmp_[j] = sl.all_tokens[cursor + j];
            batch_pos_tmp_[j] = static_cast<std::int32_t>(cursor + j);
            batch_seq_slots_tmp_[j] = static_cast<std::int32_t>(seq_slot);
        }
        const std::int32_t last = static_cast<std::int32_t>(count - 1);
        const std::int32_t slot = static_cast<std::int32_t>(seq_slot);
        const std::int32_t* history = sl.all_tokens.data();
        const auto length = cursor + count;
        StepBatchInput in{batch_tokens_tmp_.data(), batch_pos_tmp_.data(),
            batch_seq_slots_tmp_.data(), count, &last, &slot, 1, &history, &length};
        std::int32_t ignored = 0;
        StepBatchOutput out{&ignored, 1};
        if (auto st = draft_engine_->step(in, sl.sampling, out); !st.ok()) return st;
        cursor += count;
    }
    return Status::Ok();
}

Status ContinuousScheduler::run_speculative_batch(StepEvent* events, std::uint32_t capacity,
                                                  std::uint32_t& count) {
    for (auto seq_slot : active_decode_slots_tmp_) {
        auto& sl = slots_[seq_slot];
        // Every returned token and its possible finish event must fit the caller's buffer.
        if (!events || capacity - count < 2U) break;
        if (auto st = sync_draft(seq_slot); !st.ok()) {
            release_slot_and_emit(seq_slot, StepEventKind::Error, false, st, events, capacity, count);
            continue;
        }
        const auto remaining = std::min(sl.max_new_tokens - sl.generated_count,
            cfg_.max_seq_len - static_cast<std::uint32_t>(sl.all_tokens.size()) - 1U);
        const auto limit = std::min(remaining, capacity - count - 1U);
        if (limit == 0) {
            release_slot_and_emit(seq_slot, StepEventKind::Finished, false, Status::Ok(), events, capacity, count);
            continue;
        }
        // Reserve target blocks before any tentative writes; only verified blocks are promoted.
        (void)ensure_kv_headroom(2U);
        sl.all_tokens.push_back(sl.pending_token);
        if (!sl.radix_tokens.empty()) sl.radix_tokens.push_back(sl.pending_token);
        SpeculativeRoundInput input;
        input.pending_token = sl.pending_token;
        input.seq_slot = seq_slot;
        input.history = sl.all_tokens.data();
        input.history_len = static_cast<std::uint32_t>(sl.all_tokens.size());
        input.max_output_tokens = limit;
        SpeculativeRoundOutput output;
        const auto st = speculative_controller_.round(input, sl.sampling, output);
        if (!st.ok()) {
            release_slot_and_emit(seq_slot, StepEventKind::Error, false, st, events, capacity, count);
            continue;
        }
        ++spec_verify_steps_;
        spec_proposed_ += output.proposed;
        spec_accepted_ += output.accepted;
        for (std::uint32_t j = 0; j < output.num_tokens; ++j) {
            const auto tok = output.token_ids[j];
            if (is_stop_token(sl, tok)) {
                sl.last_stop_token = tok;
                release_slot_and_emit(seq_slot, StepEventKind::Finished, true, Status::Ok(), events, capacity, count);
                break;
            }
            ++sl.generated_count;
            record_generated_token(seq_slot, tok);
            sl.pending_token = tok;
            StepEvent ev;
            ev.kind = StepEventKind::Token;
            ev.request_id = sl.request_id;
            ev.token_id = tok;
            ev.prompt_tokens_total = sl.prompt_len;
            ev.prefix_cached_tokens = sl.prefix_cached_tokens;
            ev.generated_tokens = sl.generated_count;
            events[count++] = ev;
            if (sl.generated_count >= sl.max_new_tokens || sl.all_tokens.size() + 1U >= cfg_.max_seq_len) {
                release_slot_and_emit(seq_slot, StepEventKind::Finished, false, Status::Ok(), events, capacity, count);
                break;
            }
            if (j + 1U < output.num_tokens) {
                sl.all_tokens.push_back(tok);
                if (!sl.radix_tokens.empty()) sl.radix_tokens.push_back(tok);
            }
        }
        // The final output token remains pending, so all_tokens matches the committed KV.
        if (sl.phase != SlotPhase::Idle) promote_completed_blocks(seq_slot);
    }
    ++total_steps_;
    ++total_decode_steps_;
    ++consecutive_decode_steps_;
    for (auto& other : slots_) {
        if (other.phase == SlotPhase::PrefillChunk && !other.is_shadow) {
            ++other.prefill_age_ticks;
        }
    }
    return Status::Ok();
}

bool ContinuousScheduler::try_ngram_speculative_slot(std::uint32_t seq_slot,
                                                     StepEvent* events,
                                                     std::uint32_t capacity,
                                                     std::uint32_t& count) {
    if (!cfg_.enable_ngram_spec || !events) return false;
    auto& sl = slots_[seq_slot];
    if (sl.sampling.temperature > 0.0f) {
        // Strict sampling equivalence: only greedy decoding uses prompt-lookup drafts.
        ++spec_bypassed_steps_;
        return false;
    }
    const std::uint32_t L = static_cast<std::uint32_t>(sl.all_tokens.size());
    if (capacity - count < 3U || sl.generated_count + 1U >= sl.max_new_tokens ||
        L + 2U >= cfg_.max_seq_len) {
        ++spec_bypassed_steps_;
        return false;
    }
    const std::uint32_t remaining = std::min(sl.max_new_tokens - sl.generated_count,
                                             cfg_.max_seq_len - L - 1U);
    if (remaining <= 1U) {
        ++spec_bypassed_steps_;
        return false;
    }
    const std::uint32_t clen = L + 1U;
    auto ctx_at = [&](std::uint32_t i) -> std::int32_t {
        return i < L ? sl.all_tokens[i] : sl.pending_token;
    };
    std::uint32_t max_budget = std::min<std::uint32_t>(
        {cfg_.ngram_max_draft, 6U, remaining - 1U, capacity - count - 2U});
    if (max_budget < 1U) {
        ++spec_bypassed_steps_;
        return false;
    }
    std::int32_t draft[6] = {0, 0, 0, 0, 0, 0};
    std::uint32_t k = 0;
    // Tool-schema deterministic jump-forward: match a recently emitted tool-call JSON
    // prefix and propose its syntactically fixed continuation for lossless verification.
    for (const auto& rule : sl.deterministic_drafts) {
        const std::uint32_t tn = static_cast<std::uint32_t>(rule.trigger.size());
        if (tn == 0U || clen < tn || rule.draft.empty()) continue;
        bool match = true;
        for (std::uint32_t j = 0; j < tn; ++j) {
            if (ctx_at(clen - tn + j) != rule.trigger[j]) {
                match = false;
                break;
            }
        }
        if (!match) continue;
        const std::uint32_t take =
            std::min<std::uint32_t>(max_budget, static_cast<std::uint32_t>(rule.draft.size()));
        for (std::uint32_t t = 0; t < take; ++t) draft[t] = rule.draft[t];
        k = take;
        break;
    }
    if (k == 0U) {
        if (sl.ngram_budget == 0U) {
            if (sl.ngram_cooldown > 0U) {
                --sl.ngram_cooldown;
                ++spec_bypassed_steps_;
                return false;
            }
            sl.ngram_budget = std::min<std::uint32_t>(2U, cfg_.ngram_max_draft);
        }
        const std::uint32_t budget = std::min<std::uint32_t>({sl.ngram_budget, max_budget});
        if (budget < 1U) {
            ++spec_bypassed_steps_;
            return false;
        }
        const std::uint32_t window = cfg_.ngram_window == 0U ? clen : cfg_.ngram_window;
        const std::uint32_t min_start = clen > window ? clen - window : 0U;
        const std::uint32_t min_ng =
            std::max<std::uint32_t>(2U, std::min<std::uint32_t>(cfg_.ngram_min_match, 4U));
        const std::uint32_t max_ng = 4U;
        for (std::uint32_t n = max_ng; n >= min_ng && k == 0U; --n) {
        if (clen <= n || min_start > clen - 1U - n) continue;
        const std::uint32_t upper = clen - 1U - n;
        for (std::int64_t p = static_cast<std::int64_t>(upper);
             p >= static_cast<std::int64_t>(min_start); --p) {
            bool match = true;
            for (std::uint32_t j = 0; j < n; ++j) {
                if (ctx_at(static_cast<std::uint32_t>(p) + j) != ctx_at(clen - n + j)) {
                    match = false;
                    break;
                }
            }
            if (!match) continue;
            const std::uint32_t start = static_cast<std::uint32_t>(p) + n;
            const std::uint32_t avail = clen - start;
            const std::uint32_t take = std::min(budget, avail);
            for (std::uint32_t t = 0; t < take; ++t) draft[t] = ctx_at(start + t);
            k = take;
            break;
        }
        }
    }
    if (k == 0U) {
        ++spec_bypassed_steps_;
        return false;
    }
    (void)ensure_kv_headroom(2U);
    sl.all_tokens.push_back(sl.pending_token);
    if (!sl.radix_tokens.empty()) sl.radix_tokens.push_back(sl.pending_token);
    std::int32_t toks[7] = {0};
    std::int32_t pos[7] = {0};
    std::int32_t seq_slots[7] = {0};
    toks[0] = sl.pending_token;
    pos[0] = static_cast<std::int32_t>(L);
    seq_slots[0] = static_cast<std::int32_t>(seq_slot);
    for (std::uint32_t i = 0; i < k; ++i) {
        toks[i + 1U] = draft[i];
        pos[i + 1U] = static_cast<std::int32_t>(L + 1U + i);
        seq_slots[i + 1U] = static_cast<std::int32_t>(seq_slot);
    }
    const std::int32_t last = static_cast<std::int32_t>(k);
    const std::int32_t active_slot = static_cast<std::int32_t>(seq_slot);
    const std::int32_t* hist_ptr = sl.all_tokens.data();
    const std::uint32_t hist_len = static_cast<std::uint32_t>(sl.all_tokens.size());
    StepBatchInput in;
    in.token_ids = toks;
    in.positions = pos;
    in.token_seq_slots = seq_slots;
    in.num_tokens = k + 1U;
    in.last_token_indices = &last;
    in.active_seq_slots = &active_slot;
    in.num_seqs = 1U;
    in.history_ptrs = &hist_ptr;
    in.history_lens = &hist_len;
    std::uint64_t rng = sl.sampling.seed != 0 ? sl.sampling.seed : 42ULL;
    std::uint32_t accepted = 0;
    std::int32_t correction = -1;
    const Status st = engine_->verify_tokens(in, nullptr, draft, k, sl.all_tokens.data(),
                                             hist_len, sl.sampling, rng, accepted,
                                             correction);
    if (!st.ok()) {
        if (st.code() == StatusCode::NotSupported) {
            (void)engine_->rollback_sequence(seq_slot, L);
            sl.all_tokens.pop_back();
            if (!sl.radix_tokens.empty()) sl.radix_tokens.pop_back();
            ++spec_bypassed_steps_;
            return false;
        }
        release_slot_and_emit(seq_slot, StepEventKind::Error, false, st, events, capacity,
                              count);
        return true;
    }
    if (accepted > k || correction < 0) {
        release_slot_and_emit(seq_slot, StepEventKind::Error, false,
                              Status::InternalError("Invalid n-gram speculative response"),
                              events, capacity, count);
        return true;
    }
    ++spec_verify_steps_;
    ++ngram_rounds_;
    spec_proposed_ += k;
    spec_accepted_ += accepted;
    ngram_drafted_tokens_ += k;
    ngram_accepted_tokens_ += accepted;
    if (accepted == 0U) {
        if (sl.ngram_budget > 0U) --sl.ngram_budget;
        if (sl.ngram_budget == 0U) sl.ngram_cooldown = cfg_.ngram_probe_cooldown;
    } else {
        if (accepted >= k &&
            sl.ngram_budget < std::min<std::uint32_t>(6U, cfg_.ngram_max_draft)) {
            ++sl.ngram_budget;
        }
        sl.ngram_cooldown = 0U;
    }
    const std::uint32_t retained = L + accepted + 1U;
    if (auto rb = engine_->rollback_sequence(seq_slot, retained); !rb.ok()) {
        release_slot_and_emit(seq_slot, StepEventKind::Error, false, rb, events, capacity,
                              count);
        return true;
    }
    const std::uint32_t num_out = accepted + 1U;
    for (std::uint32_t j = 0; j < num_out; ++j) {
        const std::int32_t tok = (j < accepted) ? draft[j] : correction;
        if (is_stop_token(sl, tok)) {
            sl.last_stop_token = tok;
            release_slot_and_emit(seq_slot, StepEventKind::Finished, true, Status::Ok(),
                                  events, capacity, count);
            break;
        }
        ++sl.generated_count;
        record_generated_token(seq_slot, tok);
        sl.pending_token = tok;
        StepEvent ev;
        ev.kind = StepEventKind::Token;
        ev.request_id = sl.request_id;
        ev.token_id = tok;
        ev.prompt_tokens_total = sl.prompt_len;
        ev.prefix_cached_tokens = sl.prefix_cached_tokens;
        ev.generated_tokens = sl.generated_count;
        events[count++] = ev;
        if (sl.generated_count >= sl.max_new_tokens ||
            sl.all_tokens.size() + 1U >= cfg_.max_seq_len) {
            release_slot_and_emit(seq_slot, StepEventKind::Finished, false, Status::Ok(),
                                  events, capacity, count);
            break;
        }
        if (j + 1U < num_out) {
            sl.all_tokens.push_back(tok);
            if (!sl.radix_tokens.empty()) sl.radix_tokens.push_back(tok);
        }
    }
    if (sl.phase != SlotPhase::Idle) promote_completed_blocks(seq_slot);
    ++total_steps_;
    ++total_decode_steps_;
    ++consecutive_decode_steps_;
    for (auto& other : slots_) {
        if (other.phase == SlotPhase::PrefillChunk && !other.is_shadow) {
            ++other.prefill_age_ticks;
        }
    }
    return true;
}

Status ContinuousScheduler::run_decode_batch(StepEvent* out_events,
                                             std::uint32_t max_events,
                                             std::uint32_t& out_count) {
    const std::uint32_t real_n = static_cast<std::uint32_t>(active_decode_slots_tmp_.size());
    bool any_mrope = false;
    for (std::uint32_t i = 0; i < real_n; ++i) {
        const auto& sl = slots_[active_decode_slots_tmp_[i]];
        if (!sl.mrope_t.empty()) any_mrope = true;
    }
    if (draft_engine_ && real_n <= 2U && !any_mrope)
        return run_speculative_batch(out_events, max_events, out_count);
    if (draft_engine_) ++spec_bypassed_steps_; // B=3 and above use ordinary batching.
    // Prompt-Lookup n-gram self-speculation: greedy, zero-VRAM, B=1 only.
    if (cfg_.enable_ngram_spec && draft_engine_ == nullptr && real_n == 1U &&
        !any_mrope) {
        if (try_ngram_speculative_slot(active_decode_slots_tmp_[0], out_events,
                                       max_events, out_count)) {
            return Status::Ok();
        }
    } else if (cfg_.enable_ngram_spec && draft_engine_ == nullptr && real_n > 1U) {
        ++spec_bypassed_steps_;
    }
    std::uint32_t new_blk_needed = 0;
    for (std::uint32_t i = 0; i < real_n; ++i) {
        const std::uint32_t s = active_decode_slots_tmp_[i];
        const std::uint32_t pos = static_cast<std::uint32_t>(slots_[s].all_tokens.size());
        if ((pos % kKvBlockTokens) == 0U) {
            ++new_blk_needed;
        }
    }
    if (new_blk_needed > 0U) {
        (void)ensure_kv_headroom(new_blk_needed);
    }

    for (std::uint32_t i = 0; i < real_n; ++i) {
        const std::uint32_t s = active_decode_slots_tmp_[i];
        auto& sl = slots_[s];
        const std::int32_t tok = sl.pending_token;
        const std::int32_t pos = static_cast<std::int32_t>(sl.all_tokens.size());
        sl.all_tokens.push_back(tok);
        if (!sl.radix_tokens.empty()) sl.radix_tokens.push_back(tok);

        batch_tokens_tmp_[i] = tok;
        batch_pos_tmp_[i] = pos;
        if (any_mrope) {
            const std::int32_t mpos = sl.mrope_t.empty() ? pos : (pos + sl.mrope_delta);
            batch_pos_t_tmp_[i] = mpos;
            batch_pos_h_tmp_[i] = mpos;
            batch_pos_w_tmp_[i] = mpos;
        }
        batch_seq_slots_tmp_[i] = static_cast<std::int32_t>(s);
        batch_last_idx_tmp_[i] = static_cast<std::int32_t>(i);
        batch_active_slots_tmp_[i] = static_cast<std::int32_t>(s);
        batch_hist_ptrs_tmp_[i] = sl.all_tokens.data();
        batch_hist_lens_tmp_[i] = static_cast<std::uint32_t>(sl.all_tokens.size());
    }

    // Pad pure Decode batch up to {1, 2, 4, 8} CUDA Graph bucket if an idle/pad slot exists.
    std::uint32_t batch_tokens = real_n;
    std::int32_t pad_slot = -1;
    if (cfg_.align_decode_buckets && real_n <= 8U) {
        const std::uint32_t target_b = round_up_cuda_decode_bucket(real_n);
        if (target_b > real_n) {
            for (std::uint32_t s = 0; s < cfg_.max_active_seqs; ++s) {
                if (slots_[s].phase == SlotPhase::Idle) {
                    pad_slot = static_cast<std::int32_t>(s);
                    break;
                }
            }
            if (pad_slot < 0 && dedicated_pad_slot_ >= 0) {
                pad_slot = dedicated_pad_slot_;
            }
            if (pad_slot >= 0) {
                batch_tokens = target_b;
                for (std::uint32_t i = real_n; i < batch_tokens; ++i) {
                    batch_tokens_tmp_[i] = 0;
                    batch_pos_tmp_[i] = 0;
                    batch_pos_t_tmp_[i] = 0;
                    batch_pos_h_tmp_[i] = 0;
                    batch_pos_w_tmp_[i] = 0;
                    batch_seq_slots_tmp_[i] = pad_slot;
                }
                ++total_bucket_padded_steps_;
            }
        }
    }

    StepBatchInput in;
    in.token_ids = batch_tokens_tmp_.data();
    in.positions = batch_pos_tmp_.data();
    in.token_seq_slots = batch_seq_slots_tmp_.data();
    in.num_tokens = batch_tokens;
    in.last_token_indices = batch_last_idx_tmp_.data();
    in.active_seq_slots = batch_active_slots_tmp_.data();
    in.num_seqs = real_n;
    in.history_ptrs = batch_hist_ptrs_tmp_.data();
    in.history_lens = batch_hist_lens_tmp_.data();
    if (any_mrope) {
        in.positions_t = batch_pos_t_tmp_.data();
        in.positions_h = batch_pos_h_tmp_.data();
        in.positions_w = batch_pos_w_tmp_.data();
    }

    StepBatchOutput out{batch_sampled_tmp_.data(), real_n};
    const SamplingParams& step_sp = slots_[active_decode_slots_tmp_[0]].sampling;
    Status st = engine_->step(in, step_sp, out);
    if (pad_slot >= 0) {
        engine_->release_sequence(static_cast<std::uint32_t>(pad_slot));
    }
    if (!st.ok()) {
        for (std::uint32_t i = 0; i < real_n; ++i) {
            release_slot_and_emit(active_decode_slots_tmp_[i], StepEventKind::Error, false, st,
                                  out_events, max_events, out_count);
        }
        return Status::Ok();
    }

    ++total_steps_;
    ++total_decode_steps_;
    ++consecutive_decode_steps_;

    for (std::uint32_t i = 0; i < real_n; ++i) {
        const std::uint32_t s = active_decode_slots_tmp_[i];
        auto& sl = slots_[s];
        promote_completed_blocks(s);

        bool forced_tok = false;
        std::int32_t tok = batch_sampled_tmp_[i];
        if (sl.forced_token_head < sl.forced_token_queue.size()) {
            tok = sl.forced_token_queue[sl.forced_token_head++];
            forced_tok = true;
        }
        if (sl.aborted) {
            release_slot_and_emit(s, StepEventKind::Aborted, false, Status::Ok(), out_events,
                                  max_events, out_count);
            continue;
        }
        if (!forced_tok && is_stop_token(sl, tok)) {
            sl.last_stop_token = tok;
            release_slot_and_emit(s, StepEventKind::Finished, true, Status::Ok(), out_events,
                                  max_events, out_count);
            continue;
        }
        if (sl.all_tokens.size() + 1ULL >= cfg_.max_seq_len) {
            ++sl.generated_count;
            record_generated_token(s, tok);
            if (out_events && out_count < max_events) {
                StepEvent ev;
                ev.kind = StepEventKind::Token;
                ev.request_id = sl.request_id;
                ev.token_id = tok;
                ev.prompt_tokens_total = sl.prompt_len;
                ev.prefix_cached_tokens = sl.prefix_cached_tokens;
                ev.generated_tokens = sl.generated_count;
                out_events[out_count++] = ev;
            }
            release_slot_and_emit(s, StepEventKind::Finished, false, Status::Ok(), out_events,
                                  max_events, out_count);
            continue;
        }

        ++sl.generated_count;
        record_generated_token(s, tok);
        sl.pending_token = tok;
        if (out_events && out_count < max_events) {
            StepEvent ev;
            ev.kind = StepEventKind::Token;
            ev.request_id = sl.request_id;
            ev.token_id = tok;
            ev.prompt_tokens_total = sl.prompt_len;
            ev.prefix_cached_tokens = sl.prefix_cached_tokens;
            ev.generated_tokens = sl.generated_count;
            out_events[out_count++] = ev;
        }
        if (sl.generated_count >= sl.max_new_tokens) {
            release_slot_and_emit(s, StepEventKind::Finished, false, Status::Ok(), out_events,
                                  max_events, out_count);
        }
    }
    for (auto& other : slots_) {
        if (other.phase == SlotPhase::PrefillChunk && !other.is_shadow) {
            ++other.prefill_age_ticks;
        }
    }
    return Status::Ok();
}

Status ContinuousScheduler::step_once(StepEvent* out_events,
                                      std::uint32_t max_events,
                                      std::uint32_t& out_count) {
    out_count = 0;
    if (!initialized_) {
        return Status::InvalidArgument("ContinuousScheduler not initialized");
    }

    // 1. Flush any in-flight abort flags first to reclaim KV blocks immediately.
    for (std::uint32_t s = 0; s < cfg_.max_active_seqs; ++s) {
        if (slots_[s].phase != SlotPhase::Idle && slots_[s].aborted) {
            release_slot_and_emit(s, StepEventKind::Aborted, false, Status::Ok(), out_events,
                                  max_events, out_count);
        }
    }

    // 2. Low-priority Shadow Prefill yields immediately to any real traffic.
    bool real_activity = wait_count_ > 0U;
    if (!real_activity) {
        for (const auto& sl : slots_) {
            if (sl.phase != SlotPhase::Idle && !sl.is_shadow) {
                real_activity = true;
                break;
            }
        }
    }
    if (real_activity) {
        cancel_shadow_for_real_traffic();
    }

    // 3. Delay Hit: let same-prefix waiters attach after the in-flight predecessor.
    for (auto& w : waiting_pool_) {
        if (!w.occupied || w.aborted) continue;
        if (cfg_.enable_delay_hit && waiting_should_delay(w)) {
            if (w.delay_wait_steps < cfg_.delay_hit_timeout_steps) {
                ++w.delay_wait_steps;
                if (!w.delayed_once) {
                    w.delayed_once = true;
                    ++delay_hit_waits_;
                }
            }
        } else {
            w.delay_wait_steps = 0;
        }
    }

    // 4. Admit waiting requests into idle slots (matches Radix prefix immediately).
    admit_waiting_requests(out_events, max_events, out_count);

    real_activity = wait_count_ > 0U;
    if (!real_activity) {
        for (const auto& sl : slots_) {
            if (sl.phase != SlotPhase::Idle && !sl.is_shadow) {
                real_activity = true;
                break;
            }
        }
    }
    if (!real_activity) {
        bool has_shadow_slot = false;
        for (const auto& sl : slots_) {
            if (sl.phase != SlotPhase::Idle && sl.is_shadow) {
                has_shadow_slot = true;
                break;
            }
        }
        if (!has_shadow_slot) {
            (void)try_start_shadow_slot();
        }
    }

    // 5. Collect Decode-ready slots and pick the highest-priority Prefill slot.
    active_decode_slots_tmp_.clear();
    for (std::uint32_t s = 0; s < cfg_.max_active_seqs; ++s) {
        if (slots_[s].phase == SlotPhase::RunningDecode && !slots_[s].is_shadow) {
            active_decode_slots_tmp_.push_back(s);
        }
    }
    const std::int32_t prefill_slot = pick_prefill_slot();

    // 6. Decode-first interleaved chunked prefill with bounded ITL slice. Pure decode
    // steps stay bucket-aligned for CUDA Graph; interleaved prefills use a small slice
    // (interleave_prefill_tokens) so a cold 4K-16K prompt never freezes live streams.
    if (!active_decode_slots_tmp_.empty()) {
        if (prefill_slot < 0 ||
            consecutive_decode_steps_ < cfg_.decode_steps_per_prefill_chunk) {
            return run_decode_batch(out_events, max_events, out_count);
        }
        rr_prefill_cursor_ =
            (static_cast<std::uint32_t>(prefill_slot) + 1U) % cfg_.max_active_seqs;
        const std::uint32_t slice = cfg_.interleave_prefill_tokens > 0U
                                        ? cfg_.interleave_prefill_tokens
                                        : cfg_.prefill_chunk_size;
        return run_prefill_chunk(static_cast<std::uint32_t>(prefill_slot),
                                 std::min(slice, cfg_.prefill_chunk_size), out_events,
                                 max_events, out_count);
    }
    if (prefill_slot >= 0) {
        rr_prefill_cursor_ =
            (static_cast<std::uint32_t>(prefill_slot) + 1U) % cfg_.max_active_seqs;
        return run_prefill_chunk(static_cast<std::uint32_t>(prefill_slot),
                                 cfg_.prefill_chunk_size, out_events, max_events, out_count);
    }
    return Status::Ok();
}

} // namespace udf::core
