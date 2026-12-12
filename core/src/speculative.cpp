#include "udf/core/speculative.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>

namespace udf::core {
Status MvpDraftProposer::initialize(MvpEngine* engine) {
    if (!engine || engine->scratchpad_plan().max_tokens < 2)
        return Status::InvalidArgument("Draft engine requires two token capacity");
    engine_ = engine;
    cached_ = {};
    return Status::Ok();
}
Status MvpDraftProposer::propose(std::int32_t pending, std::uint32_t position,
    std::uint32_t slot, const std::int32_t* history, std::uint32_t history_len,
    const SamplingParams& sampling, std::uint32_t snapshot_slot,
    DeviceSlice& distribution, float& probability, std::int32_t& token, std::uint64_t& rng) {
    if (!engine_) return Status::InvalidArgument("Draft proposer not initialized");
    if (!cached_.logits || cached_epoch_ != engine_->forward_epoch() ||
        cached_token_ != pending || cached_slot_ != slot || cached_length_ != position + 1 ||
        engine_->seq_len(slot) != position + 1) {
        if (engine_->seq_len(slot) != position && engine_->seq_len(slot) != position + 1)
            return Status::InvalidArgument("Draft KV does not match proposal position");
        if (auto st = catch_up(&pending, 1, position, slot, sampling); !st.ok()) return st;
    }
    return engine_->snapshot_distribution(cached_, cached_.logits_rows - 1, history,
        history_len, sampling, snapshot_slot, distribution, probability, token, rng);
}
Status MvpDraftProposer::rollback(std::uint32_t slot, std::uint32_t length) {
    cached_ = {};
    if (!engine_) return Status::InvalidArgument("Draft proposer not initialized");
    return engine_->rollback_sequence(slot, length);
}
Status MvpDraftProposer::catch_up(const std::int32_t* tokens, std::uint32_t count,
    std::uint32_t position, std::uint32_t slot, const SamplingParams& sampling) {
    if (!engine_ || !tokens || count == 0 || count > 2)
        return Status::InvalidArgument("Invalid draft catchup");
    const std::int32_t positions[2] = {static_cast<std::int32_t>(position),
                                      static_cast<std::int32_t>(position + 1)};
    const std::int32_t slots[2] = {static_cast<std::int32_t>(slot), static_cast<std::int32_t>(slot)};
    const auto last = static_cast<std::int32_t>(count - 1);
    StepBatchInput in;
    in.token_ids = tokens; in.positions = positions; in.token_seq_slots = slots;
    in.num_tokens = count; in.last_token_indices = &last; in.active_seq_slots = slots;
    in.num_seqs = 1; in.return_all_logits = true;
    cached_ = {};
    if (auto st = engine_->step(in, sampling, cached_); !st.ok()) return st;
    cached_slot_ = slot; cached_length_ = position + count;
    cached_token_ = tokens[count - 1]; cached_epoch_ = engine_->forward_epoch();
    return Status::Ok();
}
Status SpeculativeController::initialize(MvpEngine* target, IDraftProposer* draft,
    const SpeculativeConfig& config) {
    if (!target || !draft || config.max_draft_tokens < 1 || config.max_draft_tokens > 6 ||
        !std::isfinite(config.confidence_threshold) || config.confidence_threshold < 0 ||
        config.confidence_threshold > 1 || !std::isfinite(config.initial_acceptance_ema) ||
        config.initial_acceptance_ema < 0 || config.initial_acceptance_ema > 6 ||
        target->scratchpad_plan().max_tokens < config.max_draft_tokens + 1)
        return Status::InvalidArgument("Invalid speculative controller configuration");
    target_ = target; draft_ = draft; config_ = config;
    acceptance_ema_ = config.initial_acceptance_ema;
    current_budget_ = config.max_draft_tokens;
    rng_states_.assign(target->scratchpad_plan().max_seqs, 42);
    rng_seeded_.assign(target->scratchpad_plan().max_seqs, 0);
    history_.resize(static_cast<std::size_t>(target->kv_plan().max_blocks_per_seq) *
                    target->kv_plan().block_size + 8);
    return Status::Ok();
}
std::uint32_t SpeculativeController::draft_budget() const noexcept {
    return current_budget_;
}
Status SpeculativeController::round(const SpeculativeRoundInput& input,
    const SamplingParams& sampling, SpeculativeRoundOutput& output) {
    output = {};
    if (!target_ || !draft_ || !input.history || input.history_len == 0 ||
        input.history_len + 6ULL > history_.size() || input.max_output_tokens == 0 ||
        input.seq_slot >= rng_states_.size() ||
        input.history[input.history_len - 1] != input.pending_token ||
        target_->seq_len(input.seq_slot) != input.history_len - 1)
        return Status::InvalidArgument("Invalid speculative round history or KV state");
    auto& rng = rng_states_[input.seq_slot];
    if (!rng_seeded_[input.seq_slot]) { rng = sampling.seed; rng_seeded_[input.seq_slot] = 1; }
    const auto base = input.history_len - 1;
    const auto rng_before = rng;
    const auto recover = [&](Status error) {
        (void)target_->rollback_sequence(input.seq_slot, base);
        (void)draft_->rollback(input.seq_slot, base);
        rng = rng_before;
        return error;
    };
    const auto budget = std::min(draft_budget(), input.max_output_tokens - 1);
    std::memcpy(history_.data(), input.history, input.history_len * sizeof(std::int32_t));
    tokens_[0] = input.pending_token;
    auto now = [] { return std::chrono::steady_clock::now(); };
    const auto t_round0 = now();
    std::uint32_t proposed = 0;
    float confidence = 1;
    for (; proposed < budget;) {
        float probability = 0;
        auto st = draft_->propose(tokens_[proposed], base + proposed, input.seq_slot,
            history_.data(), input.history_len + proposed, sampling, proposed,
            distributions_[proposed], probability, tokens_[proposed + 1], rng);
        if (!st.ok()) return recover(st);
        if (!std::isfinite(probability) || probability < 0 || probability > 1) {
            return recover(Status::InvalidArgument("Invalid draft probability"));
        }
        history_[input.history_len + proposed] = tokens_[proposed + 1];
        confidence *= probability;
        ++proposed;
        if (confidence < config_.confidence_threshold) break;
    }
    const auto t_draft1 = now();
    for (std::uint32_t i = 0; i <= proposed; ++i) {
        positions_[i] = static_cast<std::int32_t>(base + i);
        slots_[i] = static_cast<std::int32_t>(input.seq_slot);
    }
    const auto last = static_cast<std::int32_t>(proposed);
    StepBatchInput in;
    in.token_ids = tokens_.data(); in.positions = positions_.data();
    in.token_seq_slots = slots_.data(); in.num_tokens = proposed + 1;
    in.last_token_indices = &last; in.active_seq_slots = slots_.data(); in.num_seqs = 1;
    std::uint32_t accepted = 0;
    std::int32_t correction = 0;
    auto st = target_->verify_tokens(in, distributions_.data(), tokens_.data() + 1,
        proposed, input.history, input.history_len, sampling, rng, accepted, correction);
    if (!st.ok() || accepted > proposed) {
        return recover(st.ok() ? Status::InternalError("Invalid verifier accepted count") : st);
    }
    const auto t_verify1 = now();
    const auto retained = base + accepted + 1;
    if (auto rollback = target_->rollback_sequence(input.seq_slot, retained); !rollback.ok())
        return recover(rollback);
    const auto t_rollback1 = now();
    if (proposed && accepted == proposed) {
        const std::int32_t catchup[2] = {tokens_[proposed], correction};
        if (auto catchup_status = draft_->catch_up(catchup, 2, base + proposed,
                                                 input.seq_slot, sampling);
            !catchup_status.ok()) return recover(catchup_status);
    } else {
        // With a zero draft budget, draft may still have consumed the pending token
        // during the preceding full-acceptance catchup, or may lag target by one.
        if (proposed) {
            if (auto rollback = draft_->rollback(input.seq_slot, retained); !rollback.ok())
                return recover(rollback);
        } else {
            if (auto catchup_status = draft_->catch_up(&input.pending_token, 1, base,
                input.seq_slot, sampling); !catchup_status.ok()) return recover(catchup_status);
        }
    }
    const auto t_catchup1 = now();
    output.timing.draft_ms = std::chrono::duration<double, std::milli>(t_draft1 - t_round0).count();
    output.timing.verify_ms = std::chrono::duration<double, std::milli>(t_verify1 - t_draft1).count();
    output.timing.rollback_ms = std::chrono::duration<double, std::milli>(t_rollback1 - t_verify1).count();
    output.timing.catchup_ms = std::chrono::duration<double, std::milli>(t_catchup1 - t_rollback1).count();
    output.timing.draft_steps = proposed;
    output.timing.catchup_calls = (proposed && accepted == proposed) ? 1U : 0U;
    for (std::uint32_t i = 0; i < accepted; ++i) output.token_ids[i] = tokens_[i + 1];
    output.token_ids[accepted] = correction;
    output.num_tokens = accepted + 1; output.proposed = proposed;
    output.accepted = accepted; output.fully_accepted = accepted == proposed;
    if (proposed) acceptance_ema_ = 0.85f * acceptance_ema_ +
        0.15f * static_cast<float>(accepted);
    if (proposed && acceptance_ema_ > 3.2f)
        current_budget_ = std::min(config_.max_draft_tokens, current_budget_ + 1);
    else if (proposed && acceptance_ema_ < 1.2f)
        current_budget_ = std::max(1U, current_budget_ - 1);
    return Status::Ok();
}
} // namespace udf::core
