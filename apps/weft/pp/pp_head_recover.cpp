#include "pp/pp_head_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "udf/backends/execution_context.hpp"

namespace weft::pp {

udf::core::Status PpPipeline::run() {
    udf::core::Status status = udf::core::Status::Ok();
    while (active > 0U) {
        if (!aborting && sink.cancelled && sink.cancelled()) aborting = true;
        if (aborting && (using_local || ledger->slots_in_flight() == 0U)) break;
        if (using_local) {
            if (!local_round()) {
                status = udf::core::Status::InternalError(err);
                break;
            }
            continue;
        }
        const auto sig = remote_round();
        if (sig == udf::core::PpSignal::Ok) continue;
        if (sig == udf::core::PpSignal::Other) {
            status = udf::core::Status::InternalError(err);
            break;
        }

        // Recoverable transport fault: bump the epoch exactly once and return every
        // credit, so no frame from either epoch can slip in mid-recovery.
        const auto kind = udf::core::classify_signal(sig);
        fault_name = udf::core::pp_fault_kind_name(kind);
        fault_at = ms_since_now(t_run0);
        ++recovery_count;
        if (s.transport_) s.transport_->close();
        s.transport_.reset();
        s.ready_ = false;
        epoch = s.recovery_.trip(kind);
        ledger->reset();
        for (auto& q : reqs) {
            q.in_flight = false;
            q.ledger_mb = 0;
        }
        std::cerr << "[pp] fault=" << fault_name << " epoch=" << epoch
                  << " committed=" << generated_total << "\n";

        CapacityEstimate est;
        const bool measured = estimate_full_model(s.opts_, est);
        udf::core::PpRecoveryBudget budget;
        budget.required_full_model_bytes = measured ? est.total : 0;
        budget.usable_bytes = s.usable_bytes();
        budget.allow_reconnect = s.opts_.allow_reconnect;
        budget.peer_may_reconnect = s.opts_.allow_reconnect;
        const auto action = udf::core::PpRecoveryState::decide(budget);
        action_name = udf::core::pp_recovery_action_name(action);

        if (aborting) break;  // the caller no longer wants the answer
        if (action == udf::core::PpRecoveryAction::DegradeLocal) {
            bool insufficient = false;
            if (degrade_local(est, insufficient)) continue;
            if (!insufficient) {
                status = udf::core::Status::InternalError("local replay could not be started");
                break;
            }
            // fall through to the structured capacity error
        } else if (action == udf::core::PpRecoveryAction::AwaitReconnect) {
            if (reconnect()) continue;
        }

        // Structured, non-hanging refusal: keep the committed prefix and exit.
        std::uint64_t committed_tokens = 0;
        for (const auto& c : commit) committed_tokens += c.committed_tokens;
        std::cerr << "[pp] insufficient capacity for local degradation: "
                  << (measured ? est.total : 0) << " bytes required, " << s.usable_bytes()
                  << " usable; committed prefix kept (" << committed_tokens << " tokens)\n";
        out.insufficient_capacity = true;
        out.required_bytes = measured ? est.total : 0;
        out.usable_bytes = s.usable_bytes();
        status = udf::core::Status::NotSupported(
            "insufficient_capacity: this node cannot host the whole model");
        break;
    }

    s.using_local_ = using_local;
    s.local_ready_ = local_ready;
    for (std::uint32_t r = 0; r < parallel; ++r) s.next_mb_[r] = reqs[r].microbatch;

    out.wall_ms = ms_since_now(t_run0);
    out.generated = generated_total;
    out.split = s.plan_.split;
    out.prompt_tokens = prompt_len;
    out.degraded = using_local;
    out.cancelled = aborting;
    out.stopped_by_eos = stopped_by_eos;
    out.session_epoch = epoch;
    out.faults = recovery_count;
    out.last_fault = fault_name;
    out.recovery_action = action_name;
    out.recovery_ms = recovery_ms;
    out.recovered_tokens = recovered_tokens;
    out.prefill_bytes = prefill_bytes;
    out.decode_bytes = decode_bytes;
    out.int8_frames = int8_frames;
    out.fp16_frames = fp16_frames;
    publish();
    return status;
}

// Local degraded execution: one synchronous step per active request.
bool PpPipeline::local_round() {
    for (std::uint32_t r = 0; r < parallel; ++r) {
        ReqState& q = reqs[r];
        if (q.done) continue;
        const bool prefill = q.need_prefill;
        const std::uint32_t rows = prefill ? static_cast<std::uint32_t>(q.transcript.size()) : 1U;
        if (rows > capacity) {
            err = "local replay needs " + std::to_string(rows) + " rows > --max-batch-tokens";
            return false;
        }
        udf::core::StepBatchInput in{};
        in.token_ids = prefill ? q.transcript.data() : &q.pending;
        if (prefill) {
            in.positions = q.positions.data();
        } else {
            q.decode_pos = static_cast<std::int32_t>(q.next_pos);
            in.positions = &q.decode_pos;
        }
        in.token_seq_slots = q.slots.data();
        in.num_tokens = rows;
        std::int32_t last_idx = static_cast<std::int32_t>(rows - 1);
        in.last_token_indices = &last_idx;
        const std::int32_t slot = static_cast<std::int32_t>(r);
        in.active_seq_slots = &slot;
        in.num_seqs = 1;

        std::int32_t token = 0;
        udf::core::StepBatchOutput step_out{};
        step_out.sampled_token_ids = &token;
        step_out.num_seqs = 1;
        const auto t_step0 = std::chrono::steady_clock::now();
        s.local_rt_.engine.set_stage_activation_codec(
            udf::core::MvpEngine::StageActivationCodec::Fp16);
        if (auto st = s.local_rt_.engine.step(in, sampling, step_out); !st.ok()) {
            err = "local replay step failed: " + st.message();
            return false;
        }
        const double step = ms_since_now(t_step0);
        q.last_head_ms = step;
        q.last_seal_ms = 0.0;
        q.last_send_ms = 0.0;
        commit[r].rng_state = s.local_rt_.engine.sequence_rng_state(r);
        finish_token(r, token, step, 0.0);
    }
    return true;
}

// Build a whole-model stage on this node, verify the committed prefix by teacher
// forcing, and resume. Returns false when the budget cannot hold it.
bool PpPipeline::degrade_local(const CapacityEstimate& est, bool& insufficient) {
    insufficient = false;
    udf::core::PpRecoveryBudget budget;
    budget.required_full_model_bytes = est.total;
    budget.usable_bytes = s.usable_bytes();
    budget.allow_reconnect = s.opts_.allow_reconnect;
    budget.peer_may_reconnect = s.opts_.allow_reconnect;
    const auto action = udf::core::PpRecoveryState::decide(budget);
    action_name = udf::core::pp_recovery_action_name(action);
    std::cerr << "[pp] recovery decision=" << action_name << " required_bytes=" << est.total
              << " usable_bytes=" << s.usable_bytes() << "\n";
    if (action == udf::core::PpRecoveryAction::FailInsufficientCapacity) {
        insufficient = true;
        return false;
    }
    if (action == udf::core::PpRecoveryAction::AwaitReconnect) return false;

    if (!local_ready) {
        if (!open_model(s.opts_, s.local_mi_, err)) {
            insufficient = true;
            return false;
        }
        if (!load_stage(s.opts_, s.local_mi_, s.local_mi_.total_layers, udf::core::StageRole::Local,
                        s.local_rt_, err)) {
            insufficient = true;
            return false;
        }
        local_ready = true;
    }
    // Replay every active transcript from row 0 and restore the sampler state.
    for (std::uint32_t r = 0; r < parallel; ++r) {
        ReqState& q = reqs[r];
        q.in_flight = false;
        q.ledger_mb = 0;
        if (q.done) continue;
        q.transcript = q.prompt;
        q.transcript.insert(q.transcript.end(), q.committed.begin(), q.committed.end());
        q.need_prefill = true;
        q.pending = -1;
        std::cerr << "[pp] replay request " << r << ": prompt+" << q.generated
                  << " committed = " << q.transcript.size() << " rows\n";
        if (auto st = s.local_rt_.engine.set_sequence_rng_state(r, commit[r].rng_state); !st.ok()) {
            err = "cannot restore the sampler state: " + st.message();
            return false;
        }
    }
    using_local = true;
    return true;
}

// Reconnect to the peer, redo the PSK + contract handshake on a new epoch and replay
// the transcript remotely. Any reuse of unverified old KV is refused.
bool PpPipeline::reconnect() {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(s.opts_.reconnect_wait_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        std::string connect_err;
        auto conn = udf::pal::create_async_connector(s.peer_host_, s.peer_port_, connect_err);
        if (conn.ok()) {
            auto fresh = std::move(conn.value());
            if (fresh->connect(udf::pal::Deadline::after_ms(2000)).ok()) {
                SplitPlan replan;
                udf::core::PpNodeProfile rtail{};
                if (handshake_head(*fresh, s.psk_, s.mi_, s.self_, s.link_,
                                   placement_policy(s.opts_),
                                   static_cast<std::int32_t>(s.plan_.split), replan, rtail, err)) {
                    if (replan.split != s.plan_.split) {
                        std::cerr << "[pp] peer re-planned to split=" << replan.split
                                  << "; refusing to reuse the loaded shard\n";
                        fresh->close();
                        return false;
                    }
                    s.transport_ = std::move(fresh);
                    s.recovery_.reattach(s.recovery_.session_epoch());
                    epoch = s.recovery_.session_epoch();
                    guard.reset();
                    ledger->reset();
                    s.seq_ = 2;
                    for (std::uint32_t r = 0; r < parallel; ++r) {
                        s.next_mb_[r] = 0U;
                        reqs[r].microbatch = 0U;
                        reqs[r].ledger_mb = 0U;
                        reqs[r].in_flight = false;
                        commit[r].session_epoch = epoch;
                        if (reqs[r].done) continue;
                        reqs[r].transcript = reqs[r].prompt;
                        reqs[r].transcript.insert(reqs[r].transcript.end(),
                                                  reqs[r].committed.begin(),
                                                  reqs[r].committed.end());
                        reqs[r].need_prefill = true;
                        reqs[r].pending = -1;
                    }
                    s.ready_ = true;
                    std::cerr << "[pp] reconnected on epoch " << epoch
                              << "; replaying the committed transcript\n";
                    return true;
                }
                fresh->close();
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    return false;
}

// Publishes what /v1/system/cluster reads. Only real measurements: the transport
// numbers come from the frames this request actually exchanged.
void PpPipeline::publish() {
    PpHeadStats st;
    {
        std::lock_guard<std::mutex> lk(s.stats_mu_);
        st = s.stats_;
    }
    st.degraded = using_local;
    st.ready = using_local || (s.transport_ != nullptr && s.ready_);
    st.session_epoch = epoch;
    st.faults += recovery_count;
    if (fault_name != "none") st.last_fault = fault_name;
    st.recovery_ms = recovery_ms;
    st.replayed_tokens = recovered_tokens;
    if (action_name != "none") st.recovery_action = action_name;
    st.wire_codec = int8_frames > 0U ? "int8" : "fp16";
    st.int8_saved_ratio =
        int8_fp16_equiv > 0U
            ? 1.0 - static_cast<double>(int8_wire_bytes) / static_cast<double>(int8_fp16_equiv)
            : 0.0;
    st.hmac_ms = mean(out.seal_ms);
    st.step_ms = mean(out.head_ms) + mean(out.net_ms) + mean(out.tail_ms);
    st.last_payload_bytes = prefill_bytes + decode_bytes;
    std::vector<double> link_ms;
    link_ms.reserve(out.net_ms.size());
    for (std::size_t i = 0; i < out.net_ms.size(); ++i) {
        const double tail = i < out.tail_ms.size() ? out.tail_ms[i] : 0.0;
        link_ms.push_back(std::max(out.net_ms[i] - tail, 0.0));
    }
    st.rtt_p50_ms = percentile(link_ms, 0.50);
    st.rtt_p95_ms = percentile(link_ms, 0.95);
    double link_sum = 0.0;
    for (double v : link_ms) link_sum += v;
    const double megabits = static_cast<double>(prefill_bytes + decode_bytes) * 8.0 / 1.0e6;
    st.link_bandwidth_mbps = link_sum > 1.0 ? megabits / (link_sum / 1000.0) : 0.0;
    ++st.requests_served;
    {
        std::lock_guard<std::mutex> lk(s.stats_mu_);
        s.stats_ = st;
    }
}

}  // namespace weft::pp
