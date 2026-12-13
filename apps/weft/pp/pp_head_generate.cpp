#include "pp/pp_head_session.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

#include "pp/pp_head_pipeline.hpp"
#include "udf/core/activation_codec.hpp"

namespace weft::pp {

void PpHeadSession::finish_remote() {
    if (!transport_) return;
    if (ready_) (void)send_fin(*transport_, psk_, ++seq_);
    transport_->close();
    transport_.reset();
    ready_ = false;
}

udf::core::Status PpHeadSession::generate(const PpGenerationRequest& req, std::uint32_t parallel,
                                          const PpTokenSink& sink, PpGenerationOutcome& out) {
    out = PpGenerationOutcome{};
    if (!tokenizer_) return udf::core::Status::InternalError("head session is not connected");
    if (parallel == 0U) parallel = 1U;
    PpPipeline p(*this, req, parallel, sink, out);
    if (auto st = p.init(); !st.ok()) return st;
    return p.run();
}

PpPipeline::PpPipeline(PpHeadSession& session, const PpGenerationRequest& request,
                       std::uint32_t par, const PpTokenSink& token_sink,
                       PpGenerationOutcome& outcome)
    : s(session), req(request), parallel(par), sink(token_sink), out(outcome) {}

udf::core::Status PpPipeline::init() {
    if (parallel > udf::core::PpMicrobatchLedger::kMaxRequests) {
        return udf::core::Status::InvalidArgument("parallel requests exceed the ledger capacity");
    }
    capacity = std::max(s.opts_.max_batch_tokens, 8U);
    prompt_len = static_cast<std::uint32_t>(req.prompt_tokens.size());
    if (prompt_len == 0U) return udf::core::Status::InvalidArgument("empty prompt");
    if (prompt_len > capacity) {
        return udf::core::Status::InvalidArgument(
            "prompt has " + std::to_string(prompt_len) + " tokens but --max-batch-tokens is " +
            std::to_string(s.opts_.max_batch_tokens));
    }
    max_tokens = req.max_tokens != 0U ? req.max_tokens : s.opts_.max_tokens;
    if (!s.using_local_ && !s.ready_) {
        return udf::core::Status::InternalError("cluster session is not connected");
    }
    sampling = req.sampling;
    sampling.vocab_limit = static_cast<std::uint32_t>(s.tokenizer_->vocab_id_limit());
    hidden = s.mi_.total_cfg.hidden_size;

    const std::size_t max_fp16_bytes =
        static_cast<std::size_t>(capacity) * hidden * sizeof(std::uint16_t);
    const std::size_t max_int8_bytes = static_cast<std::size_t>(capacity) * (hidden + 2U);
    const std::size_t max_wire_bytes = std::max(max_fp16_bytes, max_int8_bytes);
    activation.assign(max_wire_bytes, 0);
    frame_buf.assign(4 + udf::core::kFrameHeaderBytes + max_wire_bytes, 0);

    codec_pref = s.opts_.wire_pref == WirePref::Fp16
                     ? udf::core::WireCodecPref::Fp16
                     : s.opts_.wire_pref == WirePref::Int8 ? udf::core::WireCodecPref::Int8
                                                           : udf::core::WireCodecPref::Auto;

    reqs.assign(parallel, ReqState{});
    for (std::uint32_t r = 0; r < parallel; ++r) {
        ReqState& q = reqs[r];
        q.prompt = req.prompt_tokens;
        q.transcript = req.prompt_tokens;
        q.positions.resize(s.opts_.max_seq_len);
        for (std::uint32_t i = 0; i < s.opts_.max_seq_len; ++i) {
            q.positions[i] = static_cast<std::int32_t>(i);
        }
        q.slots.assign(capacity, static_cast<std::int32_t>(r));
        q.next_pos = prompt_len;
    }

    // Credit window: every request may hold one activation in flight; the byte
    // budget covers all of them in the largest (FP16) frame form.
    ledger = std::make_unique<udf::core::PpMicrobatchLedger>(
        static_cast<std::uint64_t>(parallel) * max_fp16_bytes, parallel);

    if (s.next_mb_.size() < parallel) s.next_mb_.resize(parallel, 0U);
    for (std::uint32_t r = 0; r < parallel; ++r) reqs[r].microbatch = s.next_mb_[r];

    epoch = s.recovery_.session_epoch();
    commit.assign(parallel, udf::core::PpCommitRecord{});
    for (std::uint32_t r = 0; r < parallel; ++r) {
        commit[r].request_id = r;
        commit[r].session_epoch = epoch;
        commit[r].prompt_len = prompt_len;
        commit[r].rng_state = sampling.seed;
    }
    using_local = s.using_local_;
    local_ready = s.local_ready_;
    active = parallel;
    t_run0 = std::chrono::steady_clock::now();
    for (auto& q : reqs) q.admit = ms_since_now(t_run0);
    return udf::core::Status::Ok();
}

void PpPipeline::finish_token(std::uint32_t idx, std::int32_t token, double latency,
                              double tail_step_ms) {
    ReqState& q = reqs[idx];
    ++q.generated;
    ++generated_total;
    q.transcript.push_back(token);
    q.committed.push_back(token);
    commit[idx].committed_tokens = q.generated;
    commit[idx].session_epoch = epoch;
    commit[idx].sampler_step = q.generated;
    // Position rule: prompt + committed - 1 is where the next input token goes.
    q.next_pos = prompt_len + q.generated - 1U;
    commit[idx].kv_written_len = q.need_prefill ? prompt_len : prompt_len + q.generated - 1U;
    const bool stop = s.is_stop_token(token);
    if (stop) stopped_by_eos = true;
    if (q.need_prefill) {
        q.need_prefill = false;
        out.ttft_ms.push_back(ms_since_now(t_run0) - q.admit);
    } else {
        out.token_ms.push_back(latency);
    }
    if (!aborting && sink.on_token && !stop) sink.on_token(idx, token);
    out.head_ms.push_back(q.last_head_ms);
    out.seal_ms.push_back(q.last_seal_ms);
    out.net_ms.push_back(q.last_send_ms);
    out.tail_ms.push_back(tail_step_ms);
    if (using_local) {
        if (!recovery_timed) {
            recovery_ms = ms_since_now(t_run0) - fault_at;
            recovery_timed = true;
        }
        ++recovered_tokens;
    }
    if (stop || q.generated >= max_tokens) {
        q.done = true;
        --active;
    } else {
        q.pending = token;
    }
}

// Sends one microbatch for request `idx`. Returns Ok on success, a transport signal
// on a recoverable fault, or Other when local execution itself failed.
udf::core::PpSignal PpPipeline::send_one(std::uint32_t idx, ReqState& q) {
    q.step_begin = ms_since_now(t_run0);
    const bool prefill = q.need_prefill;
    const std::uint32_t rows = prefill ? static_cast<std::uint32_t>(q.transcript.size()) : 1U;
    if (rows > capacity) {
        err = "transcript of " + std::to_string(rows) + " tokens exceeds --max-batch-tokens " +
              std::to_string(capacity);
        return udf::core::PpSignal::Other;
    }
    const std::uint32_t start_pos = prefill ? 0U : q.next_pos;
    const std::size_t fp16_bytes = static_cast<std::size_t>(rows) * hidden * sizeof(std::uint16_t);
    const bool int8 = udf::core::select_int8_codec(codec_pref, fp16_bytes, s.peer_int8_);
    const std::size_t wire_bytes = int8 ? static_cast<std::size_t>(rows) * (hidden + 2U) : fp16_bytes;

    udf::core::StepBatchInput in{};
    in.token_ids = prefill ? q.transcript.data() : &q.pending;
    if (prefill) {
        in.positions = q.positions.data();
    } else {
        q.decode_pos = static_cast<std::int32_t>(start_pos);
        in.positions = &q.decode_pos;
    }
    in.token_seq_slots = q.slots.data();
    in.num_tokens = rows;
    std::int32_t last_idx = static_cast<std::int32_t>(rows - 1);
    in.last_token_indices = &last_idx;
    const std::int32_t slot = static_cast<std::int32_t>(idx);
    in.active_seq_slots = &slot;
    in.num_seqs = 1;

    std::int32_t unused_token = 0;
    udf::core::StepBatchOutput step_out{};
    step_out.sampled_token_ids = &unused_token;
    step_out.num_seqs = 1;
    step_out.stage_activation = activation.data();
    step_out.stage_activation_bytes = activation.size();
    s.rt_.engine.set_stage_activation_codec(
        int8 ? udf::core::MvpEngine::StageActivationCodec::Int8
             : udf::core::MvpEngine::StageActivationCodec::Fp16);

    const auto t_step0 = std::chrono::steady_clock::now();
    if (auto st = s.rt_.engine.step(in, sampling, step_out); !st.ok()) {
        err = "head step failed: " + st.message();
        return udf::core::PpSignal::Other;
    }
    const double head_step = ms_since_now(t_step0);
    if (step_out.stage_activation_bytes != wire_bytes) {
        err = "head produced " + std::to_string(step_out.stage_activation_bytes) +
              " bytes, expected " + std::to_string(wire_bytes);
        return udf::core::PpSignal::Other;
    }

    udf::core::WeftFrameHeader h{};
    h.frame_type = udf::core::FrameType::Data;
    h.codec = int8 ? udf::core::FrameCodec::Int8 : udf::core::FrameCodec::Fp16;
    h.session_epoch = epoch;
    h.seq_generation = ++s.seq_;
    h.request_id = idx;
    h.microbatch_id = static_cast<std::uint16_t>(q.microbatch);
    h.token_begin = start_pos;
    h.token_end = start_pos + rows;
    h.stage_begin = s.rt_.contract.stage_begin;
    h.stage_end = s.rt_.contract.stage_end;
    h.rows = rows;
    h.cols = hidden;
    h.payload_bytes = static_cast<std::uint32_t>(wire_bytes);
    h.model_digest = s.rt_.contract.model_digest;

    const auto t_seal0 = std::chrono::steady_clock::now();
    const std::size_t frame_len =
        udf::core::seal_frame_into(h, activation.data(), h.payload_bytes, s.psk_, frame_buf.data(),
                                   frame_buf.size());
    const double seal = ms_since_now(t_seal0);
    if (frame_len == 0U) {
        err = "frame buffer too small for the activation";
        return udf::core::PpSignal::Other;
    }

    if (!ledger->admit(idx, q.ledger_mb, wire_bytes).ok()) {
        err = "credit window rejected the microbatch";
        return udf::core::PpSignal::Other;
    }
    const auto t_send0 = std::chrono::steady_clock::now();
    const auto io = s.transport_->send_frame(frame_buf.data(), frame_len,
                                             udf::pal::Deadline::after_ms(60000));
    const double send = ms_since_now(t_send0);
    if (!io.ok()) {
        (void)ledger->complete(idx, q.ledger_mb);
        err = std::string("send failed: ") + udf::pal::io_status_name(io.status);
        return signal_from_io(io.status);
    }

    q.last_head_ms = head_step;
    q.last_seal_ms = seal;
    q.last_send_ms = send;
    q.in_flight = true;
    ++q.microbatch;
    if (prefill) prefill_bytes += wire_bytes;
    else decode_bytes += wire_bytes;
    if (int8) {
        ++int8_frames;
        int8_wire_bytes += wire_bytes;
        int8_fp16_equiv += fp16_bytes;
    } else {
        ++fp16_frames;
    }
    return udf::core::PpSignal::Ok;
}

// One round of the remote pipeline: admit what fits, then collect one reply.
udf::core::PpSignal PpPipeline::remote_round() {
    if (!aborting) {
        for (std::uint32_t r = 0; r < parallel; ++r) {
            ReqState& q = reqs[r];
            if (q.done || q.in_flight) continue;
            const std::size_t upper =
                static_cast<std::size_t>(q.need_prefill ? q.transcript.size() : 1U) * hidden *
                sizeof(std::uint16_t);
            if (!ledger->can_admit(r, upper)) continue;
            const auto sig = send_one(r, q);
            if (sig != udf::core::PpSignal::Ok) return sig;
        }
    }
    if (ledger->slots_in_flight() == 0U) return udf::core::PpSignal::Ok;

    const auto t_recv0 = std::chrono::steady_clock::now();
    Received rx;
    if (!recv_checked(*s.transport_, s.psk_, rx, s.opts_.recv_timeout_ms, err)) {
        std::cerr << "[pp] recv fault: " << err << "\n";
        return udf::core::PpSignal::Closed;
    }
    const double recv = ms_since_now(t_recv0);
    // Old-epoch residue is dropped without touching the ledger or KV state.
    if (rx.header.session_epoch != epoch) {
        std::cerr << "[pp] dropping a frame from epoch " << rx.header.session_epoch
                  << " while running epoch " << epoch << "\n";
        return udf::core::PpSignal::Ok;
    }
    const auto rej = guard.observe(rx.header.session_epoch, rx.header.seq_generation);
    if (rej == udf::core::FrameReject::StaleEpoch ||
        rej == udf::core::FrameReject::ReplayedFrame) {
        return udf::core::PpSignal::Ok;
    }
    if (rej != udf::core::FrameReject::Ok) {
        std::cerr << "[pp] reply rejected: " << udf::core::frame_reject_name(rej) << "\n";
        return udf::core::PpSignal::Malformed;
    }
    const std::uint64_t req = rx.header.request_id;
    if (req >= parallel || rx.header.payload_bytes < 4U || rx.payload == nullptr) {
        std::cerr << "[pp] malformed reply frame\n";
        return udf::core::PpSignal::Malformed;
    }
    ReqState& q = reqs[req];
    const std::uint32_t mb = rx.header.microbatch_id;
    if (!q.in_flight || q.microbatch != mb + 1U) {
        std::cerr << "[pp] reply for an unexpected microbatch\n";
        return udf::core::PpSignal::Malformed;
    }
    if (!ledger->complete(static_cast<std::uint32_t>(req), q.ledger_mb).ok()) {
        err = "ledger rejected the completed microbatch";
        return udf::core::PpSignal::Other;
    }
    ++q.ledger_mb;
    std::int32_t token = 0;
    std::memcpy(&token, rx.payload, sizeof(token));
    float tail_step_ms = 0.0f;
    if (rx.header.payload_bytes >= 8U) {
        std::memcpy(&tail_step_ms, rx.payload + sizeof(token), sizeof(tail_step_ms));
    }
    std::uint64_t tail_rng = commit[req].rng_state;
    if (rx.header.payload_bytes >= 16U) {
        std::memcpy(&tail_rng, rx.payload + 8U, sizeof(tail_rng));
    }
    commit[req].rng_state = tail_rng;
    const double latency = ms_since_now(t_run0) - q.step_begin;
    q.in_flight = false;
    q.last_send_ms += recv;
    out.open_ms.push_back(rx.open_ms);
    finish_token(static_cast<std::uint32_t>(req), token, latency,
                 static_cast<double>(tail_step_ms));
    return udf::core::PpSignal::Ok;
}

}  // namespace weft::pp
