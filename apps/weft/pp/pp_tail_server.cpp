#include "pp/pp_tail_server.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include "pp/pp_stage.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/sampler.hpp"
#include "weft_commands.hpp"

namespace weft::pp {

namespace {

using Clock = std::chrono::steady_clock;

int serve_once(const PpOptions& o, const udf::core::Psk& psk, udf::pal::IAsyncTransport& t,
               const SplitPlan& plan, StageRuntime& rt, std::uint32_t& epoch,
               std::uint32_t& accepted_out, std::uint64_t& bytes_in_out,
               std::uint64_t& int8_out, std::uint64_t& fp16_out) {
    const std::uint32_t hidden = rt.cfg.hidden_size;
    const std::uint32_t capacity = std::max(o.max_batch_tokens, 8U);
    std::vector<std::int32_t> positions(o.max_seq_len);
    std::vector<std::int32_t> slots(capacity, 0);
    udf::core::SamplingParams sampling;
    sampling.temperature = o.temperature;
    sampling.top_k = o.top_k;
    sampling.top_p = o.top_p;
    sampling.repetition_penalty = o.rep_penalty;
    sampling.seed = o.seed;

    const std::uint32_t frame_budget = o.max_tokens + 16U;
    std::vector<std::uint32_t> next_mb(o.concurrency, 0U);
    udf::core::ReplayGuard guard;
    Received rx;
    std::string err;
    // token + tail_ms + the sampler state after this draw, so a degraded head
    // can resume the exact random stream (RFC-005 §7.1).
    std::vector<std::uint8_t> reply(16);
    std::vector<std::uint8_t> reply_frame(4 + udf::core::kFrameHeaderBytes + reply.size());
    std::uint32_t accepted = 0;
    std::uint32_t seq = 2;
    std::uint64_t bytes_in = 0;
    std::uint64_t fp16_frames = 0;
    std::uint64_t int8_frames = 0;
    bool dumped = false;
    int rc = 0;

    while (true) {
        if (!recv_checked(t, psk, rx, o.recv_timeout_ms, err)) {
            std::cerr << "[pp] tail fault: " << err << "\n";
            rc = 1;
            break;
        }
        const auto rej = guard.observe(rx.header.session_epoch, rx.header.seq_generation);
        if (rej == udf::core::FrameReject::StaleEpoch ||
            rej == udf::core::FrameReject::ReplayedFrame) {
            std::cerr << "[pp] tail dropped a stale frame (epoch " << rx.header.session_epoch
                      << ")\n";
            continue;
        }
        if (rej != udf::core::FrameReject::Ok) {
            std::cerr << "tail rejected a frame: " << udf::core::frame_reject_name(rej) << "\n";
            rc = 1;
            break;
        }
        epoch = rx.header.session_epoch;
        if (rx.header.frame_type == udf::core::FrameType::Control) {
            if ((rx.header.flags & 1U) != 0U) {
                send_fin(t, psk, ++seq);
                break;
            }
            std::cerr << "unexpected control frame\n";
            rc = 1;
            break;
        }
        const std::uint32_t rows = rx.header.rows;
        const std::uint32_t req = static_cast<std::uint32_t>(rx.header.request_id);
        if (req >= o.concurrency) {
            std::cerr << "request id " << req << " exceeds --concurrency\n";
            rc = 1;
            break;
        }
        if (rx.header.microbatch_id != next_mb[req]) {
            std::cerr << "out-of-order microbatch " << rx.header.microbatch_id << " for request "
                      << req << " (expected " << next_mb[req] << ")\n";
            rc = 1;
            break;
        }
        if (rows == 0U || rows > capacity) {
            std::cerr << "activation rows " << rows << " exceed capacity " << capacity << "\n";
            rc = 1;
            break;
        }
        const bool int8 = rx.header.codec == udf::core::FrameCodec::Int8;
        const std::size_t expect_bytes =
            int8 ? static_cast<std::size_t>(rows) * (hidden + 2U)
                 : static_cast<std::size_t>(rows) * hidden * sizeof(std::uint16_t);
        if (rx.header.cols != hidden || rx.header.payload_bytes != expect_bytes ||
            rx.payload == nullptr) {
            std::cerr << "malformed activation frame (codec=" << static_cast<int>(rx.header.codec)
                      << " bytes=" << rx.header.payload_bytes << " expected=" << expect_bytes
                      << ")\n";
            rc = 1;
            break;
        }
        if (accepted >= frame_budget) {
            std::cerr << "activation budget exhausted (--max-tokens " << o.max_tokens << ")\n";
            rc = 1;
            break;
        }
        if (rx.header.model_digest != rt.contract.model_digest) {
            std::cerr << "activation frame carries a different model digest\n";
            rc = 1;
            break;
        }
        const std::uint32_t base_pos = rx.header.token_begin;
        if (base_pos + rows > o.max_seq_len) {
            std::cerr << "activating rows beyond the position capacity\n";
            rc = 1;
            break;
        }
        for (std::uint32_t i = 0; i < rows; ++i) {
            positions[i] = static_cast<std::int32_t>(base_pos + i);
            slots[i] = static_cast<std::int32_t>(req);
        }
        std::int32_t last_idx = static_cast<std::int32_t>(rows - 1);
        const std::int32_t active_slot = static_cast<std::int32_t>(req);

        udf::core::StepBatchInput in{};
        in.positions = positions.data();
        in.token_seq_slots = slots.data();
        in.num_tokens = rows;
        in.last_token_indices = &last_idx;
        in.active_seq_slots = &active_slot;
        in.num_seqs = 1;
        in.stage_activation = const_cast<std::uint8_t*>(rx.payload);
        in.stage_activation_bytes = rx.header.payload_bytes;

        std::int32_t token = 0;
        udf::core::StepBatchOutput out{};
        out.sampled_token_ids = &token;
        out.num_seqs = 1;
        rt.engine.set_stage_activation_codec(
            int8 ? udf::core::MvpEngine::StageActivationCodec::Int8
                 : udf::core::MvpEngine::StageActivationCodec::Fp16);
        const auto t0 = Clock::now();
        if (auto st = rt.engine.step(in, sampling, out); !st.ok()) {
            std::cerr << "tail step failed: " << st.message() << "\n";
            rc = 1;
            break;
        }
        const double step_ms = ms_since_now(t0);

        if (!o.dump_logits.empty() && !dumped) {
            std::vector<float> logits(rt.cfg.vocab_size, 0.0f);
            bool have = rt.session->copy_last_step_logits(logits.data(), logits.size()).ok();
            if (!have && out.logits) {
                std::memcpy(logits.data(), out.logits, logits.size() * sizeof(float));
                have = true;
            }
            if (have) {
                std::ofstream ofs(o.dump_logits, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(logits.data()),
                          static_cast<std::streamsize>(logits.size() * sizeof(float)));
                dumped = true;
                std::cerr << "[pp] dumped prefill logits to " << o.dump_logits << "\n";
            }
        }

        std::memcpy(reply.data(), &token, sizeof(token));
        const float f = static_cast<float>(step_ms);
        std::memcpy(reply.data() + sizeof(token), &f, sizeof(f));
        const std::uint64_t rng = rt.engine.sequence_rng_state(req);
        std::memcpy(reply.data() + sizeof(token) + sizeof(f), &rng, sizeof(rng));
        udf::core::WeftFrameHeader h{};
        h.frame_type = udf::core::FrameType::Data;
        h.codec = udf::core::FrameCodec::Raw;
        h.session_epoch = epoch;
        h.seq_generation = ++seq;
        h.request_id = req;
        h.microbatch_id = rx.header.microbatch_id;
        h.rows = 1;
        h.cols = 1;
        h.payload_bytes = static_cast<std::uint32_t>(reply.size());
        const std::size_t frame_len =
            udf::core::seal_frame_into(h, reply.data(), h.payload_bytes, psk, reply_frame.data(),
                                       reply_frame.size());
        if (frame_len == 0U ||
            !t.send_frame(reply_frame.data(), frame_len, udf::pal::Deadline::after_ms(60000)).ok()) {
            std::cerr << "failed to send the sampled token\n";
            rc = 1;
            break;
        }
        ++next_mb[req];
        bytes_in += rx.header.payload_bytes;
        if (int8) ++int8_frames;
        else ++fp16_frames;
        ++accepted;
        std::fprintf(stderr, "[pp] step %u req=%u rows=%u %s tail_ms=%.3f\n", accepted, req, rows,
                     int8 ? "int8" : "fp16", step_ms);
    }

    accepted_out = accepted;
    bytes_in_out = bytes_in;
    int8_out = int8_frames;
    fp16_out = fp16_frames;
    if (rc == 0) {
        std::printf("[pp] json={\"role\":\"tail\",\"steps\":%u,\"activation_bytes_in\":%llu,"
                    "\"int8_frames\":%llu,\"fp16_frames\":%llu,\"backend\":\"%s\",\"split\":%u,"
                    "\"concurrency\":%u,\"epoch\":%u}\n",
                    accepted, static_cast<unsigned long long>(bytes_in),
                    static_cast<unsigned long long>(int8_frames),
                    static_cast<unsigned long long>(fp16_frames), rt.backend_name.c_str(),
                    plan.split, o.concurrency, epoch);
    }
    t.close();
    return rc;
}

}  // namespace

int run_tail_server(const PpOptions& o, const udf::core::Psk& psk) {
    for (;;) {
        ModelInfo mi(nullptr);
        std::string err;
        if (!open_model(o, mi, err)) return 1;
        const std::string backend = planned_backend(o);
        const std::string profile_path = resolve_or_auto_profile(o.profile_path, true);
        const std::string node_id = o.node_id.empty() ? ("tail-" + backend) : o.node_id;
        const udf::core::PpNodeProfile self =
            build_local_profile(o, mi, backend, node_id, profile_path);

        auto listener = udf::pal::create_async_listener(o.bind_host, static_cast<std::uint16_t>(o.port),
                                                        err);
        if (!listener.ok()) {
            std::cerr << "listen failed: " << err << " (" << listener.status().message() << ")\n";
            return 1;
        }
        std::cerr << "[pp] tail listening on " << o.bind_host << ":" << o.port << " (psk "
                  << psk.size() << " bytes, concurrency " << o.concurrency << ")\n";
        auto t = std::move(listener.value());
        if (!t->accept(udf::pal::Deadline::never()).ok()) {
            std::cerr << "accept failed\n";
            return 1;
        }
        SplitPlan plan;
        udf::core::PpNodeProfile head{};
        udf::core::PpLinkProfile link{};
        if (!handshake_tail(*t, psk, mi, self, plan, head, link, err)) {
            std::cerr << "stage handshake failed: " << err << "\n";
            return 1;
        }
        std::cerr << "[pp] handshake ok: split=" << plan.split << " peer=" << head.node_id
                  << " planner_decode_ms=" << plan.costs.decode_ms_per_token
                  << " stage_bytes=" << plan.costs.stage0_bytes << "/" << plan.costs.stage1_bytes
                  << "\n";

        StageRuntime rt;
        if (!load_stage(o, mi, plan.split, udf::core::StageRole::Tail, rt, err)) return 1;

        // Tell the head the stage is warm before it starts timing. Without this the
        // first send would block on our weight upload and pollute TTFT.
        {
            udf::core::WeftFrameHeader ready_base{};
            if (!send_message(*t, psk, udf::core::FrameType::Control, 1, 2, ready_base, nullptr, 0)) {
                std::cerr << "failed to announce readiness\n";
                return 1;
            }
        }

        std::uint32_t epoch = 1;
        std::uint32_t accepted = 0;
        std::uint64_t bytes_in = 0;
        std::uint64_t int8_frames = 0;
        std::uint64_t fp16_frames = 0;
        const int rc = serve_once(o, psk, *t, plan, rt, epoch, accepted, bytes_in, int8_frames,
                                  fp16_frames);
        if (rc == 0 || !o.allow_reconnect) return rc;
        std::cerr << "[pp] tail waiting for a new epoch handshake\n";
    }
}

}  // namespace weft::pp
