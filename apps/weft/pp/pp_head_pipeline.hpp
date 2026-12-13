#pragma once

// Per-request driver of the head session. Split from the public header because the
// pipeline state (KV offsets, ledger, sampler commit records) is only meaningful
// inside one generate() call, and because the recovery paths deserve their own
// translation unit. Not a public API: `PpPipeline` is a friend of the session.

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pp/pp_head_session.hpp"
#include "udf/core/activation_codec.hpp"
#include "udf/core/pp_ledger.hpp"

namespace weft::pp {

struct ReqState {
    std::vector<std::int32_t> prompt;
    std::vector<std::int32_t> transcript;  // prompt + every committed token
    std::vector<std::int32_t> committed;   // tokens emitted from the reply stream
    std::vector<std::int32_t> positions;   // max_seq_len, prefilled 0..len-1
    std::vector<std::int32_t> slots;       // max_batch_tokens, all own id
    std::uint32_t next_pos = 0;
    std::uint32_t generated = 0;
    std::uint32_t microbatch = 0;   // on the wire: monotonic for the whole session
    std::uint32_t ledger_mb = 0;    // inside one generate(): starts at 0
    std::int32_t pending = -1;
    std::int32_t decode_pos = 0;
    bool need_prefill = true;
    bool in_flight = false;
    bool done = false;
    double admit = 0.0;
    double step_begin = 0.0;
    double last_head_ms = 0.0;
    double last_seal_ms = 0.0;
    double last_send_ms = 0.0;
};

struct PpPipeline {
    PpPipeline(PpHeadSession& session, const PpGenerationRequest& request, std::uint32_t par,
               const PpTokenSink& token_sink, PpGenerationOutcome& outcome);

    /// Validates the request and sizes every buffer. Non-Ok => generate() returns it.
    udf::core::Status init();
    /// Runs prefill + decode to completion, then publishes the measurements.
    udf::core::Status run();

    void finish_token(std::uint32_t idx, std::int32_t token, double latency, double tail_step_ms);
    udf::core::PpSignal send_one(std::uint32_t idx, ReqState& q);
    udf::core::PpSignal remote_round();
    bool local_round();
    bool degrade_local(const CapacityEstimate& est, bool& insufficient);
    bool reconnect();
    void publish();

    PpHeadSession& s;
    const PpGenerationRequest& req;
    std::uint32_t parallel;
    const PpTokenSink& sink;
    PpGenerationOutcome& out;

    udf::core::SamplingParams sampling{};
    udf::core::WireCodecPref codec_pref = udf::core::WireCodecPref::Auto;
    std::vector<ReqState> reqs;
    std::unique_ptr<udf::core::PpMicrobatchLedger> ledger;
    udf::core::ReplayGuard guard;
    std::vector<std::uint8_t> activation;
    std::vector<std::uint8_t> frame_buf;
    std::vector<udf::core::PpCommitRecord> commit;

    std::uint32_t capacity = 8;
    std::uint32_t prompt_len = 0;
    std::uint32_t max_tokens = 0;
    std::uint32_t hidden = 0;
    std::uint32_t epoch = 1;
    std::uint32_t active = 0;

    std::uint64_t generated_total = 0;
    std::uint64_t prefill_bytes = 0;
    std::uint64_t decode_bytes = 0;
    std::uint64_t int8_frames = 0;
    std::uint64_t fp16_frames = 0;
    std::uint64_t int8_wire_bytes = 0;
    std::uint64_t int8_fp16_equiv = 0;

    bool stopped_by_eos = false;
    bool using_local = false;
    bool local_ready = false;
    bool aborting = false;
    bool recovery_timed = false;
    double recovery_ms = 0.0;
    double fault_at = 0.0;
    std::uint32_t recovered_tokens = 0;
    std::uint32_t recovery_count = 0;
    std::string fault_name = "none";
    std::string action_name = "none";
    std::string err;

    std::chrono::steady_clock::time_point t_run0{};
};

}  // namespace weft::pp
