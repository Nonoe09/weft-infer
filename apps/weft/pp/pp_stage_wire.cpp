#include "pp/pp_stage.hpp"

#include <iostream>
#include <string>
#include <vector>

#include "udf/pal/mapped_file.hpp"

namespace weft::pp {

using Clock = std::chrono::steady_clock;

bool send_message(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk,
                  udf::core::FrameType type, std::uint32_t epoch, std::uint32_t seq,
                  const udf::core::WeftFrameHeader& base, const void* payload,
                  std::uint32_t bytes) {
    udf::core::WeftFrameHeader h = base;
    h.frame_type = type;
    h.session_epoch = epoch;
    h.seq_generation = seq;
    h.payload_bytes = bytes;
    const auto frame =
        udf::core::seal_frame(h, static_cast<const std::uint8_t*>(payload), bytes, psk);
    return t.send_frame(frame.data(), frame.size(), udf::pal::Deadline::after_ms(60000)).ok();
}

bool send_fin(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, std::uint32_t seq) {
    udf::core::WeftFrameHeader base{};
    base.flags = 1U;
    return send_message(t, psk, udf::core::FrameType::Control, 1, seq, base, nullptr, 0);
}

bool recv_checked(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, Received& out,
                  std::uint32_t timeout_ms, std::string& err) {
    const auto io = t.recv_frame(out.bytes, kMaxFrameBytes,
                                 udf::pal::Deadline::after_ms(timeout_ms));
    if (!io.ok()) {
        err = std::string("recv: ") + udf::pal::io_status_name(io.status) +
              (io.detail.empty() ? "" : (" " + io.detail));
        return false;
    }
    const auto t_open0 = Clock::now();
    udf::core::OpenedFrame opened{};
    const auto rej = udf::core::open_frame(out.bytes.data(), out.bytes.size(), psk,
                                           udf::core::FrameLimits{}, opened);
    out.open_ms = ms_since_now(t_open0);
    if (rej != udf::core::FrameReject::Ok) {
        err = std::string("frame rejected: ") + udf::core::frame_reject_name(rej);
        return false;
    }
    out.header = opened.header;
    out.payload = opened.payload;
    return true;
}

udf::core::PpSignal signal_from_io(udf::pal::IoStatus status) {
    switch (status) {
        case udf::pal::IoStatus::Ok: return udf::core::PpSignal::Ok;
        case udf::pal::IoStatus::Timeout: return udf::core::PpSignal::Timeout;
        case udf::pal::IoStatus::Closed: return udf::core::PpSignal::Closed;
        case udf::pal::IoStatus::Truncated: return udf::core::PpSignal::Truncated;
        case udf::pal::IoStatus::Malformed: return udf::core::PpSignal::Malformed;
        default: return udf::core::PpSignal::Other;
    }
}

bool handshake_head(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, ModelInfo& mi,
                    const udf::core::PpNodeProfile& self, const udf::core::PpLinkProfile& link,
                    udf::core::PlacementPolicy policy, std::int32_t requested, SplitPlan& plan,
                    udf::core::PpNodeProfile& peer, std::string& err) {
    udf::core::ReplayGuard guard;
    udf::core::WeftFrameHeader base{};
    const udf::core::PpHellow hello{mi.base, self, link, static_cast<std::uint32_t>(policy),
                                    requested, mi.total_layers};
    const auto payload = udf::core::encode_pp_hello(hello);
    if (!send_message(t, psk, udf::core::FrameType::Control, 1, 1, base, payload.data(),
                      static_cast<std::uint32_t>(payload.size()))) {
        err = "failed to send the stage hello";
        return false;
    }
    Received rx;
    if (!recv_checked(t, psk, rx, 15000, err)) return false;
    if (guard.observe(rx.header.session_epoch, rx.header.seq_generation) !=
        udf::core::FrameReject::Ok) {
        err = "stale or replayed hello";
        return false;
    }
    udf::core::PpHellow reply{};
    if (!udf::core::decode_pp_hello(rx.payload, rx.header.payload_bytes, reply)) {
        err = "malformed stage hello";
        return false;
    }
    if (auto st = udf::core::verify_stage_identity(mi.base, reply.contract); !st.ok()) {
        err = st.message();
        return false;
    }
    peer = reply.node;
    if (reply.node.max_concurrency != self.max_concurrency) {
        err = "both nodes must use the same --concurrency";
        return false;
    }
    if (reply.requested_split < 1 ||
        static_cast<std::uint32_t>(reply.requested_split) >= mi.total_layers) {
        err = "peer returned an invalid split";
        return false;
    }
    SplitPlan recomputed;
    if (!decide_split(mi, self, reply.node, link, policy, reply.requested_split, recomputed, err)) {
        return false;
    }
    if (recomputed.split != static_cast<std::uint32_t>(reply.requested_split)) {
        err = "local planner disagrees with the peer's cut";
        return false;
    }
    plan = recomputed;
    if (!send_message(t, psk, udf::core::FrameType::Control, 1, 2, base, nullptr, 0)) {
        err = "failed to acknowledge the stage hello";
        return false;
    }
    return true;
}

bool handshake_tail(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, ModelInfo& mi,
                    const udf::core::PpNodeProfile& self, SplitPlan& plan,
                    udf::core::PpNodeProfile& head, udf::core::PpLinkProfile& link,
                    std::string& err) {
    udf::core::ReplayGuard guard;
    Received rx;
    if (!recv_checked(t, psk, rx, 15000, err)) return false;
    udf::core::PpHellow hello{};
    if (!udf::core::decode_pp_hello(rx.payload, rx.header.payload_bytes, hello)) {
        err = "malformed stage hello";
        return false;
    }
    if (guard.observe(rx.header.session_epoch, rx.header.seq_generation) !=
        udf::core::FrameReject::Ok) {
        err = "stale or replayed hello";
        return false;
    }
    if (auto st = udf::core::verify_stage_identity(mi.base, hello.contract); !st.ok()) {
        err = st.message();
        return false;
    }
    if (hello.node.max_concurrency != self.max_concurrency) {
        err = "both nodes must use the same --concurrency";
        return false;
    }
    const auto policy = hello.policy == 0U ? udf::core::PlacementPolicy::Capacity
                                           : udf::core::PlacementPolicy::Balanced;
    if (!decide_split(mi, hello.node, self, hello.link, policy, hello.requested_split, plan, err)) {
        return false;
    }
    head = hello.node;
    link = hello.link;

    // Reply with our profile and the agreed cut.
    udf::core::WeftFrameHeader base{};
    const udf::core::PpHellow reply{mi.base, self, hello.link, hello.policy,
                                    static_cast<std::int32_t>(plan.split), mi.total_layers};
    const auto payload = udf::core::encode_pp_hello(reply);
    if (!send_message(t, psk, udf::core::FrameType::Control, 1, 1, base, payload.data(),
                      static_cast<std::uint32_t>(payload.size()))) {
        err = "failed to send the stage hello";
        return false;
    }
    if (!recv_checked(t, psk, rx, 15000, err)) return false;
    if (guard.observe(rx.header.session_epoch, rx.header.seq_generation) !=
        udf::core::FrameReject::Ok) {
        err = "stale or replayed hello ack";
        return false;
    }
    return true;
}

bool estimate_full_model(const PpOptions& o, CapacityEstimate& est) {
    auto opener = [](const std::string& path)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(path);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };
    udf::core::HfModelLoader loader(opener);
    if (!loader.open(o.model_dir).ok()) return false;
    for (const auto& t : loader.weights().list_tensors()) est.weights += t.byte_size;
    const auto& cfg = loader.config();
    auto sp = udf::core::ActivationScratchpadPlan::build(
        cfg, std::max(o.max_batch_tokens, 8U), std::max(o.concurrency, 8U), 2);
    if (sp.ok()) est.scratch = sp.value().total_bytes;
    auto kv = udf::core::PagedKvPoolPlan::build(cfg, o.max_seq_len, o.concurrency, 0, 2);
    if (kv.ok()) est.kv = kv.value().total_kv_bytes;
    est.total = est.weights + est.scratch + est.kv;
    return true;
}

}  // namespace weft::pp
