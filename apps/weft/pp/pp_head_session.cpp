#include "pp/pp_head_session.hpp"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <thread>
#include <utility>

#include "udf/core/profile_schema.hpp"
#include "udf/backends/execution_context.hpp"
#include "weft_commands.hpp"

namespace weft::pp {

PpHeadSession::PpHeadSession(PpOptions opts, udf::core::Psk psk)
    : opts_(std::move(opts)), psk_(std::move(psk)), model_dir_(opts_.model_dir) {}

PpHeadSession::~PpHeadSession() { close(); }

bool PpHeadSession::is_stop_token(std::int32_t id) const {
    if (!tokenizer_) return false;
    return (tokenizer_->eos_token_id() >= 0 && id == tokenizer_->eos_token_id()) ||
           (tokenizer_->im_end_token_id() >= 0 && id == tokenizer_->im_end_token_id()) ||
           (tokenizer_->eot_token_id() >= 0 && id == tokenizer_->eot_token_id());
}

bool PpHeadSession::connect(std::string& err, const StageCallback& stage) {
    if (ready_ && !using_local_) {
        err = "the head session is already connected";
        return false;
    }
    const std::filesystem::path dir(opts_.model_dir);
    const bool is_gguf = dir.extension() == ".gguf";
    std::string tokenizer_cfg_json;
    std::string model_cfg_json;
    if (!is_gguf) {
        std::string tokenizer_json;
        if (!read_text_file(dir / "tokenizer.json", tokenizer_json)) {
            err = "Missing tokenizer.json in " + opts_.model_dir;
            return false;
        }
        read_text_file(dir / "tokenizer_config.json", tokenizer_cfg_json);
        read_text_file(dir / "config.json", model_cfg_json);

        tokenizer_ = std::make_unique<udf::core::BpeTokenizer>();
        if (auto st = tokenizer_->load_from_json_bytes(tokenizer_json, tokenizer_cfg_json);
            !st.ok()) {
            err = "Failed to parse tokenizer.json: " + st.message();
            return false;
        }
        chat_kind_ = udf::core::detect_chat_template(
            udf::core::extract_json_string_field(model_cfg_json, "model_type"),
            tokenizer_cfg_json);
    }
    model_id_ = dir.filename().string();

    if (!open_model(opts_, mi_, err)) return false;
    if (is_gguf) {
        // Single-file models carry their BPE vocabulary inside the GGUF header.
        tokenizer_ = std::make_unique<udf::core::BpeTokenizer>();
        if (auto st = mi_.gguf.init_tokenizer(*tokenizer_); !st.ok()) {
            err = "Failed to init GGUF tokenizer: " + st.message();
            return false;
        }
        chat_kind_ = mi_.gguf.chat_template_kind();
    }
    backend_ = planned_backend(opts_);
    profile_path_ = resolve_or_auto_profile(opts_.profile_path, true);
    node_id_ = opts_.node_id.empty() ? ("head-" + backend_) : opts_.node_id;
    self_ = build_local_profile(opts_, mi_, backend_, node_id_, profile_path_);

    if (!split_peer(opts_.peer, peer_host_, peer_port_)) {
        err = "--peer must be host:port";
        return false;
    }
    if (stage) stage("connecting_peer");
    // The tail is started by hand, so it may still be loading weights when the head
    // asks to connect. Retry for a bounded window instead of failing on ECONNREFUSED.
    const auto connect_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(20);
    for (;;) {
        std::string connect_err;
        auto connector = udf::pal::create_async_connector(peer_host_, peer_port_, connect_err);
        if (connector.ok()) {
            transport_ = std::move(connector.value());
            if (transport_->connect(udf::pal::Deadline::after_ms(2000)).ok()) break;
            transport_.reset();
        }
        if (std::chrono::steady_clock::now() >= connect_deadline) {
            err = "connect to " + opts_.peer + " failed";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }

    const std::int32_t requested =
        opts_.split_auto ? -1 : static_cast<std::int32_t>(opts_.split);
    plan_ = SplitPlan{};
    peer_ = udf::core::PpNodeProfile{};
    link_ = udf::core::PpLinkProfile{};
    if (stage) stage("handshaking");
    if (!handshake_head(*transport_, psk_, mi_, self_, link_, placement_policy(opts_), requested,
                        plan_, peer_, err)) {
        transport_->close();
        transport_.reset();
        return false;
    }
    std::cerr << "[pp] handshake ok: split=" << plan_.split << " peer=" << peer_.node_id
              << " planner_decode_ms=" << plan_.costs.decode_ms_per_token
              << " stage_bytes=" << plan_.costs.stage0_bytes << "/" << plan_.costs.stage1_bytes
              << "\n";

    if (stage) stage("loading_weights");
    if (!load_stage(opts_, mi_, plan_.split, udf::core::StageRole::Head, rt_, err)) return false;
    if (opts_.wire_pref == WirePref::Int8 && !(peer_.wire_flags & udf::core::kPpWireInt8)) {
        err = "peer does not support INT8 activation frames";
        return false;
    }
    if (opts_.wire_pref == WirePref::Int8 && !rt_.supports_int8) {
        err = "local backend does not support INT8 activation frames";
        return false;
    }
    peer_int8_ = (peer_.wire_flags & udf::core::kPpWireInt8) != 0U && rt_.supports_int8;

    // The tail announces readiness after its weight upload; anything earlier would
    // charge our first send with the peer's load time.
    if (stage) stage("awaiting_tail");
    udf::core::ReplayGuard ready_guard;
    {
        Received ready;
        if (!recv_checked(*transport_, psk_, ready, 60000, err)) {
            err = "failed to receive the tail readiness frame: " + err;
            return false;
        }
        if (ready.header.frame_type != udf::core::FrameType::Control ||
            ready_guard.observe(ready.header.session_epoch, ready.header.seq_generation) !=
                udf::core::FrameReject::Ok) {
            err = "malformed or replayed readiness frame";
            return false;
        }
    }

    ready_ = true;
    using_local_ = false;
    if (stage) stage("ready");
    seq_ = 2;
    next_mb_.assign(std::max<std::uint32_t>(opts_.concurrency, 1U), 0U);

    PpHeadStats st;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        st = stats_;
    }
    st.ready = true;
    st.degraded = false;
    st.backend = rt_.backend_name;
    st.model_id = model_id_;
    st.model_dir = model_dir_;
    st.node_id = node_id_;
    st.split = plan_.split;
    st.total_layers = mi_.total_layers;
    st.local_begin = rt_.contract.stage_begin;
    st.local_end = rt_.contract.stage_end;
    st.local_has_embed = true;
    st.local_has_lm_head = false;
    st.peer_node_id = peer_.node_id;
    st.peer_host = peer_host_;
    st.peer_port = peer_port_;
    st.peer_backend = peer_.backend == udf::core::PpBackendKind::Cuda
                          ? "cuda"
                          : (peer_.backend == udf::core::PpBackendKind::Metal ? "metal" : "cpu");
    st.peer_begin = plan_.split;
    st.peer_end = mi_.total_layers;
    st.peer_has_embed = false;
    st.peer_has_lm_head = true;
    st.peer_layer_ms = peer_.layer_ms;
    st.peer_lm_head_ms = peer_.lm_head_ms;
    st.wire_codec = opts_.wire_pref == WirePref::Int8 ? "int8" : "fp16";
    st.session_epoch = recovery_.session_epoch();
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_ = st;
    }
    return true;
}

void PpHeadSession::close() {
    if (transport_) {
        transport_->close();
        transport_.reset();
    }
    ready_ = false;
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.ready = false;
}

PpHeadStats PpHeadSession::stats() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return stats_;
}

}  // namespace weft::pp
