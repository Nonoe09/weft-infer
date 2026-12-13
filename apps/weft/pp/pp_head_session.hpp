#pragma once

// Reusable head role of the two-node pipeline.
//
// The head owns embed + layers [0, split), the sealed-frame transport, the sampler
// state carried back by the tail and the RFC-005 §7.1 recovery machine. It is driven
// by two callers that must never diverge:
//   * `weft pp --role head` (the CLI benchmark loop), and
//   * `weft serve` in ClusterHead mode (POST /v1/cluster/connect).
//
// `connect()` is blocking (weights, handshake, tail readiness) and must be called from
// a worker thread; `generate()` is blocking too and streams every committed token
// through a sink so the HTTP layer can keep its reactor free.

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "pp/pp_stage.hpp"
#include "udf/core/chat_template.hpp"
#include "udf/core/pp_ledger.hpp"
#include "udf/core/pp_recovery.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/tokenizer.hpp"

namespace weft::pp {

struct PpGenerationRequest {
    std::vector<std::int32_t> prompt_tokens;
    std::uint32_t max_tokens = 64;
    udf::core::SamplingParams sampling;
};

/// One committed token per callback, in order, including the stop token (callers
/// filter it with `is_stop_token`). `cancelled` is polled between pipeline steps.
struct PpTokenSink {
    std::function<void(std::uint32_t request_index, std::int32_t token)> on_token;
    std::function<bool()> cancelled;
};

struct PpGenerationOutcome {
    std::uint32_t prompt_tokens = 0;
    std::uint64_t generated = 0;
    std::uint32_t split = 0;
    std::uint32_t session_epoch = 1;
    bool degraded = false;
    bool cancelled = false;
    bool stopped_by_eos = false;
    bool insufficient_capacity = false;
    std::uint32_t faults = 0;
    std::string last_fault = "none";
    std::string recovery_action = "none";
    double recovery_ms = 0.0;
    std::uint32_t recovered_tokens = 0;
    std::uint64_t required_bytes = 0;
    std::uint64_t usable_bytes = 0;
    std::uint64_t prefill_bytes = 0;
    std::uint64_t decode_bytes = 0;
    std::uint64_t int8_frames = 0;
    std::uint64_t fp16_frames = 0;
    double wall_ms = 0.0;
    std::vector<double> ttft_ms;
    std::vector<double> token_ms;
    std::vector<double> head_ms;
    std::vector<double> net_ms;
    std::vector<double> tail_ms;
    std::vector<double> seal_ms;
    std::vector<double> open_ms;
};

/// Everything `/v1/system/cluster` and the console need, written by the worker thread.
struct PpHeadStats {
    bool ready = false;
    bool degraded = false;
    std::string backend;
    std::string model_id;
    std::string model_dir;
    std::string node_id;
    std::uint32_t split = 0;
    std::uint32_t total_layers = 0;
    std::uint32_t local_begin = 0;
    std::uint32_t local_end = 0;
    bool local_has_embed = false;
    bool local_has_lm_head = false;
    std::string peer_node_id;
    std::string peer_host;
    std::uint16_t peer_port = 0;
    std::string peer_backend;
    std::uint32_t peer_begin = 0;
    std::uint32_t peer_end = 0;
    bool peer_has_embed = false;
    bool peer_has_lm_head = false;
    double peer_layer_ms = 0.0;
    double peer_lm_head_ms = 0.0;
    std::string wire_codec = "fp16";
    double link_bandwidth_mbps = 0.0;
    double rtt_p50_ms = 0.0;
    double rtt_p95_ms = 0.0;
    std::uint64_t last_payload_bytes = 0;
    double int8_saved_ratio = 0.0;
    double hmac_ms = 0.0;
    double step_ms = 0.0;
    std::uint32_t session_epoch = 1;
    std::uint32_t faults = 0;
    std::string last_fault = "none";
    double recovery_ms = 0.0;
    std::uint32_t replayed_tokens = 0;
    std::string recovery_action = "none";
    double vram_used_mb = 0.0;
    std::uint64_t requests_served = 0;
};

struct PpPipeline;

class PpHeadSession {
public:
    PpHeadSession(PpOptions opts, udf::core::Psk psk);
    ~PpHeadSession();
    PpHeadSession(const PpHeadSession&) = delete;
    PpHeadSession& operator=(const PpHeadSession&) = delete;

    /// Loads tokenizer + head shard, connects, handshakes, waits for the tail's ready
    /// frame. Blocking. On failure `err` carries the stage-specific reason.
    using StageCallback = std::function<void(std::string_view)>;
    bool connect(std::string& err, const StageCallback& stage = {});

    /// Runs `parallel` copies of the prompt through the pipeline (or locally once
    /// degraded). Streaming and blocking. Outcome covers both success and the
    /// structured capacity refusal (returns `NotSupported` in that case).
    udf::core::Status generate(const PpGenerationRequest& req, std::uint32_t parallel,
                               const PpTokenSink& sink, PpGenerationOutcome& out);

    void close();

    /// Sends the end-of-stream control frame and closes the transport. The CLI calls
    /// this once its benchmark loop is done; `weft serve` keeps the link open across
    /// requests and only calls it on disconnect.
    void finish_remote();

    [[nodiscard]] bool ready() const { return ready_; }
    [[nodiscard]] bool is_stop_token(std::int32_t id) const;
    [[nodiscard]] const udf::core::BpeTokenizer* tokenizer() const { return tokenizer_.get(); }
    [[nodiscard]] udf::core::ChatTemplateKind chat_kind() const { return chat_kind_; }
    [[nodiscard]] const std::string& model_id() const { return model_id_; }
    [[nodiscard]] const std::string& model_dir() const { return model_dir_; }
    [[nodiscard]] PpHeadStats stats() const;

private:
    friend struct PpPipeline;

    [[nodiscard]] std::uint64_t usable_bytes() const {
        return opts_.vram_budget_bytes ? opts_.vram_budget_bytes : opts_.usable_memory_bytes;
    }

    PpOptions opts_;
    udf::core::Psk psk_;
    ModelInfo mi_{nullptr};
    StageRuntime rt_;
    udf::core::PpRecoveryState recovery_{1U};
    SplitPlan plan_{};
    udf::core::PpNodeProfile self_{};
    udf::core::PpNodeProfile peer_{};
    udf::core::PpLinkProfile link_{};
    std::unique_ptr<udf::pal::IAsyncTransport> transport_;
    std::unique_ptr<udf::core::BpeTokenizer> tokenizer_;
    udf::core::ChatTemplateKind chat_kind_ = udf::core::ChatTemplateKind::Raw;
    std::string model_id_;
    std::string model_dir_;
    std::string backend_;
    std::string profile_path_;
    std::string node_id_;
    std::string peer_host_;
    std::uint16_t peer_port_ = 0;
    bool ready_ = false;
    bool peer_int8_ = false;
    std::uint32_t seq_ = 2;
    std::vector<std::uint32_t> next_mb_;

    // Degraded-local state persists across requests: once the peer is gone and the
    // whole model fits, staying local is cheaper than replaying remotely again.
    ModelInfo local_mi_{nullptr};
    StageRuntime local_rt_;
    bool using_local_ = false;
    bool local_ready_ = false;

    mutable std::mutex stats_mu_;
    PpHeadStats stats_{};
};

}  // namespace weft::pp
