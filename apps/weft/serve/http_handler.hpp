#pragma once

// HTTP request handler for `weft serve`: route dispatch, streaming and completion
// finalisation. Protocol-specific rendering lives in api_openai/anthropic/responses.cpp;
// control-plane routes in api_control.cpp; the runtime and its swap policy in
// model_runtime.cpp / model_supervisor.cpp.

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <unordered_map>
#include <vector>

#include "serve/api_anthropic.hpp"
#include "serve/api_cluster.hpp"
#include "serve/api_control.hpp"
#include "serve/api_openai.hpp"
#include "serve/api_responses.hpp"
#include "serve/http_wire.hpp"
#include "serve/json_util.hpp"
#include "serve/model_downloader.hpp"
#include "serve/model_supervisor.hpp"
#include "serve/protocol_openai.hpp"
#include "serve/text_tool_salvage.hpp"
#include "serve/serve_types.hpp"
#include "serve/sse_codec.hpp"
#include "serve/stream_types.hpp"
#include "serve_system_api.hpp"
#include "udf/core/chat_template.hpp"
#include "udf/core/fidelity.hpp"
#include "udf/core/model_advisor.hpp"
#include "udf/core/scheduler.hpp"
#include "udf/core/tool_call_stream.hpp"
#include "udf/core/tool_wait_policy.hpp"
#include "udf/core/reasoning_stream.hpp"
#include "udf/pal/http_server.hpp"

namespace weft {

/// Resolves the active hardware profile (falling back to a live device probe) for the
/// advisor when no model runtime is loaded.
[[nodiscard]] udf::core::AdvisorHardware advisor_hardware_for(const ModelSupervisor& supervisor);

class WeftServeHandler final : public udf::pal::IHttpServerHandler {
public:
    WeftServeHandler(ModelSupervisor& supervisor, udf::pal::IHttpServer* server,
                     std::string api_key = {});
    ~WeftServeHandler() override;

    /// Stops any active remote download and removes its temporary files.
    void shutdown();

    void on_http_request(const udf::pal::HttpRequest& req) override;
    void on_connection_closed(std::uint64_t conn_id) override;
    void on_reactor_tick() override;

    /// Number of in-flight requests (used by the shutdown path and tests).
    [[nodiscard]] std::size_t active_count() const { return active_reqs_.size(); }

private:
    struct ActiveRequest {
        std::shared_ptr<LoadedModelRuntime> rt;
        ServeProtocol proto = ServeProtocol::OpenAiChat;
        std::uint64_t request_id = 0;
        std::uint64_t conn_id = 0;
        std::uint64_t created_ts = 0;
        bool stream = false;
        bool keep_alive = true;
        double started_ms = 0.0;
        double first_token_ms = 0.0;
        std::uint32_t emitted = 0;
        std::vector<std::string> stop_strings;
        std::size_t max_stop_len = 0;
        udf::core::BpeTokenizer::StreamingDecoder decoder{nullptr, true};
        std::string stop_pending;
        std::string full_text;
        std::string message_id;
        std::uint32_t prompt_tokens = 0;
        bool aborted = false;
        bool include_usage = false;
        double last_emit_ms = 0.0;
        udf::core::RequestPriority priority = udf::core::RequestPriority::Agent;
        bool tools_enabled = false;
        udf::core::ReasoningStream reasoner;
        // Special-symbol IDs decoded as literal markers so the reasoner can split
        // thinking output even when the tokenizer marks them as skipped controls.
        std::int32_t think_open_id = -1;
        std::int32_t think_close_id = -1;
        udf::core::ToolCallStream tool_splitter;
        // Promotes a fenced / bare JSON call that a checkpoint printed as prose.
        TextToolSalvage salvage;
        std::string reasoning_text;
        std::string tool_args;
        std::string scratch_a;
        std::string scratch_b;
        std::string scratch_c;
        std::string scratch_d;
        std::string scratch_e;
        // Cluster mode identity: the runtime may be remote, so the stream cannot ask it
        // for these after the fact.
        std::string model_id_text;
        std::string fidelity_text = "exact";
        std::string fidelity_reason;
        std::string cluster_mode;  // "" = single node, else pp|degraded
        std::uint32_t session_epoch = 0;
    };

    void handle_inference(const udf::pal::HttpRequest& req, std::string_view path);
    void handle_tokenize(const udf::pal::HttpRequest& req);
    [[nodiscard]] bool authorized(const udf::pal::HttpRequest& req) const;
    void handle_preflight(const udf::pal::HttpRequest& req);
    void submit(const udf::pal::HttpRequest& req, const std::shared_ptr<LoadedModelRuntime>& rt,
                ServeProtocol proto, const ParsedOpenAiRequest& parsed);
    void submit_cluster(const udf::pal::HttpRequest& req,
                        const std::shared_ptr<ClusterRuntime>& cluster, ServeProtocol proto,
                        const ParsedOpenAiRequest& parsed);

    void handle_event(const std::shared_ptr<LoadedModelRuntime>& rt, const ServeOutboundEv& ev);
    void handle_text_piece(ActiveRequest& ar, const std::string& piece);
    void emit_fragment(ActiveRequest& ar, std::string_view frag);
    void emit_reasoning(ActiveRequest& ar, std::string_view text);
    void emit_content_piece(ActiveRequest& ar, std::string_view text);
    void route_piece(ActiveRequest& ar, std::string_view piece);
    void finish_stream(ActiveRequest& ar, const char* finish_reason, const ServeOutboundEv& ev);
    void record_perf(const ActiveRequest& ar);
    [[nodiscard]] std::string receipt_json(const ActiveRequest& ar,
                                          std::uint32_t radix_reused) const;
    void erase_active(std::unordered_map<std::uint64_t, ActiveRequest>::iterator it);

    void send_json(std::uint64_t conn_id, int code, std::string_view status_text,
                   const std::string& body, bool keep_alive);
    void send_error(std::uint64_t conn_id, int code, std::string_view status_text,
                    std::string_view message, const char* type, bool keep_alive);
    /// Rejects a prompt that cannot fit the served window with `400
    /// context_length_exceeded`. Returns true when the request was answered.
    bool reject_context_overflow(const udf::pal::HttpRequest& req, std::size_t prompt_tokens,
                                 std::uint32_t limit);
    [[nodiscard]] std::string stream_headers(const LoadedModelRuntime& rt,
                                             std::uint8_t priority) const;
    [[nodiscard]] std::string stream_headers_cluster(const std::string& mode, std::uint32_t epoch,
                                                      const std::string& fidelity,
                                                      const std::string& reason,
                                                      std::uint8_t priority) const;
    [[nodiscard]] SystemTelemetry snapshot_telemetry() const;

    ModelSupervisor& supervisor_;
    udf::pal::IHttpServer* server_ = nullptr;
    udf::core::ToolWaitPolicy tool_wait_;
    std::string api_key_;
    std::string models_dir_;
    std::unique_ptr<ModelDownloader> downloader_;
    std::uint64_t next_req_id_ = 1;
    std::unordered_map<std::uint64_t, ActiveRequest> active_reqs_;
    std::unordered_map<std::uint64_t, std::uint64_t> conn_to_req_;
};

}  // namespace weft
