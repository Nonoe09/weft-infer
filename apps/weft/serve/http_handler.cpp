#include "serve/http_handler.hpp"

#include <algorithm>
#include <cstring>
#include <ctime>

namespace weft {

namespace {

/// Names the request declared; the salvage stage promotes nothing outside this list.
std::vector<std::string> tool_whitelist(const ParsedOpenAiRequest& parsed) {
    std::vector<std::string> names;
    names.reserve(parsed.tools.size());
    for (const auto& def : parsed.tools) {
        if (!def.name.empty()) names.push_back(def.name);
    }
    return names;
}

}  // namespace

namespace {

const char* priority_name(udf::core::RequestPriority p) {
    switch (p) {
        case udf::core::RequestPriority::Interactive: return "interactive";
        case udf::core::RequestPriority::Background: return "background";
        case udf::core::RequestPriority::Agent: break;
    }
    return "agent";
}

}  // namespace

void WeftServeHandler::send_json(std::uint64_t conn_id, int code, std::string_view status_text,
                                 const std::string& body, bool keep_alive) {
    server_->send_response_bytes(conn_id,
                                 make_http_json_response(code, status_text, body, keep_alive),
                                 !keep_alive);
}

void WeftServeHandler::send_error(std::uint64_t conn_id, int code, std::string_view status_text,
                                  std::string_view message, const char* type, bool keep_alive) {
    send_json(conn_id, code, status_text, error_json(message, type), keep_alive);
}

bool WeftServeHandler::reject_context_overflow(const udf::pal::HttpRequest& req,
                                               std::size_t prompt_tokens,
                                               std::uint32_t limit) {
    if (limit == 0 || prompt_tokens + 1U <= limit) return false;
    std::string body = "{\"error\":{\"message\":\"prompt has ";
    body += std::to_string(prompt_tokens);
    body += " tokens but the served context window is ";
    body += std::to_string(limit);
    body += " (prompt + 1 generated token must fit); raise max_seq_len or shorten the "
            "prompt\",\"type\":\"invalid_request_error\",\"code\":"
            "\"context_length_exceeded\",\"param\":\"messages\",\"prompt_tokens\":";
    body += std::to_string(prompt_tokens);
    body += ",\"context_length\":";
    body += std::to_string(limit);
    body += "}}";
    send_json(req.conn_id, 400, "Bad Request", body, req.keep_alive);
    return true;
}

namespace {

bool constant_time_equal(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    }
    return diff == 0;
}

}  // namespace

bool WeftServeHandler::authorized(const udf::pal::HttpRequest& req) const {
    if (api_key_.empty()) return true;
    const std::string_view bearer = req.header("authorization");
    if (bearer.size() > 7 && bearer.substr(0, 7) == "Bearer ") {
        if (constant_time_equal(bearer.substr(7), api_key_)) return true;
    }
    return constant_time_equal(req.header("x-api-key"), api_key_);
}

void WeftServeHandler::handle_preflight(const udf::pal::HttpRequest& req) {
    server_->send_response_bytes(
        req.conn_id,
        "HTTP/1.1 204 No Content\r\n" + std::string(kCorsHeaders) +
            "Content-Length: 0\r\nConnection: " +
            std::string(req.keep_alive ? "keep-alive" : "close") + "\r\n\r\n",
        !req.keep_alive);
}

void WeftServeHandler::on_http_request(const udf::pal::HttpRequest& req) {
    const std::string_view path =
        std::string_view(req.target).substr(0, req.target.find('?'));

    if (req.method == "OPTIONS") {
        handle_preflight(req);
        return;
    }

    // `/` and `/health` stay public: the console page itself cannot carry a header, and a
    // probe must work before credentials are configured.
    const bool protected_path = path.rfind("/v1/", 0) == 0;
    if (protected_path && !authorized(req)) {
        send_error(req.conn_id, 401, "Unauthorized", "Missing or invalid API key",
                   "authentication_error", req.keep_alive);
        return;
    }

    if (req.method == "GET" && (path == "/" || path == "/index.html")) {
        server_->send_response_bytes(
            req.conn_id,
            make_http_response(200, "OK", kHtmlContentType,
                               std::string_view(ui_index_html(), ui_index_html_size()),
                               req.keep_alive),
            !req.keep_alive);
        return;
    }

    if (req.method == "GET" && path == "/health") {
        send_json(req.conn_id, 200, "OK", build_health_json(snapshot_telemetry()),
                  req.keep_alive);
        return;
    }

    if (req.method == "GET" && path == "/v1/system/telemetry") {
        send_json(req.conn_id, 200, "OK", build_telemetry_json(snapshot_telemetry()),
                  req.keep_alive);
        return;
    }

    if (req.method == "GET" && path == "/v1/models") {
        std::uint32_t context_length = 0;
        std::uint32_t max_model_len = 0;
        if (auto rt = supervisor_.current()) {
            context_length = rt->context().max_seq_len;
            max_model_len = rt->context().model_max_context;
        }
        send_json(req.conn_id, 200, "OK",
                  openai_models_json(supervisor_.current_model_id(), context_length,
                                     max_model_len),
                  req.keep_alive);
        return;
    }

    if (req.method == "GET" && path == "/v1/system/recommend") {
        auto rt = supervisor_.current();
        const std::string profile = rt ? rt->profile_json() : std::string();
        const auto hw = udf::core::advisor_hardware_from_profile_json(profile);
        const auto report = udf::core::advise(hw);
        send_json(req.conn_id, 200, "OK", udf::core::advisor_report_to_json(report, false),
                  req.keep_alive);
        return;
    }

    if (const auto cluster = handle_cluster_request(req, supervisor_); cluster.handled) {
        send_json(req.conn_id, cluster.code, cluster.status_text, cluster.body, req.keep_alive);
        return;
    }

    if (const auto control = handle_control_request(req, supervisor_); control.handled) {
        send_json(req.conn_id, control.code, control.status_text, control.body, req.keep_alive);
        return;
    }

    handle_inference(req, path);
}

void WeftServeHandler::handle_inference(const udf::pal::HttpRequest& req,
                                        std::string_view path) {
    if (req.method != "POST") {
        send_error(req.conn_id, 404, "Not Found", "Not found", "not_found", req.keep_alive);
        return;
    }

    auto rt = supervisor_.current();
    auto cluster = supervisor_.cluster();
    const auto chat_kind = rt ? rt->chat_kind()
                              : (cluster ? cluster->chat_kind()
                                         : udf::core::ChatTemplateKind::ChatML);
    ServeProtocol proto = ServeProtocol::OpenAiChat;
    ParsedOpenAiRequest parsed;
    bool ok = false;

    if (path == "/v1/chat/completions") {
        proto = ServeProtocol::OpenAiChat;
        ok = parse_openai_request(req.body, true, chat_kind, parsed);
    } else if (path == "/v1/completions") {
        proto = ServeProtocol::OpenAiCompletion;
        ok = parse_openai_request(req.body, false, chat_kind, parsed);
    } else if (path == "/v1/messages") {
        proto = ServeProtocol::AnthropicMessages;
        ok = parse_anthropic_request(req.body, chat_kind, parsed);
    } else if (path == "/v1/responses") {
        proto = ServeProtocol::Responses;
        ok = parse_responses_request(req.body, chat_kind, parsed);
    } else {
        send_error(req.conn_id, 404, "Not Found", "Not found", "not_found", req.keep_alive);
        return;
    }

    if (!ok) {
        send_error(req.conn_id, 400, "Bad Request",
                   parsed.error_msg.empty() ? "Invalid request" : parsed.error_msg,
                   "invalid_request_error", req.keep_alive);
        return;
    }

    if (!rt && !cluster) {
        const ModelState state = supervisor_.state();
        const char* message = state == ModelState::Loading ? "model loading"
                              : state == ModelState::Failed
                                  ? "model failed to load; see /v1/system/telemetry"
                                  : "no model loaded; POST /v1/models/load first";
        send_error(req.conn_id, 503, "Service Unavailable", message, "service_unavailable",
                   req.keep_alive);
        return;
    }
    if (cluster) {
        submit_cluster(req, cluster, proto, parsed);
        return;
    }
    submit(req, rt, proto, parsed);
}

void WeftServeHandler::submit(const udf::pal::HttpRequest& req,
                              const std::shared_ptr<LoadedModelRuntime>& rt,
                              ServeProtocol proto, const ParsedOpenAiRequest& parsed) {
    auto enc = rt->tokenizer().encode(parsed.prompt_text, true);
    if (!enc.ok() || enc.value().empty()) {
        send_error(req.conn_id, 400, "Bad Request", "Failed to tokenize prompt",
                   "invalid_request_error", req.keep_alive);
        return;
    }
    if (reject_context_overflow(req, enc.value().size(), rt->context().max_seq_len)) return;

    const std::int32_t slot = rt->acquire_payload_slot();
    if (slot < 0) {
        send_error(req.conn_id, 503, "Service Unavailable",
                   "Server queue full or model draining", "rate_limit_error", req.keep_alive);
        return;
    }

    const std::uint64_t rid = next_req_id_++;
    auto& payload = rt->payload(static_cast<std::size_t>(slot));
    payload.spec.request_id = rid;
    payload.spec.prompt_tokens = std::move(enc.value());
    payload.spec.max_new_tokens = parsed.max_tokens;
    payload.spec.sampling.temperature = parsed.temperature;
    payload.spec.sampling.top_k = parsed.top_k;
    payload.spec.sampling.top_p = parsed.top_p;
    payload.spec.sampling.repetition_penalty = parsed.rep_penalty;
    payload.spec.sampling.seed = parsed.seed;
    payload.spec.sampling.vocab_limit =
        static_cast<std::uint32_t>(rt->tokenizer().vocab_id_limit());
    payload.spec.stop_token_ids.clear();
    payload.spec.priority = parsed.priority;

    rt->register_request(rid);
    if (!rt->push_enqueue(rid, static_cast<std::uint32_t>(slot))) {
        rt->unregister_request(rid);
        rt->release_payload_slot(static_cast<std::size_t>(slot));
        send_error(req.conn_id, 503, "Service Unavailable", "Engine ring full", "server_error",
                   req.keep_alive);
        return;
    }

    ActiveRequest ar;
    ar.rt = rt;
    ar.proto = proto;
    ar.request_id = rid;
    ar.conn_id = req.conn_id;
    ar.created_ts = static_cast<std::uint64_t>(std::time(nullptr));
    ar.stream = parsed.stream;
    ar.keep_alive = req.keep_alive;
    ar.priority = parsed.priority;
    ar.include_usage = parsed.include_usage;
    ar.last_emit_ms = now_ms();
    ar.stop_strings = parsed.stop_strings;
    for (const auto& s : ar.stop_strings) {
        ar.max_stop_len = std::max(ar.max_stop_len, s.size());
    }
    ar.decoder = udf::core::BpeTokenizer::StreamingDecoder(&rt->tokenizer(), true);
    if (proto == ServeProtocol::OpenAiChat || proto == ServeProtocol::AnthropicMessages) {
        ar.reasoner.reset(udf::core::ReasoningMarkers::ThinkTag);
        if (parsed.tools_requested) {
            ar.tools_enabled = true;
            switch (rt->chat_kind()) {
                case udf::core::ChatTemplateKind::Llama3:
                    ar.tool_splitter.reset(udf::core::ToolMarkerKind::LlamaPythonTag);
                    break;
                case udf::core::ChatTemplateKind::Mistral:
                    ar.tool_splitter.reset(udf::core::ToolMarkerKind::MistralToolCalls);
                    break;
                case udf::core::ChatTemplateKind::ChatML:
                case udf::core::ChatTemplateKind::Raw:
                    ar.tool_splitter.reset(udf::core::ToolMarkerKind::QwenToolCall);
                    break;
            }
            // Fenced / bare JSON is only promoted when its name is declared here.
            ar.salvage.reset(tool_whitelist(parsed));
        }
    }
    ar.message_id = (proto == ServeProtocol::AnthropicMessages ? "msg_" : "resp_") +
                    std::to_string(rid);
    ar.started_ms = now_ms();
    active_reqs_[rid] = std::move(ar);
    conn_to_req_[req.conn_id] = rid;

    StreamIds ids;
    ids.request_id = rid;
    ids.created_ts = active_reqs_[rid].created_ts;
    ids.model = rt->model_id();
    ids.message_id = active_reqs_[rid].message_id;
    ids.is_chat = (proto == ServeProtocol::OpenAiChat);

    if (parsed.stream) {
        const std::string headers = stream_headers(*rt, static_cast<std::uint8_t>(parsed.priority));
        server_->send_response_bytes(req.conn_id, headers, false);
        std::string opening;
        switch (proto) {
            case ServeProtocol::OpenAiChat:
                opening = sse_event(openai_stream_chunk(ids, "", true, nullptr));
                break;
            case ServeProtocol::OpenAiCompletion:
                break;
            case ServeProtocol::AnthropicMessages:
                opening = anthropic_stream_start(ids, static_cast<std::uint32_t>(
                                                           payload.spec.prompt_tokens.size()));
                break;
            case ServeProtocol::Responses:
                opening = responses_stream_start(ids, static_cast<std::uint32_t>(
                                                           payload.spec.prompt_tokens.size()));
                break;
        }
        if (!opening.empty()) {
            server_->send_response_bytes(req.conn_id, wrap_http_chunk(opening), false);
        }
    }
    rt->wake_engine();
}

std::string WeftServeHandler::stream_headers(const LoadedModelRuntime& rt,
                                             std::uint8_t priority) const {
    std::string extra = "X-Weft-Fidelity: ";
    extra += udf::core::fidelity_mode_name(rt.fidelity().mode);
    extra += "\r\nX-Weft-Priority: ";
    extra += priority_name(static_cast<udf::core::RequestPriority>(priority));
    extra += "\r\nX-Weft-Cluster-Mode: single\r\n";
    return make_http_sse_headers(true, extra);
}

void WeftServeHandler::on_reactor_tick() {
    for (const auto& rt : supervisor_.runtimes()) {
        ServeOutboundEv ev;
        while (rt->pop_event(ev)) {
            handle_event(rt, ev);
        }
    }
    if (auto cluster = supervisor_.cluster()) {
        ServeOutboundEv ev;
        while (cluster->pop_event(ev)) {
            handle_event(nullptr, ev);
        }
    }

    // Keep proxies and browsers from timing out during a long prefill: one SSE comment
    // frame every 5 s on every open stream that produced nothing.
    const double now = now_ms();
    for (auto& entry : active_reqs_) {
        ActiveRequest& ar = entry.second;
        if (!ar.stream || ar.conn_id == 0) continue;
        if (now - ar.last_emit_ms < 5000.0) continue;
        server_->send_response_bytes(ar.conn_id, wrap_http_chunk(": ping\n\n"), false);
        ar.last_emit_ms = now;
    }
}

void WeftServeHandler::on_connection_closed(std::uint64_t conn_id) {
    auto it = conn_to_req_.find(conn_id);
    if (it == conn_to_req_.end()) return;
    const std::uint64_t rid = it->second;
    conn_to_req_.erase(it);
    auto rit = active_reqs_.find(rid);
    if (rit == active_reqs_.end()) return;
    auto& ar = rit->second;
    if (ar.rt) {
        ar.rt->push_abort(rid);
        ar.rt->wake_engine();
    } else if (auto cluster = supervisor_.cluster()) {
        cluster->abort(rid);
    }
    erase_active(rit);
}

void WeftServeHandler::erase_active(
    std::unordered_map<std::uint64_t, ActiveRequest>::iterator it) {
    const std::uint64_t rid = it->first;
    const std::uint64_t conn = it->second.conn_id;
    if (it->second.rt) it->second.rt->unregister_request(rid);
    conn_to_req_.erase(conn);
    active_reqs_.erase(it);
}

void WeftServeHandler::handle_event(const std::shared_ptr<LoadedModelRuntime>& rt,
                                    const ServeOutboundEv& ev) {
    auto rit = active_reqs_.find(ev.request_id);
    if (rit == active_reqs_.end()) return;
    auto& ar = rit->second;

    if (ev.kind == udf::core::StepEventKind::Token) {
        if (ar.first_token_ms <= 0.0) ar.first_token_ms = now_ms();
        ++ar.emitted;
        handle_text_piece(ar, ar.decoder.push_token(ev.token_id));
        if (ar.aborted) finish_stream(ar, "stop", ev);
        return;
    }
    if (ev.kind == udf::core::StepEventKind::Finished) {
        handle_text_piece(ar, ar.decoder.flush());
        if (!ar.stop_pending.empty() && !ar.aborted) {
            emit_fragment(ar, ar.stop_pending);
            ar.stop_pending.clear();
        }
        record_perf(ar);
        const char* reason = (ev.stopped_by_eos || ar.aborted) ? "stop" : "length";
        finish_stream(ar, reason, ev);
        return;
    }
    if (ev.kind == udf::core::StepEventKind::Aborted) {
        erase_active(rit);
        return;
    }
    if (ev.kind == udf::core::StepEventKind::Error) {
        if (ar.stream) {
            server_->send_response_bytes(ar.conn_id,
                                         wrap_http_chunk("data: [DONE]\n\n") + "0\r\n\r\n", true);
        } else {
            send_error(ar.conn_id, 500, "Internal Server Error", ev.error_msg, "server_error",
                       false);
        }
        erase_active(rit);
        return;
    }
    (void)rt;
}

void WeftServeHandler::handle_text_piece(ActiveRequest& ar, const std::string& piece) {
    if (piece.empty() || ar.aborted) return;
    if (ar.stop_strings.empty()) {
        route_piece(ar, piece);
        return;
    }
    ar.stop_pending.append(piece);
    std::size_t best_pos = std::string::npos;
    for (const auto& s : ar.stop_strings) {
        const std::size_t pos = ar.stop_pending.find(s);
        if (pos != std::string::npos && pos < best_pos) best_pos = pos;
    }
    if (best_pos != std::string::npos) {
        route_piece(ar, std::string_view(ar.stop_pending.data(), best_pos));
        ar.stop_pending.clear();
        ar.aborted = true;
        if (ar.rt) {
            ar.rt->push_abort(ar.request_id);
            ar.rt->wake_engine();
        }
        return;
    }
    const std::size_t hold = (ar.max_stop_len > 0) ? (ar.max_stop_len - 1U) : 0U;
    if (ar.stop_pending.size() <= hold) return;
    std::size_t safe = ar.stop_pending.size() - hold;
    // Do not split a multi-byte UTF-8 sequence when holding tail bytes.
    while (safe > 0 &&
           (static_cast<unsigned char>(ar.stop_pending[safe]) & 0xC0U) == 0x80U) {
        --safe;
    }
    if (safe > 0) {
        route_piece(ar, std::string_view(ar.stop_pending.data(), safe));
        ar.stop_pending.erase(0, safe);
    }
}

void WeftServeHandler::record_perf(const ActiveRequest& ar) {
    if (ar.started_ms <= 0.0) return;
    const double now = now_ms();
    const double ttft = ar.first_token_ms > 0.0 ? ar.first_token_ms - ar.started_ms : 0.0;
    const double decode_ms = now - (ar.first_token_ms > 0.0 ? ar.first_token_ms : ar.started_ms);
    double tps = 0.0;
    double bw = 0.0;
    if (ar.emitted > 0U && decode_ms > 1.0) {
        tps = static_cast<double>(ar.emitted) * 1000.0 / decode_ms;
        if (ar.rt) {
            std::lock_guard<std::mutex> lk(ar.rt->health().mu);
            bw = tps * (ar.rt->health().active_step_mb / 1024.0);
        }
    }
    supervisor_.record_request(ttft, tps, bw);
}

}  // namespace weft
