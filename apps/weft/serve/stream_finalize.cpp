#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

#include "serve/http_handler.hpp"

namespace weft {

namespace {

const char* protocol_reason(ServeProtocol proto, const char* finish_reason) {
    if (proto == ServeProtocol::AnthropicMessages) {
        return std::strcmp(finish_reason, "length") == 0 ? "max_tokens" : "end_turn";
    }
    return finish_reason;
}

const char* priority_name(udf::core::RequestPriority p) {
    switch (p) {
        case udf::core::RequestPriority::Interactive: return "interactive";
        case udf::core::RequestPriority::Background: return "background";
        case udf::core::RequestPriority::Agent: break;
    }
    return "agent";
}

const char* protocol_name(ServeProtocol proto) {
    switch (proto) {
        case ServeProtocol::OpenAiChat: return "openai_chat";
        case ServeProtocol::OpenAiCompletion: return "openai_completion";
        case ServeProtocol::AnthropicMessages: return "anthropic_messages";
        case ServeProtocol::Responses: return "responses";
    }
    return "openai_chat";
}

bool is_blank_text(std::string_view text) {
    for (const char c : text) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
    }
    return true;
}

}  // namespace

std::string WeftServeHandler::receipt_json(const ActiveRequest& ar,
                                          std::uint32_t radix_reused) const {
    const double ttft = (ar.first_token_ms > 0.0 && ar.started_ms > 0.0)
                            ? ar.first_token_ms - ar.started_ms
                            : 0.0;
    const double decode_ms =
        (ar.first_token_ms > 0.0) ? (now_ms() - ar.first_token_ms) : 0.0;
    const double tps = (ar.emitted > 0U && decode_ms > 1.0)
                           ? static_cast<double>(ar.emitted) * 1000.0 / decode_ms
                           : 0.0;
    const char* fidelity = ar.rt ? udf::core::fidelity_mode_name(ar.rt->fidelity().mode)
                                 : (ar.fidelity_text.empty() ? "exact" : ar.fidelity_text.c_str());
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "{\"ttft_ms\":%.2f,\"tok_s\":%.2f,\"radix_reused\":%u,\"fidelity\":\"%s\"}",
                  ttft, tps, radix_reused, fidelity);
    return std::string(buf);
}

void WeftServeHandler::finish_stream(ActiveRequest& ar, const char* finish_reason,
                                     const ServeOutboundEv& ev) {
    ar.scratch_a.clear();
    ar.scratch_b.clear();
    if (ar.reasoner.enabled()) {
        ar.reasoner.finish(ar.scratch_a, ar.scratch_b);
        if (!ar.scratch_b.empty()) emit_reasoning(ar, ar.scratch_b);
        if (!ar.scratch_a.empty()) emit_content_piece(ar, ar.scratch_a);
        ar.scratch_a.clear();
    }
    std::vector<ToolCall> calls;
    const std::vector<ToolCall>* calls_ptr = nullptr;
    if (ar.tools_enabled) {
        ar.scratch_a.clear();
        ar.scratch_c.clear();
        ar.tool_splitter.finish(ar.scratch_a, ar.scratch_c);
        ar.tool_args += ar.scratch_c;
        ar.scratch_d.clear();
        ar.scratch_b.clear();
        ar.salvage.finish(ar.scratch_b, ar.scratch_d);
        ar.tool_args += ar.scratch_d;
        ar.scratch_a += ar.scratch_b;
        if (!ar.scratch_a.empty()) emit_fragment(ar, ar.scratch_a);
        if (ar.tool_splitter.saw_call() || ar.salvage.saw_call()) {
            (void)extract_tool_calls(ar.tool_args, calls);
        }
        // Fallback for checkpoints that answer with the bare JSON object instead of the
        // documented marker: only for the non-streaming body, where nothing was flushed.
        if (calls.empty() && !ar.stream) {
            std::size_t begin = ar.full_text.find_first_not_of(" \n\r\t");
            if (begin != std::string::npos &&
                (ar.full_text[begin] == '{' || ar.full_text[begin] == '[')) {
                (void)extract_tool_calls(std::string_view(ar.full_text).substr(begin), calls);
            }
        }
    }

    // Safety net for thinking models truncated inside `<think>` (or emitting only
    // reasoning): never hand a client an empty visible answer when reasoning exists.
    const bool thinking_open = ar.reasoner.enabled() && ar.reasoner.in_reasoning();
    bool fallback_reasoning = false;
    if (calls.empty() && is_blank_text(ar.full_text) && !is_blank_text(ar.reasoning_text)) {
        fallback_reasoning = true;
        if (ar.stream) {
            emit_fragment(ar, ar.reasoning_text);
        } else {
            ar.full_text = ar.reasoning_text;
        }
    }

    UsageTotals usage;
    usage.prompt_tokens = ev.prompt_tokens != 0U ? ev.prompt_tokens
                                                 : static_cast<std::uint32_t>(0);
    usage.completion_tokens = ev.generated_tokens;
    usage.cached_tokens = ev.prefix_cached_tokens;

    StreamIds ids;
    ids.request_id = ar.request_id;
    ids.created_ts = ar.created_ts;
    ids.message_id = ar.message_id;
    ids.is_chat = (ar.proto == ServeProtocol::OpenAiChat);
    if (ar.rt) ids.model = ar.rt->model_id();
    else if (!ar.model_id_text.empty()) ids.model = ar.model_id_text;

    if (!calls.empty() && ar.rt) {
        // Tool-wait-aware KV parking: keep fast local tool session suffixes hot;
        // demote slow build/test suffixes so shared prefixes stay resident.
        const bool slow = tool_wait_.is_slow(calls.front().name);
        const auto hint = slow ? udf::core::ToolRetentionHint::DemoteSlow
                               : udf::core::ToolRetentionHint::ProtectFast;
        ar.rt->push_tool_hint(ar.request_id, static_cast<std::uint32_t>(hint));
        ar.rt->wake_engine();
    }
    if (!calls.empty()) calls_ptr = &calls;
    const char* reason = calls_ptr ? "tool_calls" : protocol_reason(ar.proto, finish_reason);
    const std::uint64_t conn = ar.conn_id;
    const bool keep_alive = ar.keep_alive;

    {
        const double now = now_ms();
        const double ttft = (ar.first_token_ms > 0.0 && ar.started_ms > 0.0)
                                ? ar.first_token_ms - ar.started_ms
                                : 0.0;
        const double decode_ms =
            (ar.first_token_ms > 0.0) ? (now - ar.first_token_ms) : 0.0;
        const double tps = (ar.emitted > 0U && decode_ms > 1.0)
                               ? static_cast<double>(ar.emitted) * 1000.0 / decode_ms
                               : 0.0;
        const std::uint32_t logged_prompt =
            ev.prompt_tokens != 0U ? ev.prompt_tokens : ar.prompt_tokens;
        const char* model = ar.rt ? ar.rt->model_id().c_str()
                                  : (ar.model_id_text.empty() ? "" : ar.model_id_text.c_str());
        std::fprintf(
            stderr,
            "[weft serve] request id=%llu proto=%s model=%s stream=%d prompt_tokens=%u "
            "cached_tokens=%u completion_tokens=%u finish_reason=%s ttft_ms=%.1f "
            "decode_tok_s=%.2f content_chars=%zu reasoning_chars=%zu tool_calls=%zu "
            "thinking_open=%d thinking_clamped=%d fallback=%d\n",
            static_cast<unsigned long long>(ar.request_id), protocol_name(ar.proto), model,
            ar.stream ? 1 : 0, logged_prompt, ev.prefix_cached_tokens, ev.generated_tokens,
            reason, ttft, tps, ar.full_text.size(), ar.reasoning_text.size(),
            calls.size(),
            thinking_open ? 1 : 0, ev.thinking_clamped ? 1 : 0, fallback_reasoning ? 1 : 0);
        std::fflush(stderr);
    }

    const std::string receipt = receipt_json(ar, ev.prefix_cached_tokens);
    if (ar.stream) {
        std::string tail;
        switch (ar.proto) {
            case ServeProtocol::OpenAiChat:
            case ServeProtocol::OpenAiCompletion:
                if (calls_ptr) {
                    tail.clear();
                    for (std::size_t i = 0; i < calls_ptr->size(); ++i) {
                        tail += sse_event(openai_tool_call_chunk(ids, (*calls_ptr)[i], i));
                    }
                    tail += sse_event(
                        openai_stream_chunk(ids, "", false, "tool_calls", receipt.c_str()));
                } else {
                    tail = sse_event(
                        openai_stream_chunk(ids, "", false, finish_reason, receipt.c_str()));
                }
                if (ar.include_usage) {
                    tail += sse_event(openai_usage_chunk(ids, usage));
                }
                tail += sse_done();
                break;
            case ServeProtocol::AnthropicMessages:
                tail = calls_ptr ? anthropic_tool_stop(ids, calls_ptr->front(), usage)
                                 : anthropic_stream_stop(ids, reason, usage.completion_tokens);
                break;
            case ServeProtocol::Responses:
                tail = responses_stream_stop(ids, ar.full_text, usage, calls_ptr);
                break;
        }
        // The chunked terminator must stay outside the chunk payload, otherwise the
        // browser sees ERR_INCOMPLETE_CHUNKED_ENCODING instead of a clean end of body.
        (void)keep_alive;
        server_->send_response_bytes(conn, wrap_http_chunk(tail) + "0\r\n\r\n", true);
    } else {
        std::string body;
        switch (ar.proto) {
            case ServeProtocol::OpenAiChat:
            case ServeProtocol::OpenAiCompletion:
                body = openai_completion_body_ex(
                    ids, calls_ptr ? std::string_view{} : std::string_view(ar.full_text), reason,
                    usage, ar.reasoning_text, calls_ptr, receipt.c_str());
                break;
            case ServeProtocol::AnthropicMessages:
                body = calls_ptr
                           ? anthropic_tool_body(ids, std::string_view{}, calls_ptr->front(), usage)
                           : anthropic_message_body(ids, ar.full_text, reason, usage);
                break;
            case ServeProtocol::Responses:
                body = responses_body(ids, calls_ptr ? std::string_view{} : std::string_view(ar.full_text),
                                      usage, calls_ptr);
                break;
        }
        std::string extra = "X-Weft-Fidelity: ";
        extra += ar.rt ? udf::core::fidelity_mode_name(ar.rt->fidelity().mode)
                       : (ar.fidelity_text.empty() ? "exact" : ar.fidelity_text.c_str());
        if (!ar.fidelity_reason.empty()) {
            extra += "\r\nX-Weft-Fidelity-Reason: ";
            extra += ar.fidelity_reason;
        }
        extra += "\r\nX-Weft-Priority: ";
        extra += priority_name(ar.priority);
        extra += "\r\nX-Weft-Cluster-Mode: ";
        extra += ar.cluster_mode.empty() ? "single" : ar.cluster_mode;
        if (!ar.cluster_mode.empty()) {
            extra += "\r\nX-Weft-Session-Epoch: ";
            extra += std::to_string(ar.session_epoch);
        }
        extra += "\r\n";
        server_->send_response_bytes(
            conn, make_http_json_response(200, "OK", body, keep_alive, extra), !keep_alive);
    }

    const std::uint64_t rid = ar.request_id;
    auto it = active_reqs_.find(rid);
    if (it != active_reqs_.end()) {
        if (it->second.rt) it->second.rt->unregister_request(rid);
        conn_to_req_.erase(conn);
        active_reqs_.erase(it);
    }
}

}  // namespace weft
