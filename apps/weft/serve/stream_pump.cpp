#include <string>
#include <string_view>

#include "serve/http_handler.hpp"

namespace weft {

void WeftServeHandler::emit_fragment(ActiveRequest& ar, std::string_view frag) {
    if (frag.empty()) return;
    ar.full_text.append(frag);
    if (!ar.stream) return;

    StreamIds ids;
    ids.request_id = ar.request_id;
    ids.created_ts = ar.created_ts;
    ids.model = ar.rt ? std::string_view(ar.rt->model_id()) : std::string_view(ar.model_id_text);
    ids.message_id = ar.message_id;
    ids.is_chat = (ar.proto == ServeProtocol::OpenAiChat);

    std::string payload;
    switch (ar.proto) {
        case ServeProtocol::OpenAiChat:
        case ServeProtocol::OpenAiCompletion:
            payload = sse_event(openai_stream_chunk(ids, frag, false, nullptr));
            break;
        case ServeProtocol::AnthropicMessages:
            payload = anthropic_stream_text(ids, frag);
            break;
        case ServeProtocol::Responses:
            payload = responses_stream_text(ids, frag);
            break;
    }
    if (!payload.empty()) server_->send_response_bytes(ar.conn_id, wrap_http_chunk(payload), false);
}

void WeftServeHandler::route_piece(ActiveRequest& ar, std::string_view piece) {
    if (piece.empty()) return;
    if (!ar.tools_enabled && !ar.reasoner.enabled()) {
        emit_fragment(ar, piece);
        return;
    }

    ar.scratch_a.clear();
    ar.scratch_b.clear();
    if (ar.reasoner.enabled()) {
        ar.reasoner.push(piece, ar.scratch_a, ar.scratch_b);
        if (!ar.scratch_b.empty()) {
            ar.reasoning_text += ar.scratch_b;
            if (ar.stream && ar.proto == ServeProtocol::OpenAiChat) {
                StreamIds ids;
                ids.request_id = ar.request_id;
                ids.created_ts = ar.created_ts;
                ids.model = ar.rt ? std::string_view(ar.rt->model_id())
                                  : std::string_view(ar.model_id_text);
                ids.message_id = ar.message_id;
                ids.is_chat = true;
                server_->send_response_bytes(
                    ar.conn_id, wrap_http_chunk(sse_event(openai_reasoning_chunk(ids, ar.scratch_b))),
                    false);
            }
        }
    } else {
        ar.scratch_a.assign(piece);
    }

    if (!ar.tools_enabled) {
        emit_fragment(ar, ar.scratch_a);
        return;
    }
    ar.tool_args.reserve(ar.tool_args.size() + ar.scratch_a.size());
    ar.scratch_b.clear();
    ar.scratch_c.clear();
    ar.tool_splitter.push(ar.scratch_a, ar.scratch_b, ar.scratch_c);

    // A checkpoint that printed the call as prose still gets it executed: the salvage
    // stage holds back a fenced/bare JSON candidate and either promotes it to a call or
    // replays it verbatim, so nothing leaks into the visible answer.
    ar.scratch_d.clear();
    ar.scratch_a.clear();  // held back by the salvage stage, so nothing may survive here
    ar.salvage.push(ar.scratch_b, ar.scratch_a, ar.scratch_d);
    ar.tool_args.append(ar.scratch_c);
    ar.tool_args.append(ar.scratch_d);
    emit_fragment(ar, ar.scratch_a);
}

}  // namespace weft
