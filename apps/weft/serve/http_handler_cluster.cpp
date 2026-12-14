// ClusterHead request submission: everything here runs on the HTTP reactor thread
// and must never block. Tokenisation is local and cheap; the pipeline itself runs on
// the ClusterRuntime worker, which pushes the same StepEvents the local engine does,
// so closing a stream needs no special case.

#include <ctime>
#include <string>
#include <utility>

#include "serve/http_handler.hpp"

#include <vector>

namespace weft {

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

void WeftServeHandler::submit_cluster(const udf::pal::HttpRequest& req,
                                      const std::shared_ptr<ClusterRuntime>& cluster,
                                      ServeProtocol proto, const ParsedOpenAiRequest& parsed) {
    const auto* tokenizer = cluster->tokenizer();
    if (!tokenizer) {
        send_error(req.conn_id, 503, "Service Unavailable", "cluster session is not ready",
                   "service_unavailable", req.keep_alive);
        return;
    }
    auto enc = tokenizer->encode(parsed.prompt_text, true);
    if (!enc.ok() || enc.value().empty()) {
        send_error(req.conn_id, 400, "Bad Request", "Failed to tokenize prompt",
                   "invalid_request_error", req.keep_alive);
        return;
    }
    if (reject_context_overflow(req, enc.value().size(), cluster->options().max_seq_len)) {
        return;
    }

    const std::uint64_t rid = next_req_id_++;
    ClusterRuntime::Job job;
    job.rid = rid;
    job.prompt = std::move(enc.value());
    job.max_tokens = parsed.max_tokens;
    job.sampling.temperature = parsed.temperature;
    job.sampling.top_k = parsed.top_k;
    job.sampling.top_p = parsed.top_p;
    job.sampling.repetition_penalty = parsed.rep_penalty;
    job.sampling.seed = parsed.seed;
    job.sampling.vocab_limit = static_cast<std::uint32_t>(tokenizer->vocab_id_limit());
    const std::uint32_t prompt_tokens = static_cast<std::uint32_t>(job.prompt.size());

    ActiveRequest ar;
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
    ar.decoder = udf::core::BpeTokenizer::StreamingDecoder(tokenizer, true);
    ar.think_open_id = tokenizer->token_id("<think>");
    ar.think_close_id = tokenizer->token_id("</think>");
    ar.model_id_text = cluster->model_id();
    const auto stats = cluster->stats();
    ar.cluster_mode = stats.degraded ? "degraded" : "pp";
    ar.session_epoch = stats.session_epoch;
    if (stats.wire_codec == "int8") {
        ar.fidelity_text = "approx";
        ar.fidelity_reason = "int8_activations";
    }
    const auto chat_kind = cluster->chat_kind();
    if (proto == ServeProtocol::OpenAiChat || proto == ServeProtocol::AnthropicMessages) {
        ar.reasoner.reset(udf::core::ReasoningMarkers::ThinkTag);
        if (parsed.tools_requested) {
            ar.tools_enabled = true;
            switch (chat_kind) {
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
            std::vector<std::string> names;
            for (const auto& def : parsed.tools) {
                if (!def.name.empty()) names.push_back(def.name);
            }
            ar.salvage.reset(std::move(names));
        }
    }
    ar.message_id = (proto == ServeProtocol::AnthropicMessages ? "msg_" : "resp_") +
                    std::to_string(rid);
    ar.started_ms = now_ms();
    active_reqs_[rid] = std::move(ar);
    conn_to_req_[req.conn_id] = rid;

    if (parsed.stream) {
        const std::string headers =
            stream_headers_cluster(stats.degraded ? "degraded" : "pp", stats.session_epoch,
                                   stats.wire_codec == "int8" ? "approx" : "exact",
                                   stats.wire_codec == "int8" ? "int8_activations" : "",
                                   static_cast<std::uint8_t>(parsed.priority));
        server_->send_response_bytes(req.conn_id, headers, false);
        StreamIds ids;
        ids.request_id = rid;
        ids.created_ts = active_reqs_[rid].created_ts;
        ids.model = active_reqs_[rid].model_id_text;
        ids.message_id = active_reqs_[rid].message_id;
        ids.is_chat = (proto == ServeProtocol::OpenAiChat);
        std::string opening;
        switch (proto) {
            case ServeProtocol::OpenAiChat:
                opening = sse_event(openai_stream_chunk(ids, "", true, nullptr));
                break;
            case ServeProtocol::OpenAiCompletion:
                break;
            case ServeProtocol::AnthropicMessages:
                opening = anthropic_stream_start(ids, prompt_tokens);
                break;
            case ServeProtocol::Responses:
                opening = responses_stream_start(ids, prompt_tokens);
                break;
        }
        if (!opening.empty()) {
            server_->send_response_bytes(req.conn_id, wrap_http_chunk(opening), false);
        }
    }

    if (!cluster->enqueue(std::move(job))) {
        auto it = active_reqs_.find(rid);
        if (it != active_reqs_.end()) erase_active(it);
        send_error(req.conn_id, 503, "Service Unavailable", "cluster queue full",
                   "rate_limit_error", false);
    }
}

std::string WeftServeHandler::stream_headers_cluster(const std::string& mode, std::uint32_t epoch,
                                                     const std::string& fidelity,
                                                     const std::string& reason,
                                                     std::uint8_t priority) const {
    std::string extra = "X-Weft-Fidelity: ";
    extra += fidelity;
    extra += "\r\n";
    if (!reason.empty()) {
        extra += "X-Weft-Fidelity-Reason: ";
        extra += reason;
        extra += "\r\n";
    }
    extra += "X-Weft-Priority: ";
    extra += priority_name(static_cast<udf::core::RequestPriority>(priority));
    extra += "\r\nX-Weft-Cluster-Mode: ";
    extra += mode;
    extra += "\r\nX-Weft-Session-Epoch: ";
    extra += std::to_string(epoch);
    extra += "\r\n";
    return make_http_sse_headers(true, extra);
}

}  // namespace weft
