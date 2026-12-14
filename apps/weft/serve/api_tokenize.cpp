#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "serve/http_handler.hpp"

namespace weft {

namespace {

/// Reads `text`, `texts` and records whether `messages` is present from the JSON body.
struct TokenizeInput {
    bool has_text = false;
    bool has_messages = false;
    std::string text;
    std::vector<std::string> texts;
};

bool parse_tokenize_body(std::string_view body, TokenizeInput& out) {
    std::size_t p = skip_ws(body, 0);
    if (p >= body.size() || body[p] != '{') return false;
    ++p;
    while (p < body.size()) {
        p = skip_ws(body, p);
        if (p >= body.size()) return false;
        if (body[p] == '}') return true;
        if (body[p] == ',') {
            ++p;
            continue;
        }
        std::string key;
        if (!parse_json_string(body, p, key)) return false;
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') return false;
        p = skip_ws(body, p + 1);
        if (key == "text") {
            if (p < body.size() && body[p] == '"') {
                if (!parse_json_string(body, p, out.text)) return false;
                out.has_text = true;
            } else {
                p = skip_json_value(body, p);
            }
        } else if (key == "texts") {
            if (p >= body.size() || body[p] != '[') return false;
            ++p;
            while (p < body.size()) {
                p = skip_ws(body, p);
                if (p >= body.size()) return false;
                if (body[p] == ']') {
                    ++p;
                    break;
                }
                if (body[p] == ',') {
                    ++p;
                    continue;
                }
                if (body[p] != '"') {
                    p = skip_json_value(body, p);
                    continue;
                }
                std::string item;
                if (!parse_json_string(body, p, item)) return false;
                out.texts.push_back(std::move(item));
            }
        } else if (key == "messages") {
            out.has_messages = true;
            p = skip_json_value(body, p);
        } else {
            p = skip_json_value(body, p);
        }
    }
    return true;
}

}  // namespace

void WeftServeHandler::handle_tokenize(const udf::pal::HttpRequest& req) {
    std::shared_ptr<LoadedModelRuntime> rt = supervisor_.current();
    std::shared_ptr<ClusterRuntime> cluster;
    const udf::core::BpeTokenizer* tokenizer = nullptr;
    std::string model_id;
    udf::core::ChatTemplateKind chat_kind = udf::core::ChatTemplateKind::ChatML;
    bool thinking = false;
    if (rt) {
        tokenizer = &rt->tokenizer();
        model_id = rt->model_id();
        chat_kind = rt->chat_kind();
        thinking = rt->has_thinking();
    } else if ((cluster = supervisor_.cluster()) && cluster->tokenizer()) {
        tokenizer = cluster->tokenizer();
        model_id = cluster->model_id();
        chat_kind = cluster->chat_kind();
    }
    if (!tokenizer) {
        send_error(req.conn_id, 503, "Service Unavailable",
                   "no model loaded; POST /v1/models/load first", "service_unavailable",
                   req.keep_alive);
        return;
    }
    if (!json_body_is_object(req.body)) {
        send_error(req.conn_id, 400, "Bad Request", "Request body must be a JSON object",
                   "invalid_request_error", req.keep_alive);
        return;
    }
    TokenizeInput input;
    if (!parse_tokenize_body(req.body, input)) {
        send_error(req.conn_id, 400, "Bad Request", "Invalid JSON body",
                   "invalid_request_error", req.keep_alive);
        return;
    }

    std::vector<std::size_t> counts;
    if (!input.texts.empty()) {
        counts.reserve(input.texts.size());
        for (const auto& text : input.texts) {
            const auto enc = tokenizer->encode(text, true);
            if (!enc.ok()) {
                send_error(req.conn_id, 400, "Bad Request", "Failed to tokenize text",
                           "invalid_request_error", req.keep_alive);
                return;
            }
            counts.push_back(enc.value().size());
        }
    } else if (input.has_text) {
        const auto enc = tokenizer->encode(input.text, true);
        if (!enc.ok()) {
            send_error(req.conn_id, 400, "Bad Request", "Failed to tokenize text",
                       "invalid_request_error", req.keep_alive);
            return;
        }
        counts.push_back(enc.value().size());
    } else if (input.has_messages) {
        ParsedOpenAiRequest parsed;
        if (!parse_openai_request(req.body, true, chat_kind, parsed, thinking)) {
            send_error(req.conn_id, 400, "Bad Request",
                       parsed.error_msg.empty() ? "Invalid messages" : parsed.error_msg,
                       "invalid_request_error", req.keep_alive);
            return;
        }
        const auto enc = tokenizer->encode(parsed.prompt_text, true);
        if (!enc.ok()) {
            send_error(req.conn_id, 400, "Bad Request", "Failed to tokenize messages",
                       "invalid_request_error", req.keep_alive);
            return;
        }
        counts.push_back(enc.value().size());
    } else {
        send_error(req.conn_id, 400, "Bad Request", "Missing text, texts or messages",
                   "invalid_request_error", req.keep_alive);
        return;
    }

    std::size_t total = 0;
    std::string body = "{\"counts\":[";
    for (std::size_t i = 0; i < counts.size(); ++i) {
        if (i) body += ',';
        body += std::to_string(counts[i]);
        total += counts[i];
    }
    body += "],\"total\":";
    body += std::to_string(total);
    body += ",\"model\":\"";
    body += json_escape(model_id);
    body += "\"}";
    send_json(req.conn_id, 200, "OK", body, req.keep_alive);
}

}  // namespace weft
