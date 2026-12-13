#include "serve/api_anthropic.hpp"

#include <cstdlib>
#include <sstream>
#include <vector>

#include "serve/json_util.hpp"
#include "serve/sse_codec.hpp"

namespace weft {

namespace {

struct Block {
    std::string role;
    std::string text;
};

/// Parses a content value that is either a string or an array of `{"type","text"}`.
void parse_content_value(std::string_view body, std::size_t& p, std::string& out) {
    out.clear();
    if (p >= body.size()) return;
    if (body[p] == '"') {
        (void)parse_json_string(body, p, out);
        return;
    }
    if (body[p] != '[') {
        p = skip_json_value(body, p);
        return;
    }
    ++p;
    while (p < body.size()) {
        p = skip_ws(body, p);
        if (body[p] == ']') {
            ++p;
            return;
        }
        if (body[p] == ',') {
            ++p;
            continue;
        }
        if (body[p] != '{') {
            p = skip_json_value(body, p);
            continue;
        }
        ++p;
        std::string type;
        std::string text;
        while (p < body.size()) {
            p = skip_ws(body, p);
            if (body[p] == '}') {
                ++p;
                break;
            }
            if (body[p] == ',') {
                ++p;
                continue;
            }
            std::string mk;
            if (!parse_json_string(body, p, mk)) return;
            p = skip_ws(body, p);
            if (p < body.size() && body[p] == ':') p = skip_ws(body, p + 1);
            if (mk == "type" && p < body.size() && body[p] == '"') {
                (void)parse_json_string(body, p, type);
            } else if (mk == "text" && p < body.size() && body[p] == '"') {
                (void)parse_json_string(body, p, text);
            } else {
                p = skip_json_value(body, p);
            }
        }
        if (type.empty() || type == "text") out.append(text);
    }
}

}  // namespace

bool parse_anthropic_request(std::string_view body, udf::core::ChatTemplateKind chat_kind,
                             ParsedOpenAiRequest& out) {
    out.is_chat = true;
    std::size_t p = skip_ws(body, 0);
    if (p >= body.size() || body[p] != '{') {
        out.error_msg = "Request body must be a JSON object";
        return false;
    }
    ++p;

    std::vector<Block> messages;
    std::string system;
    out.max_tokens = 0;

    while (p < body.size()) {
        p = skip_ws(body, p);
        if (p < body.size() && body[p] == '}') break;
        if (p < body.size() && body[p] == ',') {
            ++p;
            continue;
        }
        std::string key;
        if (!parse_json_string(body, p, key)) {
            out.error_msg = "Malformed JSON key";
            return false;
        }
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') {
            out.error_msg = "Expected ':' after JSON key";
            return false;
        }
        p = skip_ws(body, p + 1);

        if (key == "system") {
            parse_content_value(body, p, system);
        } else if (key == "max_tokens" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.max_tokens = static_cast<std::uint32_t>(
                std::strtoul(std::string(body.substr(p, end_v - p)).c_str(), nullptr, 10));
            p = end_v;
        } else if (key == "stream" && p < body.size()) {
            if (body.substr(p, 4) == "true") {
                out.stream = true;
                p += 4;
            } else if (body.substr(p, 5) == "false") {
                out.stream = false;
                p += 5;
            } else {
                p = skip_json_value(body, p);
            }
        } else if (key == "temperature" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.temperature = std::strtof(std::string(body.substr(p, end_v - p)).c_str(), nullptr);
            p = end_v;
        } else if (key == "top_p" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.top_p = std::strtof(std::string(body.substr(p, end_v - p)).c_str(), nullptr);
            p = end_v;
        } else if (key == "top_k" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.top_k = static_cast<std::uint32_t>(
                std::strtoul(std::string(body.substr(p, end_v - p)).c_str(), nullptr, 10));
            p = end_v;
        } else if (key == "stop_sequences" && p < body.size() && body[p] == '[') {
            ++p;
            while (p < body.size()) {
                p = skip_ws(body, p);
                if (body[p] == ']') {
                    ++p;
                    break;
                }
                if (body[p] == ',') {
                    ++p;
                    continue;
                }
                if (body[p] == '"') {
                    std::string s;
                    if (parse_json_string(body, p, s) && !s.empty()) {
                        out.stop_strings.push_back(std::move(s));
                    }
                } else {
                    p = skip_json_value(body, p);
                }
            }
        } else if (key == "messages" && p < body.size() && body[p] == '[') {
            ++p;
            while (p < body.size()) {
                p = skip_ws(body, p);
                if (body[p] == ']') {
                    ++p;
                    break;
                }
                if (body[p] == ',') {
                    ++p;
                    continue;
                }
                if (body[p] != '{') {
                    p = skip_json_value(body, p);
                    continue;
                }
                ++p;
                Block block;
                while (p < body.size()) {
                    p = skip_ws(body, p);
                    if (body[p] == '}') {
                        ++p;
                        break;
                    }
                    if (body[p] == ',') {
                        ++p;
                        continue;
                    }
                    std::string mk;
                    if (!parse_json_string(body, p, mk)) break;
                    p = skip_ws(body, p);
                    if (p < body.size() && body[p] == ':') p = skip_ws(body, p + 1);
                    if (mk == "role" && p < body.size() && body[p] == '"') {
                        (void)parse_json_string(body, p, block.role);
                    } else if (mk == "content") {
                        parse_content_value(body, p, block.text);
                    } else {
                        p = skip_json_value(body, p);
                    }
                }
                if (!block.role.empty()) messages.push_back(std::move(block));
            }
        } else {
            p = skip_json_value(body, p);
        }
    }

    if (messages.empty()) {
        out.error_msg = "Missing or empty 'messages' array";
        return false;
    }
    if (out.max_tokens == 0U) out.max_tokens = 512U;

    std::vector<udf::core::ChatMessage> rendered;
    rendered.reserve(messages.size() + 1);
    if (!system.empty()) rendered.push_back(udf::core::ChatMessage{"system", system});
    for (const auto& m : messages) {
        rendered.push_back(udf::core::ChatMessage{m.role, m.text});
    }
    out.prompt_text = udf::core::render_chat_prompt(chat_kind, rendered, system);
    return true;
}

std::string anthropic_stream_start(const StreamIds& ids, std::uint32_t input_tokens) {
    std::ostringstream start;
    start << "{\"type\":\"message_start\",\"message\":{\"id\":\"" << json_escape(ids.message_id)
          << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
          << json_escape(ids.model) << "\",\"content\":[],\"stop_reason\":null,"
          << "\"usage\":{\"input_tokens\":" << input_tokens << ",\"output_tokens\":0}}}";

    std::string out = sse_event_named("message_start", start.str());
    out += sse_event_named(
        "content_block_start",
        "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
    return out;
}

std::string anthropic_stream_text(const StreamIds&, std::string_view text) {
    if (text.empty()) return {};
    std::string payload = "{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"";
    payload += json_escape(text);
    payload += "\"}}";
    return sse_event_named("content_block_delta", payload);
}

std::string anthropic_stream_stop(const StreamIds&, const char* stop_reason,
                                  std::uint32_t output_tokens) {
    std::string out =
        sse_event_named("content_block_stop", "{\"type\":\"content_block_stop\",\"index\":0}");

    std::string delta = "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"";
    delta += stop_reason;
    delta += "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":";
    delta += std::to_string(output_tokens);
    delta += "}}";
    out += sse_event_named("message_delta", delta);
    out += sse_event_named("message_stop", "{\"type\":\"message_stop\"}");
    return out;
}

std::string anthropic_message_body(const StreamIds& ids, std::string_view text,
                                   const char* stop_reason, const UsageTotals& usage) {
    std::ostringstream oss;
    oss << "{\"id\":\"" << json_escape(ids.message_id) << "\",\"type\":\"message\","
        << "\"role\":\"assistant\",\"model\":\"" << json_escape(ids.model)
        << "\",\"content\":[{\"type\":\"text\",\"text\":\"" << json_escape(text) << "\"}],"
        << "\"stop_reason\":\"" << stop_reason << "\",\"stop_sequence\":null,"
        << "\"usage\":{\"input_tokens\":" << usage.prompt_tokens
        << ",\"output_tokens\":" << usage.completion_tokens << "}}";
    return oss.str();
}

}  // namespace weft
