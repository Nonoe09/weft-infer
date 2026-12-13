#include "serve/api_responses.hpp"

#include <cstdlib>
#include <sstream>
#include <vector>

#include "serve/json_util.hpp"
#include "serve/sse_codec.hpp"

namespace weft {

namespace {

/// Reads an `input` value: a plain string, or an array of `{"role","content"}`
/// items where `content` is a string or an array of text blocks.
void parse_input_value(std::string_view body, std::size_t& p,
                       std::vector<udf::core::ChatMessage>& turns) {
    if (p >= body.size()) return;
    if (body[p] == '"') {
        std::string text;
        if (parse_json_string(body, p, text) && !text.empty()) {
            turns.push_back(udf::core::ChatMessage{"user", std::move(text)});
        }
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
        udf::core::ChatMessage turn;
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
                (void)parse_json_string(body, p, turn.role);
            } else if (mk == "content") {
                if (p < body.size() && body[p] == '"') {
                    (void)parse_json_string(body, p, turn.content);
                } else if (p < body.size() && body[p] == '[') {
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
                            std::string bk;
                            if (!parse_json_string(body, p, bk)) break;
                            p = skip_ws(body, p);
                            if (p < body.size() && body[p] == ':') p = skip_ws(body, p + 1);
                            if (bk == "text" && p < body.size() && body[p] == '"') {
                                std::string piece;
                                (void)parse_json_string(body, p, piece);
                                turn.content += piece;
                            } else {
                                p = skip_json_value(body, p);
                            }
                        }
                    }
                } else {
                    p = skip_json_value(body, p);
                }
            } else {
                p = skip_json_value(body, p);
            }
        }
        if (turn.role.empty()) turn.role = "user";
        if (!turn.content.empty()) turns.push_back(std::move(turn));
    }
}

}  // namespace

bool parse_responses_request(std::string_view body, udf::core::ChatTemplateKind chat_kind,
                             ParsedOpenAiRequest& out) {
    out.is_chat = true;
    std::size_t p = skip_ws(body, 0);
    if (p >= body.size() || body[p] != '{') {
        out.error_msg = "Request body must be a JSON object";
        return false;
    }
    ++p;

    std::vector<udf::core::ChatMessage> turns;
    std::string instructions;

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

        if (key == "input") {
            parse_input_value(body, p, turns);
        } else if (key == "instructions" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, instructions);
        } else if ((key == "max_output_tokens" || key == "max_tokens") && p < body.size()) {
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
        } else {
            p = skip_json_value(body, p);
        }
    }

    if (turns.empty()) {
        out.error_msg = "Missing or empty 'input'";
        return false;
    }
    if (out.max_tokens == 0U) out.max_tokens = 512U;

    std::vector<udf::core::ChatMessage> rendered;
    rendered.reserve(turns.size() + 1);
    if (!instructions.empty()) {
        rendered.push_back(udf::core::ChatMessage{"system", instructions});
    }
    for (auto& t : turns) rendered.push_back(std::move(t));
    out.prompt_text = udf::core::render_chat_prompt(chat_kind, rendered, instructions);
    return true;
}

std::string responses_stream_start(const StreamIds& ids, std::uint32_t input_tokens) {
    std::ostringstream created;
    created << "{\"type\":\"response.created\",\"response\":{\"id\":\""
            << json_escape(ids.message_id) << "\",\"object\":\"response\",\"created_at\":"
            << ids.created_ts << ",\"status\":\"in_progress\",\"model\":\""
            << json_escape(ids.model) << "\",\"output\":[],\"usage\":{\"input_tokens\":"
            << input_tokens << ",\"output_tokens\":0}}}";
    std::string out = sse_event_named("response.created", created.str());
    out += sse_event_named(
        "response.in_progress",
        "{\"type\":\"response.in_progress\",\"response\":{\"status\":\"in_progress\"}}");
    return out;
}

std::string responses_stream_text(const StreamIds& ids, std::string_view text) {
    if (text.empty()) return {};
    std::string payload = "{\"type\":\"response.output_text.delta\",\"item_id\":\"";
    payload += json_escape(ids.message_id);
    payload += "\",\"output_index\":0,\"content_index\":0,\"delta\":\"";
    payload += json_escape(text);
    payload += "\"}";
    return sse_event_named("response.output_text.delta", payload);
}

std::string responses_stream_stop(const StreamIds& ids, std::string_view text,
                                  const UsageTotals& usage) {
    std::string done = "{\"type\":\"response.output_text.done\",\"item_id\":\"";
    done += json_escape(ids.message_id);
    done += "\",\"output_index\":0,\"content_index\":0,\"text\":\"";
    done += json_escape(text);
    done += "\"}";

    std::ostringstream completed;
    completed << "{\"type\":\"response.completed\",\"response\":{\"id\":\""
              << json_escape(ids.message_id) << "\",\"object\":\"response\",\"created_at\":"
              << ids.created_ts << ",\"status\":\"completed\",\"model\":\""
              << json_escape(ids.model) << "\",\"output\":[{\"id\":\"msg_"
              << ids.request_id << "\",\"type\":\"message\",\"role\":\"assistant\","
              << "\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\""
              << json_escape(text) << "\",\"annotations\":[]}]}],"
              << "\"usage\":{\"input_tokens\":" << usage.prompt_tokens
              << ",\"output_tokens\":" << usage.completion_tokens
              << ",\"total_tokens\":" << (usage.prompt_tokens + usage.completion_tokens)
              << "}}}";
    return sse_event_named("response.output_text.done", done) +
           sse_event_named("response.completed", completed.str());
}

std::string responses_body(const StreamIds& ids, std::string_view text,
                           const UsageTotals& usage) {
    std::ostringstream oss;
    oss << "{\"id\":\"" << json_escape(ids.message_id)
        << "\",\"object\":\"response\",\"created_at\":" << ids.created_ts
        << ",\"status\":\"completed\",\"model\":\"" << json_escape(ids.model)
        << "\",\"output\":[{\"id\":\"msg_" << ids.request_id
        << "\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\","
        << "\"content\":[{\"type\":\"output_text\",\"text\":\"" << json_escape(text)
        << "\",\"annotations\":[]}]}],\"usage\":{\"input_tokens\":" << usage.prompt_tokens
        << ",\"output_tokens\":" << usage.completion_tokens
        << ",\"total_tokens\":" << (usage.prompt_tokens + usage.completion_tokens) << "}}";
    return oss.str();
}

}  // namespace weft
