#include "serve/protocol_openai.hpp"

#include <cstdlib>

#include "serve/json_util.hpp"

namespace weft {

namespace {

struct ChatMsg {
    std::string role;
    std::string content;
};

}  // namespace

bool parse_openai_request(std::string_view body, bool is_chat,
                          udf::core::ChatTemplateKind chat_kind, ParsedOpenAiRequest& out) {
    out.is_chat = is_chat;
    std::size_t p = skip_ws(body, 0);
    if (p >= body.size() || body[p] != '{') {
        out.error_msg = "Request body must be a JSON object";
        return false;
    }
    ++p;

    std::vector<ChatMsg> messages;
    std::string completion_prompt;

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

        if (key == "prompt" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, completion_prompt);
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
        } else if ((key == "max_tokens" || key == "max_completion_tokens") && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.max_tokens = static_cast<std::uint32_t>(
                std::strtoul(std::string(body.substr(p, end_v - p)).c_str(), nullptr, 10));
            p = end_v;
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
        } else if ((key == "repetition_penalty" || key == "rep_penalty") && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.rep_penalty = std::strtof(std::string(body.substr(p, end_v - p)).c_str(), nullptr);
            p = end_v;
        } else if (key == "seed" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.seed = std::strtoull(std::string(body.substr(p, end_v - p)).c_str(), nullptr, 10);
            p = end_v;
        } else if ((key == "priority" || key == "service_tier") && p < body.size()) {
            std::string tier;
            if (body[p] == '"') {
                (void)parse_json_string(body, p, tier);
            } else {
                p = skip_json_value(body, p);
            }
            if (tier == "interactive" || tier == "default") {
                out.priority = udf::core::RequestPriority::Interactive;
            } else if (tier == "background" || tier == "batch") {
                out.priority = udf::core::RequestPriority::Background;
            } else {
                out.priority = udf::core::RequestPriority::Agent;
            }
        } else if (key == "tools" && p < body.size()) {
            if (body[p] == '[') {
                const std::size_t begin = skip_ws(body, p + 1);
                out.tools_requested = begin < body.size() && body[begin] != ']';
            }
            p = skip_json_value(body, p);
        } else if (key == "reasoning_effort" || key == "enable_thinking" ||
                   key == "thinking") {
            out.reasoning_requested = body.substr(p, 4) != "null";
            p = skip_json_value(body, p);
        } else if (key == "stop" && p < body.size()) {
            if (body[p] == '"') {
                std::string s;
                if (parse_json_string(body, p, s) && !s.empty()) {
                    out.stop_strings.push_back(std::move(s));
                }
            } else if (body[p] == '[') {
                ++p;
                while (p < body.size()) {
                    p = skip_ws(body, p);
                    if (p < body.size() && body[p] == ']') {
                        ++p;
                        break;
                    }
                    if (p < body.size() && body[p] == ',') {
                        ++p;
                        continue;
                    }
                    if (p < body.size() && body[p] == '"') {
                        std::string s;
                        if (parse_json_string(body, p, s) && !s.empty()) {
                            out.stop_strings.push_back(std::move(s));
                        }
                    } else {
                        p = skip_json_value(body, p);
                    }
                }
            } else {
                p = skip_json_value(body, p);
            }
        } else if (key == "messages" && p < body.size() && body[p] == '[') {
            ++p;
            while (p < body.size()) {
                p = skip_ws(body, p);
                if (p < body.size() && body[p] == ']') {
                    ++p;
                    break;
                }
                if (p < body.size() && body[p] == ',') {
                    ++p;
                    continue;
                }
                if (p >= body.size() || body[p] != '{') {
                    p = skip_json_value(body, p);
                    continue;
                }
                ++p;
                ChatMsg cm;
                while (p < body.size()) {
                    p = skip_ws(body, p);
                    if (p < body.size() && body[p] == '}') {
                        ++p;
                        break;
                    }
                    if (p < body.size() && body[p] == ',') {
                        ++p;
                        continue;
                    }
                    std::string mk;
                    if (!parse_json_string(body, p, mk)) break;
                    p = skip_ws(body, p);
                    if (p < body.size() && body[p] == ':') p = skip_ws(body, p + 1);
                    if (mk == "role" && p < body.size() && body[p] == '"') {
                        (void)parse_json_string(body, p, cm.role);
                    } else if (mk == "content" && p < body.size() && body[p] == '"') {
                        (void)parse_json_string(body, p, cm.content);
                    } else {
                        p = skip_json_value(body, p);
                    }
                }
                if (!cm.role.empty()) {
                    messages.push_back(std::move(cm));
                }
            }
        } else {
            p = skip_json_value(body, p);
        }
    }

    if (is_chat) {
        if (messages.empty()) {
            out.error_msg = "Missing or empty 'messages' array";
            return false;
        }
        std::vector<udf::core::ChatMessage> rendered;
        rendered.reserve(messages.size());
        for (const auto& m : messages) {
            rendered.push_back(udf::core::ChatMessage{m.role, m.content});
        }
        out.prompt_text =
            udf::core::render_chat_prompt(chat_kind, rendered, "You are a helpful assistant.");
    } else {
        if (completion_prompt.empty()) {
            out.error_msg = "Missing or empty 'prompt'";
            return false;
        }
        out.prompt_text = std::move(completion_prompt);
    }
    return true;
}

}  // namespace weft
