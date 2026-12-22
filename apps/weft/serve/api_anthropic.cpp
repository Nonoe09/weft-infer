#include "serve/api_anthropic.hpp"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <utility>
#include <vector>

#include "serve/api_openai.hpp"
#include "serve/json_util.hpp"
#include "serve/protocol_openai.hpp"
#include "serve/sse_codec.hpp"
#include "udf/core/json_canonical.hpp"

namespace weft {

namespace {

struct BlockIn {
    std::string text;
    std::vector<ParsedToolCall> tool_uses;
    std::vector<std::pair<std::string, std::string>> tool_results;  // tool_use_id, content
};

/// Parses one text block object's `text`, one `tool_use`, or one `tool_result`.
void parse_block(std::string_view body, std::size_t& p, BlockIn& out) {
    if (p >= body.size() || body[p] != '{') {
        p = skip_json_value(body, p);
        return;
    }
    ++p;
    std::string type;
    std::string text;
    std::string id;
    std::string name;
    std::string input;
    std::string tool_use_id;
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
        std::string key;
        if (!parse_json_string(body, p, key)) return;
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') return;
        p = skip_ws(body, p + 1);
        if (key == "type" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, type);
        } else if (key == "text" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, text);
        } else if (key == "id" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, id);
        } else if (key == "name" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, name);
        } else if (key == "input") {
            const std::size_t end = skip_json_value(body, p);
            input.assign(body.substr(p, end - p));
            p = end;
        } else if (key == "tool_use_id" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, tool_use_id);
        } else if (key == "content" && type == "tool_result") {
            // tool_result content is a string or an array of text blocks.
            if (p < body.size() && body[p] == '"') {
                (void)parse_json_string(body, p, text);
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
                    if (body[p] == '{') {
                        BlockIn inner;
                        parse_block(body, p, inner);
                        text += inner.text;
                    } else {
                        p = skip_json_value(body, p);
                    }
                }
            } else {
                p = skip_json_value(body, p);
            }
        } else {
            p = skip_json_value(body, p);
        }
    }
    if (type == "tool_use" && !name.empty()) {
        out.tool_uses.push_back(ParsedToolCall{id, name, input.empty() ? "{}" : input});
    } else if (type == "tool_result") {
        out.tool_results.emplace_back(tool_use_id, text);
    } else {
        out.text += text;
    }
}

/// Reads `content`, which is a string or an array of Anthropic content blocks.
void parse_blocks(std::string_view body, std::size_t& p, BlockIn& out) {
    if (p >= body.size()) return;
    if (body[p] == '"') {
        (void)parse_json_string(body, p, out.text);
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
        parse_block(body, p, out);
    }
}

struct MsgIn {
    std::string role;
    BlockIn blocks;
};

std::string call_id_for(const StreamIds& ids) {
    return "toolu_" + std::to_string(ids.request_id);
}

}  // namespace

bool parse_anthropic_request(std::string_view body, udf::core::ChatTemplateKind chat_kind,
                             ParsedOpenAiRequest& out, bool thinking_model,
                             std::optional<bool> default_thinking) {
    out.is_chat = true;
    std::size_t p = skip_ws(body, 0);
    if (p >= body.size() || body[p] != '{') {
        out.error_msg = "Request body must be a JSON object";
        return false;
    }
    ++p;

    std::vector<MsgIn> messages;
    std::string system;
    std::optional<bool> template_thinking;
    std::optional<bool> thinking_field;
    std::optional<bool> effort_thinking;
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
            BlockIn sys;
            parse_blocks(body, p, sys);
            system = sys.text;
        } else if (key == "max_tokens" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            const std::string raw(body.substr(p, end_v - p));
            char* stop = nullptr;
            const long long parsed = std::strtoll(raw.c_str(), &stop, 10);
            out.max_tokens =
                (stop != raw.c_str() && parsed > 0)
                    ? static_cast<std::uint32_t>(std::min<long long>(parsed, 1LL << 20))
                    : 0U;
            p = end_v;
        } else if (key == "enable_thinking") {
            parse_thinking_directive(body, p, out.enable_thinking);
        } else if ((key == "max_thinking_tokens" || key == "thinking_budget") &&
                   p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            const std::string raw(body.substr(p, end_v - p));
            char* stop = nullptr;
            const long long val = std::strtoll(raw.c_str(), &stop, 10);
            if (stop != raw.c_str() && val >= 0) {
                out.max_thinking_tokens =
                    static_cast<std::uint32_t>(std::min<long long>(val, 1LL << 20));
            }
            p = end_v;
        } else if (key == "thinking") {
            const std::size_t start_v = p;
            const std::size_t end_v = skip_json_value(body, p);
            const std::string_view obj = body.substr(start_v, end_v - start_v);
            const std::size_t bp = obj.find("\"budget_tokens\"");
            if (bp != std::string_view::npos) {
                const std::size_t colon = obj.find(':', bp);
                if (colon != std::string_view::npos) {
                    const std::size_t vpos = skip_ws(obj, colon + 1);
                    const std::size_t vend = skip_json_value(obj, vpos);
                    const std::string raw(obj.substr(vpos, vend - vpos));
                    char* stop = nullptr;
                    const long long val = std::strtoll(raw.c_str(), &stop, 10);
                    if (stop != raw.c_str() && val >= 0) {
                        out.max_thinking_tokens =
                            static_cast<std::uint32_t>(std::min<long long>(val, 1LL << 20));
                    }
                }
            }
            parse_thinking_directive(body, p, thinking_field);
        } else if (key == "reasoning_effort") {
            parse_reasoning_effort_directive(body, p, effort_thinking);
        } else if (key == "chat_template_kwargs") {
            parse_chat_template_kwargs_directive(body, p, template_thinking);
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
        } else if (key == "tools" && p < body.size() && body[p] == '[') {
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
                ParsedToolDef def;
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
                    if (mk == "name" && p < body.size() && body[p] == '"') {
                        (void)parse_json_string(body, p, def.name);
                    } else if (mk == "description" && p < body.size() && body[p] == '"') {
                        (void)parse_json_string(body, p, def.description);
                    } else if (mk == "input_schema") {
                        const std::size_t end = skip_json_value(body, p);
                        def.input_schema.assign(body.substr(p, end - p));
                        p = end;
                    } else {
                        p = skip_json_value(body, p);
                    }
                }
                if (!def.name.empty()) out.tools.push_back(std::move(def));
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
                MsgIn msg;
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
                        (void)parse_json_string(body, p, msg.role);
                    } else if (mk == "content") {
                        parse_blocks(body, p, msg.blocks);
                    } else {
                        p = skip_json_value(body, p);
                    }
                }
                if (!msg.role.empty()) messages.push_back(std::move(msg));
            }
        } else {
            p = skip_json_value(body, p);
        }
    }

    if (messages.empty()) {
        out.error_msg = "Missing or empty 'messages' array";
        return false;
    }
    if (!out.enable_thinking.has_value()) {
        if (template_thinking.has_value()) {
            out.enable_thinking = template_thinking;
        } else if (thinking_field.has_value()) {
            out.enable_thinking = thinking_field;
        } else if (effort_thinking.has_value()) {
            out.enable_thinking = effort_thinking;
        } else if (thinking_model && default_thinking.has_value()) {
            out.enable_thinking = default_thinking;
        }
    }
    if (out.enable_thinking.value_or(false)) out.reasoning_requested = true;
    if (out.max_tokens == 0U) out.max_tokens = kDefaultChatMaxTokens;

    out.tools_requested = !out.tools.empty();
    for (auto& def : out.tools) {
        def.input_schema = udf::core::canonicalize_tool_schema(def.input_schema);
    }

    std::vector<udf::core::ChatMessage> rendered;
    std::string system_text = system;
    if (out.tools_requested) {
        const std::string preamble = build_tools_preamble(chat_kind, out.tools);
        system_text = system_text.empty() ? preamble : system_text + "\n\n" + preamble;
    }
    if (!system_text.empty()) {
        rendered.push_back(udf::core::ChatMessage{"system", system_text, {}, {}});
    }
    for (const auto& msg : messages) {
        if (msg.role == "assistant") {
            udf::core::ChatMessage converted{"assistant", msg.blocks.text, {}, {}};
            for (const auto& call : msg.blocks.tool_uses) {
                converted.tool_calls.push_back(
                    udf::core::ChatToolCall{call.id, call.name, call.arguments});
            }
            rendered.push_back(std::move(converted));
            continue;
        }
        for (const auto& result : msg.blocks.tool_results) {
            rendered.push_back(udf::core::ChatMessage{"tool", result.second, {}, result.first});
        }
        if (!msg.blocks.text.empty()) {
            rendered.push_back(udf::core::ChatMessage{"user", msg.blocks.text, {}, {}});
        }
    }
    out.prompt_text = udf::core::render_chat_prompt_thinking(
        chat_kind, rendered, system, thinking_model, out.enable_thinking);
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

std::string anthropic_tool_stop(const StreamIds& ids, const ToolCall& call,
                                const UsageTotals& usage) {
    std::string out =
        sse_event_named("content_block_stop", "{\"type\":\"content_block_stop\",\"index\":0}");

    std::string start = "{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"";
    start += json_escape(call_id_for(ids));
    start += "\",\"name\":\"";
    start += json_escape(call.name);
    start += "\",\"input\":{}}}";
    out += sse_event_named("content_block_start", start);

    std::string delta =
        "{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"";
    delta += json_escape(call.arguments_json);
    delta += "\"}}";
    out += sse_event_named("content_block_delta", delta);
    out += sse_event_named("content_block_stop", "{\"type\":\"content_block_stop\",\"index\":1}");

    std::string message_delta =
        "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\",\"stop_sequence\":null},"
        "\"usage\":{\"output_tokens\":";
    message_delta += std::to_string(usage.completion_tokens);
    message_delta += "}}";
    out += sse_event_named("message_delta", message_delta);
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

std::string anthropic_tool_body(const StreamIds& ids, std::string_view text, const ToolCall& call,
                                const UsageTotals& usage) {
    std::ostringstream oss;
    oss << "{\"id\":\"" << json_escape(ids.message_id) << "\",\"type\":\"message\","
        << "\"role\":\"assistant\",\"model\":\"" << json_escape(ids.model) << "\",\"content\":[";
    if (!text.empty()) {
        oss << "{\"type\":\"text\",\"text\":\"" << json_escape(text) << "\"},";
    }
    oss << "{\"type\":\"tool_use\",\"id\":\"" << json_escape(call_id_for(ids)) << "\",\"name\":\""
        << json_escape(call.name) << "\",\"input\":"
        << (call.arguments_json.empty() ? "{}" : call.arguments_json) << "}],"
        << "\"stop_reason\":\"tool_use\",\"stop_sequence\":null,"
        << "\"usage\":{\"input_tokens\":" << usage.prompt_tokens
        << ",\"output_tokens\":" << usage.completion_tokens << "}}";
    return oss.str();
}

}  // namespace weft
