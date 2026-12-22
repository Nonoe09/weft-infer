#include "serve/api_responses.hpp"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <vector>

#include "serve/json_util.hpp"
#include "serve/tool_choice.hpp"
#include "udf/core/json_canonical.hpp"
#include "serve/sse_codec.hpp"

namespace weft {

namespace {

std::string trim_ascii(std::string_view s) {
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' ||
                     s[e - 1] == '\n'))
        --e;
    return std::string(s.substr(b, e - b));
}

/// Reads a Responses content value (string or array of text blocks). Handles
/// `text`, `input_text`, `output_text` and plain string parts.
void parse_text_content(std::string_view body, std::size_t& p, std::string& out) {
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
        if (p >= body.size()) return;
        if (body[p] == ']') {
            ++p;
            return;
        }
        if (body[p] == ',') {
            ++p;
            continue;
        }
        if (body[p] == '"') {
            std::string piece;
            (void)parse_json_string(body, p, piece);
            out += piece;
            continue;
        }
        if (body[p] != '{') {
            p = skip_json_value(body, p);
            continue;
        }
        ++p;
        std::string piece;
        while (p < body.size()) {
            p = skip_ws(body, p);
            if (p >= body.size()) break;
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
                std::string t;
                (void)parse_json_string(body, p, t);
                piece += t;
            } else {
                p = skip_json_value(body, p);
            }
        }
        out += piece;
    }
}

struct InputItem {
    std::string type;
    std::string role;
    std::string content;
    std::string text;
    std::string name;
    std::string arguments;
    std::string call_id;
    std::string id;
    std::string output;
};

void parse_input_item(std::string_view body, std::size_t& p, InputItem& item) {
    if (p >= body.size() || body[p] != '{') {
        p = skip_json_value(body, p);
        return;
    }
    ++p;
    while (p < body.size()) {
        p = skip_ws(body, p);
        if (p >= body.size()) return;
        if (body[p] == '}') {
            ++p;
            return;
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
            (void)parse_json_string(body, p, item.type);
        } else if (mk == "role" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, item.role);
        } else if (mk == "content") {
            parse_text_content(body, p, item.content);
        } else if (mk == "text" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, item.text);
        } else if (mk == "name" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, item.name);
        } else if (mk == "arguments") {
            if (p < body.size() && body[p] == '"') {
                (void)parse_json_string(body, p, item.arguments);
            } else {
                const std::size_t end_v = skip_json_value(body, p);
                item.arguments.assign(body.substr(p, end_v - p));
                p = end_v;
            }
        } else if (mk == "call_id" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, item.call_id);
        } else if (mk == "id" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, item.id);
        } else if (mk == "output") {
            if (p < body.size() && body[p] == '"') {
                (void)parse_json_string(body, p, item.output);
            } else {
                parse_text_content(body, p, item.output);
            }
        } else {
            p = skip_json_value(body, p);
        }
    }
}

/// Reads an `input` value: plain string or array of Response input items.
void parse_input_value(std::string_view body, std::size_t& p,
                       std::vector<udf::core::ChatMessage>& turns) {
    if (p >= body.size()) return;
    if (body[p] == '"') {
        std::string text;
        if (parse_json_string(body, p, text) && !trim_ascii(text).empty()) {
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
        if (p >= body.size()) return;
        if (body[p] == ']') {
            ++p;
            return;
        }
        if (body[p] == ',') {
            ++p;
            continue;
        }
        if (body[p] == '"') {
            std::string text;
            (void)parse_json_string(body, p, text);
            if (!trim_ascii(text).empty()) {
                turns.push_back(udf::core::ChatMessage{"user", std::move(text)});
            }
            continue;
        }
        if (body[p] != '{') {
            p = skip_json_value(body, p);
            continue;
        }
        InputItem item;
        parse_input_item(body, p, item);
        const std::string type = item.type;
        if (type == "function_call") {
            udf::core::ChatToolCall call;
            call.id = !item.call_id.empty() ? item.call_id : item.id;
            call.name = item.name;
            call.arguments = item.arguments;
            if (call.name.empty()) continue;
            if (!turns.empty() && turns.back().role == "assistant" &&
                turns.back().content.empty()) {
                turns.back().tool_calls.push_back(std::move(call));
            } else {
                udf::core::ChatMessage msg;
                msg.role = "assistant";
                msg.tool_calls.push_back(std::move(call));
                turns.push_back(std::move(msg));
            }
        } else if (type == "function_call_output") {
            std::string out_text = !item.output.empty() ? item.output : item.content;
            udf::core::ChatMessage msg;
            msg.role = "tool";
            msg.content = std::move(out_text);
            msg.tool_call_id = item.call_id;
            if (!msg.content.empty() || !msg.tool_call_id.empty()) {
                turns.push_back(std::move(msg));
            }
        } else if (type == "reasoning") {
            continue;
        } else {
            std::string role = item.role.empty() ? "user" : item.role;
            if (role == "developer") role = "system";
            std::string content = !item.content.empty() ? item.content : item.text;
            if (trim_ascii(content).empty()) continue;
            turns.push_back(udf::core::ChatMessage{std::move(role), std::move(content)});
        }
    }
}

void parse_tool_object(std::string_view body, std::size_t& p, ParsedToolDef& out) {
    if (p >= body.size() || body[p] != '{') {
        p = skip_json_value(body, p);
        return;
    }
    ++p;
    while (p < body.size()) {
        p = skip_ws(body, p);
        if (p >= body.size()) return;
        if (body[p] == '}') {
            ++p;
            return;
        }
        if (body[p] == ',') {
            ++p;
            continue;
        }
        std::string key;
        if (!parse_json_string(body, p, key)) return;
        p = skip_ws(body, p);
        if (p < body.size() && body[p] == ':') p = skip_ws(body, p + 1);
        if (key == "name" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, out.name);
        } else if (key == "description" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, out.description);
        } else if (key == "parameters" || key == "input_schema") {
            const std::size_t end_v = skip_json_value(body, p);
            out.input_schema.assign(body.substr(p, end_v - p));
            p = end_v;
        } else if (key == "function" && p < body.size() && body[p] == '{') {
            parse_tool_object(body, p, out);
        } else {
            p = skip_json_value(body, p);
        }
    }
}

}  // namespace

bool parse_responses_request(std::string_view body, udf::core::ChatTemplateKind chat_kind,
                             ParsedOpenAiRequest& out, bool thinking_model,
                             std::optional<bool> default_thinking) {
    out.is_chat = true;
    std::size_t p = skip_ws(body, 0);
    if (p >= body.size() || body[p] != '{') {
        out.error_msg = "Request body must be a JSON object";
        return false;
    }
    ++p;

    std::vector<udf::core::ChatMessage> turns;
    std::string instructions;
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

        if (key == "input") {
            parse_input_value(body, p, turns);
        } else if (key == "instructions" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, instructions);
        } else if ((key == "max_output_tokens" || key == "max_tokens") &&
                   p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            const std::string raw(body.substr(p, end_v - p));
            char* stop = nullptr;
            const long long parsed = std::strtoll(raw.c_str(), &stop, 10);
            out.max_tokens =
                (stop != raw.c_str() && parsed > 0)
                    ? static_cast<std::uint32_t>(std::min<long long>(parsed, 1LL << 20))
                    : 0U;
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
            out.temperature =
                std::strtof(std::string(body.substr(p, end_v - p)).c_str(), nullptr);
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
        } else if ((key == "repetition_penalty" || key == "rep_penalty") &&
                   p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.rep_penalty =
                std::strtof(std::string(body.substr(p, end_v - p)).c_str(), nullptr);
            p = end_v;
        } else if (key == "seed" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.seed = std::strtoull(std::string(body.substr(p, end_v - p)).c_str(),
                                     nullptr, 10);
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
            parse_thinking_directive(body, p, thinking_field);
        } else if (key == "reasoning_effort") {
            parse_reasoning_effort_directive(body, p, effort_thinking);
        } else if (key == "chat_template_kwargs") {
            parse_chat_template_kwargs_directive(body, p, template_thinking);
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
        } else if (key == "tool_choice" && p < body.size()) {
            if (!parse_tool_choice(body, p, out)) return false;
        } else if (key == "tools" && p < body.size() && body[p] == '[') {
            ++p;
            while (p < body.size()) {
                p = skip_ws(body, p);
                if (p >= body.size()) break;
                if (body[p] == ']') {
                    ++p;
                    break;
                }
                if (body[p] == ',') {
                    ++p;
                    continue;
                }
                ParsedToolDef def;
                parse_tool_object(body, p, def);
                if (!def.name.empty()) out.tools.push_back(std::move(def));
            }
        } else if (key == "stream_options" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            const std::string_view slice = body.substr(p, end_v - p);
            out.include_usage = slice.find("\"include_usage\"") != std::string_view::npos &&
                                slice.find("true") != std::string_view::npos;
            p = end_v;
        } else {
            p = skip_json_value(body, p);
        }
    }

    if (turns.empty()) {
        out.error_msg = "Missing or empty 'input'";
        return false;
    }
    if (std::string choice_err; !validate_tool_choice(out, choice_err)) {
        out.error_msg = std::move(choice_err);
        return false;
    }
    out.tools_requested = !out.tools.empty() && !out.tool_choice_none;
    for (auto& def : out.tools) {
        def.input_schema = udf::core::canonicalize_tool_schema(def.input_schema);
    }
    if (out.max_tokens == 0U) out.max_tokens = kDefaultChatMaxTokens;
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

    std::vector<udf::core::ChatMessage> rendered;
    rendered.reserve(turns.size() + 1);
    bool have_system = false;
    std::string system_text = instructions;
    if (out.tools_requested) {
        std::string preamble = build_tools_preamble(chat_kind, out.tools);
        if (out.tool_choice == ParsedOpenAiRequest::ToolChoice::Required) {
            preamble += "\nYou must call at least one of the tools above in this turn.\n";
        } else if (out.tool_choice == ParsedOpenAiRequest::ToolChoice::Named) {
            preamble += "\nCall the function \"" + out.tool_choice_name +
                        "\" in this turn, with its arguments only.\n";
        }
        system_text = system_text.empty() ? preamble : system_text + "\n\n" + preamble;
        have_system = true;
    } else if (!instructions.empty()) {
        have_system = true;
    }
    if (have_system) {
        rendered.push_back(udf::core::ChatMessage{"system", system_text});
    }
    for (auto& t : turns) rendered.push_back(std::move(t));
    out.prompt_text = udf::core::render_chat_prompt_thinking(
        chat_kind, rendered,
        have_system ? std::string_view{} : std::string_view("You are a helpful assistant."),
        thinking_model, out.enable_thinking);
    return true;
}

namespace {

std::string item_id_for(const StreamIds& ids) {
    return "msg_" + std::to_string(ids.request_id);
}

std::string output_json(const StreamIds& ids, std::string_view text,
                        const std::vector<ToolCall>* calls) {
    std::ostringstream out;
    out << "[";
    bool first = true;
    if (calls != nullptr && !calls->empty()) {
        for (std::size_t i = 0; i < calls->size(); ++i) {
            const ToolCall& call = (*calls)[i];
            if (!first) out << ",";
            first = false;
            out << "{\"id\":\"fc_" << ids.request_id << "_" << i
                << "\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\""
                << json_escape(call.id.empty() ? ("call_" + std::to_string(ids.request_id) +
                                                  "_" + std::to_string(i))
                                               : call.id)
                << "\",\"name\":\"" << json_escape(call.name) << "\",\"arguments\":\""
                << json_escape(call.arguments_json) << "\"}";
        }
    } else {
        out << "{\"id\":\"" << item_id_for(ids)
            << "\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\","
               "\"content\":[{\"type\":\"output_text\",\"text\":\""
            << json_escape(text) << "\",\"annotations\":[]}]}";
    }
    out << "]";
    return out.str();
}

}  // namespace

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
        "{\"type\":\"response.in_progress\",\"response\":{\"id\":\"" +
            json_escape(ids.message_id) +
            "\",\"object\":\"response\",\"status\":\"in_progress\"}}");
    out += sse_event_named(
        "response.output_item.added",
        "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"" +
            item_id_for(ids) +
            "\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\","
            "\"content\":[]}}");
    out += sse_event_named(
        "response.content_part.added",
        "{\"type\":\"response.content_part.added\",\"item_id\":\"" + item_id_for(ids) +
            "\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\","
            "\"text\":\"\",\"annotations\":[]}}");
    return out;
}

std::string responses_stream_text(const StreamIds& ids, std::string_view text) {
    if (text.empty()) return {};
    std::string payload = "{\"type\":\"response.output_text.delta\",\"item_id\":\"";
    payload += item_id_for(ids);
    payload += "\",\"output_index\":0,\"content_index\":0,\"delta\":\"";
    payload += json_escape(text);
    payload += "\"}";
    return sse_event_named("response.output_text.delta", payload);
}

std::string responses_stream_stop(const StreamIds& ids, std::string_view text,
                                  const UsageTotals& usage,
                                  const std::vector<ToolCall>* calls) {
    std::string tail;
    if (calls != nullptr && !calls->empty()) {
        for (std::size_t i = 0; i < calls->size(); ++i) {
            const std::string fc_id = "fc_" + std::to_string(ids.request_id) + "_" +
                                      std::to_string(i);
            const std::string call_id =
                (*calls)[i].id.empty()
                    ? "call_" + std::to_string(ids.request_id) + "_" + std::to_string(i)
                    : (*calls)[i].id;
            const std::string item = "{\"id\":\"" + fc_id +
                                     "\",\"type\":\"function_call\",\"status\":\"completed\","
                                     "\"call_id\":\"" + json_escape(call_id) + "\",\"name\":\"" +
                                     json_escape((*calls)[i].name) + "\",\"arguments\":\"" +
                                     json_escape((*calls)[i].arguments_json) + "\"}";
            tail += sse_event_named(
                "response.output_item.added",
                "{\"type\":\"response.output_item.added\",\"output_index\":" +
                    std::to_string(i) + ",\"item\":{\"id\":\"" + fc_id +
                    "\",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":\"" +
                    json_escape(call_id) + "\",\"name\":\"" +
                    json_escape((*calls)[i].name) + "\",\"arguments\":\"\"}}");
            tail += sse_event_named(
                "response.function_call_arguments.done",
                "{\"type\":\"response.function_call_arguments.done\",\"item_id\":\"" + fc_id +
                    "\",\"output_index\":" + std::to_string(i) + ",\"arguments\":\"" +
                    json_escape((*calls)[i].arguments_json) + "\"}");
            tail += sse_event_named(
                "response.output_item.done",
                "{\"type\":\"response.output_item.done\",\"output_index\":" +
                    std::to_string(i) + ",\"item\":" + item + "}");
        }
    } else {
        const std::string item_id = item_id_for(ids);
        std::string done = "{\"type\":\"response.output_text.done\",\"item_id\":\"";
        done += item_id;
        done += "\",\"output_index\":0,\"content_index\":0,\"text\":\"";
        done += json_escape(text);
        done += "\"}";
        tail += sse_event_named("response.output_text.done", done);
        tail += sse_event_named(
            "response.content_part.done",
            "{\"type\":\"response.content_part.done\",\"item_id\":\"" + item_id +
                "\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":"
                "\"output_text\",\"text\":\"" + json_escape(text) + "\",\"annotations\":[]}}");
        tail += sse_event_named(
            "response.output_item.done",
            "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":"
            "{\"id\":\"" + item_id + "\",\"type\":\"message\",\"role\":\"assistant\","
            "\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"" +
                json_escape(text) + "\",\"annotations\":[]}]}}");
    }

    std::ostringstream completed;
    completed << "{\"type\":\"response.completed\",\"response\":{\"id\":\""
              << json_escape(ids.message_id) << "\",\"object\":\"response\",\"created_at\":"
              << ids.created_ts << ",\"status\":\"completed\",\"model\":\""
              << json_escape(ids.model) << "\",\"output\":" << output_json(ids, text, calls)
              << ",\"usage\":{\"input_tokens\":" << usage.prompt_tokens
              << ",\"output_tokens\":" << usage.completion_tokens
              << ",\"total_tokens\":" << (usage.prompt_tokens + usage.completion_tokens)
              << "}}}";
    tail += sse_event_named("response.completed", completed.str());
    return tail;
}

std::string responses_body(const StreamIds& ids, std::string_view text,
                           const UsageTotals& usage, const std::vector<ToolCall>* calls) {
    std::ostringstream oss;
    oss << "{\"id\":\"" << json_escape(ids.message_id)
        << "\",\"object\":\"response\",\"created_at\":" << ids.created_ts
        << ",\"status\":\"completed\",\"model\":\"" << json_escape(ids.model)
        << "\",\"output\":" << output_json(ids, text, calls)
        << ",\"usage\":{\"input_tokens\":" << usage.prompt_tokens
        << ",\"output_tokens\":" << usage.completion_tokens
        << ",\"total_tokens\":" << (usage.prompt_tokens + usage.completion_tokens) << "}}";
    return oss.str();
}

}  // namespace weft
