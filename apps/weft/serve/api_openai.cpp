#include "serve/api_openai.hpp"

#include <sstream>

#include "serve/json_util.hpp"

namespace weft {

std::string openai_stream_chunk(const StreamIds& ids, std::string_view text, bool include_role,
                                const char* finish_reason, const char* extra_json) {
    std::ostringstream oss;
    oss << "{\"id\":\"weft-" << ids.request_id << "\",\"object\":\""
        << (ids.is_chat ? "chat.completion.chunk" : "text_completion") << "\",\"created\":"
        << ids.created_ts << ",\"model\":\"" << json_escape(ids.model)
        << "\",\"choices\":[{\"index\":0,";
    if (ids.is_chat) {
        oss << "\"delta\":{";
        bool any = false;
        if (include_role) {
            oss << "\"role\":\"assistant\"";
            any = true;
        }
        if (!text.empty()) {
            if (any) oss << ",";
            oss << "\"content\":\"" << json_escape(text) << "\"";
        }
        oss << "}";
    } else {
        oss << "\"text\":\"" << json_escape(text) << "\"";
    }
    oss << ",\"finish_reason\":";
    if (finish_reason) {
        oss << "\"" << finish_reason << "\"";
    } else {
        oss << "null";
    }
    oss << "}]";
    if (extra_json) oss << ",\"weft\":" << extra_json;
    oss << "}";
    return oss.str();
}

std::string openai_completion_body(const StreamIds& ids, std::string_view text,
                                   const char* finish_reason, const UsageTotals& usage) {
    return openai_completion_body_ex(ids, text, finish_reason, usage, {}, nullptr);
}

std::string openai_completion_body_ex(const StreamIds& ids, std::string_view text,
                                      const char* finish_reason, const UsageTotals& usage,
                                      std::string_view reasoning, const ToolCall* call,
                                      const char* extra_json) {
    std::ostringstream oss;
    oss << "{\"id\":\"weft-" << ids.request_id << "\",\"object\":\""
        << (ids.is_chat ? "chat.completion" : "text_completion") << "\",\"created\":"
        << ids.created_ts << ",\"model\":\"" << json_escape(ids.model)
        << "\",\"choices\":[{\"index\":0,";
    if (ids.is_chat) {
        oss << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(text) << "\"";
        if (!reasoning.empty()) {
            oss << ",\"reasoning_content\":\"" << json_escape(reasoning) << "\"";
        }
        if (call) {
            oss << ",\"tool_calls\":[{\"id\":\"call_" << ids.request_id
                << "\",\"type\":\"function\",\"function\":{\"name\":\""
                << json_escape(call->name) << "\",\"arguments\":\""
                << json_escape(call->arguments_json) << "\"}}]";
        }
        oss << "}";
    } else {
        oss << "\"text\":\"" << json_escape(text) << "\"";
    }
    oss << ",\"finish_reason\":\"" << finish_reason << "\"}],"
        << "\"usage\":{\"prompt_tokens\":" << usage.prompt_tokens
        << ",\"completion_tokens\":" << usage.completion_tokens
        << ",\"cached_tokens\":" << usage.cached_tokens
        << ",\"total_tokens\":" << (usage.prompt_tokens + usage.completion_tokens) << "}";
    if (extra_json) oss << ",\"weft\":" << extra_json;
    oss << "}";
    return oss.str();
}

std::string openai_usage_chunk(const StreamIds& ids, const UsageTotals& usage) {
    std::ostringstream oss;
    oss << "{\"id\":\"weft-" << ids.request_id << "\",\"object\":\"chat.completion.chunk\","
        << "\"created\":" << ids.created_ts << ",\"model\":\"" << json_escape(ids.model)
        << "\",\"choices\":[],\"usage\":{\"prompt_tokens\":" << usage.prompt_tokens
        << ",\"completion_tokens\":" << usage.completion_tokens
        << ",\"total_tokens\":" << (usage.prompt_tokens + usage.completion_tokens) << "}}";
    return oss.str();
}

std::string openai_models_json(std::string_view model_id) {
    if (model_id.empty()) return "{\"object\":\"list\",\"data\":[]}";
    return "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_id) +
           "\",\"object\":\"model\",\"owned_by\":\"weft\"}]}";
}

bool extract_tool_call(std::string_view json, ToolCall& out) {
    std::size_t p = skip_ws(json, 0);
    if (p < json.size() && json[p] == '[') {
        // Mistral emits an array of calls; the first entry is what we surface today.
        ++p;
        p = skip_ws(json, p);
    }
    if (p >= json.size() || json[p] != '{') return false;
    ++p;
    out.name.clear();
    out.arguments_json.clear();
    while (p < json.size()) {
        p = skip_ws(json, p);
        if (json[p] == '}') break;
        if (json[p] == ',') {
            ++p;
            continue;
        }
        std::string key;
        if (!parse_json_string(json, p, key)) return false;
        p = skip_ws(json, p);
        if (p >= json.size() || json[p] != ':') return false;
        p = skip_ws(json, p + 1);
        const std::size_t end = skip_json_value(json, p);
        if (end <= p) return false;
        if (key == "name" && json[p] == '"') {
            (void)parse_json_string(json, p, out.name);
        } else if (key == "arguments") {
            out.arguments_json = std::string(json.substr(p, end - p));
            if (json[p] == '"') {
                // Already a JSON string: unwrap so clients receive the raw object text.
                std::string unwrapped;
                std::size_t q = p;
                if (parse_json_string(json, q, unwrapped)) out.arguments_json = std::move(unwrapped);
            }
        }
        p = end;
    }
    return !out.name.empty();
}

std::string openai_tool_call_chunk(const StreamIds& ids, const ToolCall& call) {
    std::ostringstream oss;
    oss << "{\"id\":\"weft-" << ids.request_id << "\",\"object\":\"chat.completion.chunk\","
        << "\"created\":" << ids.created_ts << ",\"model\":\"" << json_escape(ids.model)
        << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\","
        << "\"tool_calls\":[{\"index\":0,\"id\":\"call_" << ids.request_id
        << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(call.name)
        << "\",\"arguments\":\"" << json_escape(call.arguments_json)
        << "\"}}]},\"finish_reason\":null}]}";
    return oss.str();
}

std::string openai_reasoning_chunk(const StreamIds& ids, std::string_view text) {
    if (text.empty()) return {};
    std::ostringstream oss;
    oss << "{\"id\":\"weft-" << ids.request_id << "\",\"object\":\"chat.completion.chunk\","
        << "\"created\":" << ids.created_ts << ",\"model\":\"" << json_escape(ids.model)
        << "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\""
        << json_escape(text) << "\"},\"finish_reason\":null}]}";
    return oss.str();
}

}  // namespace weft
