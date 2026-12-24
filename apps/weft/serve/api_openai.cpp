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
                                      std::string_view reasoning,
                                      const std::vector<ToolCall>* calls,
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
        if (calls && !calls->empty()) {
            oss << ",\"tool_calls\":[";
            for (std::size_t i = 0; i < calls->size(); ++i) {
                const ToolCall& call = (*calls)[i];
                if (i != 0) oss << ',';
                oss << "{\"index\":" << i << ",\"id\":\""
                    << json_escape(call.id.empty() ? ("call_" + std::to_string(ids.request_id) +
                                                      "_" + std::to_string(i))
                                                   : call.id)
                    << "\",\"type\":\"function\",\"function\":{\"name\":\""
                    << json_escape(call.name) << "\",\"arguments\":\""
                    << json_escape(call.arguments_json) << "\"}}";
            }
            oss << "]";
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
        << ",\"cached_tokens\":" << usage.cached_tokens
        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << usage.cached_tokens << "}"
        << ",\"total_tokens\":" << (usage.prompt_tokens + usage.completion_tokens) << "}}";
    return oss.str();
}

std::string openai_models_json(std::string_view model_id, std::uint32_t context_length,
                               std::uint32_t max_model_len, bool vision, bool thinking) {
    if (model_id.empty()) return "{\"object\":\"list\",\"data\":[]}";
    // Clients such as Claude Code / Cline size their context planner from these two
    // fields, so report the *effective* window (context_length) and the model's own
    // ceiling (max_model_len) instead of leaving them to guess.
    return "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_id) +
           "\",\"object\":\"model\",\"owned_by\":\"weft\",\"context_length\":" +
           std::to_string(context_length) + ",\"max_model_len\":" +
           std::to_string(max_model_len) + ",\"vision\":" + (vision ? "true" : "false") +
           ",\"thinking\":" + (thinking ? "true" : "false") + "}]}";
}

bool extract_tool_call(std::string_view json, ToolCall& out) {
    std::vector<ToolCall> calls;
    return extract_tool_calls(json, calls) > 0 ? (out = calls.front(), true) : false;
}

std::size_t extract_tool_calls(std::string_view json, std::vector<ToolCall>& out) {
    std::size_t p = skip_ws(json, 0);
    const std::size_t before = out.size();
    while (p < json.size()) {
        p = skip_ws(json, p);
        if (p >= json.size()) break;
        if (json[p] == ',') {
            ++p;
            continue;
        }
        if (json[p] == '[' || json[p] == ']') {  // Mistral array wrapper
            ++p;
            continue;
        }
        if (json[p] != '{') break;
        ToolCall call;
        std::size_t q = p;
        ++q;
        bool usable = false;
        while (q < json.size()) {
            q = skip_ws(json, q);
            if (q >= json.size() || json[q] == '}') break;
            if (json[q] == ',') {
                ++q;
                continue;
            }
            std::string key;
            if (!parse_json_string(json, q, key)) break;
            q = skip_ws(json, q);
            if (q >= json.size() || json[q] != ':') break;
            q = skip_ws(json, q + 1);
            const std::size_t end = skip_json_value(json, q);
            if (end <= q) break;
            if (key == "name" && json[q] == '"') {
                (void)parse_json_string(json, q, call.name);
                usable = true;
            } else if (key == "id" && json[q] == '"') {
                (void)parse_json_string(json, q, call.id);
            } else if (key == "arguments") {
                call.arguments_json = std::string(json.substr(q, end - q));
                if (json[q] == '"') {
                    // Already a JSON string: unwrap so clients receive the raw object text.
                    std::string unwrapped;
                    std::size_t r = q;
                    if (parse_json_string(json, r, unwrapped)) {
                        call.arguments_json = std::move(unwrapped);
                    }
                }
                usable = true;
            }
            q = end;
        }
        const std::size_t close = q < json.size() ? q + 1 : q;
        if (usable && !call.name.empty()) out.push_back(std::move(call));
        p = close;
        // A malformed tail must not loop forever.
        if (p == before && close <= p) break;
    }
    return out.size() - before;
}

std::string openai_tool_call_chunk(const StreamIds& ids, const ToolCall& call,
                                   std::size_t index) {
    std::ostringstream oss;
    oss << "{\"id\":\"weft-" << ids.request_id << "\",\"object\":\"chat.completion.chunk\","
        << "\"created\":" << ids.created_ts << ",\"model\":\"" << json_escape(ids.model)
        << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\","
        << "\"tool_calls\":[{\"index\":" << index << ",\"id\":\""
        << json_escape(call.id.empty() ? ("call_" + std::to_string(ids.request_id) + "_" +
                                         std::to_string(index))
                                      : call.id)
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
