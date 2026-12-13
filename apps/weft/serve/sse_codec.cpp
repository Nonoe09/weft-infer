#include "serve/sse_codec.hpp"

#include <sstream>

#include "serve/json_util.hpp"

namespace weft {

std::string sse_event(std::string_view json) {
    std::string out;
    out.reserve(json.size() + 8U);
    out.append("data: ");
    out.append(json);
    out.append("\n\n");
    return out;
}

std::string sse_done() { return "data: [DONE]\n\n"; }

std::string openai_delta_json(const OpenAiStreamIds& ids, std::string_view text,
                              bool include_role, const char* finish_reason) {
    std::ostringstream oss;
    oss << "{\"id\":\"weft-" << ids.request_id << "\",\"object\":\""
        << (ids.is_chat ? "chat.completion.chunk" : "text_completion")
        << "\",\"created\":" << ids.created_ts << ",\"model\":\"" << json_escape(ids.model)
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
    oss << "}]}";
    return oss.str();
}

std::string openai_final_json(const OpenAiStreamIds& ids, std::string_view text,
                              const char* finish_reason, std::uint32_t prompt_tokens,
                              std::uint32_t completion_tokens, std::uint32_t cached_tokens) {
    std::ostringstream oss;
    oss << "{\"id\":\"weft-" << ids.request_id << "\",\"object\":\""
        << (ids.is_chat ? "chat.completion" : "text_completion")
        << "\",\"created\":" << ids.created_ts << ",\"model\":\"" << json_escape(ids.model)
        << "\",\"choices\":[{\"index\":0,";
    if (ids.is_chat) {
        oss << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(text) << "\"}";
    } else {
        oss << "\"text\":\"" << json_escape(text) << "\"";
    }
    oss << ",\"finish_reason\":\"" << finish_reason << "\"}],"
        << "\"usage\":{\"prompt_tokens\":" << prompt_tokens
        << ",\"completion_tokens\":" << completion_tokens << ",\"cached_tokens\":"
        << cached_tokens << ",\"total_tokens\":" << (prompt_tokens + completion_tokens) << "}}";
    return oss.str();
}

std::string error_json(std::string_view message, const char* type) {
    std::string out = "{\"error\":{\"message\":\"";
    out += json_escape(message);
    out += "\",\"type\":\"";
    out += type;
    out += "\"}}";
    return out;
}

}  // namespace weft
