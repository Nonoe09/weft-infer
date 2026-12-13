#include "serve/tool_choice.hpp"

#include "serve/json_util.hpp"

namespace weft {

bool parse_tool_choice(std::string_view body, std::size_t& p, ParsedOpenAiRequest& out) {
    if (p >= body.size()) return true;
    if (body[p] == '"') {
        std::string choice;
        (void)parse_json_string(body, p, choice);
        if (choice == "none") {
            out.tool_choice = ParsedOpenAiRequest::ToolChoice::None;
        } else if (choice == "auto") {
            out.tool_choice = ParsedOpenAiRequest::ToolChoice::Auto;
        } else if (choice == "required" || choice == "any") {
            out.tool_choice = ParsedOpenAiRequest::ToolChoice::Required;
        } else {
            out.error_msg = "Invalid tool_choice '" + choice +
                            "'; expected none|auto|required or a function object";
            return false;
        }
        out.tool_choice_none = out.tool_choice == ParsedOpenAiRequest::ToolChoice::None;
        return true;
    }
    if (body[p] == '{') {
        const std::size_t end_v = skip_json_value(body, p);
        const std::string_view slice = body.substr(p, end_v - p);
        const std::size_t name_pos = slice.find("\"name\"");
        if (name_pos == std::string_view::npos) {
            out.error_msg =
                "tool_choice object must be {\"type\":\"function\",\"function\":{\"name\":...}}";
            return false;
        }
        std::size_t q = p + name_pos + 6;
        q = skip_ws(body, q);
        if (q < body.size() && body[q] == ':') {
            q = skip_ws(body, q + 1);
        }
        std::string name;
        if (!parse_json_string(body, q, name) || name.empty()) {
            out.error_msg = "tool_choice.function.name must be a non-empty string";
            return false;
        }
        out.tool_choice = ParsedOpenAiRequest::ToolChoice::Named;
        out.tool_choice_name = std::move(name);
        out.tool_choice_none = false;
        p = end_v;
        return true;
    }
    out.error_msg = "tool_choice must be a string or a function object";
    return false;
}

bool validate_tool_choice(const ParsedOpenAiRequest& request, std::string& error_msg) {
    if (request.tool_choice != ParsedOpenAiRequest::ToolChoice::Named) return true;
    for (const auto& def : request.tools) {
        if (def.name == request.tool_choice_name) return true;
    }
    error_msg = "tool_choice names an unknown function '" + request.tool_choice_name + "'";
    return false;
}

}  // namespace weft
