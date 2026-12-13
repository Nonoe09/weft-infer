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

std::string sse_event_named(std::string_view name, std::string_view json) {
    std::string out;
    out.reserve(name.size() + json.size() + 12U);
    out.append("event: ");
    out.append(name);
    out.append("\ndata: ");
    out.append(json);
    out.append("\n\n");
    return out;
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
