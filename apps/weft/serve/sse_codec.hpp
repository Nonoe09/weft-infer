#pragma once

// SSE / OpenAI wire payload builders.
//
// Business code composes JSON via these helpers instead of hand-concatenating strings,
// so escape rules and the SSE framing live in exactly one place. Every builder is pure:
// it returns a payload and never touches a socket.

#include <cstdint>
#include <string>
#include <string_view>

namespace weft {

/// `data: <json>\n\n` — one SSE event.
[[nodiscard]] std::string sse_event(std::string_view json);

/// `event: <name>\ndata: <json>\n\n` — a named event (Anthropic/Responses style).
[[nodiscard]] std::string sse_event_named(std::string_view name, std::string_view json);

/// `data: [DONE]\n\n` — stream terminator.
[[nodiscard]] std::string sse_done();

/// `{"error":{"message":...,"type":...}}` for every protocol.
[[nodiscard]] std::string error_json(std::string_view message, const char* type);

}  // namespace weft
