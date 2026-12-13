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

/// Identity fields echoed in every OpenAI chunk.
struct OpenAiStreamIds {
    std::uint64_t request_id = 0;
    std::uint64_t created_ts = 0;
    bool is_chat = true;
    std::string_view model;
};

/// `data: <json>\n\n` — one SSE event.
[[nodiscard]] std::string sse_event(std::string_view json);

/// `data: [DONE]\n\n` — stream terminator.
[[nodiscard]] std::string sse_done();

/// One streaming chunk. `text` empty plus `finish_reason` null is the role preamble.
[[nodiscard]] std::string openai_delta_json(const OpenAiStreamIds& ids, std::string_view text,
                                            bool include_role, const char* finish_reason);

/// Non-streaming completion body.
[[nodiscard]] std::string openai_final_json(const OpenAiStreamIds& ids, std::string_view text,
                                            const char* finish_reason,
                                            std::uint32_t prompt_tokens,
                                            std::uint32_t completion_tokens,
                                            std::uint32_t cached_tokens);

/// `{"error":{"message":...,"type":...}}` for every protocol.
[[nodiscard]] std::string error_json(std::string_view message, const char* type);

}  // namespace weft
