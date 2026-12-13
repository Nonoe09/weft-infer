#pragma once

// OpenAI request shapes for `/v1/chat/completions` and `/v1/completions`.
//
// Parsing only: it turns a request body into a rendered prompt plus sampling knobs.
// Submission, streaming and cancellation belong to the handler.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "udf/core/chat_template.hpp"
#include "udf/core/scheduler.hpp"

namespace weft {

struct ParsedOpenAiRequest {
    bool is_chat = false;
    bool stream = false;
    std::string prompt_text;
    std::uint32_t max_tokens = 128;
    float temperature = 0.0f;
    float top_p = 0.95f;
    std::uint32_t top_k = 40;
    float rep_penalty = 1.0f;
    std::uint64_t seed = 42;
    std::vector<std::string> stop_strings;
    /// Admission class (RFC-007 section 4); echoed as `X-Weft-Priority`.
    udf::core::RequestPriority priority = udf::core::RequestPriority::Agent;
    /// True when the request declared tools, which enables tool-call splitting.
    bool tools_requested = false;
    /// True when the request asked for thinking/reasoning output.
    bool reasoning_requested = false;
    std::string error_msg;
};

/// Renders chat `messages` through `chat_kind` (or takes `prompt` verbatim for the
/// legacy completion endpoint). Returns false with `out.error_msg` set.
[[nodiscard]] bool parse_openai_request(std::string_view body, bool is_chat,
                                        udf::core::ChatTemplateKind chat_kind,
                                        ParsedOpenAiRequest& out);

}  // namespace weft
