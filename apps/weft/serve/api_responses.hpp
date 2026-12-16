#pragma once

// OpenAI Responses API adapter (`POST /v1/responses`): request parsing plus the
// `response.*` SSE event sequence.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "serve/api_openai.hpp"
#include "serve/protocol_openai.hpp"
#include "serve/stream_types.hpp"
#include "udf/core/chat_template.hpp"

namespace weft {

/// Parses a Responses body (`input` as a string or role/content items, optional
/// `instructions`, `tools`, `tool_choice` and `max_output_tokens`) into the common
/// request shape.
[[nodiscard]] bool parse_responses_request(std::string_view body,
                                           udf::core::ChatTemplateKind chat_kind,
                                           ParsedOpenAiRequest& out,
                                           bool thinking_model = false,
                                           std::optional<bool> default_thinking = std::nullopt);

/// `response.created` + `response.in_progress`.
[[nodiscard]] std::string responses_stream_start(const StreamIds& ids,
                                                 std::uint32_t input_tokens);

/// One `response.output_text.delta`.
[[nodiscard]] std::string responses_stream_text(const StreamIds& ids, std::string_view text);

/// `response.output_text.done` / item completion + `response.completed`.
[[nodiscard]] std::string responses_stream_stop(
    const StreamIds& ids, std::string_view text, const UsageTotals& usage,
    const std::vector<ToolCall>* calls = nullptr);

/// Non-streaming response object.
[[nodiscard]] std::string responses_body(const StreamIds& ids, std::string_view text,
                                         const UsageTotals& usage,
                                         const std::vector<ToolCall>* calls = nullptr);

}  // namespace weft
