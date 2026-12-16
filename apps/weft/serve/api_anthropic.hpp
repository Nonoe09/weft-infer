#pragma once

// Anthropic Messages API adapter (`POST /v1/messages`): request parsing plus the
// `event:`-framed SSE sequence Anthropic clients expect.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "serve/api_openai.hpp"
#include "serve/protocol_openai.hpp"
#include "serve/stream_types.hpp"
#include "udf/core/chat_template.hpp"

namespace weft {

/// Parses an Anthropic body into the common request shape (`system`, `messages` with
/// string or block content, `stop_sequences`). Returns false with `out.error_msg` set.
[[nodiscard]] bool parse_anthropic_request(std::string_view body,
                                           udf::core::ChatTemplateKind chat_kind,
                                           ParsedOpenAiRequest& out,
                                           bool thinking_model = false,
                                           std::optional<bool> default_thinking = std::nullopt);

/// `message_start` + `content_block_start`: opens the stream and the first text block.
[[nodiscard]] std::string anthropic_stream_start(const StreamIds& ids, std::uint32_t input_tokens);

/// One `content_block_delta` carrying a text fragment.
[[nodiscard]] std::string anthropic_stream_text(const StreamIds& ids, std::string_view text);

/// `content_block_stop` + `message_delta` + `message_stop`: closes the stream.
[[nodiscard]] std::string anthropic_stream_stop(const StreamIds& ids, const char* stop_reason,
                                                std::uint32_t output_tokens);

/// `content_block_stop` + `tool_use` block + `message_delta(tool_use)` + `message_stop`.
[[nodiscard]] std::string anthropic_tool_stop(const StreamIds& ids, const ToolCall& call,
                                              const UsageTotals& usage);

/// Non-streaming body that returns a `tool_use` content block.
[[nodiscard]] std::string anthropic_tool_body(const StreamIds& ids, std::string_view text,
                                              const ToolCall& call, const UsageTotals& usage);

/// Non-streaming message body.
[[nodiscard]] std::string anthropic_message_body(const StreamIds& ids, std::string_view text,
                                                 const char* stop_reason,
                                                 const UsageTotals& usage);

}  // namespace weft
