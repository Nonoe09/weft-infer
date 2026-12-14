#pragma once

// OpenAI-compatible rendering: chunk payloads, final bodies and the model list.
// Request parsing lives in protocol_openai.cpp; framing lives in sse_codec.cpp.

#include <string>
#include <vector>
#include <string_view>

#include "serve/stream_types.hpp"

namespace weft {

/// One streaming chunk (`chat.completion.chunk` / `text_completion`). An empty `text`
/// with a null `finish_reason` is the assistant-role preamble.
[[nodiscard]] std::string openai_stream_chunk(const StreamIds& ids, std::string_view text,
                                              bool include_role, const char* finish_reason,
                                              const char* extra_json = nullptr);

/// Non-streaming completion body with usage accounting.
[[nodiscard]] std::string openai_completion_body(const StreamIds& ids, std::string_view text,
                                                 const char* finish_reason,
                                                 const UsageTotals& usage);

/// `{"object":"list","data":[...]}` for `GET /v1/models`.
[[nodiscard]] std::string openai_models_json(std::string_view model_id,
                                             std::uint32_t context_length,
                                             std::uint32_t max_model_len,
                                             bool vision = false,
                                             bool thinking = false);

/// Usage-only streaming chunk (`stream_options.include_usage`).
[[nodiscard]] std::string openai_usage_chunk(const StreamIds& ids, const UsageTotals& usage);

/// One function call split out of the model's textual output.
struct ToolCall {
    std::string id;              // empty = the emitter synthesises one
    std::string name;
    std::string arguments_json;  // raw JSON text of the arguments value
};

/// Extracts `name` and `arguments` from the first call in `json`. False when unusable.
[[nodiscard]] bool extract_tool_call(std::string_view json, ToolCall& out);

/// Extracts every call in `json`: `<tool_call>` blocks arrive concatenated, Mistral
/// emits a JSON array, and some checkpoints emit back-to-back objects. Each call keeps
/// its own name/arguments so parallel calls never overwrite one another.
[[nodiscard]] std::size_t extract_tool_calls(std::string_view json, std::vector<ToolCall>& out);

/// One chunk carrying a complete `tool_calls` entry at `index` (0, 1, ...).
[[nodiscard]] std::string openai_tool_call_chunk(const StreamIds& ids, const ToolCall& call,
                                                 std::size_t index);

/// One chunk carrying `delta.reasoning_content`.
[[nodiscard]] std::string openai_reasoning_chunk(const StreamIds& ids, std::string_view text);

/// Completion body with optional reasoning text and tool call.
[[nodiscard]] std::string openai_completion_body_ex(const StreamIds& ids, std::string_view text,
                                                    const char* finish_reason,
                                                    const UsageTotals& usage,
                                                    std::string_view reasoning,
                                                    const std::vector<ToolCall>* calls,
                                                    const char* extra_json = nullptr);

}  // namespace weft
