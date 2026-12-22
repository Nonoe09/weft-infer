#pragma once

// OpenAI request shapes for `/v1/chat/completions` and `/v1/completions`.
//
// Parsing only: it turns a request body into a rendered prompt plus sampling knobs.
// Submission, streaming and cancellation belong to the handler.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "udf/core/chat_template.hpp"
#include "udf/core/scheduler.hpp"

namespace weft {

/// Default completion budget when a client omits `max_tokens`. Thinking models spend
/// part of the budget inside `<think>`, so a tiny default (formerly 128) produced empty
/// `content` replies even though the model answered normally.
inline constexpr std::uint32_t kDefaultChatMaxTokens = 4096U;

/// One tool definition supplied by the client (function calling).
struct ParsedToolDef {
    std::string name;
    std::string description;
    std::string input_schema;  // raw JSON of the parameter schema
};

/// One historical function call, from an assistant turn or a provider's tool_use block.
struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments;  // raw JSON text of the arguments object
};

struct ParsedOpenAiRequest {
    bool is_chat = false;
    bool stream = false;
    std::string prompt_text;
    std::uint32_t max_tokens = kDefaultChatMaxTokens;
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
    /// `enable_thinking` (top-level or `chat_template_kwargs.enable_thinking`).
    /// `nullopt` = model default; true/false = explicit template-level switch.
    std::optional<bool> enable_thinking;
    /// Optional per-request thinking token budget (`max_thinking_tokens` / `thinking_budget`
    /// / Anthropic `thinking.budget_tokens`). `nullopt` = inherit server default.
    std::optional<std::uint32_t> max_thinking_tokens;
    /// `stream_options.include_usage`: emit a final usage-only chunk.
    bool include_usage = false;
    /// Tool definitions from the request, and whether tool parsing should be active.
    std::vector<ParsedToolDef> tools;
    /// `tool_choice` semantics: auto (default), none, required, or one named function.
    enum class ToolChoice { Auto, None, Required, Named };
    ToolChoice tool_choice = ToolChoice::Auto;
    std::string tool_choice_name;
    bool tool_choice_none = false;
    /// Ordered image URLs (`data:image/...;base64,...`) and inline image markers.
    std::vector<std::string> image_urls;
    bool has_images = false;
    std::string error_msg;
};

/// System-message preamble that teaches the model the tool-call marker for `chat_kind`.
[[nodiscard]] std::string build_tools_preamble(udf::core::ChatTemplateKind chat_kind,
                                               const std::vector<ParsedToolDef>& tools);

/// Renders chat `messages` through `chat_kind` (or takes `prompt` verbatim for the
/// legacy completion endpoint). Returns false with `out.error_msg` set. `thinking_model`
/// enables template-level `enable_thinking == false` control for reasoning families.
[[nodiscard]] bool parse_openai_request(std::string_view body, bool is_chat,
                                        udf::core::ChatTemplateKind chat_kind,
                                        ParsedOpenAiRequest& out,
                                        bool thinking_model = false,
                                        std::optional<bool> default_thinking = std::nullopt);

/// Shared thinking-control value parsers for all three wire protocols. Each consumes the
/// JSON value starting at `p` and sets `out` when the value expresses an enable/disable
/// decision; `p` always advances past the value.
void parse_thinking_directive(std::string_view body, std::size_t& p, std::optional<bool>& out);
void parse_reasoning_effort_directive(std::string_view body, std::size_t& p,
                                      std::optional<bool>& out);
void parse_chat_template_kwargs_directive(std::string_view body, std::size_t& p,
                                          std::optional<bool>& out);

}  // namespace weft
