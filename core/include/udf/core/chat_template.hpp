#pragma once

// Chat prompt rendering per model family.
//
// The CLI used to hard-code Qwen's ChatML markers, which silently produced garbage
// for Llama 3 and Mistral checkpoints. The template is now selected from
// `model_type` plus the tokenizer's special-token vocabulary and rendered here.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace udf::core {

enum class ChatTemplateKind : std::uint8_t {
    ChatML = 0,  // Qwen2/2.5/3: <|im_start|>role\n ... <|im_end|>
    Llama3 = 1,  // <|start_header_id|>role<|end_header_id|>\n\n ... <|eot_id|>
    Mistral = 2, // [INST] ... [/INST] with <s> ... </s>
    Raw = 3,     // no template: the prompt is passed through verbatim
};

[[nodiscard]] const char* chat_template_name(ChatTemplateKind kind) noexcept;

/// Picks the template from the checkpoint's `model_type` and (optionally) the raw
/// `tokenizer_config.json` text, which is where the special-token spelling lives.
[[nodiscard]] ChatTemplateKind detect_chat_template(std::string_view model_type,
                                                    std::string_view tokenizer_config_json);

/// True for reasoning families (Qwen3 / DeepSeek-R1 / QwQ / any tokenizer that defines a
/// `<think>` token). Qwen2.5 and Qwen2.5-VL are intentionally not thinking models.
[[nodiscard]] bool detect_thinking_model(std::string_view model_type,
                                         std::string_view model_name,
                                         std::string_view tokenizer_config_json,
                                         bool has_think_token) noexcept;

/// One historical function call (assistant turn) or its result (tool turn).
struct ChatToolCall {
    std::string id;         // provider call id (may be empty for text-only models)
    std::string name;
    std::string arguments;  // raw JSON text of the arguments object
};

struct ChatMessage {
    std::string role;  // "system" | "user" | "assistant" | "tool"
    std::string content;
    std::vector<ChatToolCall> tool_calls;  // assistant history
    std::string tool_call_id;              // tool result -> which call

    ChatMessage() = default;
    ChatMessage(std::string role_in, std::string content_in)
        : role(std::move(role_in)), content(std::move(content_in)) {}
    ChatMessage(std::string role_in, std::string content_in, std::vector<ChatToolCall> calls,
                std::string call_id)
        : role(std::move(role_in)),
          content(std::move(content_in)),
          tool_calls(std::move(calls)),
          tool_call_id(std::move(call_id)) {}
};

/// Renders a full prompt ending with the assistant header so the model continues
/// the answer. When the conversation has no system message, `default_system` is
/// inserted (pass an empty string to omit it).
[[nodiscard]] std::string render_chat_prompt(ChatTemplateKind kind,
                                             const std::vector<ChatMessage>& messages,
                                             std::string_view default_system);

/// Convenience wrapper for a single user turn.
[[nodiscard]] std::string render_chat_prompt(ChatTemplateKind kind, std::string_view user_prompt,
                                             std::string_view system_prompt);

/// Template-level thinking control. On a thinking-capable model, an explicit
/// `enable_thinking == false` appends the empty `<think>\\n</think>\\n` block right after
/// the assistant prefix; `true` and `nullopt` stay unchanged. Non-thinking models ignore
/// the flag entirely (zero prompt side effect).
[[nodiscard]] std::string render_chat_prompt_thinking(
    ChatTemplateKind kind, const std::vector<ChatMessage>& messages,
    std::string_view default_system, bool thinking_model,
    std::optional<bool> enable_thinking);

/// Textual marker that closes an assistant turn; the CLI stops when the tokenizer
/// maps it to a token id (empty for Raw).
[[nodiscard]] const char* chat_turn_end_marker(ChatTemplateKind kind) noexcept;

/// System preamble emitted once at the start of a session (empty when the model
/// has no system role, as for Mistral).
[[nodiscard]] std::string render_chat_system_prefix(ChatTemplateKind kind,
                                                    std::string_view system_prompt);

/// One incremental turn, for multi-turn REPLs that keep the KV cache alive.
/// `first_turn` emits the model's begin-of-text / [INST] opener when no system
/// preamble was written. Appending the system prefix, one suffix per message and
/// then the assistant prefix reproduces render_chat_prompt() byte for byte.
[[nodiscard]] std::string render_chat_turn_suffix(ChatTemplateKind kind, std::string_view role,
                                                  std::string_view content, bool first_turn);

/// Opens the assistant reply after a user turn.
[[nodiscard]] std::string render_chat_assistant_prefix(ChatTemplateKind kind);

}  // namespace udf::core
