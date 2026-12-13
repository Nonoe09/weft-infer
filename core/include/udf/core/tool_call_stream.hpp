#pragma once

// Incremental splitter for streamed tool calls (RFC-006 3.1).
//
// Models emit a textual call block inside their normal token stream. This class turns
// that stream into two channels — prose and call JSON — while handling markers that are
// split across token boundaries. Invalid JSON is never repaired: the raw text is routed
// back to `content` and `malformed_count()` increments, so the caller can surface it.
//
// Allocation discipline: the parser keeps at most one marker's worth of bytes (<= 32) in
// its own buffer, everything else is appended to caller-owned strings. After `reset()`
// a steady-state stream performs no heap allocation.

#include <cstdint>
#include <string>
#include <string_view>

namespace udf::core {

enum class ToolMarkerKind : std::uint8_t {
    None = 0,        // never enter a call (parsers disabled)
    QwenToolCall = 1,   // <tool_call> {json} </tool_call>
    LlamaPythonTag = 2, // <|python_tag|> {json}   (call ends at balanced braces)
    MistralToolCalls = 3, // [TOOL_CALLS] [{json}, ...] (array is captured verbatim)
};

struct ToolMarkerSpec {
    std::string_view open_marker;
    std::string_view close_marker;  // empty => brace-terminated
    bool brace_terminated = false;
};

[[nodiscard]] ToolMarkerSpec tool_marker_spec(ToolMarkerKind kind) noexcept;

class ToolCallStream {
public:
    ToolCallStream() = default;

    /// Resets the parser for one request. Allocation-free once capacity exists.
    void reset(ToolMarkerKind kind = ToolMarkerKind::None);

    /// Consumes one decoded text piece. Returns the number of channels written (0..2):
    /// prose is appended to `content`, call JSON to `arguments`.
    std::uint32_t push(std::string_view piece, std::string& content, std::string& arguments);

    /// Flushes held-back marker bytes (call at end of stream).
    void finish(std::string& content, std::string& arguments);

    [[nodiscard]] bool in_call() const noexcept { return state_ == State::InCall; }
    [[nodiscard]] bool saw_call() const noexcept { return saw_call_; }
    [[nodiscard]] bool call_closed() const noexcept { return state_ == State::Done; }
    [[nodiscard]] std::uint32_t malformed_count() const noexcept { return malformed_; }
    /// True when the last closed call passed the JSON structural check.
    [[nodiscard]] bool last_call_valid() const noexcept { return last_call_valid_; }

private:
    enum class State : std::uint8_t { Content = 0, InCall, Done };

    void emit(std::string& content, std::string_view text);
    void enter_call(std::string& arguments);
    void close_call(std::string& content, std::string& arguments);

    State state_ = State::Content;
    ToolMarkerSpec spec_{};
    bool enabled_ = false;
    bool saw_call_ = false;
    bool last_call_valid_ = false;
    std::uint32_t malformed_ = 0;

    // Incremental marker matching (bounded by the marker length).
    std::string pending_;
    std::uint32_t close_mark_len_ = 0;

    // JSON structural state.
    bool json_mode_ = false;
    bool json_started_ = false;
    bool in_string_ = false;
    bool escaped_ = false;
    std::int32_t depth_ = 0;
};

/// Structural JSON check used by the splitter and by tests (no arena, no recursion
/// beyond nesting depth 64). Returns false for truncated/oversized input.
[[nodiscard]] bool tool_json_looks_valid(std::string_view text) noexcept;

}  // namespace udf::core
