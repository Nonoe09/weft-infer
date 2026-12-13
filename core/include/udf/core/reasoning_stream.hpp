#pragma once

// Incremental splitter for chain-of-thought output (RFC-006 3.2).
//
// Reasoning models emit their thinking first, usually wrapped in a marker pair. This
// class routes the stream into `reasoning` and `content` while tolerating a marker that
// is split across tokens. When the model has no reasoning markers the parser is disabled
// and `push` is a single append (zero overhead, zero allocation).

#include <cstdint>
#include <string>
#include <string_view>

namespace udf::core {

enum class ReasoningMarkers : std::uint8_t {
    None = 0,   // not a reasoning model: straight pass-through
    ThinkTag = 1,
};

struct ReasoningSpec {
    std::string_view open_marker;
    std::string_view close_marker;
    /// True when text before `open_marker` is answer content (Qwen3-thinking style).
    /// False when everything before `close_marker` is reasoning (DeepSeek-R1 distill).
    bool require_open = true;
};

[[nodiscard]] ReasoningSpec reasoning_spec(ReasoningMarkers kind) noexcept;

class ReasoningStream {
public:
    ReasoningStream() = default;

    void reset(ReasoningMarkers kind = ReasoningMarkers::None);

    /// Consumes one decoded piece; appends to `content` and/or `reasoning`.
    /// Returns the number of channels written (0..2).
    std::uint32_t push(std::string_view piece, std::string& content, std::string& reasoning);

    /// Flushes any held-back marker bytes at end of stream.
    void finish(std::string& content, std::string& reasoning);

    [[nodiscard]] bool in_reasoning() const noexcept { return state_ == State::Reasoning; }
    [[nodiscard]] bool saw_reasoning() const noexcept { return saw_reasoning_; }
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

private:
    enum class State : std::uint8_t { Content = 0, Reasoning };

    void enter_reasoning(std::string& reasoning);
    void leave_reasoning();

    State state_ = State::Content;
    ReasoningSpec spec_{};
    bool enabled_ = false;
    bool saw_reasoning_ = false;
    bool close_seen_ = false;
    std::string pending_;
};

}  // namespace udf::core
