#pragma once

// Textual tool-call salvage for models that describe a call instead of emitting the
// protocol marker (RFC-006 follow-up).
//
// Qwen2.5-Instruct in particular regresses to a fenced block when the rendered prompt is
// not exactly the shape it was trained on:
//
//     ```python
//     {"name": "write_file", "arguments": {"path": "hello.txt", "content": "..."}}
//     ```
//
// The splitter in `core/` only understands `<tool_call>`. This stage runs on the *prose*
// channel it produces, holds back a fenced block or a leading bare JSON object just long
// enough to decide what it is, and either promotes it to a real call or replays it
// verbatim. Promotion is deliberately strict, so an ordinary code answer is never eaten:
//   1. the body must be structurally valid JSON,
//   2. it must contain at least one object with a string `name` and an `arguments` value
//      that is an object or a JSON-encoded object,
//   3. every `name` must appear in the request's own tool whitelist.
//
// Allocation: one buffer bounded by `kMaxCaptureBytes`; once it overflows the stage stops
// capturing for the rest of the request and streams everything through.

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace weft {

class TextToolSalvage {
public:
    /// Names declared by the request. An empty list disables promotion entirely.
    void reset(std::vector<std::string> allowed_names);

    /// Splits `text` into visible prose (`out_content`) and promoted call JSON
    /// (`out_calls`, consumed by `extract_tool_calls`).
    void push(std::string_view text, std::string& out_content, std::string& out_calls);

    /// Flushes a candidate that never closed (a truncated answer must stay visible).
    void finish(std::string& out_content, std::string& out_calls);

    [[nodiscard]] bool saw_call() const noexcept { return saw_call_; }

    /// True when a candidate was held back and has not been resolved yet.
    [[nodiscard]] bool holding() const noexcept { return mode_ != Mode::Plain; }

private:
    enum class Mode : unsigned char {
        Plain = 0,      // normal prose
        FenceInfo,      // after ```, reading the language tag up to the newline
        FenceBody,      // inside ``` ... ```, buffering a JSON-looking block
        FenceReplay,    // inside ``` ... ``` that will not be promoted: stream it out
        Bare,           // leading JSON object with no fence
    };

    void feed_char(char c, std::string& out_content, std::string& out_calls);
    void enter_fence(std::string& out_content, std::string& out_calls);
    void resolve_fence(std::string& out_content, std::string& out_calls);
    void flush_capture(std::string& out_content);
    void resolve_bare(std::string& out_content, std::string& out_calls);

    std::vector<std::string> allowed_;
    bool saw_call_ = false;
    bool disabled_ = false;
    Mode mode_ = Mode::Plain;

    /// Consecutive backticks seen in Plain / FenceBody.
    unsigned char ticks_ = 0;
    /// Capture buffer: the exact bytes of the candidate, fences included.
    std::string capture_;
    /// Where the JSON body starts inside `capture_` (after ``` + language tag).
    std::size_t body_at_ = 0;
    /// Characters emitted so far, used to only sniff a bare object at the very start.
    std::size_t emitted_ = 0;

    // Bare-object JSON state.
    std::int32_t depth_ = 0;
    bool in_string_ = false;
    bool escaped_ = false;
};

}  // namespace weft
