#include "serve/text_tool_salvage.hpp"

#include <cctype>
#include <utility>

#include "serve/api_openai.hpp"
#include "udf/core/tool_call_stream.hpp"

namespace weft {

namespace {

constexpr std::size_t kMaxCaptureBytes = 128U * 1024U;
constexpr std::size_t kMaxInfoBytes = 64U;

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

std::string_view trimmed(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && is_space(text[begin])) ++begin;
    std::size_t end = text.size();
    while (end > begin && is_space(text[end - 1])) --end;
    return text.substr(begin, end - begin);
}

/// The body must be a JSON object or array whose every entry names a declared tool and
/// carries an object (or JSON-string) argument payload.
bool looks_like_call(std::string_view body, const std::vector<std::string>& allowed) {
    const std::string_view t = trimmed(body);
    if (t.empty() || (t.front() != '{' && t.front() != '[')) return false;
    if (!udf::core::tool_json_looks_valid(t)) return false;

    std::vector<ToolCall> calls;
    (void)extract_tool_calls(t, calls);
    if (calls.empty()) return false;
    for (const auto& call : calls) {
        bool known = false;
        for (const auto& name : allowed) {
            if (name == call.name) {
                known = true;
                break;
            }
        }
        if (!known) return false;
        const std::string_view args = trimmed(call.arguments_json);
        if (args.empty() || args.front() != '{' || !udf::core::tool_json_looks_valid(args)) {
            return false;
        }
    }
    return true;
}

}  // namespace

void TextToolSalvage::reset(std::vector<std::string> allowed_names) {
    allowed_ = std::move(allowed_names);
    saw_call_ = false;
    disabled_ = allowed_.empty();
    mode_ = Mode::Plain;
    ticks_ = 0;
    capture_.clear();
    body_at_ = 0;
    emitted_ = 0;
    depth_ = 0;
    in_string_ = false;
    escaped_ = false;
    if (capture_.capacity() < 256U) capture_.reserve(256U);
}

void TextToolSalvage::flush_capture(std::string& out_content) {
    out_content.append(capture_);
    emitted_ += capture_.size();
    capture_.clear();
    ticks_ = 0;
    mode_ = Mode::Plain;
}

void TextToolSalvage::enter_fence(std::string& out_content, std::string& out_calls) {
    (void)out_content;
    (void)out_calls;
    capture_.assign("```");
    body_at_ = 3;
    ticks_ = 0;
    mode_ = Mode::FenceInfo;
}

void TextToolSalvage::resolve_fence(std::string& out_content, std::string& out_calls) {
    const std::size_t body_end =
        capture_.size() >= 3 ? capture_.size() - 3 : capture_.size();
    const std::string_view body(capture_.data() + body_at_, body_end - body_at_);
    if (looks_like_call(body, allowed_)) {
        saw_call_ = true;
        out_calls.append(body.data(), body.size());
        capture_.clear();
        ticks_ = 0;
        mode_ = Mode::Plain;
        return;
    }
    flush_capture(out_content);
}

void TextToolSalvage::resolve_bare(std::string& out_content, std::string& out_calls) {
    if (looks_like_call(capture_, allowed_)) {
        saw_call_ = true;
        out_calls.append(capture_);
        capture_.clear();
        mode_ = Mode::Plain;
        depth_ = 0;
        return;
    }
    flush_capture(out_content);
    depth_ = 0;
    in_string_ = false;
    escaped_ = false;
}

void TextToolSalvage::feed_char(char c, std::string& out_content, std::string& out_calls) {
    if (disabled_) {
        out_content.push_back(c);
        ++emitted_;
        return;
    }

    switch (mode_) {
        case Mode::Plain: {
            if (c == '`') {
                ++ticks_;
                if (ticks_ >= 3U) {
                    ticks_ = 0;
                    enter_fence(out_content, out_calls);
                }
                return;
            }
            if (ticks_ > 0U) {
                // Not a fence after all: replay the backticks we sniffed.
                out_content.append(static_cast<std::size_t>(ticks_), '`');
                emitted_ += ticks_;
                ticks_ = 0;
            }
            if (c == '{' && emitted_ == 0U) {
                // A lone object at the very start of the reply: decide after it closes.
                capture_.assign(1, '{');
                depth_ = 1;
                in_string_ = false;
                escaped_ = false;
                mode_ = Mode::Bare;
                return;
            }
            out_content.push_back(c);
            if (!is_space(c)) ++emitted_;
            return;
        }

        case Mode::FenceInfo: {
            capture_.push_back(c);
            if (c == '\n') {
                body_at_ = capture_.size();
                mode_ = Mode::FenceBody;
                return;
            }
            if (capture_.size() > kMaxInfoBytes) {
                body_at_ = 3;
                mode_ = Mode::FenceBody;
            }
            return;
        }

        case Mode::FenceBody: {
            if (c == '`') {
                ++ticks_;
                capture_.push_back(c);
                if (ticks_ >= 3U) resolve_fence(out_content, out_calls);
                return;
            }
            ticks_ = 0;
            capture_.push_back(c);
            if (capture_.size() > kMaxCaptureBytes) {
                flush_capture(out_content);
                disabled_ = true;
                return;
            }
            // Early out: a fence that opens with anything but JSON is ordinary prose.
            // Stream the buffered prefix now instead of holding the whole block back.
            const std::string_view body(capture_.data() + body_at_,
                                        capture_.size() - body_at_);
            const std::string_view t = trimmed(body);
            if (!t.empty() && t.front() != '{' && t.front() != '[') {
                out_content.append(capture_);
                emitted_ += capture_.size();
                capture_.clear();
                mode_ = Mode::FenceReplay;
            }
            return;
        }

        case Mode::FenceReplay: {
            if (c == '`') {
                ++ticks_;
                if (ticks_ >= 3U) {
                    out_content.append("```");
                    emitted_ += 3U;
                    ticks_ = 0;
                    mode_ = Mode::Plain;
                }
                return;
            }
            if (ticks_ > 0U) {
                out_content.append(static_cast<std::size_t>(ticks_), '`');
                emitted_ += ticks_;
                ticks_ = 0;
            }
            out_content.push_back(c);
            ++emitted_;
            return;
        }

        case Mode::Bare: {
            capture_.push_back(c);
            if (in_string_) {
                if (escaped_) {
                    escaped_ = false;
                } else if (c == '\\') {
                    escaped_ = true;
                } else if (c == '"') {
                    in_string_ = false;
                }
                return;
            }
            if (c == '"') {
                in_string_ = true;
            } else if (c == '{' || c == '[') {
                ++depth_;
            } else if (c == '}' || c == ']') {
                if (--depth_ <= 0) resolve_bare(out_content, out_calls);
            }
            if (capture_.size() > kMaxCaptureBytes) {
                flush_capture(out_content);
                disabled_ = true;
            }
            return;
        }
    }
}

void TextToolSalvage::push(std::string_view text, std::string& out_content,
                           std::string& out_calls) {
    for (const char c : text) feed_char(c, out_content, out_calls);
}

void TextToolSalvage::finish(std::string& out_content, std::string& out_calls) {
    (void)out_calls;
    if (ticks_ > 0U && (mode_ == Mode::Plain || mode_ == Mode::FenceReplay)) {
        out_content.append(static_cast<std::size_t>(ticks_), '`');
        emitted_ += ticks_;
        ticks_ = 0;
    }
    if (!capture_.empty()) {
        // Truncated candidate: showing the raw text is far better than losing it.
        flush_capture(out_content);
    }
    mode_ = Mode::Plain;
    depth_ = 0;
}

}  // namespace weft
