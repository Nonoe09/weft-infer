#include "udf/core/tool_call_stream.hpp"

namespace udf::core {

namespace {

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

}  // namespace

ToolMarkerSpec tool_marker_spec(ToolMarkerKind kind) noexcept {
    switch (kind) {
        case ToolMarkerKind::QwenToolCall:
            return ToolMarkerSpec{"<tool_call>", "</tool_call>", false};
        case ToolMarkerKind::LlamaPythonTag:
            return ToolMarkerSpec{"<|python_tag|>", {}, true};
        case ToolMarkerKind::MistralToolCalls:
            return ToolMarkerSpec{"[TOOL_CALLS]", {}, true};
        case ToolMarkerKind::None:
            break;
    }
    return ToolMarkerSpec{};
}

void ToolCallStream::reset(ToolMarkerKind kind) {
    state_ = State::Content;
    spec_ = tool_marker_spec(kind);
    enabled_ = !spec_.open_marker.empty();
    saw_call_ = false;
    last_call_valid_ = false;
    malformed_ = 0;
    pending_.clear();
    if (pending_.capacity() < 64U) pending_.reserve(64U);
    close_mark_len_ = 0;
    json_mode_ = false;
    json_started_ = false;
    in_string_ = false;
    escaped_ = false;
    depth_ = 0;
}

void ToolCallStream::emit(std::string& content, std::string_view text) {
    if (!text.empty()) content.append(text.data(), text.size());
}

void ToolCallStream::enter_call(std::string& arguments) {
    state_ = State::InCall;
    saw_call_ = true;
    last_call_valid_ = false;
    json_mode_ = false;
    json_started_ = false;
    in_string_ = false;
    escaped_ = false;
    depth_ = 0;
    close_mark_len_ = 0;
    arguments.clear();
}

void ToolCallStream::close_call(std::string& content, std::string& /*arguments*/) {
    last_call_valid_ = json_started_ && depth_ == 0 && !in_string_;
    if (!last_call_valid_) {
        // Never repair and never drop: mark the block so the client sees the failure.
        ++malformed_;
        content += "<tool_call_malformed>";
    }
    state_ = State::Done;
}

std::uint32_t ToolCallStream::push(std::string_view piece, std::string& content,
                                   std::string& arguments) {
    if (!enabled_ || state_ == State::Done) {
        emit(content, piece);
        return piece.empty() ? 0U : 1U;
    }
    bool wrote_content = false;
    bool wrote_call = false;

    std::size_t i = 0;
    while (i < piece.size()) {
        const char c = piece[i];

        if (state_ == State::Done) {
            content.push_back(c);
            wrote_content = true;
            ++i;
            continue;
        }

        if (state_ == State::Content) {
            const std::size_t matched = pending_.size();
            if (matched < spec_.open_marker.size() && c == spec_.open_marker[matched]) {
                pending_.push_back(c);
                if (pending_.size() == spec_.open_marker.size()) {
                    pending_.clear();
                    enter_call(arguments);
                    wrote_call = true;
                }
                ++i;
                continue;
            }
            if (!pending_.empty()) {
                content.append(pending_);
                pending_.clear();
                wrote_content = true;
                continue;  // re-handle `c`
            }
            content.push_back(c);
            wrote_content = true;
            ++i;
            continue;
        }

        // ---- inside a call ----
        // 1. The close marker wins over everything, so even a broken JSON body ends.
        if (!spec_.close_marker.empty()) {
            if (close_mark_len_ < spec_.close_marker.size() &&
                c == spec_.close_marker[close_mark_len_]) {
                ++close_mark_len_;
                ++i;
                if (close_mark_len_ == spec_.close_marker.size()) {
                    close_mark_len_ = 0;
                    close_call(content, arguments);
                }
                continue;
            }
            if (close_mark_len_ > 0) {
                arguments.append(spec_.close_marker.data(), close_mark_len_);
                close_mark_len_ = 0;
                wrote_call = true;
                continue;  // re-handle `c` as body content
            }
        }

        // 2. Optional leading whitespace, then classify the body.
        if (!json_started_ && is_space(c)) {
            arguments.push_back(c);
            wrote_call = true;
            ++i;
            continue;
        }
        if (!json_started_) {
            json_started_ = true;
            if (c == '{' || c == '[') {
                json_mode_ = true;
                depth_ = 1;
            } else if (spec_.close_marker.empty()) {
                // Brace-terminated syntax with a non-JSON body: unusable, close now.
                ++i;
                close_call(content, arguments);
                continue;
            }
            arguments.push_back(c);
            wrote_call = true;
            ++i;
            continue;
        }

        arguments.push_back(c);
        wrote_call = true;
        if (json_mode_) {
            if (in_string_) {
                if (escaped_) {
                    escaped_ = false;
                } else if (c == '\\') {
                    escaped_ = true;
                } else if (c == '"') {
                    in_string_ = false;
                }
            } else if (c == '"') {
                in_string_ = true;
            } else if (c == '{' || c == '[') {
                ++depth_;
            } else if (c == '}' || c == ']') {
                --depth_;
                if (depth_ <= 0) {
                    json_mode_ = false;
                    if (spec_.close_marker.empty()) {
                        ++i;
                        close_call(content, arguments);
                        continue;
                    }
                }
            }
        }
        ++i;
    }

    return (wrote_content ? 1U : 0U) + (wrote_call ? 1U : 0U);
}

void ToolCallStream::finish(std::string& content, std::string& arguments) {
    if (!pending_.empty()) {
        content.append(pending_);
        pending_.clear();
    }
    if (state_ == State::InCall) {
        if (close_mark_len_ > 0) {
            arguments.append(spec_.close_marker.data(), close_mark_len_);
            close_mark_len_ = 0;
        }
        close_call(content, arguments);
    }
}

bool tool_json_looks_valid(std::string_view text) noexcept {
    std::size_t i = 0;
    while (i < text.size() && is_space(text[i])) ++i;
    if (i >= text.size() || (text[i] != '{' && text[i] != '[')) return false;
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (; i < text.size(); ++i) {
        const char c = text[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            if (++depth > 64) return false;
        } else if (c == '}' || c == ']') {
            if (--depth < 0) return false;
            if (depth == 0) {
                for (std::size_t j = i + 1; j < text.size(); ++j) {
                    if (!is_space(text[j])) return false;
                }
                return true;
            }
        }
    }
    return false;
}

}  // namespace udf::core
