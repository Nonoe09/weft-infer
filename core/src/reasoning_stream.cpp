#include "udf/core/reasoning_stream.hpp"

namespace udf::core {

ReasoningSpec reasoning_spec(ReasoningMarkers kind) noexcept {
    switch (kind) {
        case ReasoningMarkers::ThinkTag:
            return ReasoningSpec{"<think>", "</think>", true};
        case ReasoningMarkers::None:
            break;
    }
    return ReasoningSpec{};
}

void ReasoningStream::reset(ReasoningMarkers kind) {
    spec_ = reasoning_spec(kind);
    enabled_ = !spec_.open_marker.empty() || !spec_.close_marker.empty();
    state_ = spec_.require_open ? State::Content : State::Reasoning;
    saw_reasoning_ = false;
    close_seen_ = false;
    pending_.clear();
    if (pending_.capacity() < 64U) pending_.reserve(64U);
}

void ReasoningStream::enter_reasoning(std::string& reasoning) {
    state_ = State::Reasoning;
    saw_reasoning_ = true;
    reasoning.clear();
}

void ReasoningStream::leave_reasoning() {
    state_ = State::Content;
    close_seen_ = true;
}

std::uint32_t ReasoningStream::push(std::string_view piece, std::string& content,
                                    std::string& reasoning) {
    if (!enabled_) {
        if (piece.empty()) return 0U;
        content.append(piece.data(), piece.size());
        return 1U;
    }

    bool wrote_content = false;
    bool wrote_reasoning = false;
    std::size_t i = 0;
    while (i < piece.size()) {
        const char c = piece[i];

        if (state_ == State::Content) {
            if (close_seen_ || spec_.open_marker.empty()) {
                content.push_back(c);
                wrote_content = true;
                ++i;
                continue;
            }
            const std::size_t matched = pending_.size();
            if (matched < spec_.open_marker.size() && c == spec_.open_marker[matched]) {
                pending_.push_back(c);
                ++i;
                if (pending_.size() == spec_.open_marker.size()) {
                    pending_.clear();
                    enter_reasoning(reasoning);
                }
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

        // Reasoning
        if (spec_.close_marker.empty()) {
            reasoning.push_back(c);
            wrote_reasoning = true;
            ++i;
            continue;
        }
        const std::size_t matched = pending_.size();
        if (matched < spec_.close_marker.size() && c == spec_.close_marker[matched]) {
            pending_.push_back(c);
            ++i;
            if (pending_.size() == spec_.close_marker.size()) {
                pending_.clear();
                leave_reasoning();
            }
            continue;
        }
        if (!pending_.empty()) {
            reasoning.append(pending_);
            pending_.clear();
            wrote_reasoning = true;
            continue;  // re-handle `c`
        }
        reasoning.push_back(c);
        wrote_reasoning = true;
        ++i;
    }

    return (wrote_content ? 1U : 0U) + (wrote_reasoning ? 1U : 0U);
}

void ReasoningStream::finish(std::string& content, std::string& reasoning) {
    if (pending_.empty()) return;
    if (state_ == State::Content) {
        content.append(pending_);
    } else {
        reasoning.append(pending_);
    }
    pending_.clear();
}

}  // namespace udf::core
