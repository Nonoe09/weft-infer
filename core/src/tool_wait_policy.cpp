#include "udf/core/tool_wait_policy.hpp"

#include <algorithm>
#include <cctype>
#include <initializer_list>

namespace udf::core {

namespace {

std::string lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        out.push_back(c);
    }
    return out;
}

bool contains_any(std::string_view s, std::initializer_list<std::string_view> needles) {
    for (const auto needle : needles) {
        if (s.find(needle) != std::string_view::npos) return true;
    }
    return false;
}

} // namespace

bool ToolWaitPolicy::looks_slow(std::string_view tool_name) noexcept {
    const std::string name = lower_ascii(tool_name);
    if (name.empty()) return false;
    if (contains_any(name, {"read_file", "list_dir", "list_files", "glob", "grep",
                            "search", "stat", "pwd", "get_file", "view_file"})) {
        return false;
    }
    return contains_any(name, {"bash", "shell", "exec", "run_command", "run_terminal",
                               "pytest", "test", "build", "compile", "cmake", "make",
                               "cargo", "npm", "pnpm", "yarn", "pip", "install", "git",
                               "docker", "kubectl", "deploy", "benchmark"});
}

void ToolWaitPolicy::record(std::string_view tool_name, double wait_ms) {
    if (tool_name.empty() || wait_ms < 0.0) return;
    const std::string key(tool_name);
    auto it = samples_.find(key);
    if (it == samples_.end()) {
        samples_.emplace(key, wait_ms);
    } else {
        it->second = kEmaAlpha * wait_ms + (1.0 - kEmaAlpha) * it->second;
    }
}

double ToolWaitPolicy::predicted_wait_ms(std::string_view tool_name) const {
    const std::string key(tool_name);
    auto it = samples_.find(key);
    if (it != samples_.end()) return it->second;
    return looks_slow(tool_name) ? kDefaultSlowMs : kDefaultFastMs;
}

bool ToolWaitPolicy::is_slow(std::string_view tool_name, double threshold_ms) const {
    return predicted_wait_ms(tool_name) >= threshold_ms;
}

} // namespace udf::core
