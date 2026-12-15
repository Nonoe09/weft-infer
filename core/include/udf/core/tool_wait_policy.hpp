#pragma once

// Lightweight tool round-trip EMA policy used to park / retain KV state during
// agent tool windows. Fast local tools keep their session suffix protected in
// the hot Radix LRU; slow build/test tools demote the exclusive suffix so it is
// reclaimed first while shared prefixes stay resident.

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>

namespace udf::core {

class ToolWaitPolicy {
public:
    /// Default wait threshold separating fast (ms) from slow (seconds) tools.
    static constexpr double kSlowThresholdMs = 1500.0;
    static constexpr double kDefaultFastMs = 80.0;
    static constexpr double kDefaultSlowMs = 2500.0;
    static constexpr double kEmaAlpha = 0.35;

    /// Heuristic classification by tool name (for first-seen tools without samples).
    [[nodiscard]] static bool looks_slow(std::string_view tool_name) noexcept;

    /// Records an observed round-trip wait for `tool_name` and updates its EMA.
    void record(std::string_view tool_name, double wait_ms);

    /// Predicted wait in ms: EMA when sampled, otherwise a name heuristic.
    [[nodiscard]] double predicted_wait_ms(std::string_view tool_name) const;

    /// True when the tool's predicted or heuristic wait is >= threshold.
    [[nodiscard]] bool is_slow(std::string_view tool_name,
                               double threshold_ms = kSlowThresholdMs) const;

    void clear() { samples_.clear(); }

private:
    std::unordered_map<std::string, double> samples_;
};

} // namespace udf::core
