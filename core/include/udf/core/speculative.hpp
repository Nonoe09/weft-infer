#pragma once

#include <array>
#include <cstdint>
#include <vector>
#include "udf/core/forward_graph.hpp"

namespace udf::core {

inline constexpr std::uint32_t kMaxDraftTokens = 6;
struct SpeculativeConfig {
    std::uint32_t max_draft_tokens = 6;
    float confidence_threshold = 0.1f;
    float initial_acceptance_ema = 0.8f;
};
struct SpeculativeRoundInput {
    std::int32_t pending_token = 0;
    std::uint32_t seq_slot = 0;
    // Includes pending_token. Target KV contains history_len - 1 tokens.
    const std::int32_t* history = nullptr;
    std::uint32_t history_len = 0;
    std::uint32_t max_output_tokens = 7;
};
struct SpeculativeRoundTiming {
    double draft_ms = 0.0;      // proposals (k sequential draft forwards + snapshots)
    double verify_ms = 0.0;     // target multi-row forward + device verification
    double catchup_ms = 0.0;    // draft two-token catch-up after full acceptance
    double rollback_ms = 0.0;   // target/draft KV rollback
    std::uint32_t draft_steps = 0;
    std::uint32_t catchup_calls = 0;
};

struct SpeculativeRoundOutput {
    std::array<std::int32_t, 7> token_ids{};
    std::uint32_t num_tokens = 0;
    std::uint32_t proposed = 0;
    std::uint32_t accepted = 0;
    bool fully_accepted = false;
    SpeculativeRoundTiming timing;
};

/// Implementations retain normalized proposal distributions across the verify forward.
class IDraftProposer {
public:
    virtual ~IDraftProposer() = default;
    virtual Status propose(std::int32_t pending, std::uint32_t position,
        std::uint32_t slot, const std::int32_t* history, std::uint32_t history_len,
        const SamplingParams& sampling, std::uint32_t snapshot_slot,
        DeviceSlice& distribution, float& probability, std::int32_t& token,
        std::uint64_t& rng) = 0;
    virtual Status rollback(std::uint32_t slot, std::uint32_t length) = 0;
    /// Full acceptance consumes the final draft token and target bonus in one forward.
    virtual Status catch_up(const std::int32_t* tokens, std::uint32_t count,
        std::uint32_t position, std::uint32_t slot, const SamplingParams& sampling) = 0;
};

class MvpDraftProposer final : public IDraftProposer {
public:
    Status initialize(MvpEngine* engine);
    Status propose(std::int32_t pending, std::uint32_t position,
        std::uint32_t slot, const std::int32_t* history, std::uint32_t history_len,
        const SamplingParams& sampling, std::uint32_t snapshot_slot,
        DeviceSlice& distribution, float& probability, std::int32_t& token,
        std::uint64_t& rng) override;
    Status rollback(std::uint32_t slot, std::uint32_t length) override;
    Status catch_up(const std::int32_t* tokens, std::uint32_t count,
        std::uint32_t position, std::uint32_t slot, const SamplingParams& sampling) override;
private:
    MvpEngine* engine_ = nullptr;
    StepBatchOutput cached_{};
    std::uint32_t cached_slot_ = 0;
    std::uint32_t cached_length_ = 0;
    std::int32_t cached_token_ = -1;
    std::uint64_t cached_epoch_ = 0;
};

/// Single active round; successful rounds allocate no memory. initialize reserves history.
class SpeculativeController {
public:
    Status initialize(MvpEngine* target, IDraftProposer* draft,
        const SpeculativeConfig& config = {});
    Status round(const SpeculativeRoundInput& input, const SamplingParams& sampling,
        SpeculativeRoundOutput& output);
    [[nodiscard]] float acceptance_ema() const noexcept { return acceptance_ema_; }
    [[nodiscard]] std::uint32_t draft_budget() const noexcept;
private:
    MvpEngine* target_ = nullptr;
    IDraftProposer* draft_ = nullptr;
    SpeculativeConfig config_{};
    float acceptance_ema_ = 0.8f;
    std::uint32_t current_budget_ = 6;
    std::vector<std::uint64_t> rng_states_;
    std::vector<std::uint8_t> rng_seeded_;
    std::vector<std::int32_t> history_;
    std::array<std::int32_t, 7> tokens_{};
    std::array<std::int32_t, 7> positions_{};
    std::array<std::int32_t, 7> slots_{};
    std::array<DeviceSlice, 6> distributions_{};
};
} // namespace udf::core
