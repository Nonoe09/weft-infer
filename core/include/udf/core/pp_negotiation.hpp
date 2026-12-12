#pragma once

// Versioned handshake payload for automatic stage placement.
//
// The head sends its device profile, the measured 5A link model and the
// requested cut (`-1` = let the oracle decide). The tail answers with its own
// profile and the decided cut. Both sides then run the same deterministic
// oracle over the exchanged numbers and reject a disagreement, so placement is
// never unilateral.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "udf/core/stage_executor.hpp"

namespace udf::core {

inline constexpr std::uint16_t kPpHelloVersion = 1U;
inline constexpr std::uint32_t kPpWireFp16 = 1U << 0;
inline constexpr std::uint32_t kPpWireInt8 = 1U << 1;

enum class PpBackendKind : std::uint32_t {
    Cpu = 0,
    Metal = 1,
    Cuda = 2,
};

/// Everything the planner needs to know about one node. Memory budgets are in
/// bytes; timings are milliseconds measured on that node.
struct PpNodeProfile {
    std::string node_id = "node";
    std::uint64_t usable_memory_bytes = 0;   // effective ceiling for this stage
    std::uint64_t vram_budget_bytes = 0;     // explicit --vram-budget (0 = auto)
    double layer_ms = 1.0;
    double lm_head_ms = 1.0;
    std::uint64_t vocab_bytes = 0;           // shared FP16 vocab when tied
    std::uint32_t max_concurrency = 1;
    std::uint32_t wire_flags = kPpWireFp16;
    PpBackendKind backend = PpBackendKind::Cpu;
};

/// 5A link model. Decode frames are latency bound, prefill chunks bandwidth bound.
struct PpLinkProfile {
    double decode_rtt_ms = 5.5;
    double decode_bytes_per_token = 16384.0;
    double decode_bw_bytes_per_ms = 1400.0;
    double prefill_bytes = 1048576.0;
    double prefill_bw_bytes_per_ms = 18000.0;
    double embed_ms = 0.0;
};

struct PpHellow {
    StageContract contract{};          // stage_begin/stage_end are 0 while negotiating
    PpNodeProfile node{};
    PpLinkProfile link{};
    std::uint32_t policy = 0;          // 0 = capacity, 1 = balanced
    std::int32_t requested_split = -1;  // -1 = auto
    std::uint32_t total_layers = 0;
};

[[nodiscard]] std::vector<std::uint8_t> encode_pp_hello(const PpHellow& hello);
[[nodiscard]] bool decode_pp_hello(const std::uint8_t* data, std::size_t len,
                                   PpHellow& out) noexcept;

}  // namespace udf::core
