#pragma once

// Auditable fidelity verdict for a generated response (RFC-007 section 5).
//
// The engine only downgrades a response when the operator explicitly enabled a lossy
// path, and records *why* in a bitmask so a client can audit it. The HTTP layer copies
// this value verbatim into `X-Weft-Fidelity`; it never infers the verdict itself.

#include <cstdint>
#include <string>
#include <string_view>

namespace udf::core {

enum class FidelityMode : std::uint8_t {
    Exact = 0,
    Approx = 1,
};

enum FidelityReason : std::uint32_t {
    kFidelityNone = 0U,
    kFidelityColdKvInt8 = 1U << 0,       // tier-2 KV stored/streamed as INT8
    kFidelitySparseAttention = 1U << 1,  // Top-K cold page selection
    kFidelityColdExpert = 1U << 2,       // experts streamed from host memory
};

/// A mode plus its reasons. `Exact` always has an empty mask; `set_reason` can never
/// produce that inconsistent state because it upgrades the mode.
struct FidelityState {
    FidelityMode mode = FidelityMode::Exact;
    std::uint32_t reasons = kFidelityNone;

    void set_reason(std::uint32_t reason) noexcept {
        reasons |= reason;
        if (reasons != kFidelityNone) mode = FidelityMode::Approx;
    }

    [[nodiscard]] bool exact() const noexcept { return mode == FidelityMode::Exact; }
};

/// `"exact"` / `"approx"`, the value of the `X-Weft-Fidelity` header.
[[nodiscard]] const char* fidelity_mode_name(FidelityMode mode) noexcept;

/// Stable lowercase names for telemetry, e.g. `cold_kv_int8`, `sparse_attention`.
[[nodiscard]] std::string fidelity_reason_names(std::uint32_t reasons);

/// Rebuilds a state from the telemetry representation (used by tests and the console).
[[nodiscard]] FidelityState fidelity_from_names(std::string_view mode,
                                                std::string_view reasons_csv);

}  // namespace udf::core
