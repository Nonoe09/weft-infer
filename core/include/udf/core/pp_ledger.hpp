#pragma once

// Credit-bounded microbatch ledger for the pipeline scheduler.
//
// The head keeps at most `slot_credits` activations in flight and never exceeds
// `byte_credits` bytes, and each request's microbatches must leave in order and
// come back in order. The ledger owns no dynamic memory after construction, so
// the steady-state scheduling loop stays allocation free; the unit test drives
// 10,000 microbatches through it and checks both bounds and leak freedom.

#include <array>
#include <cstdint>

#include "udf/core/cluster_protocol.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

class PpMicrobatchLedger {
public:
    static constexpr std::uint32_t kMaxRequests = 64U;

    PpMicrobatchLedger(std::uint64_t byte_credits, std::uint32_t slot_credits) noexcept;

    /// True when `bytes` still fits both the byte and the slot window and this
    /// request has no microbatch in flight.
    [[nodiscard]] bool can_admit(std::uint32_t request, std::uint64_t bytes) const noexcept;

    /// Registers `microbatch_id` as in flight. Rejects an unknown request, a
    /// duplicate, an out-of-order id, or a window overflow.
    [[nodiscard]] Status admit(std::uint32_t request, std::uint32_t microbatch_id,
                               std::uint64_t bytes) noexcept;

    /// Completes the in-flight microbatch, releasing its bytes and slot. Rejects
    /// an id that is not the one in flight (a duplicated or stale reply).
    [[nodiscard]] Status complete(std::uint32_t request, std::uint32_t microbatch_id) noexcept;

    [[nodiscard]] std::uint64_t bytes_in_flight() const noexcept { return credit_.bytes_in_use(); }
    [[nodiscard]] std::uint64_t byte_credits() const noexcept { return byte_credits_; }
    [[nodiscard]] std::uint32_t slots_in_flight() const noexcept { return credit_.slots_in_use(); }
    [[nodiscard]] std::uint32_t slot_credits() const noexcept { return slot_credits_; }
    [[nodiscard]] std::uint32_t next_microbatch(std::uint32_t request) const noexcept;
    [[nodiscard]] bool has_in_flight(std::uint32_t request) const noexcept;

    /// Returns every byte and slot to the window and forgets all request state.
    /// Used when a fault invalidates the in-flight set; no heap traffic.
    void reset() noexcept;

private:
    struct RequestSlot {
        std::uint64_t bytes = 0;
        std::uint32_t in_flight_id = 0;
        std::uint32_t next_id = 0;
        bool in_flight = false;
    };

    std::uint64_t byte_credits_ = 0;
    std::uint32_t slot_credits_ = 0;
    CreditWindow credit_;
    std::array<RequestSlot, kMaxRequests> slots_{};
};

}  // namespace udf::core
