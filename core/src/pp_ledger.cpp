#include "udf/core/pp_ledger.hpp"

namespace udf::core {

PpMicrobatchLedger::PpMicrobatchLedger(std::uint64_t byte_credits,
                                       std::uint32_t slot_credits) noexcept
    : byte_credits_(byte_credits),
      slot_credits_(slot_credits),
      credit_(byte_credits, slot_credits) {}

bool PpMicrobatchLedger::can_admit(std::uint32_t request, std::uint64_t bytes) const noexcept {
    if (request >= kMaxRequests) return false;
    const auto& slot = slots_[request];
    if (slot.in_flight) return false;
    return credit_.can_acquire(bytes);
}

Status PpMicrobatchLedger::admit(std::uint32_t request, std::uint32_t microbatch_id,
                                 std::uint64_t bytes) noexcept {
    if (request >= kMaxRequests) {
        return Status::InvalidArgument("Pipeline ledger: request id out of range");
    }
    auto& slot = slots_[request];
    if (slot.in_flight) {
        return Status::InvalidArgument("Pipeline ledger: request already has a microbatch in flight");
    }
    if (microbatch_id != slot.next_id) {
        return Status::InvalidArgument("Pipeline ledger: out-of-order microbatch id");
    }
    if (!credit_.acquire(bytes)) {
        return Status::InvalidArgument("Pipeline ledger: credit window exhausted");
    }
    slot.in_flight = true;
    slot.in_flight_id = microbatch_id;
    slot.bytes = bytes;
    return Status::Ok();
}

Status PpMicrobatchLedger::complete(std::uint32_t request,
                                    std::uint32_t microbatch_id) noexcept {
    if (request >= kMaxRequests) {
        return Status::InvalidArgument("Pipeline ledger: request id out of range");
    }
    auto& slot = slots_[request];
    if (!slot.in_flight) {
        return Status::InvalidArgument("Pipeline ledger: no microbatch in flight");
    }
    if (slot.in_flight_id != microbatch_id) {
        return Status::InvalidArgument("Pipeline ledger: reply does not match the in-flight id");
    }
    credit_.release(slot.bytes);
    slot.in_flight = false;
    slot.bytes = 0;
    ++slot.next_id;
    return Status::Ok();
}

std::uint32_t PpMicrobatchLedger::next_microbatch(std::uint32_t request) const noexcept {
    if (request >= kMaxRequests) return 0;
    return slots_[request].next_id;
}

bool PpMicrobatchLedger::has_in_flight(std::uint32_t request) const noexcept {
    if (request >= kMaxRequests) return false;
    return slots_[request].in_flight;
}

void PpMicrobatchLedger::reset() noexcept {
    credit_ = CreditWindow(byte_credits_, slot_credits_);
    for (auto& slot : slots_) slot = RequestSlot{};
}

}  // namespace udf::core
