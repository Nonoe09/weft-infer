#include "udf/core/pp_recovery.hpp"

namespace udf::core {

const char* pp_fault_kind_name(PpFaultKind kind) noexcept {
    switch (kind) {
        case PpFaultKind::None: return "none";
        case PpFaultKind::Timeout: return "timeout";
        case PpFaultKind::Closed: return "closed";
        case PpFaultKind::Truncated: return "truncated";
        case PpFaultKind::Malformed: return "malformed";
    }
    return "unknown";
}

PpFaultKind classify_signal(PpSignal signal) noexcept {
    switch (signal) {
        case PpSignal::Ok: return PpFaultKind::None;
        case PpSignal::Timeout: return PpFaultKind::Timeout;
        case PpSignal::Closed: return PpFaultKind::Closed;
        case PpSignal::Truncated: return PpFaultKind::Truncated;
        case PpSignal::Malformed: return PpFaultKind::Malformed;
        case PpSignal::Other: return PpFaultKind::Closed;
    }
    return PpFaultKind::Closed;
}

PpFaultKind classify_frame_reject(FrameReject reject) noexcept {
    switch (reject) {
        case FrameReject::Ok: return PpFaultKind::None;
        case FrameReject::ShortFrame: return PpFaultKind::Truncated;
        case FrameReject::BadLength:
        case FrameReject::OversizePayload:
        case FrameReject::BadMagic:
        case FrameReject::BadVersion:
        case FrameReject::BadAuthTag:
        case FrameReject::BadCodec: return PpFaultKind::Malformed;
        // A stale or replayed frame is not a transport fault; the caller drops it
        // through PpRecoveryState::accepts_epoch instead of tripping the machine.
        case FrameReject::StaleEpoch:
        case FrameReject::ReplayedFrame: return PpFaultKind::None;
    }
    return PpFaultKind::Malformed;
}

Status PpCommitRecord::validate() const noexcept {
    if (prompt_len == 0U) {
        return Status::InvalidArgument("commit record has an empty prompt");
    }
    if (kv_written_len > total_tokens()) {
        return Status::InvalidArgument("KV prefix is ahead of the committed transcript");
    }
    return Status::Ok();
}

const char* pp_recovery_action_name(PpRecoveryAction action) noexcept {
    switch (action) {
        case PpRecoveryAction::Continue: return "continue";
        case PpRecoveryAction::DegradeLocal: return "degrade-local";
        case PpRecoveryAction::AwaitReconnect: return "await-reconnect";
        case PpRecoveryAction::FailInsufficientCapacity: return "fail-insufficient-capacity";
    }
    return "unknown";
}

std::uint32_t PpRecoveryState::trip(PpFaultKind kind) noexcept {
    if (kind != PpFaultKind::None) {
        fault_ = kind;
        ++faults_;
    }
    if (!detached_) {
        detached_ = true;
        ++epoch_;
        ++trips_;
    }
    return epoch_;
}

void PpRecoveryState::reattach(std::uint32_t new_epoch) noexcept {
    if (new_epoch > epoch_) epoch_ = new_epoch;
    detached_ = false;
    fault_ = PpFaultKind::None;
}

PpRecoveryAction PpRecoveryState::decide(const PpRecoveryBudget& budget) noexcept {
    const bool fits = budget.usable_bytes == 0U ||
                      budget.required_full_model_bytes <= budget.usable_bytes;
    if (fits) return PpRecoveryAction::DegradeLocal;
    if (budget.allow_reconnect && budget.peer_may_reconnect) {
        return PpRecoveryAction::AwaitReconnect;
    }
    return PpRecoveryAction::FailInsufficientCapacity;
}

std::uint32_t PpRecoveryState::replay_tokens(const PpCommitRecord& rec) noexcept {
    return rec.total_tokens();
}

}  // namespace udf::core
