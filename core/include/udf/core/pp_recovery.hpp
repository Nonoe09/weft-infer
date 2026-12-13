#pragma once

// Failure recovery state machine for the two-node pipeline (RFC-005 §7.1).
//
// The head must never confuse "tokens I have committed to the transcript" with
// "rows that are actually in a KV cache". A committed token is emitted and can
// never be taken back; the KV prefix may lag behind it (the token was sent but
// the tail died before writing its row). Recovery therefore carries a per-request
// commit record (prompt + committed tokens + sampler step/rng state + epoch +
// kv_written_len) and rebuilds the KV by teacher-forcing the committed prefix.
//
// On a fault the epoch is bumped exactly once, every credit the ledger granted is
// returned, and all frames from older epochs are dropped. The planner then decides
// whether this node can host the whole model (DegradeLocal), whether the peer may
// reconnect and replay the transcript on a fresh epoch (AwaitReconnect), or that
// capacity is insufficient and a structured error must be reported.
//
// Pure C++20: no sockets, no threads, no GPU headers.

#include <cstddef>
#include <cstdint>
#include <string>

#include "udf/core/cluster_protocol.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

enum class PpFaultKind : std::uint8_t {
    None = 0,
    Timeout,    // no frame arrived before the deadline
    Closed,     // peer closed between frames (process died / socket shutdown)
    Truncated,  // EOF inside a frame
    Malformed,  // length prefix, size limit, bad auth tag or impossible header
};

[[nodiscard]] const char* pp_fault_kind_name(PpFaultKind kind) noexcept;

/// PAL-independent view of a transport outcome so core/ never includes PAL.
enum class PpSignal : std::uint8_t {
    Ok = 0,
    Timeout,
    Closed,
    Truncated,
    Malformed,
    Other,
};

[[nodiscard]] PpFaultKind classify_signal(PpSignal signal) noexcept;

/// Maps a frame rejection onto the fault taxonomy. Stale/replayed frames are not
/// faults of the transport: they are handled separately by the epoch guard, so
/// they map to Malformed only when the frame itself is broken.
[[nodiscard]] PpFaultKind classify_frame_reject(FrameReject reject) noexcept;

/// Request-level commit point. `committed_tokens` counts tokens beyond the prompt
/// that were emitted to the caller; `kv_written_len` counts rows that exist in the
/// local KV cache (prompt included) and may be smaller after a fault.
struct PpCommitRecord {
    std::uint64_t request_id = 0;
    std::uint32_t session_epoch = 0;
    std::uint32_t prompt_len = 0;
    std::uint32_t committed_tokens = 0;
    std::uint32_t kv_written_len = 0;
    std::uint64_t sampler_step = 0;  // stochastic draws consumed so far
    std::uint64_t rng_state = 0;     // sampler state after the last committed token
    std::uint32_t last_microbatch = 0;

    [[nodiscard]] std::uint32_t total_tokens() const noexcept {
        return prompt_len + committed_tokens;
    }
    /// True when the transcript is ahead of the KV cache (the fault landed between
    /// commit and KV write); replay must cover the whole transcript.
    [[nodiscard]] bool kv_behind() const noexcept { return kv_written_len < total_tokens(); }
    /// Rejects a record whose KV cannot be ahead of the transcript.
    [[nodiscard]] Status validate() const noexcept;
};

enum class PpRecoveryAction : std::uint8_t {
    Continue = 0,             // no fault outstanding: keep pipelining
    DegradeLocal,             // this node fits the whole model and replays locally
    AwaitReconnect,           // peer may come back on a new epoch; hold the transcript
    FailInsufficientCapacity, // structured error; never hang and never pretend
};

[[nodiscard]] const char* pp_recovery_action_name(PpRecoveryAction action) noexcept;

/// Inputs of the post-fault placement decision. `usable_bytes == 0` means the node
/// has no explicit ceiling.
struct PpRecoveryBudget {
    std::uint64_t required_full_model_bytes = 0;
    std::uint64_t usable_bytes = 0;
    bool allow_reconnect = false;
    bool peer_may_reconnect = false;
};

/// Epoch + admission state machine. One instance lives for the whole run.
class PpRecoveryState {
public:
    explicit PpRecoveryState(std::uint32_t epoch = 1U) noexcept : epoch_(epoch) {}

    [[nodiscard]] std::uint32_t session_epoch() const noexcept { return epoch_; }
    [[nodiscard]] bool attached() const noexcept { return !detached_; }
    [[nodiscard]] PpFaultKind last_fault() const noexcept { return fault_; }
    [[nodiscard]] std::uint32_t fault_count() const noexcept { return faults_; }
    [[nodiscard]] std::uint32_t trips() const noexcept { return trips_; }

    /// Enters the fault state and returns the new session epoch. Repeated calls
    /// inside the same fault burst are idempotent: the epoch advances only once.
    std::uint32_t trip(PpFaultKind kind) noexcept;

    /// A frame is acceptable only while attached and only for the live epoch: a
    /// fault suspends admission until the new handshake calls reattach(), so no
    /// frame from either epoch can slip in mid-recovery.
    [[nodiscard]] bool accepts_epoch(std::uint32_t frame_epoch) const noexcept {
        return !detached_ && frame_epoch == epoch_;
    }

    /// Called after a successful re-handshake: resumes admission on `new_epoch`.
    void reattach(std::uint32_t new_epoch) noexcept;

    /// Pure capacity/topology decision taken right after a fault.
    [[nodiscard]] static PpRecoveryAction decide(const PpRecoveryBudget& budget) noexcept;

    /// Number of tokens the teacher-forcing replay must cover: the entire committed
    /// transcript (prompt + committed tokens), independent of how far the KV got.
    [[nodiscard]] static std::uint32_t replay_tokens(const PpCommitRecord& rec) noexcept;

private:
    std::uint32_t epoch_ = 1U;
    std::uint32_t trips_ = 0U;
    std::uint32_t faults_ = 0U;
    bool detached_ = false;
    PpFaultKind fault_ = PpFaultKind::None;
};

}  // namespace udf::core
