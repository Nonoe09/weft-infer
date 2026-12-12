#pragma once

// Versioned cluster framing, authentication and flow control for heterogeneous
// pipeline stages. Pure C++20: no sockets, no OpenSSL, no OS headers may appear
// here or anywhere else in core/ (audited by test_cluster_transport).

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "udf/core/status.hpp"

namespace udf::core {

inline constexpr std::uint32_t kFrameMagic = 0x57465431U;  // "WFT1"
inline constexpr std::uint16_t kFrameVersion = 1U;
inline constexpr std::size_t kFrameHeaderBytes = 104U;
inline constexpr std::size_t kAuthTagBytes = 16U;
inline constexpr std::size_t kDigestBytes = 16U;

enum class FrameType : std::uint8_t {
    Control = 0,  // handshake / credit / plan updates: never queued behind data
    Data = 1,     // activations / KV pages for one microbatch
};

enum class FrameCodec : std::uint8_t {
    Raw = 0,
    Fp16 = 1,
    Int8 = 2,  // per-token symmetric INT8: FP16 scale + int8[hidden] per row
};

/// Fixed-width, little-endian header. `auth_tag` is an HMAC-SHA256 prefix over the
/// serialized header (with the tag zeroed) plus the payload.
struct WeftFrameHeader {
    std::uint32_t magic = kFrameMagic;
    std::uint16_t version = kFrameVersion;
    FrameType frame_type = FrameType::Data;
    FrameCodec codec = FrameCodec::Raw;
    std::uint32_t session_epoch = 0;
    std::uint64_t request_id = 0;
    std::uint32_t seq_generation = 0;
    std::uint16_t microbatch_id = 0;
    std::uint8_t dtype = 0;
    std::uint8_t flags = 0;
    std::uint32_t token_begin = 0;
    std::uint32_t token_end = 0;
    std::uint32_t stage_begin = 0;
    std::uint32_t stage_end = 0;
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    std::uint32_t payload_bytes = 0;
    std::array<std::uint8_t, kDigestBytes> plan_digest{};
    std::array<std::uint8_t, kDigestBytes> model_digest{};
    std::array<std::uint8_t, kAuthTagBytes> auth_tag{};
};

enum class FrameReject : std::uint8_t {
    Ok = 0,
    ShortFrame,
    BadMagic,
    BadVersion,
    BadLength,
    OversizePayload,
    StaleEpoch,
    ReplayedFrame,
    BadAuthTag,
    BadCodec,
};

[[nodiscard]] const char* frame_reject_name(FrameReject r) noexcept;

/// Serialise / parse the fixed header (no allocation, no UB on unaligned input).
void encode_header(const WeftFrameHeader& h, std::uint8_t out[kFrameHeaderBytes]) noexcept;
[[nodiscard]] FrameReject decode_header(const std::uint8_t* in, std::size_t len,
                                        WeftFrameHeader& h) noexcept;

// ---------------------------------------------------------------------------
// SHA-256 / HMAC-SHA256 (pure C++20, constant-time tag comparison)
// ---------------------------------------------------------------------------
using Sha256Digest = std::array<std::uint8_t, 32>;
using Psk = std::vector<std::uint8_t>;

[[nodiscard]] Sha256Digest sha256(const std::uint8_t* data, std::size_t len) noexcept;
[[nodiscard]] Sha256Digest hmac_sha256(const Psk& key, const std::uint8_t* data,
                                       std::size_t len) noexcept;
[[nodiscard]] bool constant_time_equal(const std::uint8_t* a, const std::uint8_t* b,
                                       std::size_t n) noexcept;

// ---------------------------------------------------------------------------
// PSK challenge-response handshake
// ---------------------------------------------------------------------------
struct HandshakeNonce {
    std::array<std::uint8_t, 32> bytes{};
};

/// Caller supplies entropy (PAL owns clock/counter); core stays OS-free.
[[nodiscard]] HandshakeNonce make_nonce(std::uint64_t lo, std::uint64_t hi) noexcept;

/// response = HMAC(psk, "weft-hs1" || client || server || plan_digest)
[[nodiscard]] Sha256Digest handshake_response(const Psk& psk, const HandshakeNonce& client,
                                              const HandshakeNonce& server,
                                              const std::array<std::uint8_t, kDigestBytes>& plan);

[[nodiscard]] bool verify_handshake(const Psk& psk, const HandshakeNonce& client,
                                    const HandshakeNonce& server,
                                    const std::array<std::uint8_t, kDigestBytes>& plan,
                                    const Sha256Digest& response) noexcept;

// ---------------------------------------------------------------------------
// Frame limits, replay guard, credit-based flow control
// ---------------------------------------------------------------------------
struct FrameLimits {
    std::uint32_t max_payload_bytes = 64U * 1024U * 1024U;
    std::uint32_t max_rows = 4096U;
    std::uint32_t max_cols = 65536U;
};

/// Monotonic session epochs plus per-epoch sequence monotonicity: a frame whose
/// epoch is older than the newest accepted one, or whose sequence does not
/// advance, is rejected instead of being executed twice.
class ReplayGuard {
public:
    [[nodiscard]] FrameReject observe(std::uint32_t session_epoch,
                                      std::uint32_t seq_generation) noexcept;
    void reset() noexcept { have_epoch_ = false; epoch_ = 0; seq_ = 0; }

private:
    bool have_epoch_ = false;
    std::uint32_t epoch_ = 0;
    std::uint32_t seq_ = 0;
};

/// Credit window in bytes and microbatch slots. Both bounds are enforced so a peer
/// can never pin more memory than the receiver granted.
class CreditWindow {
public:
    CreditWindow(std::uint64_t byte_credits, std::uint32_t slot_credits) noexcept
        : bytes_total_(byte_credits),
          bytes_available_(byte_credits),
          slots_total_(slot_credits) {}

    [[nodiscard]] bool can_acquire(std::uint64_t bytes) const noexcept {
        return bytes <= bytes_available_ && slots_in_use_ < slots_total_;
    }
    [[nodiscard]] bool acquire(std::uint64_t bytes) noexcept;
    void release(std::uint64_t bytes) noexcept;
    [[nodiscard]] std::uint64_t bytes_available() const noexcept { return bytes_available_; }
    [[nodiscard]] std::uint64_t bytes_in_use() const noexcept { return bytes_total_ - bytes_available_; }
    [[nodiscard]] std::uint32_t slots_in_use() const noexcept { return slots_in_use_; }

private:
    std::uint64_t bytes_total_ = 0;
    std::uint64_t bytes_available_ = 0;
    std::uint32_t slots_total_ = 0;
    std::uint32_t slots_in_use_ = 0;
};

// ---------------------------------------------------------------------------
// Sealing / opening whole frames
// ---------------------------------------------------------------------------
/// Full wire frame = 4-byte little-endian length prefix + header + payload.
[[nodiscard]] std::vector<std::uint8_t> seal_frame(const WeftFrameHeader& h,
                                                   const std::uint8_t* payload,
                                                   std::uint32_t payload_bytes,
                                                   const Psk& psk);

/// Same wire bytes as seal_frame(), written into caller storage. Returns the
/// frame size, or 0 when `capacity` is too small. The pipeline hot path uses this
/// to keep steady-state framing allocation free.
[[nodiscard]] std::size_t seal_frame_into(const WeftFrameHeader& h, const std::uint8_t* payload,
                                          std::uint32_t payload_bytes, const Psk& psk,
                                          std::uint8_t* out, std::size_t capacity) noexcept;

struct OpenedFrame {
    WeftFrameHeader header{};
    const std::uint8_t* payload = nullptr;  // points into the caller's buffer
    std::uint32_t payload_bytes = 0;
};

/// Verifies length prefix, magic/version, declared length, size limits, auth tag.
[[nodiscard]] FrameReject open_frame(const std::uint8_t* data, std::size_t len,
                                     const Psk& psk, const FrameLimits& limits,
                                     OpenedFrame& out) noexcept;

}  // namespace udf::core
