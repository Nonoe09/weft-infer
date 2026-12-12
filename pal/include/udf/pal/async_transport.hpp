#pragma once

// Non-blocking, deadline-bounded frame transport for heterogeneous PP stages.
// This is the only layer allowed to touch sockets. Every operation takes a
// Deadline and reports timeout / cancel / EOF / malformed distinctly so callers
// never hang on a half frame.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "udf/core/status.hpp"

namespace udf::pal {

struct Deadline {
    std::chrono::steady_clock::time_point at{};

    [[nodiscard]] static Deadline after_ms(std::uint32_t ms) noexcept {
        return Deadline{std::chrono::steady_clock::now() + std::chrono::milliseconds(ms)};
    }
    [[nodiscard]] static Deadline never() noexcept {
        return Deadline{std::chrono::steady_clock::time_point::max()};
    }
    [[nodiscard]] bool expired() const noexcept { return std::chrono::steady_clock::now() >= at; }
    [[nodiscard]] int remaining_ms() const noexcept;
};

enum class IoStatus : std::uint8_t {
    Ok = 0,
    Timeout,
    Cancelled,
    Closed,     // peer closed cleanly between frames (EOF)
    Truncated,  // EOF in the middle of a frame
    Malformed,  // length prefix / size limit violation
    Error,
};

[[nodiscard]] const char* io_status_name(IoStatus s) noexcept;

struct IoResult {
    IoStatus status = IoStatus::Ok;
    std::string detail;

    [[nodiscard]] bool ok() const noexcept { return status == IoStatus::Ok; }
    [[nodiscard]] static IoResult success() noexcept { return IoResult{}; }
    [[nodiscard]] static IoResult fail(IoStatus s, std::string d = {}) {
        return IoResult{s, std::move(d)};
    }
};

class IAsyncTransport {
public:
    virtual ~IAsyncTransport() = default;

    [[nodiscard]] virtual std::string transport_name() const = 0;
    [[nodiscard]] virtual std::string peer_name() const = 0;

    /// Block until the handshake socket is ready (non-blocking connect + poll).
    [[nodiscard]] virtual IoResult connect(Deadline deadline) = 0;
    /// Wait for one incoming connection (listener side).
    [[nodiscard]] virtual IoResult accept(Deadline deadline) = 0;
    /// Send one complete frame (length prefix included) or fail with a deadline.
    [[nodiscard]] virtual IoResult send_frame(const void* frame, std::size_t bytes,
                                              Deadline deadline) = 0;
    /// Receive one complete frame into `out` (cleared first). Rejects frames larger
    /// than `max_frame_bytes` with Malformed instead of allocating.
    [[nodiscard]] virtual IoResult recv_frame(std::vector<std::uint8_t>& out,
                                              std::size_t max_frame_bytes, Deadline deadline) = 0;
    virtual void cancel() noexcept = 0;
    virtual void close() noexcept = 0;
};

/// Listener side: binds `port` on all interfaces (or `bind_host` when given).
[[nodiscard]] core::Result<std::unique_ptr<IAsyncTransport>> create_async_listener(
    const std::string& bind_host, std::uint16_t port, std::string& err);

/// Connector side: `host:port` resolved with non-blocking connect + deadline.
[[nodiscard]] core::Result<std::unique_ptr<IAsyncTransport>> create_async_connector(
    const std::string& host, std::uint16_t port, std::string& err);

}  // namespace udf::pal
