#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <memory>
#include <string>
#include <string_view>

#include "udf/core/status.hpp"

namespace udf::pal {

struct HttpRequest {
    std::uint64_t conn_id = 0;
    std::string method;
    std::string target;
    std::string body;
    bool keep_alive = true;
    /// Lowercased header names, in wire order. Values are trimmed.
    std::vector<std::pair<std::string, std::string>> headers;

    [[nodiscard]] std::string_view header(std::string_view name) const {
        for (const auto& entry : headers) {
            if (entry.first == name) return entry.second;
        }
        return {};
    }
};

class IHttpServerHandler {
public:
    virtual ~IHttpServerHandler() = default;

    /// Called on the single reactor I/O thread when a full HTTP/1.1 request is parsed.
    virtual void on_http_request(const HttpRequest& req) = 0;

    /// Called on the reactor I/O thread on every event iteration or wake() to drain SPSC queues.
    virtual void on_reactor_tick() {}

    /// Called on the reactor I/O thread when a client disconnects or resets the socket.
    virtual void on_connection_closed(std::uint64_t conn_id) = 0;
};

/// Cross-platform zero-dependency non-blocking HTTP/1.1 + SSE Reactor server.
/// Backend implementations: kqueue (macOS), epoll + eventfd (Linux), WSAPoll (Windows).
class IHttpServer {
public:
    virtual ~IHttpServer() = default;

    [[nodiscard]] virtual core::Status bind_and_listen(const std::string& host,
                                                       std::uint16_t port) = 0;
    [[nodiscard]] virtual std::uint16_t bound_port() const noexcept = 0;

    /// Enters the reactor event loop until stop() is invoked.
    virtual core::Status run_loop(IHttpServerHandler* handler) = 0;
    virtual void stop() noexcept = 0;

    /// Enqueues raw HTTP/SSE bytes for non-blocking transmission on `conn_id`.
    virtual bool send_response_bytes(std::uint64_t conn_id,
                                     std::string_view bytes,
                                     bool close_after_flush = false) = 0;

    /// Thread-safe wakeup for cross-thread SPSC engine notifications.
    virtual void wake() noexcept = 0;
};

[[nodiscard]] std::unique_ptr<IHttpServer> create_http_server();

} // namespace udf::pal
