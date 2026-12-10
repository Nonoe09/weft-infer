#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "udf/core/status.hpp"

namespace udf::pal {

struct TransportEndpoint {
    std::string host;
    std::uint16_t port = 0;
};

/// Abstract point-to-point transport used for Stage 1 LAN baseline probes and Stage 5 PP.
class ITransport {
public:
    virtual ~ITransport() = default;

    [[nodiscard]] virtual std::string transport_name() const = 0;
    [[nodiscard]] virtual bool supports_remote_ep() const = 0;

    virtual core::Status listen(std::uint16_t port) = 0;
    virtual core::Status accept_once(std::uint32_t timeout_ms) = 0;
    virtual core::Status connect(const TransportEndpoint& peer, std::uint32_t timeout_ms) = 0;
    virtual core::Status send_bytes(const void* data, std::size_t size) = 0;
    virtual core::Status recv_bytes(void* data, std::size_t size) = 0;
    virtual void close() = 0;
};

[[nodiscard]] std::unique_ptr<ITransport> create_tcp_transport();

} // namespace udf::pal
