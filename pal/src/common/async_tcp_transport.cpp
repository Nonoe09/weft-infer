#include "udf/pal/async_transport.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <utility>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace udf::pal {
namespace {

#if defined(_WIN32)
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidSocket = INVALID_SOCKET;
void close_socket(NativeSocket s) { closesocket(s); }
#else
using NativeSocket = int;
constexpr NativeSocket kInvalidSocket = -1;
void close_socket(NativeSocket s) { ::close(s); }
#endif

void set_blocking(NativeSocket s, bool blocking) {
#if defined(_WIN32)
    u_long mode = blocking ? 0UL : 1UL;
    ioctlsocket(s, FIONBIO, &mode);
#else
    const int flags = fcntl(s, F_GETFL, 0);
    if (flags >= 0) fcntl(s, F_SETFL, blocking ? (flags & ~O_NONBLOCK) : (flags | O_NONBLOCK));
#endif
}

void set_nodelay(NativeSocket s) {
    const int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
}

class PosixAsyncTransport final : public IAsyncTransport {
public:
    PosixAsyncTransport(NativeSocket fd, bool listener, std::string peer)
        : fd_(fd), listener_(listener), peer_(std::move(peer)) {}
    ~PosixAsyncTransport() override { close(); }

    [[nodiscard]] std::string transport_name() const override { return "tcp-async"; }
    [[nodiscard]] std::string peer_name() const override { return peer_; }

    IoResult connect(Deadline deadline) override {
        if (listener_ || fd_ == kInvalidSocket) return IoResult::fail(IoStatus::Error, "not connector");
        if (!wait_ready(POLLOUT, deadline)) return pending_result();
        int err = 0;
        socklen_t len = sizeof(err);
        if (getsockopt(fd_, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&err), &len) != 0 ||
            err != 0) {
            return IoResult::fail(IoStatus::Error, "connect failed");
        }
        connected_ = true;
        set_nodelay(fd_);
        return IoResult::success();
    }

    IoResult accept(Deadline deadline) override {
        if (!listener_ || fd_ == kInvalidSocket) return IoResult::fail(IoStatus::Error, "not listener");
        if (!wait_ready(POLLIN, deadline)) return pending_result();
        sockaddr_storage addr{};
        socklen_t alen = sizeof(addr);
        const NativeSocket c = ::accept(fd_, reinterpret_cast<sockaddr*>(&addr), &alen);
        if (c == kInvalidSocket) return IoResult::fail(IoStatus::Error, "accept failed");
        set_blocking(c, false);
        set_nodelay(c);
        fd_ = c;
        listener_ = false;
        connected_ = true;
        char host[64] = {0};
        if (addr.ss_family == AF_INET) {
            inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in*>(&addr)->sin_addr, host, sizeof(host));
        }
        peer_ = host;
        return IoResult::success();
    }

    IoResult send_frame(const void* frame, std::size_t bytes, Deadline deadline) override {
        if (!connected_) return IoResult::fail(IoStatus::Error, "not connected");
        return write_all(static_cast<const std::uint8_t*>(frame), bytes, deadline);
    }

    IoResult recv_frame(std::vector<std::uint8_t>& out, std::size_t max_frame_bytes,
                        Deadline deadline) override {
        if (!connected_) return IoResult::fail(IoStatus::Error, "not connected");
        std::uint8_t prefix[4];
        IoResult r = read_exact(prefix, 4, deadline);
        if (!r.ok()) return r;
        const std::uint32_t body = static_cast<std::uint32_t>(prefix[0]) |
                                   (static_cast<std::uint32_t>(prefix[1]) << 8) |
                                   (static_cast<std::uint32_t>(prefix[2]) << 16) |
                                   (static_cast<std::uint32_t>(prefix[3]) << 24);
        if (body == 0U || body > max_frame_bytes) {
            return IoResult::fail(IoStatus::Malformed, "frame length out of range");
        }
        out.resize(static_cast<std::size_t>(4) + body);
        std::memcpy(out.data(), prefix, 4);
        r = read_exact(out.data() + 4, body, deadline);
        if (!r.ok()) {
            if (r.status == IoStatus::Closed) r.status = IoStatus::Truncated;
            return r;
        }
        return IoResult::success();
    }

    void cancel() noexcept override {
        cancelled_ = true;
        shutdown_fd();
    }

    void close() noexcept override {
        if (fd_ != kInvalidSocket) {
            close_socket(fd_);
            fd_ = kInvalidSocket;
        }
        connected_ = false;
    }

private:
    bool wait_ready(short events, Deadline deadline) {
        for (;;) {
            if (cancelled_) return false;
            if (deadline.expired()) return false;
#if defined(_WIN32)
            WSAPOLLFD p{};
            p.fd = fd_;
            p.events = events;
            const int rc = WSAPoll(&p, 1, deadline.remaining_ms());
#else
            pollfd p{};
            p.fd = fd_;
            p.events = events;
            const int rc = ::poll(&p, 1, deadline.remaining_ms());
#endif
            if (rc > 0) return true;
            if (rc == 0) return false;
            // EINTR or transient error: retry unless the deadline passed.
        }
    }

    IoResult pending_result() const {
        return IoResult::fail(cancelled_ ? IoStatus::Cancelled : IoStatus::Timeout);
    }

    IoResult write_all(const std::uint8_t* data, std::size_t bytes, Deadline deadline) {
        std::size_t off = 0;
        while (off < bytes) {
            const auto n = ::send(fd_, reinterpret_cast<const char*>(data + off),
                                  static_cast<int>(bytes - off), 0);
            if (n > 0) {
                off += static_cast<std::size_t>(n);
                continue;
            }
            if (cancelled_) return IoResult::fail(IoStatus::Cancelled);
            if (deadline.expired()) return IoResult::fail(IoStatus::Timeout);
            if (!wait_ready(POLLOUT, deadline)) return pending_result();
        }
        return IoResult::success();
    }

    IoResult read_exact(std::uint8_t* data, std::size_t bytes, Deadline deadline) {
        std::size_t off = 0;
        while (off < bytes) {
            const auto n = ::recv(fd_, reinterpret_cast<char*>(data + off),
                                  static_cast<int>(bytes - off), 0);
            if (n > 0) {
                off += static_cast<std::size_t>(n);
                continue;
            }
            if (n == 0) {
                return IoResult::fail(off == 0 ? IoStatus::Closed : IoStatus::Truncated);
            }
            if (cancelled_) return IoResult::fail(IoStatus::Cancelled);
            if (deadline.expired()) return IoResult::fail(IoStatus::Timeout);
            if (!wait_ready(POLLIN, deadline)) return pending_result();
        }
        return IoResult::success();
    }

    void shutdown_fd() noexcept {
#if defined(_WIN32)
        if (fd_ != kInvalidSocket) shutdown(fd_, SD_BOTH);
#else
        if (fd_ != kInvalidSocket) ::shutdown(fd_, SHUT_RDWR);
#endif
    }

    NativeSocket fd_ = kInvalidSocket;
    bool listener_ = false;
    bool connected_ = false;
    bool cancelled_ = false;
    std::string peer_;
};

std::unique_ptr<IAsyncTransport> make_listener(const std::string& bind_host, std::uint16_t port,
                                               std::string& err) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    const std::string service = std::to_string(port);
    const char* node = bind_host.empty() ? nullptr : bind_host.c_str();
    if (getaddrinfo(node, service.c_str(), &hints, &res) != 0 || !res) {
        err = "getaddrinfo failed";
        return nullptr;
    }
    NativeSocket fd = kInvalidSocket;
    for (addrinfo* it = res; it; it = it->ai_next) {
        fd = ::socket(it->ai_family, it->ai_socktype, it->ai_protocol);
        if (fd == kInvalidSocket) continue;
        const int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
        if (::bind(fd, it->ai_addr, static_cast<int>(it->ai_addrlen)) == 0 && ::listen(fd, 1) == 0) {
            break;
        }
        close_socket(fd);
        fd = kInvalidSocket;
    }
    freeaddrinfo(res);
    if (fd == kInvalidSocket) {
        err = "bind/listen failed";
        return nullptr;
    }
    set_blocking(fd, false);
    return std::make_unique<PosixAsyncTransport>(fd, true, "listener:" + service);
}

std::unique_ptr<IAsyncTransport> make_connector(const std::string& host, std::uint16_t port,
                                                std::string& err) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const std::string service = std::to_string(port);
    if (getaddrinfo(host.c_str(), service.c_str(), &hints, &res) != 0 || !res) {
        err = "getaddrinfo failed";
        return nullptr;
    }
    NativeSocket fd = kInvalidSocket;
    for (addrinfo* it = res; it; it = it->ai_next) {
        fd = ::socket(it->ai_family, it->ai_socktype, it->ai_protocol);
        if (fd == kInvalidSocket) continue;
        set_blocking(fd, false);
        const int rc = ::connect(fd, it->ai_addr, static_cast<int>(it->ai_addrlen));
        if (rc == 0) break;
#if defined(_WIN32)
        const int e = WSAGetLastError();
        const bool pending = (e == WSAEWOULDBLOCK);
#else
        const bool pending = (errno == EINPROGRESS || errno == EWOULDBLOCK);
        const int saved = errno;
        (void)saved;
#endif
        if (pending) break;
        close_socket(fd);
        fd = kInvalidSocket;
    }
    freeaddrinfo(res);
    if (fd == kInvalidSocket) {
        err = "connect socket failed (errno=" + std::to_string(errno) + ")";
        return nullptr;
    }
    return std::make_unique<PosixAsyncTransport>(fd, false, host + ":" + service);
}

}  // namespace

int Deadline::remaining_ms() const noexcept {
    if (at == std::chrono::steady_clock::time_point::max()) return -1;
    const auto now = std::chrono::steady_clock::now();
    if (now >= at) return 0;
    return static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(at - now).count());
}

const char* io_status_name(IoStatus s) noexcept {
    switch (s) {
        case IoStatus::Ok: return "ok";
        case IoStatus::Timeout: return "timeout";
        case IoStatus::Cancelled: return "cancelled";
        case IoStatus::Closed: return "closed";
        case IoStatus::Truncated: return "truncated";
        case IoStatus::Malformed: return "malformed";
        case IoStatus::Error: return "error";
    }
    return "unknown";
}

core::Result<std::unique_ptr<IAsyncTransport>> create_async_listener(const std::string& bind_host,
                                                                    std::uint16_t port,
                                                                    std::string& err) {
    auto t = make_listener(bind_host, port, err);
    if (!t) return core::Status::InternalError(err);
    return core::Result<std::unique_ptr<IAsyncTransport>>(std::move(t));
}

core::Result<std::unique_ptr<IAsyncTransport>> create_async_connector(const std::string& host,
                                                                     std::uint16_t port,
                                                                     std::string& err) {
    auto t = make_connector(host, port, err);
    if (!t) return core::Status::InternalError(err);
    return core::Result<std::unique_ptr<IAsyncTransport>>(std::move(t));
}

}  // namespace udf::pal
