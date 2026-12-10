#include "udf/pal/transport.hpp"

#include <algorithm>
#include <cstring>
#include <string>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#else
#  include <arpa/inet.h>
#  include <cerrno>
#  include <fcntl.h>
#  include <netdb.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <poll.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

namespace udf::pal {

namespace {

#if defined(_WIN32)
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;

struct WinsockGuard {
    WinsockGuard() {
        WSADATA wsa{};
        initialized = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~WinsockGuard() {
        if (initialized) {
            WSACleanup();
        }
    }
    bool initialized = false;
};

void ensure_winsock() {
    static WinsockGuard guard;
    (void)guard;
}

void close_socket_fd(SocketHandle s) {
    if (s != kInvalidSocket) {
        closesocket(s);
    }
}
#else
using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;

void ensure_winsock() {}

void close_socket_fd(SocketHandle s) {
    if (s != kInvalidSocket) {
        ::close(s);
    }
}
#endif

void configure_low_latency(SocketHandle s) {
    int one = 1;
#if defined(_WIN32)
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#else
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#  ifdef TCP_QUICKACK
    setsockopt(s, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#  endif
#endif
}

class TcpTransport final : public ITransport {
public:
    TcpTransport() { ensure_winsock(); }
    ~TcpTransport() override { close(); }

    std::string transport_name() const override { return "tcp"; }
    bool supports_remote_ep() const override { return false; }

    core::Status listen(std::uint16_t port) override {
        close();
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ == kInvalidSocket) {
            return core::Status::IoError("Failed to create listening socket");
        }
        int reuse = 1;
#if defined(_WIN32)
        setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR,
                   reinterpret_cast<const char*>(&reuse), sizeof(reuse));
#else
        setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port = htons(port);

        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            close();
            return core::Status::IoError("Failed to bind listening socket");
        }
        if (::listen(listen_fd_, 4) != 0) {
            close();
            return core::Status::IoError("Failed to listen on socket");
        }
        return core::Status::Ok();
    }

    core::Status accept_once(std::uint32_t timeout_ms) override {
        if (listen_fd_ == kInvalidSocket) {
            return core::Status::InvalidArgument("Socket is not listening");
        }
#if defined(_WIN32)
        WSAPOLLFD pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        int rc = WSAPoll(&pfd, 1, static_cast<INT>(timeout_ms));
#else
        pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        int rc = ::poll(&pfd, 1, static_cast<int>(timeout_ms));
#endif
        if (rc == 0) {
            return core::Status::Timeout("Timed out waiting for peer connection");
        }
        if (rc < 0) {
            return core::Status::IoError("poll() failed during accept");
        }
        sockaddr_in peer{};
        socklen_t len = sizeof(peer);
        conn_fd_ = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &len);
        if (conn_fd_ == kInvalidSocket) {
            return core::Status::IoError("accept() failed");
        }
        configure_low_latency(conn_fd_);
        return core::Status::Ok();
    }

    core::Status connect(const TransportEndpoint& peer, std::uint32_t timeout_ms) override {
        close();
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;

        addrinfo* res = nullptr;
        const std::string port_str = std::to_string(peer.port);
        if (::getaddrinfo(peer.host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
            return core::Status::NotFound("Failed to resolve peer host: " + peer.host);
        }

        core::Status final_status = core::Status::IoError("Unable to connect to peer");
        for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
            SocketHandle fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
            if (fd == kInvalidSocket) {
                continue;
            }
#if !defined(_WIN32)
            const int flags = ::fcntl(fd, F_GETFL, 0);
            ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
            int rc = ::connect(fd, p->ai_addr, p->ai_addrlen);
            if (rc == 0) {
                ::fcntl(fd, F_SETFL, flags);
                conn_fd_ = fd;
                configure_low_latency(conn_fd_);
                final_status = core::Status::Ok();
                break;
            }
            if (errno == EINPROGRESS) {
                pollfd pfd{};
                pfd.fd = fd;
                pfd.events = POLLOUT;
                int prc = ::poll(&pfd, 1, static_cast<int>(timeout_ms));
                int so_err = 0;
                socklen_t slen = sizeof(so_err);
                if (prc > 0 &&
                    ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 &&
                    so_err == 0) {
                    ::fcntl(fd, F_SETFL, flags);
                    conn_fd_ = fd;
                    configure_low_latency(conn_fd_);
                    final_status = core::Status::Ok();
                    break;
                }
                if (prc == 0) {
                    final_status = core::Status::Timeout("Connection timed out");
                }
            }
#else
            (void)timeout_ms;
            if (::connect(fd, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0) {
                conn_fd_ = fd;
                configure_low_latency(conn_fd_);
                final_status = core::Status::Ok();
                break;
            }
#endif
            close_socket_fd(fd);
        }
        ::freeaddrinfo(res);
        return final_status;
    }

    core::Status send_bytes(const void* data, std::size_t size) override {
        if (conn_fd_ == kInvalidSocket) {
            return core::Status::InvalidArgument("No active connection");
        }
        const auto* ptr = static_cast<const char*>(data);
        std::size_t sent = 0;
        while (sent < size) {
            const std::size_t chunk = std::min<std::size_t>(size - sent, 1 << 20);
#if defined(_WIN32)
            int n = ::send(conn_fd_, ptr + sent, static_cast<int>(chunk), 0);
#else
            ssize_t n = ::send(conn_fd_, ptr + sent, chunk, 0);
            if (n < 0 && errno == EINTR) {
                continue;
            }
#endif
            if (n <= 0) {
                return core::Status::IoError("Socket send failed");
            }
            sent += static_cast<std::size_t>(n);
        }
        return core::Status::Ok();
    }

    core::Status recv_bytes(void* data, std::size_t size) override {
        if (conn_fd_ == kInvalidSocket) {
            return core::Status::InvalidArgument("No active connection");
        }
        auto* ptr = static_cast<char*>(data);
        std::size_t recvd = 0;
        while (recvd < size) {
            const std::size_t chunk = std::min<std::size_t>(size - recvd, 1 << 20);
#if defined(_WIN32)
            int n = ::recv(conn_fd_, ptr + recvd, static_cast<int>(chunk), 0);
#else
            ssize_t n = ::recv(conn_fd_, ptr + recvd, chunk, 0);
            if (n < 0 && errno == EINTR) {
                continue;
            }
#endif
            if (n <= 0) {
                return core::Status::IoError("Socket recv failed or peer closed");
            }
            recvd += static_cast<std::size_t>(n);
        }
        return core::Status::Ok();
    }

    void close() override {
        close_socket_fd(conn_fd_);
        conn_fd_ = kInvalidSocket;
        close_socket_fd(listen_fd_);
        listen_fd_ = kInvalidSocket;
    }

private:
    SocketHandle listen_fd_ = kInvalidSocket;
    SocketHandle conn_fd_ = kInvalidSocket;
};

} // namespace

std::unique_ptr<ITransport> create_tcp_transport() {
    return std::make_unique<TcpTransport>();
}

} // namespace udf::pal
