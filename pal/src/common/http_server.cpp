#include "udf/pal/http_server.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#else
#  include <arpa/inet.h>
#  include <fcntl.h>
#  include <netdb.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <signal.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <unistd.h>
#  if defined(__APPLE__)
#    include <sys/event.h>
#  elif defined(__linux__)
#    include <sys/epoll.h>
#    include <sys/eventfd.h>
#  endif
#endif

namespace udf::pal {

namespace {

#if defined(_WIN32)
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
void close_socket(SocketHandle s) noexcept {
    if (s != INVALID_SOCKET) {
        closesocket(s);
    }
}
bool set_nonblocking(SocketHandle s) noexcept {
    u_long mode = 1;
    return ioctlsocket(s, FIONBIO, &mode) == 0;
}
int last_net_error() noexcept { return WSAGetLastError(); }
bool is_would_block(int err) noexcept { return err == WSAEWOULDBLOCK; }
#else
using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;
void close_socket(SocketHandle s) noexcept {
    if (s >= 0) {
        ::close(s);
    }
}
bool set_nonblocking(SocketHandle s) noexcept {
    const int flags = ::fcntl(s, F_GETFL, 0);
    if (flags < 0) {
        return false;
    }
    return ::fcntl(s, F_SETFL, flags | O_NONBLOCK) == 0;
}
int last_net_error() noexcept { return errno; }
bool is_would_block(int err) noexcept {
    return err == EAGAIN || err == EWOULDBLOCK || err == EINTR;
}
#endif

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string_view trim_ascii(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r')) {
        sv.remove_suffix(1);
    }
    return sv;
}

// Hard protocol limits: a hostile or broken client must never be able to grow the
// reactor's buffers without bound.
constexpr std::size_t kMaxHeaderBytes = 64U * 1024U;
constexpr std::size_t kMaxBodyBytes = 16U * 1024U * 1024U;
constexpr std::uint64_t kIdleConnTimeoutMs = 120'000U;

std::uint64_t mono_ms() noexcept {
    using namespace std::chrono;
    static const auto origin = steady_clock::now();
    return static_cast<std::uint64_t>(
        duration_cast<milliseconds>(steady_clock::now() - origin).count());
}

enum class ParseOutcome {
    NeedMore,
    Ok,
    Bad,
    HeaderTooLarge,
    BodyTooLarge,
};

ParseOutcome try_parse_http_request(std::string& read_buf, HttpRequest& out_req) {
    const std::size_t hdr_end = read_buf.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        if (read_buf.size() > kMaxHeaderBytes) return ParseOutcome::HeaderTooLarge;
        return ParseOutcome::NeedMore;
    }
    if (hdr_end > kMaxHeaderBytes) return ParseOutcome::HeaderTooLarge;

    const std::string_view hdr_view(read_buf.data(), hdr_end);
    const std::size_t line_end = hdr_view.find("\r\n");
    const std::string_view req_line =
        (line_end == std::string_view::npos) ? hdr_view : hdr_view.substr(0, line_end);

    const std::size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) return ParseOutcome::Bad;
    const std::size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos) return ParseOutcome::Bad;

    out_req.method.assign(req_line.substr(0, sp1));
    out_req.target.assign(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
    const std::string_view version = trim_ascii(req_line.substr(sp2 + 1));
    out_req.keep_alive = (version != "HTTP/1.0");

    std::size_t content_length = 0;
    bool chunked = false;

    std::size_t pos = (line_end == std::string_view::npos) ? hdr_end : (line_end + 2);
    while (pos < hdr_view.size()) {
        const std::size_t next = hdr_view.find("\r\n", pos);
        const std::string_view hline =
            (next == std::string_view::npos) ? hdr_view.substr(pos)
                                             : hdr_view.substr(pos, next - pos);
        pos = (next == std::string_view::npos) ? hdr_view.size() : (next + 2);

        const std::size_t colon = hline.find(':');
        if (colon == std::string_view::npos) {
            continue;
        }
        const std::string key = to_lower_ascii(trim_ascii(hline.substr(0, colon)));
        const std::string_view val = trim_ascii(hline.substr(colon + 1));
        out_req.headers.emplace_back(key, std::string(val));
        if (key == "content-length") {
            content_length = static_cast<std::size_t>(std::strtoull(std::string(val).c_str(), nullptr, 10));
            if (content_length > kMaxBodyBytes) return ParseOutcome::BodyTooLarge;
        } else if (key == "transfer-encoding") {
            if (to_lower_ascii(val).find("chunked") != std::string::npos) {
                chunked = true;
            }
        } else if (key == "connection") {
            const std::string low = to_lower_ascii(val);
            if (low.find("close") != std::string::npos) {
                out_req.keep_alive = false;
            } else if (low.find("keep-alive") != std::string::npos) {
                out_req.keep_alive = true;
            }
        }
    }

    const std::size_t body_start = hdr_end + 4;
    if (chunked) {
        std::string decoded;
        std::size_t cur = body_start;
        for (;;) {
            const std::size_t crlf = read_buf.find("\r\n", cur);
            if (crlf == std::string::npos) {
                return ParseOutcome::NeedMore;
            }
            const std::string hex_sz = read_buf.substr(cur, crlf - cur);
            const std::size_t semi = hex_sz.find(';');
            const std::size_t chunk_sz = static_cast<std::size_t>(
                std::strtoull(hex_sz.substr(0, semi).c_str(), nullptr, 16));
            cur = crlf + 2;
            if (chunk_sz == 0) {
                if (cur + 2 > read_buf.size()) {
                    return ParseOutcome::NeedMore;
                }
                cur += 2;
                out_req.body = std::move(decoded);
                read_buf.erase(0, cur);
                return ParseOutcome::Ok;
            }
            if (cur + chunk_sz + 2 > read_buf.size()) {
                return ParseOutcome::NeedMore;
            }
            if (decoded.size() + chunk_sz > kMaxBodyBytes) return ParseOutcome::BodyTooLarge;
            decoded.append(read_buf, cur, chunk_sz);
            cur += chunk_sz + 2;
        }
    }

    if (read_buf.size() < body_start + content_length) {
        if (read_buf.size() > body_start + kMaxBodyBytes) return ParseOutcome::BodyTooLarge;
        return ParseOutcome::NeedMore;
    }
    out_req.body.assign(read_buf, body_start, content_length);
    read_buf.erase(0, body_start + content_length);
    return ParseOutcome::Ok;
}

struct ConnState {
    std::uint64_t id = 0;
    SocketHandle fd = kInvalidSocket;
    std::string read_buf;
    std::string write_buf;
    std::size_t write_sent = 0;
    bool close_after_flush = false;
    bool closed_notified = false;
    std::uint64_t last_activity_ms = mono_ms();
};

class ReactorHttpServer final : public IHttpServer {
public:
    ReactorHttpServer() {
#if defined(_WIN32)
        WSADATA wsa{};
        wsa_ok_ = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
#else
        std::signal(SIGPIPE, SIG_IGN);
#endif
    }

    ~ReactorHttpServer() override {
        stop();
        cleanup_sockets();
#if defined(_WIN32)
        if (wsa_ok_) {
            WSACleanup();
        }
#endif
    }

    core::Status bind_and_listen(const std::string& host, std::uint16_t port) override {
        cleanup_sockets();

        SocketHandle s = ::socket(AF_INET, SOCK_STREAM, 0);
        if (s == kInvalidSocket) {
            return core::Status::InternalError("Failed to create HTTP listening socket");
        }

        int one = 1;
        ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
        if (!set_nonblocking(s)) {
            close_socket(s);
            return core::Status::InternalError("Failed to set listening socket non-blocking");
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        if (host.empty() || host == "0.0.0.0") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        }

        if (::bind(s, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
            close_socket(s);
            return core::Status::InternalError("Failed to bind HTTP socket on " + host + ":" +
                                               std::to_string(port));
        }
        if (::listen(s, 128) != 0) {
            close_socket(s);
            return core::Status::InternalError("Failed to listen on HTTP socket");
        }

        sockaddr_in bound{};
#if defined(_WIN32)
        int blen = sizeof(bound);
#else
        socklen_t blen = sizeof(bound);
#endif
        if (::getsockname(s, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
            bound_port_ = ntohs(bound.sin_port);
        } else {
            bound_port_ = port;
        }
        listen_fd_ = s;

#if defined(__APPLE__)
        reactor_fd_ = ::kqueue();
        if (reactor_fd_ < 0) {
            cleanup_sockets();
            return core::Status::InternalError("Failed to create kqueue reactor");
        }
        if (::pipe(wake_pipe_) != 0) {
            cleanup_sockets();
            return core::Status::InternalError("Failed to create wake pipe");
        }
        set_nonblocking(wake_pipe_[0]);
        set_nonblocking(wake_pipe_[1]);
        struct kevent evs[2];
        EV_SET(&evs[0], listen_fd_, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, nullptr);
        EV_SET(&evs[1], wake_pipe_[0], EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, nullptr);
        if (::kevent(reactor_fd_, evs, 2, nullptr, 0, nullptr) < 0) {
            cleanup_sockets();
            return core::Status::InternalError("Failed to register kqueue listen/wake fds");
        }
#elif defined(__linux__)
        reactor_fd_ = ::epoll_create1(EPOLL_CLOEXEC);
        if (reactor_fd_ < 0) {
            cleanup_sockets();
            return core::Status::InternalError("Failed to create epoll reactor");
        }
        wake_efd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (wake_efd_ < 0) {
            cleanup_sockets();
            return core::Status::InternalError("Failed to create eventfd wake channel");
        }
        epoll_event ev_l{};
        ev_l.events = EPOLLIN;
        ev_l.data.fd = listen_fd_;
        if (::epoll_ctl(reactor_fd_, EPOLL_CTL_ADD, listen_fd_, &ev_l) < 0) {
            cleanup_sockets();
            return core::Status::InternalError("Failed to add listen_fd to epoll");
        }
        epoll_event ev_w{};
        ev_w.events = EPOLLIN;
        ev_w.data.fd = wake_efd_;
        if (::epoll_ctl(reactor_fd_, EPOLL_CTL_ADD, wake_efd_, &ev_w) < 0) {
            cleanup_sockets();
            return core::Status::InternalError("Failed to add eventfd to epoll");
        }
#endif
        return core::Status::Ok();
    }

    std::uint16_t bound_port() const noexcept override { return bound_port_; }

    void stop() noexcept override {
        running_.store(false, std::memory_order_release);
        wake();
    }

    void wake() noexcept override {
#if defined(__APPLE__)
        if (wake_pipe_[1] >= 0) {
            const char b = 1;
            const ssize_t ignored = ::write(wake_pipe_[1], &b, 1);
            (void)ignored;
        }
#elif defined(__linux__)
        if (wake_efd_ >= 0) {
            const std::uint64_t one = 1ULL;
            const ssize_t ignored = ::write(wake_efd_, &one, sizeof(one));
            (void)ignored;
        }
#endif
    }

    bool send_response_bytes(std::uint64_t conn_id,
                             std::string_view bytes,
                             bool close_after_flush) override {
        {
            std::lock_guard<std::mutex> lk(tx_mu_);
            pending_tx_.push_back(OutgoingChunk{conn_id, std::string(bytes), close_after_flush});
        }
        wake();
        return true;
    }

    core::Status run_loop(IHttpServerHandler* handler) override {
        if (!handler || listen_fd_ == kInvalidSocket) {
            return core::Status::InvalidArgument("HTTP server not bound or handler null");
        }
        running_.store(true, std::memory_order_release);

#if defined(__APPLE__)
        std::vector<struct kevent> events(128);
        while (running_.load(std::memory_order_acquire)) {
            struct timespec ts{0, 2000000L}; // 2 ms safety tick
            const int nev = ::kevent(reactor_fd_, nullptr, 0, events.data(),
                                     static_cast<int>(events.size()), &ts);
            if (nev < 0) {
                if (errno == EINTR) continue;
                break;
            }
            for (int i = 0; i < nev; ++i) {
                const auto& ev = events[static_cast<std::size_t>(i)];
                const int fd = static_cast<int>(ev.ident);
                if (fd == wake_pipe_[0]) {
                    char drain[64];
                    while (::read(wake_pipe_[0], drain, sizeof(drain)) > 0) {}
                } else if (fd == listen_fd_) {
                    accept_pending();
                } else if (ev.filter == EVFILT_READ) {
                    handle_read(static_cast<SocketHandle>(fd), handler);
                } else if (ev.filter == EVFILT_WRITE) {
                    handle_write(static_cast<SocketHandle>(fd), handler);
                }
            }
            handler->on_reactor_tick();
            reap_idle(handler);
            flush_outgoing_queue(handler);
        }
#elif defined(__linux__)
        std::vector<epoll_event> events(128);
        while (running_.load(std::memory_order_acquire)) {
            const int nev = ::epoll_wait(reactor_fd_, events.data(),
                                         static_cast<int>(events.size()), 2);
            if (nev < 0) {
                if (errno == EINTR) continue;
                break;
            }
            for (int i = 0; i < nev; ++i) {
                const auto& ev = events[static_cast<std::size_t>(i)];
                const int fd = ev.data.fd;
                if (fd == wake_efd_) {
                    std::uint64_t cnt = 0;
                    while (::read(wake_efd_, &cnt, sizeof(cnt)) > 0) {}
                } else if (fd == listen_fd_) {
                    accept_pending();
                } else {
                    if (ev.events & (EPOLLERR | EPOLLHUP | EPOLLRDHUP)) {
                        handle_read(static_cast<SocketHandle>(fd), handler);
                    } else if (ev.events & EPOLLIN) {
                        handle_read(static_cast<SocketHandle>(fd), handler);
                    }
                    if (ev.events & EPOLLOUT) {
                        handle_write(static_cast<SocketHandle>(fd), handler);
                    }
                }
            }
            handler->on_reactor_tick();
            reap_idle(handler);
            flush_outgoing_queue(handler);
        }
#else
        std::vector<WSAPOLLFD> pfds;
        while (running_.load(std::memory_order_acquire)) {
            pfds.clear();
            pfds.push_back(WSAPOLLFD{listen_fd_, POLLRDNORM, 0});
            for (const auto& kv : conns_) {
                short ev = POLLRDNORM;
                if (kv.second.write_sent < kv.second.write_buf.size()) {
                    ev |= POLLWRNORM;
                }
                pfds.push_back(WSAPOLLFD{kv.second.fd, ev, 0});
            }
            const int nev = ::WSAPoll(pfds.data(), static_cast<ULONG>(pfds.size()), 2);
            if (nev > 0) {
                if (pfds[0].revents & POLLRDNORM) {
                    accept_pending();
                }
                for (std::size_t i = 1; i < pfds.size(); ++i) {
                    const SocketHandle fd = pfds[i].fd;
                    if (pfds[i].revents & (POLLRDNORM | POLLHUP | POLLERR)) {
                        handle_read(fd, handler);
                    }
                    if (pfds[i].revents & POLLWRNORM) {
                        handle_write(fd, handler);
                    }
                }
            }
            handler->on_reactor_tick();
            reap_idle(handler);
            flush_outgoing_queue(handler);
        }
#endif
        return core::Status::Ok();
    }

private:
    struct OutgoingChunk {
        std::uint64_t conn_id = 0;
        std::string data;
        bool close_after_flush = false;
    };

    void update_write_interest(SocketHandle fd, bool want_write) noexcept {
#if defined(__APPLE__)
        if (reactor_fd_ >= 0) {
            struct kevent ev;
            EV_SET(&ev, fd, EVFILT_WRITE, want_write ? (EV_ADD | EV_ENABLE) : (EV_ADD | EV_DISABLE),
                   0, 0, nullptr);
            ::kevent(reactor_fd_, &ev, 1, nullptr, 0, nullptr);
        }
#elif defined(__linux__)
        if (reactor_fd_ >= 0) {
            epoll_event ev{};
            ev.events = static_cast<std::uint32_t>(EPOLLIN | EPOLLRDHUP);
            if (want_write) ev.events |= static_cast<std::uint32_t>(EPOLLOUT);
            ev.data.fd = fd;
            ::epoll_ctl(reactor_fd_, EPOLL_CTL_MOD, fd, &ev);
        }
#else
        (void)fd;
        (void)want_write;
#endif
    }

    /// Closes connections that have been silent for too long (slowloris / dead peers).
    void reap_idle(IHttpServerHandler* handler) {
        const std::uint64_t now = mono_ms();
        std::vector<std::uint64_t> victims;
        for (const auto& entry : conns_) {
            if (now - entry.second.last_activity_ms > kIdleConnTimeoutMs) {
                victims.push_back(entry.first);
            }
        }
        for (const std::uint64_t cid : victims) close_conn(cid, handler, true);
    }

    void accept_pending() {
        for (;;) {
            sockaddr_in peer{};
#if defined(_WIN32)
            int plen = sizeof(peer);
#else
            socklen_t plen = sizeof(peer);
#endif
            SocketHandle cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen);
            if (cfd == kInvalidSocket) {
                break;
            }
            if (!set_nonblocking(cfd)) {
                close_socket(cfd);
                continue;
            }
            int nodelay = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY,
                         reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#if defined(__APPLE__)
            int nosig = 1;
            ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
            struct kevent evs[2];
            EV_SET(&evs[0], cfd, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, nullptr);
            EV_SET(&evs[1], cfd, EVFILT_WRITE, EV_ADD | EV_DISABLE, 0, 0, nullptr);
            if (::kevent(reactor_fd_, evs, 2, nullptr, 0, nullptr) < 0) {
                close_socket(cfd);
                continue;
            }
#elif defined(__linux__)
            epoll_event ev{};
            ev.events = EPOLLIN | EPOLLRDHUP;
            ev.data.fd = cfd;
            if (::epoll_ctl(reactor_fd_, EPOLL_CTL_ADD, cfd, &ev) < 0) {
                close_socket(cfd);
                continue;
            }
#endif
            const std::uint64_t cid = next_conn_id_++;
            ConnState st;
            st.id = cid;
            st.fd = cfd;
            conns_[cid] = std::move(st);
            fd_to_conn_[cfd] = cid;
        }
    }

    void close_conn(std::uint64_t conn_id, IHttpServerHandler* handler, bool notify_close) {
        auto it = conns_.find(conn_id);
        if (it == conns_.end()) {
            return;
        }
        const SocketHandle fd = it->second.fd;
        if (notify_close && handler && !it->second.closed_notified) {
            it->second.closed_notified = true;
            handler->on_connection_closed(conn_id);
        }
#if defined(__APPLE__)
        if (reactor_fd_ >= 0 && fd >= 0) {
            struct kevent evs[2];
            EV_SET(&evs[0], fd, EVFILT_READ, EV_DELETE, 0, 0, nullptr);
            EV_SET(&evs[1], fd, EVFILT_WRITE, EV_DELETE, 0, 0, nullptr);
            ::kevent(reactor_fd_, evs, 2, nullptr, 0, nullptr);
        }
#elif defined(__linux__)
        if (reactor_fd_ >= 0 && fd >= 0) {
            ::epoll_ctl(reactor_fd_, EPOLL_CTL_DEL, fd, nullptr);
        }
#endif
        fd_to_conn_.erase(fd);
        close_socket(fd);
        conns_.erase(it);
    }

    void handle_read(SocketHandle fd, IHttpServerHandler* handler) {
        auto fid = fd_to_conn_.find(fd);
        if (fid == fd_to_conn_.end()) {
            return;
        }
        const std::uint64_t cid = fid->second;
        auto it = conns_.find(cid);
        if (it == conns_.end()) {
            return;
        }

        char buf[8192];
        bool closed = false;
        for (;;) {
#if defined(_WIN32)
            const int n = ::recv(fd, buf, sizeof(buf), 0);
#else
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
#endif
            if (n > 0) {
                it->second.read_buf.append(buf, static_cast<std::size_t>(n));
            } else if (n == 0) {
                closed = true;
                break;
            } else {
                if (is_would_block(last_net_error())) {
                    break;
                }
                closed = true;
                break;
            }
        }

        for (;;) {
            HttpRequest req;
            req.conn_id = cid;
            const ParseOutcome outcome = try_parse_http_request(it->second.read_buf, req);
            if (outcome != ParseOutcome::Ok) {
                std::string_view status;
                switch (outcome) {
                    case ParseOutcome::Bad:
                        status = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        break;
                    case ParseOutcome::HeaderTooLarge:
                        status = "HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        break;
                    case ParseOutcome::BodyTooLarge:
                        status = "HTTP/1.1 413 Payload Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        break;
                    default:
                        break;
                }
                if (!status.empty()) {
                    it->second.write_buf.append(status);
                    it->second.close_after_flush = true;
                    it->second.read_buf.clear();
                    handle_write(fd, handler);
                }
                break;
            }
            it->second.last_activity_ms = mono_ms();
            handler->on_http_request(req);
            if (conns_.find(cid) == conns_.end()) {
                return;
            }
        }

        if (closed) {
            close_conn(cid, handler, true);
        }
    }

    void handle_write(SocketHandle fd, IHttpServerHandler* handler) {
        auto fid = fd_to_conn_.find(fd);
        if (fid == fd_to_conn_.end()) {
            return;
        }
        const std::uint64_t cid = fid->second;
        auto it = conns_.find(cid);
        if (it == conns_.end()) {
            return;
        }
        auto& c = it->second;
        while (c.write_sent < c.write_buf.size()) {
            const std::size_t rem = c.write_buf.size() - c.write_sent;
#if defined(_WIN32)
            const int n = ::send(fd, c.write_buf.data() + c.write_sent, static_cast<int>(rem), 0);
#elif defined(__linux__)
            const ssize_t n =
                ::send(fd, c.write_buf.data() + c.write_sent, rem, MSG_NOSIGNAL);
#else
            const ssize_t n = ::send(fd, c.write_buf.data() + c.write_sent, rem, 0);
#endif
            if (n > 0) {
                c.write_sent += static_cast<std::size_t>(n);
            } else {
                if (!is_would_block(last_net_error())) {
                    close_conn(cid, handler, true);
                    return;
                }
                break;
            }
        }
        if (c.write_sent >= c.write_buf.size()) {
            c.write_buf.clear();
            c.write_sent = 0;
            update_write_interest(fd, false);
            if (c.close_after_flush) {
                close_conn(cid, handler, true);
            }
        } else {
            update_write_interest(fd, true);
        }
    }

    void flush_outgoing_queue(IHttpServerHandler* handler) {
        std::deque<OutgoingChunk> batch;
        {
            std::lock_guard<std::mutex> lk(tx_mu_);
            if (pending_tx_.empty()) {
                return;
            }
            batch.swap(pending_tx_);
        }
        for (auto& chunk : batch) {
            auto it = conns_.find(chunk.conn_id);
            if (it == conns_.end()) {
                continue;
            }
            if (!chunk.data.empty()) {
                it->second.write_buf.append(chunk.data);
                // Streaming responses and SSE keepalive pings count as activity; otherwise
                // a long prefill/decode is misclassified as an idle connection at 120 s.
                it->second.last_activity_ms = mono_ms();
            }
            if (chunk.close_after_flush) {
                it->second.close_after_flush = true;
            }
            handle_write(it->second.fd, handler);
        }
    }

    void cleanup_sockets() noexcept {
        for (auto& kv : conns_) {
            close_socket(kv.second.fd);
        }
        conns_.clear();
        fd_to_conn_.clear();
        close_socket(listen_fd_);
        listen_fd_ = kInvalidSocket;
#if defined(__APPLE__)
        if (wake_pipe_[0] >= 0) { ::close(wake_pipe_[0]); wake_pipe_[0] = -1; }
        if (wake_pipe_[1] >= 0) { ::close(wake_pipe_[1]); wake_pipe_[1] = -1; }
        if (reactor_fd_ >= 0) { ::close(reactor_fd_); reactor_fd_ = -1; }
#elif defined(__linux__)
        if (wake_efd_ >= 0) { ::close(wake_efd_); wake_efd_ = -1; }
        if (reactor_fd_ >= 0) { ::close(reactor_fd_); reactor_fd_ = -1; }
#endif
    }

    SocketHandle listen_fd_ = kInvalidSocket;
    std::uint16_t bound_port_ = 0;
#if defined(__APPLE__)
    int reactor_fd_ = -1;
    int wake_pipe_[2] = {-1, -1};
#elif defined(__linux__)
    int reactor_fd_ = -1;
    int wake_efd_ = -1;
#elif defined(_WIN32)
    bool wsa_ok_ = false;
#endif
    std::atomic<bool> running_{false};
    std::uint64_t next_conn_id_ = 1;
    std::unordered_map<std::uint64_t, ConnState> conns_;
    std::unordered_map<SocketHandle, std::uint64_t> fd_to_conn_;
    std::mutex tx_mu_;
    std::deque<OutgoingChunk> pending_tx_;
};

} // namespace

std::unique_ptr<IHttpServer> create_http_server() {
    return std::make_unique<ReactorHttpServer>();
}

} // namespace udf::pal
