#include "bench/bench_http.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <netdb.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

namespace weft {

namespace {

std::string to_lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

int connect_tcp(const ParsedHttpUrl& base, std::string& err) {
    struct addrinfo hints {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo* res = nullptr;
    const int gai = ::getaddrinfo(base.host.c_str(), base.port.c_str(), &hints, &res);
    if (gai != 0) {
        err = std::string("getaddrinfo failed: ") + ::gai_strerror(gai);
        return -1;
    }

    int fd = -1;
    for (auto* p = res; p != nullptr; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) {
            break;
        }
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) {
        err = "Failed to connect to " + base.host + ":" + base.port + ": " + std::strerror(errno);
    }
    return fd;
}

bool send_all(int fd, const std::string& data, std::string& err) {
    std::size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = std::string("send failed: ") + std::strerror(errno);
            return false;
        }
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

int parse_status_code(const std::string& header_block) {
    const auto sp = header_block.find(' ');
    if (sp == std::string::npos) return 0;
    return std::atoi(header_block.c_str() + sp + 1);
}

bool header_is_chunked(const std::string& header_block) {
    const std::string lower = to_lower(header_block);
    const auto pos = lower.find("transfer-encoding:");
    if (pos == std::string::npos) return false;
    const auto eol = lower.find('\n', pos);
    const std::string val = lower.substr(pos, eol == std::string::npos ? std::string::npos : (eol - pos));
    return val.find("chunked") != std::string::npos;
}

std::string build_request_headers(const ParsedHttpUrl& base,
                                  const std::string& method,
                                  const std::string& path,
                                  const std::string& api_key,
                                  std::size_t content_len) {
    std::ostringstream oss;
    std::string full_path = base.base_path + path;
    if (full_path.empty()) full_path = "/";
    oss << method << " " << full_path << " HTTP/1.1\r\n"
        << "Host: " << base.host << ":" << base.port << "\r\n"
        << "Connection: close\r\n";
    if (!api_key.empty()) {
        oss << "Authorization: Bearer " << api_key << "\r\n";
    }
    if (method == "POST") {
        oss << "Content-Type: application/json\r\n"
            << "Accept: text/event-stream\r\n"
            << "Content-Length: " << content_len << "\r\n";
    }
    oss << "\r\n";
    return oss.str();
}

// Incremental HTTP chunked transfer decoder.
struct ChunkDecoder {
    std::string raw;
    bool done = false;

    void feed(const char* buf, std::size_t len, const std::function<void(const char*, std::size_t)>& emit) {
        if (done || len == 0) return;
        raw.append(buf, len);
        std::size_t pos = 0;
        while (pos < raw.size()) {
            const auto crlf = raw.find("\r\n", pos);
            if (crlf == std::string::npos) break;
            std::string size_line = raw.substr(pos, crlf - pos);
            const auto semi = size_line.find(';');
            if (semi != std::string::npos) size_line.resize(semi);
            const unsigned long chunk_sz = std::strtoul(size_line.c_str(), nullptr, 16);
            if (chunk_sz == 0UL) {
                done = true;
                pos = crlf + 2;
                break;
            }
            const std::size_t data_start = crlf + 2;
            const std::size_t needed = data_start + static_cast<std::size_t>(chunk_sz) + 2;
            if (raw.size() < needed) break;
            emit(raw.data() + data_start, static_cast<std::size_t>(chunk_sz));
            pos = needed;
        }
        if (pos > 0) {
            raw.erase(0, pos);
        }
    }
};

struct SseLineParser {
    std::string line_buf;

    void feed(const char* data, std::size_t len,
              const std::function<void(const std::string&)>& on_sse_data) {
        line_buf.append(data, len);
        std::size_t start = 0;
        while (true) {
            const auto nl = line_buf.find('\n', start);
            if (nl == std::string::npos) break;
            std::string line = line_buf.substr(start, nl - start);
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.rfind("data:", 0) == 0) {
                std::string payload = line.substr(5);
                std::size_t first = 0;
                while (first < payload.size() && (payload[first] == ' ' || payload[first] == '\t')) {
                    ++first;
                }
                if (first > 0) payload.erase(0, first);
                if (!payload.empty() && payload != "[DONE]") {
                    on_sse_data(payload);
                }
            }
            start = nl + 1;
        }
        if (start > 0) {
            line_buf.erase(0, start);
        }
    }
};

} // namespace

bool parse_http_base_url(const std::string& url, ParsedHttpUrl& out, std::string& err) {
    out = ParsedHttpUrl{};
    std::string s = url;
    if (s.rfind("http://", 0) == 0) {
        s.erase(0, 7);
    } else if (s.rfind("https://", 0) == 0) {
        err = "HTTPS is not supported directly by weft bench; use an HTTP endpoint or local proxy";
        return false;
    }
    const auto slash = s.find('/');
    std::string authority = (slash == std::string::npos) ? s : s.substr(0, slash);
    if (slash != std::string::npos) {
        out.base_path = s.substr(slash);
        while (!out.base_path.empty() && out.base_path.back() == '/') {
            out.base_path.pop_back();
        }
    }
    if (authority.empty()) {
        err = "Empty host in URL: " + url;
        return false;
    }
    if (authority.front() == '[') {
        const auto close = authority.find(']');
        if (close == std::string::npos) {
            err = "Invalid IPv6 host in URL: " + url;
            return false;
        }
        out.host = authority.substr(1, close - 1);
        if (close + 1 < authority.size() && authority[close + 1] == ':') {
            out.port = authority.substr(close + 2);
        } else {
            out.port = "80";
        }
    } else {
        const auto colon = authority.rfind(':');
        if (colon != std::string::npos) {
            out.host = authority.substr(0, colon);
            out.port = authority.substr(colon + 1);
        } else {
            out.host = authority;
            out.port = "80";
        }
    }
    if (out.host.empty() || out.port.empty()) {
        err = "Invalid host/port in URL: " + url;
        return false;
    }
    return true;
}

HttpSimpleResponse bench_http_get(const ParsedHttpUrl& base,
                                  const std::string& path,
                                  const std::string& api_key) {
    HttpSimpleResponse resp;
    const int fd = connect_tcp(base, resp.error);
    if (fd < 0) return resp;

    const std::string req = build_request_headers(base, "GET", path, api_key, 0);
    if (!send_all(fd, req, resp.error)) {
        ::close(fd);
        return resp;
    }

    std::string header_buf;
    bool headers_done = false;
    bool chunked = false;
    ChunkDecoder dec;
    char buf[16384];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            resp.error = std::string("recv failed: ") + std::strerror(errno);
            break;
        }
        if (n == 0) break;
        if (!headers_done) {
            header_buf.append(buf, static_cast<std::size_t>(n));
            const auto sep = header_buf.find("\r\n\r\n");
            if (sep != std::string::npos) {
                const std::string hdr = header_buf.substr(0, sep);
                resp.status_code = parse_status_code(hdr);
                chunked = header_is_chunked(hdr);
                headers_done = true;
                const std::string rem = header_buf.substr(sep + 4);
                header_buf.clear();
                if (!rem.empty()) {
                    if (chunked) {
                        dec.feed(rem.data(), rem.size(), [&](const char* d, std::size_t l) {
                            resp.body.append(d, l);
                        });
                    } else {
                        resp.body.append(rem);
                    }
                }
            }
        } else {
            if (chunked) {
                dec.feed(buf, static_cast<std::size_t>(n), [&](const char* d, std::size_t l) {
                    resp.body.append(d, l);
                });
            } else {
                resp.body.append(buf, static_cast<std::size_t>(n));
            }
        }
    }
    ::close(fd);
    return resp;
}

HttpSimpleResponse bench_http_post_sse(
    const ParsedHttpUrl& base,
    const std::string& path,
    const std::string& api_key,
    const std::string& json_body,
    const std::function<void(const std::string& data_payload)>& on_sse_data) {
    HttpSimpleResponse resp;
    const int fd = connect_tcp(base, resp.error);
    if (fd < 0) return resp;

    const std::string req = build_request_headers(base, "POST", path, api_key, json_body.size()) + json_body;
    if (!send_all(fd, req, resp.error)) {
        ::close(fd);
        return resp;
    }

    std::string header_buf;
    bool headers_done = false;
    bool chunked = false;
    ChunkDecoder dec;
    SseLineParser sse;
    char buf[16384];

    auto handle_body = [&](const char* d, std::size_t l) {
        if (resp.status_code >= 200 && resp.status_code < 300) {
            sse.feed(d, l, on_sse_data);
        } else {
            resp.body.append(d, l);
        }
    };

    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            resp.error = std::string("recv failed: ") + std::strerror(errno);
            break;
        }
        if (n == 0) break;
        if (!headers_done) {
            header_buf.append(buf, static_cast<std::size_t>(n));
            const auto sep = header_buf.find("\r\n\r\n");
            if (sep != std::string::npos) {
                const std::string hdr = header_buf.substr(0, sep);
                resp.status_code = parse_status_code(hdr);
                chunked = header_is_chunked(hdr);
                headers_done = true;
                const std::string rem = header_buf.substr(sep + 4);
                header_buf.clear();
                if (!rem.empty()) {
                    if (chunked) {
                        dec.feed(rem.data(), rem.size(), handle_body);
                    } else {
                        handle_body(rem.data(), rem.size());
                    }
                }
            }
        } else {
            if (chunked) {
                dec.feed(buf, static_cast<std::size_t>(n), handle_body);
            } else {
                handle_body(buf, static_cast<std::size_t>(n));
            }
        }
        if (chunked && dec.done) {
            break;
        }
    }
    ::close(fd);
    return resp;
}

} // namespace weft
