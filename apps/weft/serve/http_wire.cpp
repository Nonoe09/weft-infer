#include "serve/http_wire.hpp"

#include <chrono>
#include <cstdio>
#include <sstream>

namespace weft {

double now_ms() noexcept {
    using namespace std::chrono;
    static const auto t0 = steady_clock::now();
    return duration<double, std::milli>(steady_clock::now() - t0).count();
}

std::string make_http_json_response(int code, std::string_view status_text,
                                    std::string_view json_body, bool keep_alive,
                                    std::string_view extra_headers) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status_text << "\r\n"
        << "Content-Type: " << kJsonContentType << "\r\n"
        << kCorsHeaders
        << extra_headers
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n"
        << json_body;
    return oss.str();
}

std::string make_http_response(int code, std::string_view status_text,
                               std::string_view content_type, std::string_view body,
                               bool keep_alive, std::string_view extra_headers) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Cache-Control: no-store\r\n"
        << kCorsHeaders
        << extra_headers
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n"
        << body;
    return oss.str();
}

std::string make_http_sse_headers(bool keep_alive, std::string_view extra_headers) {
    std::ostringstream oss;
    oss << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: " << kSseContentType << "\r\n"
        << "Cache-Control: no-cache\r\n"
        << kCorsHeaders
        << extra_headers
        << "Transfer-Encoding: chunked\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n";
    return oss.str();
}

std::string wrap_http_chunk(std::string_view payload) {
    if (payload.empty()) {
        return "0\r\n\r\n";
    }
    char hdr[32];
    const int n = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    std::string out;
    out.reserve(static_cast<std::size_t>(n) + payload.size() + 2U);
    out.append(hdr, static_cast<std::size_t>(n));
    out.append(payload);
    out.append("\r\n");
    return out;
}

}  // namespace weft
