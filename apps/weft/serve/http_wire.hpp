#pragma once

// HTTP/1.1 response framing for the serve layer.
//
// Every response in the process is built here so status lines, content types, cache
// policy and connection handling stay consistent. Kept free of routing logic.

#include <cstddef>
#include <string>
#include <string_view>

namespace weft {

inline constexpr const char* kHtmlContentType = "text/html; charset=utf-8";
inline constexpr const char* kJsonContentType = "application/json";
inline constexpr const char* kSseContentType = "text/event-stream; charset=utf-8";

/// Sent on every response so browser clients on another origin can call the engine.
inline constexpr const char* kCorsHeaders =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key\r\n"
    "Access-Control-Expose-Headers: X-Weft-Fidelity, X-Weft-Priority\r\n"
    "Access-Control-Max-Age: 600\r\n";

/// Absolute value of a monotonic clock in milliseconds (shared origin per process).
[[nodiscard]] double now_ms() noexcept;

/// JSON response with `Content-Type: application/json`.
[[nodiscard]] std::string make_http_json_response(int code, std::string_view status_text,
                                                  std::string_view json_body, bool keep_alive,
                                                  std::string_view extra_headers = {});

/// Response with an explicit content type (the dashboard uses text/html).
[[nodiscard]] std::string make_http_response(int code, std::string_view status_text,
                                             std::string_view content_type,
                                             std::string_view body, bool keep_alive,
                                             std::string_view extra_headers = {});

/// Headers for a chunked SSE stream; the caller then writes `wrap_http_chunk` frames.
[[nodiscard]] std::string make_http_sse_headers(bool keep_alive,
                                                std::string_view extra_headers = {});

/// One HTTP chunk carrying `payload` (an empty payload terminates the stream).
[[nodiscard]] std::string wrap_http_chunk(std::string_view payload);

}  // namespace weft
