#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace weft {

struct ParsedHttpUrl {
    std::string host = "127.0.0.1";
    std::string port = "80";
    std::string base_path;
};

[[nodiscard]] bool parse_http_base_url(const std::string& url, ParsedHttpUrl& out, std::string& err);

struct HttpSimpleResponse {
    int status_code = 0;
    std::string body;
    std::string error;
};

/// Performs a synchronous HTTP/1.1 GET (used for `/health` and `/v1/models`).
[[nodiscard]] HttpSimpleResponse bench_http_get(const ParsedHttpUrl& base,
                                                  const std::string& path,
                                                  const std::string& api_key);

/// Performs a synchronous HTTP/1.1 POST streaming response.
/// For every complete SSE `data: ...` payload (excluding `[DONE]`), invokes `on_sse_data`.
[[nodiscard]] HttpSimpleResponse bench_http_post_sse(
    const ParsedHttpUrl& base,
    const std::string& path,
    const std::string& api_key,
    const std::string& json_body,
    const std::function<void(const std::string& data_payload)>& on_sse_data);

} // namespace weft
