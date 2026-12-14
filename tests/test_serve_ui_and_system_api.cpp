// Integration checks for the embedded dashboard and the system JSON APIs.
//
// Boots the real loopback HTTP server with a handler that serves the same payloads
// `weft serve` does (embedded HTML, /health, /v1/system/telemetry,
// /v1/system/recommend) and asserts the wire response, then validates the JSON
// documents themselves against a tiny parser.

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "serve_system_api.hpp"
#include "udf/core/model_advisor.hpp"
#include "udf/pal/http_server.hpp"

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

bool has(const std::string& haystack, const char* needle) {
    return haystack.find(needle) != std::string::npos;
}

// Tiny structural JSON check: balanced braces/brackets/quotes and a key present.
bool json_balanced(const std::string& s) {
    int depth = 0;
    bool in_string = false, escape = false;
    for (const char ch : s) {
        if (in_string) {
            if (escape) escape = false;
            else if (ch == '\\') escape = true;
            else if (ch == '"') in_string = false;
            continue;
        }
        if (ch == '"') in_string = true;
        else if (ch == '{' || ch == '[') ++depth;
        else if (ch == '}' || ch == ']') {
            --depth;
            if (depth < 0) return false;
        }
    }
    return depth == 0 && !in_string;
}

weft::SystemTelemetry sample_telemetry() {
    weft::SystemTelemetry t;
    t.backend = "metal";
    t.model = "Qwen2.5-0.5B-Instruct-AWQ";
    t.chat_template = "chatml";
    t.device_name = "Apple M3";
    t.device_kind = "metal";
    t.device_bw_gbps = 76.6;
    t.vram_used_mb = 1197.3;
    t.vram_budget_mb = 18186.2;
    t.active_step_mb = 438.6;
    t.ram_bytes = 25769803776ULL;
    t.usable_ram_bytes = 20615843016ULL;
    t.kv_blocks_free = 1024;
    t.kv_blocks_total = 1024;
    t.radix_cached_blocks = 3;
    t.radix_prefix_hits = 7;
    t.radix_tokens_reused = 512;
    t.last_ttft_ms = 283.06;
    t.last_tok_s = 113.29;
    t.last_achieved_bw_gbps = 48.52;
    t.last_eta_bw = 0.6333;
    t.thinking = true;
    return t;
}

class UiHandler final : public udf::pal::IHttpServerHandler {
public:
    udf::pal::IHttpServer* srv = nullptr;

    void on_http_request(const udf::pal::HttpRequest& req) override {
        const std::string_view path =
            std::string_view(req.target).substr(0, req.target.find('?'));
        std::string response;
        if (req.method == "GET" && (path == "/" || path == "/index.html")) {
            const std::string_view html(weft::ui_index_html(), weft::ui_index_html_size());
            response = "HTTP/1.1 200 OK\r\nContent-Type: " +
                       std::string(weft::kHtmlContentType) +
                       "\r\nContent-Length: " + std::to_string(html.size()) +
                       "\r\nConnection: close\r\n\r\n" + std::string(html);
        } else if (req.method == "GET" && path == "/health") {
            const std::string body = weft::build_health_json(sample_telemetry());
            response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        } else if (req.method == "GET" && path == "/v1/system/telemetry") {
            const std::string body = weft::build_telemetry_json(sample_telemetry());
            response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        } else if (req.method == "GET" && path == "/v1/system/recommend") {
            const auto hw = udf::core::advisor_hardware_from_profile_json("{}");
            const auto body = udf::core::advisor_report_to_json(udf::core::advise(hw), false);
            response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        } else {
            const std::string body = "{\"error\":\"not found\"}";
            response = "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n"
                       "Content-Length: " + std::to_string(body.size()) +
                       "\r\nConnection: close\r\n\r\n" + body;
        }
        srv->send_response_bytes(req.conn_id, response, true);
    }

    void on_connection_closed(std::uint64_t /*conn_id*/) override {}
};

std::string http_get(std::uint16_t port, const char* path) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
#if defined(_WIN32)
        ::closesocket(fd);
#else
        ::close(fd);
#endif
        return {};
    }
    const std::string req = std::string("GET ") + path +
                            " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    (void)::send(fd, req.data(), static_cast<int>(req.size()), 0);
    std::string acc;
    char buf[4096];
    for (;;) {
        const int n = static_cast<int>(::recv(fd, buf, sizeof(buf), 0));
        if (n <= 0) break;
        acc.append(buf, static_cast<std::size_t>(n));
    }
#if defined(_WIN32)
    ::closesocket(fd);
#else
    ::close(fd);
#endif
    return acc;
}

std::string body_of(const std::string& response) {
    const auto pos = response.find("\r\n\r\n");
    return pos == std::string::npos ? std::string{} : response.substr(pos + 4);
}

void test_payloads() {
    std::string why;
    expect(weft::ui_html_looks_valid(&why), "ui: embedded HTML passes the structural check");
    if (!why.empty()) std::fprintf(stderr, "  reason: %s\n", why.c_str());
    expect(weft::ui_index_html_size() > 4096U, "ui: embedded page is non-trivial");
    expect(weft::ui_index_html_gzip_size() > 0U, "ui: gzip payload is present");
    expect(weft::ui_index_html_gzip_size() < weft::ui_index_html_size(),
           "ui: gzip payload is smaller than raw HTML");
    const std::string gzip_bytes(weft::ui_index_html_gzip(), weft::ui_index_html_gzip_size());
    expect(gzip_bytes.size() >= 2U &&
               static_cast<unsigned char>(gzip_bytes[0]) == 0x1fU &&
               static_cast<unsigned char>(gzip_bytes[1]) == 0x8bU,
           "ui: gzip payload has the gzip magic");
    expect(weft::accepts_gzip_encoding("gzip, deflate, br"), "ui: accepts gzip token");
    expect(weft::accepts_gzip_encoding("deflate, gzip;q=0.8"), "ui: accepts weighted gzip");
    expect(!weft::accepts_gzip_encoding("gzip;q=0"), "ui: honors gzip;q=0");
    expect(!weft::accepts_gzip_encoding("br, deflate"), "ui: rejects clients without gzip");
    const std::string gz_response = weft::build_ui_html_response("gzip, deflate", false);
    expect(has(gz_response, "Content-Type: text/html; charset=utf-8"),
           "ui gzip: content type");
    expect(has(gz_response, "Content-Encoding: gzip"), "ui gzip: encoding header");
    expect(has(gz_response, "Vary: Accept-Encoding"), "ui gzip: vary header");
    const std::string gz_body = body_of(gz_response);
    expect(gz_body == gzip_bytes, "ui gzip: body is the precompressed payload");
    const std::string plain_response = weft::build_ui_html_response("identity", false);
    expect(!has(plain_response, "Content-Encoding: gzip"), "ui plain: no gzip header");
    expect(has(plain_response, "Vary: Accept-Encoding"), "ui plain: vary header");
    const std::string plain_body = body_of(plain_response);
    expect(plain_body.size() == weft::ui_index_html_size(), "ui plain: raw size");
    expect(has(plain_body, "<!doctype html>"), "ui plain: decompressed dashboard");

    const std::string health = weft::build_health_json(sample_telemetry());
    expect(json_balanced(health), "health json: balanced");
    expect(has(health, "\"status\":\"ok\""), "health json: status ok");
    expect(has(health, "\"thinking\":true"), "health json: thinking capability");
    expect(has(health, "\"radix_tokens_reused\":512"), "health json: radix reuse");

    const std::string tel = weft::build_telemetry_json(sample_telemetry());
    expect(json_balanced(tel), "telemetry json: balanced");
    for (const char* key : {"\"device\"", "\"memory\"", "\"kv\"", "\"radix\"", "\"perf\""}) {
        expect(has(tel, key), "telemetry json: section present");
    }
    expect(has(tel, "\"template\":\"chatml\""), "telemetry json: template name");
    expect(has(tel, "\"thinking\":true"), "telemetry json: thinking flag");
    expect(has(tel, "\"eta_bw\":0.6333"), "telemetry json: bandwidth efficiency");
    expect(has(tel, "\"kind\":\"metal\""), "telemetry json: device kind");

    const auto report = udf::core::advise(udf::core::advisor_hardware_from_profile_json("{}"));
    expect(json_balanced(udf::core::advisor_report_to_json(report, false)),
           "recommend json: balanced");
}

void test_endpoints() {
#if defined(_WIN32)
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    auto srv = udf::pal::create_http_server();
    if (!srv || !srv->bind_and_listen("127.0.0.1", 0).ok()) {
        std::fprintf(stderr, "FAIL: ui: could not bind the loopback server\n");
        ++g_failures;
        return;
    }
    const std::uint16_t port = srv->bound_port();
    UiHandler handler;
    handler.srv = srv.get();
    std::thread thr([&]() { (void)srv->run_loop(&handler); });

    const std::string root = http_get(port, "/");
    expect(has(root, "HTTP/1.1 200 OK"), "GET / returns 200");
    expect(has(root, "text/html; charset=utf-8"), "GET / serves text/html; charset=utf-8");
    const std::string page = body_of(root);
    expect(has(page, "<!doctype html>"), "GET / body is the dashboard");

    const std::string tel = body_of(http_get(port, "/v1/system/telemetry"));
    expect(json_balanced(tel), "GET /v1/system/telemetry returns valid JSON");
    expect(has(tel, "\"perf\""), "telemetry has a perf section");

    const std::string rec = body_of(http_get(port, "/v1/system/recommend"));
    expect(json_balanced(rec), "GET /v1/system/recommend returns valid JSON");
    expect(has(rec, "\"picks\""), "recommend has picks");
    expect(has(rec, "\"models\""), "recommend has the model table");

    const std::string health = body_of(http_get(port, "/health"));
    expect(json_balanced(health), "GET /health returns valid JSON");

    srv->stop();
    thr.join();
}

}  // namespace

int main() {
    test_payloads();
    test_endpoints();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d serve ui/system api checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_serve_ui_and_system_api\n");
    return 0;
}
