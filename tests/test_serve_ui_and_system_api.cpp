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

#include "serve/context_window.hpp"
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
    t.models_dir = "/tmp/models";
    t.models_disk_free_bytes = 123456789ULL;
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
    expect(has(tel, "\"models_dir\":\"/tmp/models\""), "telemetry json: models_dir exposed");
    expect(has(tel, "\"disk_free_bytes\":123456789"), "telemetry json: models disk free exposed");

    const auto report = udf::core::advise(udf::core::advisor_hardware_from_profile_json("{}"));
    const std::string rec_json = udf::core::advisor_report_to_json(report, false);
    expect(json_balanced(rec_json), "recommend json: balanced");
    expect(has(rec_json, "\"max_seq_len\":"), "recommend json: max_seq_len field");
    expect(has(rec_json, "\"kv_type\":"), "recommend json: kv_type field");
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

void test_context_first_planner() {
    using namespace udf::core;
    constexpr std::uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
    // Dense 8B Q4_K_M-like layout, 7 GiB budget, Q8_0 tiered KV.
    ModelConfig d;
    d.model_name = "Qwen3-8B";
    d.hidden_size = 4096;
    d.intermediate_size = 12288;
    d.num_hidden_layers = 36;
    d.num_attention_heads = 32;
    d.num_key_value_heads = 8;
    d.head_dim = 128;
    d.max_position_embeddings = 40960;
    weft::GgufWeightLayout dl;
    dl.layer_bytes.assign(36, 118ULL * 1024ULL * 1024ULL);
    dl.layer_expert_bytes.assign(36, 0);
    dl.embed_bytes = 348ULL * 1024ULL * 1024ULL;
    dl.lm_head_bytes = 348ULL * 1024ULL * 1024ULL;
    dl.final_norm_bytes = 8192;
    dl.total_bytes = dl.embed_bytes + dl.lm_head_bytes + dl.final_norm_bytes +
                     36ULL * 118ULL * 1024ULL * 1024ULL;
    const auto dense = weft::plan_gguf_offload(
        d, dl, 0, 7ULL * GiB, 128ULL * GiB, 120ULL * GiB, true, 256ULL * 1024ULL * 1024ULL,
        4, 256, -1, KvCacheQuant::Q8_0, 0, 0);
    expect(dense.feasible, "planner: dense 8B 7G tiered feasible");
    expect(!dense.hybrid, "planner: dense 8B 7G stays full GPU");
    expect(dense.max_seq_len >= 16384U, "planner: dense tiered keeps 16K context");
    expect(dense.kv_tier0_blocks > 0U, "planner: dense tiered pins Tier-0 blocks");
    expect(dense.pooled_kv_tokens > dense.max_seq_len, "planner: pooled KV spans tiers");

    // GGUF MoE Qwen3-30B-A3B-like layout on a 12 GiB device.
    ModelConfig m;
    m.model_name = "Qwen3-30B-A3B";
    m.arch = ModelArchKind::SparseMoE;
    m.hidden_size = 2048;
    m.intermediate_size = 0;
    m.num_hidden_layers = 48;
    m.num_attention_heads = 32;
    m.num_key_value_heads = 4;
    m.head_dim = 128;
    m.vocab_size = 151936;
    m.num_experts = 128;
    m.num_experts_per_tok = 8;
    m.moe_intermediate_size = 768;
    m.max_position_embeddings = 40960;
    weft::GgufWeightLayout ml;
    ml.layer_expert_bytes.assign(48, 370ULL * 1024ULL * 1024ULL);
    ml.layer_bytes.assign(48, 370ULL * 1024ULL * 1024ULL + 11ULL * 1024ULL * 1024ULL);
    ml.embed_bytes = 174ULL * 1024ULL * 1024ULL;
    ml.lm_head_bytes = 174ULL * 1024ULL * 1024ULL;
    ml.final_norm_bytes = 4096;
    ml.total_bytes = ml.embed_bytes + ml.lm_head_bytes + ml.final_norm_bytes;
    for (auto b : ml.layer_bytes) ml.total_bytes += b;
    const auto moe = weft::plan_gguf_offload(
        m, ml, 0, 12ULL * GiB, 128ULL * GiB, 120ULL * GiB, false, 0, 4, 256, -1,
        KvCacheQuant::Q8_0, 0, 0);
    expect(moe.feasible, "planner: MoE 30B 12G feasible");
    expect(moe.moe_hybrid, "planner: MoE 30B 12G uses hot/cold experts");
    expect(moe.max_seq_len >= 16384U, "planner: MoE 30B 12G auto context >= 16K");
    expect(moe.hot_expert_slots > 0U, "planner: MoE 30B 12G reserves hot experts");
    expect(moe.pooled_kv_tokens >= 16384ULL, "planner: MoE pooled KV covers floor");
}

}  // namespace

int main() {
    test_payloads();
    test_context_first_planner();
    test_endpoints();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d serve ui/system api checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_serve_ui_and_system_api\n");
    return 0;
}
