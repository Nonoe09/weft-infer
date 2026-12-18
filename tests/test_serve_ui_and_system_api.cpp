// Integration checks for the embedded dashboard and the system JSON APIs.
//
// Boots the real loopback HTTP server with a handler that serves the same payloads
// `weft serve` does (embedded HTML, /health, /v1/system/telemetry,
// /v1/system/recommend) and asserts the wire response, then validates the JSON
// documents themselves against a tiny parser.

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "serve/context_window.hpp"
#include "serve/load_plan.hpp"
#include "serve/serve_options.hpp"
#include "serve_system_api.hpp"
#include "speculative_support.hpp"
#include "test_temp_dir.hpp"
#include "weft_version.hpp"
#include "udf/core/kv_tier_manager.hpp"
#include "udf/core/model_advisor.hpp"
#include "udf/core/multi_gpu_topology.hpp"
#include "udf/core/rope.hpp"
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
    t.thinking_default = true;
    t.models_dir = "/tmp/models";
    t.models_disk_free_bytes = 123456789ULL;
    t.max_seq_len = 40960;
    t.requested_max_seq_len = 65536;
    t.model_max_context = 40960;
    t.model_native_max_seq_len = 40960;
    t.max_concurrency = 4;
    t.rope_extended = false;
    t.ram_kv_budget_mb = 1024.0;
    t.kv_sparse_topk = 64;
    t.load_adjustments.push_back(
        {"max_seq_len", "65536", "40960", "clamped_by_native_rope", "native limit"});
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
    expect(has(health, "\"version\":\"0.1.1\""), "health json: version 0.1.1");
    expect(has(health, "\"thinking\":true"), "health json: thinking capability");
    expect(has(health, "\"thinking_default\":true"), "health json: thinking default");
    expect(has(health, "\"radix_tokens_reused\":512"), "health json: radix reuse");
    expect(has(health, "\"requested_max_seq_len\":65536"), "health json: requested context");
    expect(has(health, "\"effective_max_seq_len\":40960"), "health json: effective context");
    expect(has(health, "\"model_native_max_seq_len\":40960"), "health json: native context");
    expect(has(health, "\"max_concurrency\":4"), "health json: concurrency");
    expect(has(health, "\"radix_enabled\":false"), "health json: radix flag");
    expect(has(health, "\"clamped_by_native_rope\""), "health json: adjustment reason");

    const std::string tel = weft::build_telemetry_json(sample_telemetry());
    expect(json_balanced(tel), "telemetry json: balanced");
    for (const char* key : {"\"device\"", "\"memory\"", "\"kv\"", "\"radix\"", "\"perf\""}) {
        expect(has(tel, key), "telemetry json: section present");
    }
    expect(has(tel, "\"template\":\"chatml\""), "telemetry json: template name");
    expect(has(tel, "\"version\":\"0.1.1\""), "telemetry json: version 0.1.1");
    expect(has(tel, "\"thinking\":true"), "telemetry json: thinking flag");
    expect(has(tel, "\"thinking_default\":true"), "telemetry json: thinking default");
    expect(has(tel, "\"eta_bw\":0.6333"), "telemetry json: bandwidth efficiency");
    expect(has(tel, "\"kind\":\"metal\""), "telemetry json: device kind");
    expect(has(tel, "\"models_dir\":\"/tmp/models\""), "telemetry json: models_dir exposed");
    expect(has(tel, "\"disk_free_bytes\":123456789"), "telemetry json: models disk free exposed");
    expect(has(tel, "\"requested_max_seq_len\":65536"), "telemetry json: requested context");
    expect(has(tel, "\"effective_max_seq_len\":40960"), "telemetry json: effective context");
    expect(has(tel, "\"model_native_max_seq_len\":40960"), "telemetry json: native context");
    expect(has(tel, "\"rope_extended\":false"), "telemetry json: rope extension flag");
    expect(has(tel, "\"clamped_by_native_rope\""), "telemetry json: adjustment reason");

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

    const auto moe_tiered = weft::plan_gguf_offload(
        m, ml, 0, 12ULL * GiB, 128ULL * GiB, 120ULL * GiB, true, 512ULL * 1024ULL * 1024ULL,
        4, 256, -1, KvCacheQuant::Q8_0, 0, 0);
    expect(moe_tiered.feasible, "planner: MoE 30B 12G + kv_tiered unlocked & feasible");
    expect(moe_tiered.moe_hybrid, "planner: MoE 30B tiered stays MoE hybrid");
    expect(moe_tiered.kv_tier0_blocks > 0U, "planner: MoE tiered pins Tier-0 blocks");
    expect(moe_tiered.host_kv_bytes > 0ULL &&
               moe_tiered.host_kv_bytes <= (512ULL * 1024ULL * 1024ULL),
           "planner: MoE tiered allocates Tier-1 RAM KV within watermark headroom");

    // Constrained free host RAM (13 GiB available -> 85% watermark = 11.05 GiB) fits
    // cold experts cleanly (~9 GiB) and clamps Tier-1 RAM KV well below the 4 GiB request.
    const auto moe_clamped = weft::plan_gguf_offload(
        m, ml, 0, 12ULL * GiB, 128ULL * GiB, 13ULL * GiB, true, 4ULL * GiB,
        4, 256, -1, KvCacheQuant::Q8_0, 0, 0);
    expect(moe_clamped.feasible, "planner: MoE tight RAM stays feasible instead of OOM");
    expect(moe_clamped.host_kv_bytes > 0ULL && moe_clamped.host_kv_bytes < (4ULL * GiB),
           "planner: MoE tight RAM clamps Tier-1 RAM KV below requested 4 GiB");
}

bool has_adjustment(const std::vector<weft::LoadAdjustment>& list, const char* reason) {
    for (const auto& a : list) {
        if (a.reason_code == reason) return true;
    }
    return false;
}

void test_load_plan_and_rope() {
    using namespace udf::core;
    constexpr std::uint64_t MiB = 1024ULL * 1024ULL;
    constexpr std::uint64_t GiB = 1024ULL * MiB;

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
    dl.layer_bytes.assign(36, 118ULL * MiB);
    dl.layer_expert_bytes.assign(36, 0);
    dl.embed_bytes = 348ULL * MiB;
    dl.lm_head_bytes = 348ULL * MiB;
    dl.final_norm_bytes = 8192;
    dl.total_bytes = dl.embed_bytes + dl.lm_head_bytes + dl.final_norm_bytes + 36ULL * 118ULL * MiB;

    weft::ModelLoadSpec spec;
    spec.is_gguf = true;
    spec.base_cfg = d;
    spec.layout = dl;
    spec.weight_bytes = dl.total_bytes;
    spec.host_total_bytes = 128ULL * GiB;
    spec.host_available_bytes = 120ULL * GiB;

    weft::ServeCliOptions opts;
    opts.backend = "cuda";
    opts.prefill_chunk = 256;
    opts.gpu_layers = -1;
    opts.rope_scaling = "yarn";
    opts.max_concurrency = 4;
    opts.max_seq_len = 65536;
    opts.max_seq_len_set = true;

    weft::PreparedLoad prep;
    prep.cuda_backend = true;
    prep.kv_quant = KvCacheQuant::Q8_0;
    prep.device_budget_bytes = 23ULL * GiB;
    prep.engine_max_seqs = 4;
    prep.tiered_active = false;

    // Explicit 64K on a 40960-native model: no silent 32K; 40K + native reason.
    opts.allow_extended_context = false;
    auto plan = weft::plan_model_load(opts, prep, spec);
    expect(plan.ok, "load plan: native clamp feasible");
    expect(plan.context.max_seq_len == 40960U, "load plan: 64K clamps to native 40K (not 32K)");
    expect(plan.context.requested_max_seq_len == 65536U, "load plan: requested recorded");
    expect(plan.context.native_max_seq_len == 40960U, "load plan: native recorded");
    expect(!plan.context.rope_extended, "load plan: native clamp not rope extension");
    expect(has_adjustment(plan.context.adjustments, "clamped_by_native_rope"),
           "load plan: clamped_by_native_rope reported");
    expect(plan.final_cfg.max_position_embeddings == 40960U, "load plan: final cfg keeps native");

    // Explicit opt-in YaRN extension at concurrency 1 fits 64K.
    opts.allow_extended_context = true;
    prep.engine_max_seqs = 1;
    auto ext = weft::plan_model_load(opts, prep, spec);
    expect(ext.ok, "load plan: extended feasible");
    expect(ext.context.max_seq_len == 65536U, "load plan: YaRN reaches 64K at c1");
    expect(ext.context.rope_extended, "load plan: rope_extended true");
    expect(ext.final_cfg.max_position_embeddings == 65536U, "load plan: extended ceiling");
    expect(ext.final_cfg.rope_scaling.kind == RopeScalingKind::Yarn,
           "load plan: YaRN scaling attached");
    expect(std::fabs(ext.final_cfg.rope_scaling.factor - 1.6f) < 0.001f,
           "load plan: YaRN factor 65536/40960");
    expect(!has_adjustment(ext.context.adjustments, "clamped_by_native_rope"),
           "load plan: explicit extension has no native clamp");

    // Extended 64K at concurrency 4 exceeds the pure-VRAM budget: transparent clamp.
    prep.engine_max_seqs = 4;
    auto ext4 = weft::plan_model_load(opts, prep, spec);
    expect(ext4.ok, "load plan: extended c4 feasible");
    expect(ext4.context.max_seq_len < 65536U, "load plan: c4 extended budget clamp");
    expect(has_adjustment(ext4.context.adjustments, "clamped_by_vram_budget"),
           "load plan: clamped_by_vram_budget reported");

    // Tiered KV + RAM budget keeps 64K with HiRadix and Tier-0 blocks > 0.
    opts.kv_tiered = true;
    opts.ram_kv_budget_bytes = 2ULL * GiB;
    prep.tiered_active = true;
    auto tiered = weft::plan_model_load(opts, prep, spec);
    expect(tiered.ok, "load plan: tiered extended feasible");
    expect(tiered.context.max_seq_len == 65536U, "load plan: tiered keeps 64K");
    expect(tiered.context.rope_extended, "load plan: tiered rope_extended true");
    expect(tiered.context.kv_tier0_blocks > 0U, "load plan: tiered selects Tier-0 blocks");

    // Tier-0 cap clamps to pinned minimum / total blocks with transparent adjustments.
    auto cap_low = weft::plan_context_window(d, 32768, 23ULL * GiB, dl.total_bytes, true, 0, 4,
                                             KvCacheQuant::Q8_0, 40960, 7);
    expect(cap_low.kv_tier0_blocks == 11U, "planner: tier0 cap floors at pinned minimum 11");
    expect(has_adjustment(cap_low.adjustments, "clamped_tier0_blocks"),
           "planner: tier0 cap adjustment reported");
    auto cap_high = weft::plan_context_window(d, 32768, 23ULL * GiB, dl.total_bytes, true, 0, 1,
                                              KvCacheQuant::Q8_0, 40960, 999999);
    expect(cap_high.kv_tier0_blocks == 32768U / udf::core::kKvBlockTokens,
           "planner: tier0 cap clamps to total KV blocks");
    expect(has_adjustment(cap_high.adjustments, "clamped_tier0_blocks"),
           "planner: tier0 high adjustment reported");

    // Tiered + tiny RAM budget reports clamped_by_ram_budget.
    auto ram_clamp = weft::plan_context_window(
        d, 16384, dl.total_bytes + 300ULL * MiB, dl.total_bytes, true, 16ULL * MiB, 4,
        KvCacheQuant::Q8_0, 40960, 0);
    expect(ram_clamp.max_seq_len < 16384U, "planner: tiny RAM budget clamps context");
    expect(has_adjustment(ram_clamp.adjustments, "clamped_by_ram_budget"),
           "planner: clamped_by_ram_budget reported");

    auto no_kv_room = weft::plan_context_window(d, 32768, dl.total_bytes, dl.total_bytes, false,
                                                0, 4, KvCacheQuant::Q8_0, 40960, 0);
    expect(no_kv_room.max_seq_len < 32768U, "planner: zero KV headroom clamps context");
    expect(has_adjustment(no_kv_room.adjustments, "clamped_by_vram_budget"),
           "planner: zero KV headroom reports clamped_by_vram_budget");

    // Option validation & conflict handling.
    // CLI --api-key-file trims the first non-empty line and rejects missing files.
    {
        expect(std::string(weft::kWefVersion) == "0.1.1", "cli: engine version is 0.1.1");
        const auto key_path = std::filesystem::temp_directory_path() / "weft-test-api-key.txt";
        {
            std::ofstream out(key_path, std::ios::trunc);
            out << "\n  test-key-value  \n";
        }
        std::string a0 = "serve", a1 = "--api-key-file", a2 = key_path.string();
        char* argv[] = {a0.data(), a1.data(), a2.data()};
        weft::ServeCliOptions key_opts;
        expect(weft::parse_serve_cli(3, argv, key_opts) && key_opts.api_key == "test-key-value",
               "options: --api-key-file reads first non-empty trimmed line");
        std::error_code ec;
        std::filesystem::remove(key_path, ec);
        std::string b0 = "serve", b1 = "--api-key-file", b2 = "/nonexistent/weft-key.txt";
        char* missing_argv[] = {b0.data(), b1.data(), b2.data()};
        weft::ServeCliOptions missing_opts;
        expect(!weft::parse_serve_cli(3, missing_argv, missing_opts),
               "options: --api-key-file rejects unreadable file");
    }

    weft::ServeCliOptions p;
    p.backend = "cuda";
    p.profile_path = "/nonexistent/weft_profile.json";
    p.vram_budget_bytes = 16ULL * GiB;
    p.max_concurrency = 4;
    p.kv_type = "fp16";
    p.kv_sparse_offload = KvSparseOffloadMode::Int8;
    weft::PreparedLoad prepared;
    std::string err;
    expect(weft::prepare_load_options(p, prepared, err), "options: sparse fp16 accepted");
    expect(!p.enable_radix_cache, "options: sparse disables radix");
    expect(prepared.engine_max_seqs == 4U, "options: concurrency 4 needs no extra pad slot");
    expect(has_adjustment(prepared.adjustments, "sparse_kv_disables_radix"),
           "options: sparse radix adjustment");

    auto q8_conflict = p;
    q8_conflict.kv_type = "q8_0";
    expect(!weft::prepare_load_options(q8_conflict, prepared, err), "options: sparse+q8 rejected");
    expect(err.find("Q8_0") != std::string::npos, "options: sparse+q8 error names Q8_0");

    auto tier_conflict = p;
    tier_conflict.kv_tiered = true;
    expect(!weft::prepare_load_options(tier_conflict, prepared, err),
           "options: sparse+tiered rejected");
    expect(err.find("tiered") != std::string::npos, "options: sparse+tiered error names tiered");

    auto slots = p;
    slots.kv_sparse_offload = KvSparseOffloadMode::Off;
    slots.max_concurrency = 3;
    expect(weft::prepare_load_options(slots, prepared, err) && prepared.engine_max_seqs == 4U,
           "options: concurrency 3 reserves one pad slot");
    slots.max_concurrency = 5;
    expect(weft::prepare_load_options(slots, prepared, err) && prepared.engine_max_seqs == 6U,
           "options: concurrency 5 reserves one pad slot");
    slots.max_concurrency = 8;
    expect(weft::prepare_load_options(slots, prepared, err) && prepared.engine_max_seqs == 8U,
           "options: concurrency 8 is exact");
    slots.max_concurrency = 0;
    expect(!weft::prepare_load_options(slots, prepared, err),
           "options: max_concurrency=0 rejected");

    auto think_bad = p;
    think_bad.thinking_mode = "sometimes";
    expect(!weft::prepare_load_options(think_bad, prepared, err) &&
               err.find("thinking") != std::string::npos,
           "options: invalid thinking mode rejected");
    auto think_off = p;
    think_off.thinking_mode = "false";
    expect(weft::prepare_load_options(think_off, prepared, err) &&
               think_off.thinking_mode == "off",
           "options: boolean false normalizes to thinking off");
    auto think_on = p;
    think_on.thinking_mode = "on";
    expect(weft::prepare_load_options(think_on, prepared, err) &&
               think_on.thinking_mode == "on",
           "options: thinking on accepted");

    weft::SpeculativeOptions spec_opts;
    expect(!spec_opts.ngram_enabled(), "speculative: default mode is off");
    spec_opts.mode = "ngram";
    expect(spec_opts.ngram_enabled(), "speculative: explicit ngram still enabled");

    // RoPE frequency math: linear divides frequencies, YaRN keeps high freq and divides low.
    ModelConfig rc;
    rc.head_dim = 128;
    rc.rope_theta = 1000000.0f;
    const auto base_freq = compute_rope_inv_freq(rc);
    expect(base_freq.size() == 64U, "rope: base frequency table size");
    expect(std::fabs(base_freq.front() - 1.0f) < 1e-6f, "rope: d=0 frequency is 1");
    for (std::size_t i = 1; i < base_freq.size(); ++i) {
        expect(base_freq[i] < base_freq[i - 1], "rope: base frequencies decrease");
    }
    ModelConfig lin = rc;
    lin.rope_scaling.kind = RopeScalingKind::Linear;
    lin.rope_scaling.factor = 2.0f;
    lin.rope_scaling.original_max_position_embeddings = 40960;
    const auto lin_freq = compute_rope_inv_freq(lin);
    for (std::size_t i = 0; i < base_freq.size(); ++i) {
        expect(std::fabs(lin_freq[i] - base_freq[i] / 2.0f) < 1e-5f,
               "rope: linear divides every frequency by factor");
    }
    ModelConfig yarn = rc;
    yarn.rope_scaling.kind = RopeScalingKind::Yarn;
    yarn.rope_scaling.factor = 2.0f;
    yarn.rope_scaling.original_max_position_embeddings = 40960;
    yarn.rope_scaling.beta_fast = 32.0f;
    yarn.rope_scaling.beta_slow = 1.0f;
    const auto yarn_freq = compute_rope_inv_freq(yarn);
    expect(std::fabs(yarn_freq.front() - base_freq.front()) < 1e-6f,
           "rope: YaRN extrapolates high frequencies");
    expect(std::fabs(yarn_freq.back() - base_freq.back() / 2.0f) < 1e-5f,
           "rope: YaRN interpolates low frequencies by factor");
    // Qwen3-8B parameters (theta 1e6, ctx 40960, dim 128): low=24, high=41.
    expect(std::fabs(yarn_freq[24] - base_freq[24]) < 1e-6f,
           "rope: YaRN keeps high-frequency index 24 extrapolated");
    expect(std::fabs(yarn_freq[41] - base_freq[41] / 2.0f) < 1e-6f,
           "rope: YaRN interpolates low-frequency index 41");
    {
        const float ramp = (32.0f - 24.0f) / (41.0f - 24.0f);
        const float expected = base_freq[32] * ((1.0f - ramp) + ramp / 2.0f);
        expect(std::fabs(yarn_freq[32] - expected) < 1e-5f,
               "rope: YaRN blends the middle frequencies linearly");
    }
    for (std::size_t i = 0; i < base_freq.size(); ++i) {
        expect(yarn_freq[i] >= base_freq[i] / 2.0f - 1e-6f &&
                   yarn_freq[i] <= base_freq[i] + 1e-6f,
               "rope: YaRN stays between interpolated and extrapolated");
        if (i > 0) expect(yarn_freq[i] <= yarn_freq[i - 1] + 1e-9f, "rope: YaRN monotonic");
    }
}

void test_multi_gpu_cli_and_system_json() {
    using namespace udf::core;

    {
        const auto auto_pol = parse_multi_gpu_cli_policy("auto", "", false);
        expect(auto_pol.ok(), "cli policy: auto accepted");
        expect(auto_pol.value().mode == MultiGpuSelectionMode::Auto,
               "cli policy: auto sets Auto mode");
        expect(auto_pol.value().explicit_device_ids.empty(),
               "cli policy: auto has empty explicit list");

        const auto exp_pol = parse_multi_gpu_cli_policy("0,1", "0.4,0.6", true);
        expect(exp_pol.ok(), "cli policy: 0,1 + tensor_split + disable_p2p accepted");
        expect(exp_pol.value().mode == MultiGpuSelectionMode::Explicit,
               "cli policy: 0,1 sets Explicit mode");
        expect(exp_pol.value().explicit_device_ids == std::vector<int>({0, 1}),
               "cli policy: parsed device ids 0,1");
        expect(exp_pol.value().tensor_split.size() == 2U, "cli policy: parsed split count");
        expect(exp_pol.value().disable_p2p, "cli policy: disable_p2p propagated");

        expect(!parse_multi_gpu_cli_policy("", "", false).ok(),
               "cli policy: empty --gpus rejected");
        expect(!parse_multi_gpu_cli_policy("-1", "", false).ok(),
               "cli policy: negative gpu id rejected");
        expect(!parse_multi_gpu_cli_policy("foo", "", false).ok(),
               "cli policy: non-numeric gpu id rejected");
        expect(!parse_multi_gpu_cli_policy("0,0", "", false).ok(),
               "cli policy: duplicate gpu id rejected");
        expect(!parse_multi_gpu_cli_policy("0,1", "0.5", false).ok(),
               "cli policy: mismatched tensor_split count rejected");
        expect(!parse_multi_gpu_cli_policy("0,1", "0,1", false).ok(),
               "cli policy: zero weight tensor_split rejected");
        expect(!parse_multi_gpu_cli_policy("0,1", "1,-1", false).ok(),
               "cli policy: negative tensor_split rejected");
        expect(!parse_multi_gpu_cli_policy("0,1", "abc", false).ok(),
               "cli policy: non-numeric tensor_split rejected");
    }

    {
        char arg0[] = "weft";
        char arg1[] = "--gpus";
        char arg2[] = "0,1";
        char arg3[] = "--tensor-split";
        char arg4[] = "0.45,0.55";
        char arg5[] = "--disable-p2p";
        char arg6[] = "--backend";
        char arg7[] = "cuda";
        char* argv[] = {arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7};
        weft::ServeCliOptions opts;
        expect(weft::parse_serve_cli(8, argv, opts),
               "serve cli: multi-GPU args parse cleanly");
        expect(opts.gpus == "0,1", "serve cli: gpus captured");
        expect(opts.tensor_split == "0.45,0.55", "serve cli: tensor_split captured");
        expect(opts.disable_p2p, "serve cli: disable_p2p captured");

        weft::PreparedLoad prepared;
        std::string err;
        expect(weft::prepare_load_options(opts, prepared, err),
               "prepare_load_options accepts multi-GPU opts");
        expect(prepared.gpu_device_indices == std::vector<int>({0, 1}),
               "prepared carries gpu_device_indices");
        expect(prepared.gpu_tensor_split.size() == 2U,
               "prepared carries gpu_tensor_split");
        expect(prepared.disable_p2p, "prepared carries disable_p2p");
    }
    {
        char arg0[] = "weft";
        char arg1[] = "--gpus";
        char arg2[] = "0";
        char arg3[] = "--tensor-split";
        char arg4[] = "1,2";
        char* argv[] = {arg0, arg1, arg2, arg3, arg4};
        weft::ServeCliOptions opts;
        expect(!weft::parse_serve_cli(5, argv, opts),
               "serve cli: mismatched --gpus and --tensor-split fails");
    }

    {
        GpuDeviceInfo g0;
        g0.device_id = 0;
        g0.name = "NVIDIA GeForce RTX 3080";
        g0.sm_major = 8;
        g0.sm_minor = 6;
        g0.total_vram_bytes = 10ULL << 30;
        g0.free_vram_bytes = 9500ULL << 20;
        g0.est_bandwidth_gbps = 760.0;
        g0.p2p_peer_mask = (1ULL << 1);
        g0.eligible = true;

        GpuDeviceInfo g1;
        g1.device_id = 1;
        g1.name = "NVIDIA GeForce RTX 3060";
        g1.sm_major = 8;
        g1.sm_minor = 6;
        g1.total_vram_bytes = 12ULL << 30;
        g1.free_vram_bytes = 11500ULL << 20;
        g1.est_bandwidth_gbps = 360.0;
        g1.p2p_peer_mask = (1ULL << 0);
        g1.eligible = true;

        GpuDeviceInfo g2;
        g2.device_id = 2;
        g2.name = "NVIDIA GT 1030";
        g2.sm_major = 6;
        g2.sm_minor = 1;
        g2.total_vram_bytes = 2ULL << 30;
        g2.free_vram_bytes = 1800ULL << 20;
        g2.est_bandwidth_gbps = 48.0;
        g2.eligible = false;
        g2.exclude_reason = "compute_capability_below_75";

        AdvisorHardware hw;
        hw.backend = "cuda";
        hw.device_name = "NVIDIA GeForce RTX 3080 + 1 more";
        hw.device_budget_bytes = (20ULL << 30);
        hw.device_bw_gbps = 520.0;
        hw.cpu_bw_gbps = 60.0;
        hw.pcie_gbps = 24.0;
        hw.ram_bytes = 448ULL << 30;
        hw.gpu_count = 3;
        hw.gpus = {g0, g1, g2};

        const std::string hw_json = weft::build_hardware_json(hw, (400ULL << 30));
        expect(json_balanced(hw_json), "hardware json multi-gpu: balanced");
        expect(has(hw_json, "\"device\":\"NVIDIA GeForce RTX 3080 + 1 more\""),
               "hardware json multi-gpu: backward-compat device");
        expect(has(hw_json, "\"budget_bytes\":"), "hardware json multi-gpu: backward-compat budget");
        expect(has(hw_json, "\"gpu_count\":3"), "hardware json multi-gpu: gpu_count=3");
        expect(has(hw_json, "\"gpus\":["), "hardware json multi-gpu: gpus array");
        expect(has(hw_json, "\"sm\":\"sm_86\""), "hardware json multi-gpu: sm field");
        expect(has(hw_json, "\"p2p_peers\":[1]"), "hardware json multi-gpu: p2p_peers array");
        expect(has(hw_json, "\"eligible\":false"), "hardware json multi-gpu: ineligible card flag");
        expect(has(hw_json, "\"exclude_reason\":\"compute_capability_below_75\""),
               "hardware json multi-gpu: exclude_reason");

        weft::SystemTelemetry t = sample_telemetry();
        t.gpu_count = 2;
        t.gpus = {g0, g1};
        t.multi_gpu.active = true;
        t.multi_gpu.link_mode = "p2p";
        t.multi_gpu.lm_head_returns_to_stage0 = true;
        udf::backends::MultiGpuStageTelemetry s0;
        s0.stage_index = 0;
        s0.device_id = 0;
        s0.layer_start = 0;
        s0.layer_end = 14;
        s0.hot_expert_slots = 8;
        s0.hot_expert_hits = 42;
        s0.cold_expert_evals = 7;
        s0.hot_migrations = 3;
        udf::backends::MultiGpuStageTelemetry s1;
        s1.stage_index = 1;
        s1.device_id = 1;
        s1.layer_start = 14;
        s1.layer_end = 28;
        s1.hot_expert_slots = 6;
        s1.hot_expert_hits = 18;
        s1.cold_expert_evals = 5;
        s1.hot_migrations = 2;
        t.multi_gpu.stages = {s0, s1};

        const std::string tel = weft::build_telemetry_json(t);
        expect(json_balanced(tel), "telemetry json multi-gpu: balanced");
        expect(has(tel, "\"gpu_count\":2"), "telemetry json multi-gpu: gpu_count=2");
        expect(has(tel, "\"multi_gpu\":{\"active\":true"),
               "telemetry json multi-gpu: active flag");
        expect(has(tel, "\"link_mode\":\"p2p\""), "telemetry json multi-gpu: link_mode");
        expect(has(tel, "\"lm_head_returns_to_stage0\":true"),
               "telemetry json multi-gpu: tied return flag");
        expect(has(tel, "\"stage_count\":2"), "telemetry json multi-gpu: stage_count");
        expect(has(tel, "\"hot_expert_hits\":42"), "telemetry json multi-gpu: stage 0 hits");
        expect(has(tel, "\"cold_expert_evals\":7"), "telemetry json multi-gpu: stage 0 cold evals");
        expect(has(tel, "\"hot_migrations\":3"), "telemetry json multi-gpu: stage 0 migrations");
    }

    // Stale profile.json must never clamp a larger live GPU budget downward; and tight MoE
    // budget returns ResourceExhausted diagnostic rather than falling back to Dense.
    {
        test_support::ScopedTempDir tmp("weft_serve_stale_profile");
        expect(tmp.ok(), "ScopedTempDir creates temp directory");
        const auto stale_prof = tmp.path() / "stale_profile.json";
        {
            std::ofstream ofs(stale_prof);
            ofs << "{\"backend\":\"cuda\",\"device_index\":0,\"safe_working_set_bytes\":2885681152}";
        }
        weft::ServeCliOptions stale_opts;
        stale_opts.profile_path = stale_prof.string();
        weft::PreparedLoad stale_prep;
        std::string stale_err;
        expect(weft::prepare_load_options(stale_opts, stale_prep, stale_err),
               "prepare_load_options handles stale profile.json cleanly");

        udf::core::ModelConfig moe_cfg;
        moe_cfg.arch = udf::core::ModelArchKind::SparseMoE;
        moe_cfg.num_hidden_layers = 8;
        moe_cfg.hidden_size = 1024;
        moe_cfg.num_attention_heads = 16;
        moe_cfg.num_key_value_heads = 4;
        moe_cfg.head_dim = 64;
        moe_cfg.intermediate_size = 2048;
        moe_cfg.moe_intermediate_size = 512;
        moe_cfg.num_experts = 16;
        moe_cfg.num_experts_per_tok = 4;
        moe_cfg.max_position_embeddings = 2048;
        weft::GgufWeightLayout moe_layout;
        moe_layout.embed_bytes = 256ULL << 20;
        moe_layout.final_norm_bytes = 4096ULL;
        moe_layout.lm_head_bytes = 256ULL << 20;
        moe_layout.layer_bytes.assign(8, 256ULL << 20);
        moe_layout.layer_expert_bytes.assign(8, 128ULL << 20);
        moe_layout.total_bytes = moe_layout.embed_bytes + moe_layout.lm_head_bytes +
                                 (8ULL * (256ULL << 20));
        const auto too_small = weft::plan_gguf_offload(
            moe_cfg, moe_layout, 2048, 256ULL << 20, 64ULL << 30, 60ULL << 30, false, 0ULL,
            1U, 64U, -1, udf::core::KvCacheQuant::Fp16, 0U, 0U, 2048);
        expect(!too_small.feasible && !too_small.moe_hybrid,
               "tight MoE budget fails cleanly without dense fallback");
        expect(has(too_small.error, "ResourceExhausted"),
               "tight MoE budget reports ResourceExhausted requirement");
    }

    const std::string plain_html = weft::build_ui_html_response("identity", false);
    expect(has(plain_html, "combined VRAM"),
           "embedded dashboard contains multi-GPU combined VRAM label");
}

}  // namespace

int main() {
    test_payloads();
    test_context_first_planner();
    test_load_plan_and_rope();
    test_multi_gpu_cli_and_system_json();
    test_endpoints();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d serve ui/system api checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_serve_ui_and_system_api\n");
    return 0;
}
