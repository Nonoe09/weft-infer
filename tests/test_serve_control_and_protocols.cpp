// Integration checks for the serve control plane and the three wire protocols (RFC-007).
//
// Boots the real loopback HTTP server in front of a real ModelSupervisor and a tiny
// synthetic HuggingFace checkpoint, so every assertion is made against actual HTTP
// bytes: empty start (503), path-traversal rejection (400), three load/infer/unload
// cycles, and one round trip per protocol.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "serve/api_openai.hpp"
#include "serve/http_handler.hpp"
#include "serve/model_supervisor.hpp"
#include "udf/core/scheduler.hpp"
#include "udf/pal/http_server.hpp"

namespace fs = std::filesystem;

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

std::uint16_t f32_to_fp16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
    std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    const std::uint32_t mant = bits & 0x7FFFFFU;
    if (exp <= 0) return sign;
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) |
                                      (mant >> 13));
}

struct TensorEntry {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> data;
};

void write_dense_awq_fixture(const fs::path& path) {
    constexpr std::uint32_t kHidden = 128;
    constexpr std::uint32_t kInter = 256;
    constexpr std::uint32_t kVocab = 300;
    constexpr std::uint32_t kLayers = 2;
    constexpr std::uint32_t kHeads = 4;
    constexpr std::uint32_t kKvHeads = 2;
    constexpr std::uint32_t kHeadDim = 32;
    constexpr std::uint32_t kGroup = 128;

    std::vector<TensorEntry> ents;
    auto add_f16 = [&](const std::string& n, std::uint64_t r, std::uint64_t c, float scale,
                       std::uint32_t seed) {
        TensorEntry e{n, "F16", c ? std::vector<std::uint64_t>{r, c} : std::vector<std::uint64_t>{r}, {}};
        const std::uint64_t cnt = c ? r * c : r;
        e.data.resize(cnt * 2ULL);
        auto* p = reinterpret_cast<std::uint16_t*>(e.data.data());
        for (std::uint64_t i = 0; i < cnt; ++i) {
            const std::uint32_t x =
                static_cast<std::uint32_t>(i * 2654435761ULL + seed * 1013904223ULL);
            const float v = (static_cast<float>(x & 1023U) / 512.0f - 1.0f) * scale;
            p[i] = f32_to_fp16(v);
        }
        ents.push_back(std::move(e));
    };
    auto add_awq = [&](const std::string& pfx, std::uint32_t out_f, std::uint32_t in_f,
                       std::uint32_t seed) {
        const std::uint32_t ng = in_f / kGroup;
        {
            TensorEntry e{pfx + ".qweight", "I32", {in_f, out_f / 8U}, {}};
            e.data.resize(static_cast<std::size_t>(in_f) * (out_f / 8U) * 4ULL);
            auto* p = reinterpret_cast<std::uint32_t*>(e.data.data());
            for (std::size_t i = 0; i < e.data.size() / 4ULL; ++i) {
                const std::uint32_t x =
                    static_cast<std::uint32_t>(i * 2246822519ULL + seed * 3266489917ULL);
                p[i] = (x & 0x77777777U) | 0x80808080U;
            }
            ents.push_back(std::move(e));
        }
        {
            TensorEntry e{pfx + ".scales", "F16", {ng, out_f}, {}};
            e.data.resize(static_cast<std::size_t>(ng) * out_f * 2ULL);
            auto* p = reinterpret_cast<std::uint16_t*>(e.data.data());
            std::fill(p, p + e.data.size() / 2ULL, f32_to_fp16(0.03f));
            ents.push_back(std::move(e));
        }
        {
            TensorEntry e{pfx + ".qzeros", "I32", {ng, out_f / 8U}, {}};
            e.data.resize(static_cast<std::size_t>(ng) * (out_f / 8U) * 4ULL);
            auto* p = reinterpret_cast<std::uint32_t*>(e.data.data());
            std::fill(p, p + e.data.size() / 4ULL, 0x88888888U);
            ents.push_back(std::move(e));
        }
    };

    add_f16("model.embed_tokens.weight", kVocab, kHidden, 0.25f, 1);
    add_f16("lm_head.weight", kVocab, kHidden, 0.2f, 3);
    TensorEntry final_norm{"model.norm.weight", "F16", {kHidden}, {}};
    final_norm.data.resize(kHidden * 2ULL);
    std::fill(reinterpret_cast<std::uint16_t*>(final_norm.data.data()),
              reinterpret_cast<std::uint16_t*>(final_norm.data.data()) + kHidden, f32_to_fp16(1.0f));
    ents.push_back(final_norm);

    const std::uint32_t q_dim = kHeads * kHeadDim;
    const std::uint32_t kv_dim = kKvHeads * kHeadDim;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string lp = "model.layers." + std::to_string(l);
        for (const char* suffix : {".input_layernorm.weight", ".post_attention_layernorm.weight"}) {
            TensorEntry ln = final_norm;
            ln.name = lp + suffix;
            ents.push_back(ln);
        }
        add_awq(lp + ".self_attn.q_proj", q_dim, kHidden, l * 10 + 1);
        add_awq(lp + ".self_attn.k_proj", kv_dim, kHidden, l * 10 + 2);
        add_awq(lp + ".self_attn.v_proj", kv_dim, kHidden, l * 10 + 3);
        add_awq(lp + ".self_attn.o_proj", kHidden, q_dim, l * 10 + 4);
        add_awq(lp + ".mlp.gate_proj", kInter, kHidden, l * 10 + 5);
        add_awq(lp + ".mlp.up_proj", kInter, kHidden, l * 10 + 6);
        add_awq(lp + ".mlp.down_proj", kHidden, kInter, l * 10 + 7);
    }

    std::string hdr = "{";
    std::uint64_t off = 0;
    for (std::size_t i = 0; i < ents.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + ents[i].name + "\":{\"dtype\":\"" + ents[i].dtype + "\",\"shape\":[";
        for (std::size_t j = 0; j < ents[i].shape.size(); ++j) {
            if (j) hdr += ",";
            hdr += std::to_string(ents[i].shape[j]);
        }
        const std::uint64_t sz = ents[i].data.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + sz) + "]}";
        off += sz;
    }
    hdr += "}";
    while ((hdr.size() % 8ULL) != 0ULL) hdr.push_back(' ');

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    const std::uint64_t hsz = hdr.size();
    ofs.write(reinterpret_cast<const char*>(&hsz), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : ents) {
        ofs.write(reinterpret_cast<const char*>(e.data.data()),
                  static_cast<std::streamsize>(e.data.size()));
    }
}

void write_text(const fs::path& path, const std::string& text) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs << text;
}

/// Minimal byte-level BPE tokenizer.json: byte fallback plus the ChatML specials.
void write_tokenizer(const fs::path& dir) {
    std::string json =
        R"({"added_tokens":[{"id":260,"content":"<|endoftext|>","special":true},)"
        R"({"id":261,"content":"<|im_start|>","special":true},)"
        R"({"id":262,"content":"<|im_end|>","special":true}],)"
        R"("model":{"type":"BPE","vocab":{)";
    auto push_cp = [](std::uint32_t cp, std::string& out) {
        if (cp < 0x80U) {
            out.push_back(static_cast<char>(cp));
        } else {
            out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
    };
    auto escape = [](const std::string& s) {
        std::string r;
        for (unsigned char c : s) {
            if (c == '"') r += "\\\"";
            else if (c == '\\') r += "\\\\";
            else r.push_back(static_cast<char>(c));
        }
        return r;
    };
    std::uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        std::string sym;
        push_cp(keep ? static_cast<std::uint32_t>(b) : (256U + extra++), sym);
        if (b > 0) json += ",";
        json += "\"" + escape(sym) + "\":" + std::to_string(b);
    }
    json += R"(},"merges":[]},"normalizer":null,"pre_tokenizer":{"type":"ByteLevel"}})";
    write_text(dir / "tokenizer.json", json);
    write_text(dir / "tokenizer_config.json",
               R"({"eos_token":"<|endoftext|>","bos_token":"<|endoftext|>","unk_token":"<|endoftext|>","add_bos_token":false})");
}

void write_model_dir(const fs::path& dir) {
    fs::create_directories(dir);
    write_text(dir / "config.json",
               R"({"model_type":"qwen2","vocab_size":300,"hidden_size":128,"intermediate_size":256,)"
               R"("num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,)"
               R"("max_position_embeddings":256,"tie_word_embeddings":false,)"
               R"("quantization_config":{"quant_method":"awq","bits":4,"group_size":128,"zero_point":true}})");
    write_tokenizer(dir);
    write_dense_awq_fixture(dir / "model.safetensors");
}

// ---- tiny blocking HTTP client ----

std::string http_raw(std::uint16_t port, const std::string& request) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return {};
    }
    std::size_t sent = 0;
    while (sent < request.size()) {
        const auto n = ::send(fd, request.data() + sent, request.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<std::size_t>(n);
    }
    std::string out;
    char buf[4096];
    for (;;) {
        const auto n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        out.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return out;
}

std::string http_get(std::uint16_t port, const std::string& path) {
    return http_raw(port, "GET " + path +
                             " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
}

std::string http_post(std::uint16_t port, const std::string& path, const std::string& body) {
    return http_raw(port, "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" +
                             "Content-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                             std::to_string(body.size()) + "\r\n\r\n" + body);
}

std::string status_of(const std::string& response) {
    const auto eol = response.find("\r\n");
    return eol == std::string::npos ? std::string() : response.substr(0, eol);
}

std::string body_of(const std::string& response) {
    const auto pos = response.find("\r\n\r\n");
    return pos == std::string::npos ? std::string() : response.substr(pos + 4);
}

std::string chat_body(const char* priority = nullptr) {
    std::string body =
        R"({"model":"m","messages":[{"role":"user","content":"hello world"}],"max_tokens":8,"stream":false)";
    if (priority) {
        body += ",\"priority\":\"";
        body += priority;
        body += "\"";
    }
    body += "}";
    return body;
}

}  // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / "weft_serve_control_test";
    fs::remove_all(tmp);
    write_model_dir(tmp / "m1");

    auto server = udf::pal::create_http_server();
    assert(server != nullptr);
    assert(server->bind_and_listen("127.0.0.1", 0).ok());
    const std::uint16_t port = server->bound_port();

    weft::ServeCliOptions opts;
    opts.models_dir = tmp.string();
    opts.max_concurrency = 2;
    opts.max_seq_len = 128;
    opts.prefill_chunk = 32;
    opts.backend = "cpu";
    opts.max_concurrency = 2;

    weft::ModelSupervisor supervisor(opts, server.get());
    weft::WeftServeHandler handler(supervisor, server.get());
    std::atomic<bool> running{true};
    std::thread loop([&]() { (void)server->run_loop(&handler); });

    // 1. Empty start: control call answers 503, model list is empty.
    {
        const auto r = http_post(port, "/v1/chat/completions", chat_body());
        expect(has(status_of(r), "503"), "empty start answers 503");
        expect(!has(body_of(r), "\"choices\""), "empty start has no completion");
        const auto list = http_get(port, "/v1/models/local");
        expect(has(status_of(list), "200") && has(body_of(list), "\"data\":["),
               "local model list works before load");
    }

    // 2. Path traversal is rejected before any filesystem work.
    {
        const auto r =
            http_post(port, "/v1/models/load", R"({"model_dir":"../escaped_model"})");
        expect(has(status_of(r), "400"), "traversal rejected with 400");
        expect(!has(status_of(r), "500"), "traversal is not a server error");
    }

    // 3. Three load -> infer -> unload cycles over HTTP.
    for (int cycle = 1; cycle <= 3; ++cycle) {
        const auto load = http_post(port, "/v1/models/load", R"({"model_dir":"m1"})");
        expect(has(status_of(load), "200"), "load answers 200");
        expect(has(body_of(load), "\"status\":\"ready\""), "load reports ready");

        const auto infer = http_post(port, "/v1/chat/completions", chat_body());
        expect(has(status_of(infer), "200"), "chat completion answers 200");
        expect(has(body_of(infer), "\"choices\""), "chat completion has choices");
        expect(has(infer, "X-Weft-Fidelity: exact"), "inference states fidelity");
        expect(has(infer, "X-Weft-Priority: agent"), "inference states priority");

        const auto telemetry = http_get(port, "/v1/system/telemetry");
        expect(has(body_of(telemetry), "\"loaded\":true"), "telemetry reports loaded");

        const auto unload = http_post(port, "/v1/models/unload", "{}");
        expect(has(status_of(unload), "200"), "unload answers 200");
        expect(has(body_of(unload), "\"status\":\"empty\""), "unload reports empty");

        const auto after = http_post(port, "/v1/chat/completions", chat_body());
        expect(has(status_of(after), "503"), "inference after unload answers 503");
    }

    // 4. One round trip per protocol on a freshly loaded model.
    {
        const auto load = http_post(port, "/v1/models/load", R"({"model_dir":"m1"})");
        expect(has(status_of(load), "200"), "load for protocol round trips");

        const auto anthropic = http_post(
            port, "/v1/messages",
            R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"stream":false})");
        expect(has(status_of(anthropic), "200"), "anthropic messages answers 200");
        expect(has(body_of(anthropic), "\"type\":\"message\""), "anthropic body type");
        expect(has(body_of(anthropic), "\"stop_reason\""), "anthropic stop reason");

        const auto responses = http_post(
            port, "/v1/responses",
            R"({"model":"m","input":"hi","max_output_tokens":8,"stream":false})");
        expect(has(status_of(responses), "200"), "responses answers 200");
        expect(has(body_of(responses), "\"object\":\"response\""), "responses object");
        expect(has(body_of(responses), "\"output_text\""), "responses output text");

        const auto background =
            http_post(port, "/v1/chat/completions", chat_body("background"));
        expect(has(background, "X-Weft-Priority: background"), "priority echoed");

        const auto cluster = http_get(port, "/v1/system/cluster");
        expect(has(body_of(cluster), "\"mode\":\"single\""), "cluster reports single node");

        const auto unload = http_post(port, "/v1/models/unload", "{}");
        expect(has(status_of(unload), "200"), "final unload");
    }

    // 5. Tool-call splitter output maps onto the OpenAI tool_calls shape.
    {
        weft::ToolCall call;
        expect(weft::extract_tool_call(R"({"name":"get_weather","arguments":{"city":"SF"}})", call),
               "tool call JSON is extractable");
        expect(call.name == "get_weather", "tool call name");
        expect(has(call.arguments_json, "SF"), "tool call arguments preserved");
        weft::StreamIds ids;
        ids.request_id = 7;
        ids.created_ts = 11;
        ids.model = "m";
        const auto chunk = weft::openai_tool_call_chunk(ids, call);
        expect(has(chunk, "\"tool_calls\""), "tool chunk carries tool_calls");
        expect(has(chunk, "get_weather"), "tool chunk carries the name");
    }

    // 6. Priority classes order admission deterministically and age one class.
    {
        using udf::core::RequestPriority;
        using udf::core::admission_rank;
        using udf::core::kPriorityAgeingTicks;
        expect(admission_rank(RequestPriority::Interactive, 0) <
                   admission_rank(RequestPriority::Agent, 0),
               "interactive outranks agent");
        expect(admission_rank(RequestPriority::Agent, 0) <
                   admission_rank(RequestPriority::Background, 0),
               "agent outranks background");
        expect(admission_rank(RequestPriority::Background, kPriorityAgeingTicks) ==
                   admission_rank(RequestPriority::Agent, 0),
               "aged background is promoted to agent");
    }

    server->stop();
    running.store(false);
    loop.join();
    fs::remove_all(tmp);

    if (g_failures == 0) {
        std::cout << "[PASS] test_serve_control_and_protocols\n";
        return 0;
    }
    std::fprintf(stderr, "%d serve control/protocol checks failed\n", g_failures);
    return 1;
}
