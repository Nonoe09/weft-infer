// Integration checks for the elastic PP control plane (RFC-007, Sprint 2A).
//
// Boots the real loopback HTTP server in front of a real ModelSupervisor and a tiny
// synthetic checkpoint, then runs the head against a live tail over a real socket:
//   1. POST /v1/cluster/connect answers 202 while telemetry keeps answering 200.
//   2. GET /v1/system/cluster reports the negotiated split and layer ownership.
//   3. /v1/chat/completions and /v1/messages stream through the pipeline.
//   4. A tail that dies mid-stream is replaced by the local degraded path: the SSE
//      stream still completes and the generated text is byte-identical.
//   5. POST /v1/cluster/disconnect returns the server to single-node (503).

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "pp/pp_stage.hpp"
#include "serve/http_handler.hpp"
#include "serve/model_supervisor.hpp"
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
    timeval tv{};
    tv.tv_sec = 20;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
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

// ---- fake tail role -------------------------------------------------------------

struct TailOutcome {
    int steps = 0;
    bool handshake_ok = false;
    bool died_on_purpose = false;
};

void tail_thread(std::uint16_t port, std::string model_dir, std::string psk_text, int die_after,
                 int startup_delay_ms, TailOutcome* out) {
    if (startup_delay_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(startup_delay_ms));
    }
    weft::pp::PpOptions o;
    o.role = "tail";
    o.bind_host = "127.0.0.1";
    o.port = port;
    o.model_dir = std::move(model_dir);
    o.backend = "cpu";
    o.concurrency = 1;
    o.max_seq_len = 256;
    o.max_batch_tokens = 256;
    o.max_tokens = 4096;
    o.split_auto = true;
    o.policy = "capacity";
    o.recv_timeout_ms = 20000;
    udf::core::Psk psk;
    psk.assign(psk_text.begin(), psk_text.end());

    weft::pp::ModelInfo mi(nullptr);
    std::string err;
    if (!weft::pp::open_model(o, mi, err)) return;
    const std::string backend = weft::pp::planned_backend(o);
    const std::string profile_path = weft::resolve_or_auto_profile(o.profile_path, true);
    const auto self = weft::pp::build_local_profile(o, mi, backend, "tail-cpu", profile_path);

    auto listener = udf::pal::create_async_listener(o.bind_host, port, err);
    if (!listener.ok()) return;
    auto t = std::move(listener.value());
    if (!t->accept(udf::pal::Deadline::after_ms(30000)).ok()) return;

    weft::pp::SplitPlan plan;
    udf::core::PpNodeProfile head{};
    udf::core::PpLinkProfile link{};
    if (!weft::pp::handshake_tail(*t, psk, mi, self, plan, head, link, err)) return;
    out->handshake_ok = true;

    weft::pp::StageRuntime rt;
    if (!weft::pp::load_stage(o, mi, plan.split, udf::core::StageRole::Tail, rt, err)) return;
    {
        udf::core::WeftFrameHeader ready_base{};
        if (!weft::pp::send_message(*t, psk, udf::core::FrameType::Control, 1, 2, ready_base,
                                    nullptr, 0)) {
            return;
        }
    }

    const std::uint32_t hidden = rt.cfg.hidden_size;
    const std::uint32_t capacity = std::max(o.max_batch_tokens, 8U);
    std::vector<std::int32_t> positions(o.max_seq_len);
    std::vector<std::int32_t> slots(capacity, 0);
    udf::core::SamplingParams sampling;
    sampling.temperature = 0.0f;
    sampling.top_k = 40;
    sampling.top_p = 0.95f;
    sampling.seed = 42;

    udf::core::ReplayGuard guard;
    weft::pp::Received rx;
    std::vector<std::uint8_t> reply(16);
    std::vector<std::uint8_t> reply_frame(4 + udf::core::kFrameHeaderBytes + reply.size());
    std::uint32_t next_mb = 0;
    std::uint32_t seq = 2;
    std::uint32_t epoch = 1;

    while (weft::pp::recv_checked(*t, psk, rx, o.recv_timeout_ms, err)) {
        if (guard.observe(rx.header.session_epoch, rx.header.seq_generation) !=
            udf::core::FrameReject::Ok) {
            continue;
        }
        epoch = rx.header.session_epoch;
        if (rx.header.frame_type == udf::core::FrameType::Control) break;
        if (rx.header.microbatch_id != next_mb) return;
        const std::uint32_t rows = rx.header.rows;
        if (rows == 0U || rows > capacity || rx.header.cols != hidden) return;
        const std::uint32_t req = static_cast<std::uint32_t>(rx.header.request_id);
        if (req != 0U) return;
        const std::uint32_t base_pos = rx.header.token_begin;
        if (base_pos + rows > o.max_seq_len) return;
        for (std::uint32_t i = 0; i < rows; ++i) {
            positions[i] = static_cast<std::int32_t>(base_pos + i);
            slots[i] = 0;
        }
        std::int32_t last_idx = static_cast<std::int32_t>(rows - 1);
        const std::int32_t active_slot = 0;
        udf::core::StepBatchInput in{};
        in.positions = positions.data();
        in.token_seq_slots = slots.data();
        in.num_tokens = rows;
        in.last_token_indices = &last_idx;
        in.active_seq_slots = &active_slot;
        in.num_seqs = 1;
        in.stage_activation = const_cast<std::uint8_t*>(rx.payload);
        in.stage_activation_bytes = rx.header.payload_bytes;

        std::int32_t token = 0;
        udf::core::StepBatchOutput step_out{};
        step_out.sampled_token_ids = &token;
        step_out.num_seqs = 1;
        rt.engine.set_stage_activation_codec(
            rx.header.codec == udf::core::FrameCodec::Int8
                ? udf::core::MvpEngine::StageActivationCodec::Int8
                : udf::core::MvpEngine::StageActivationCodec::Fp16);
        if (!rt.engine.step(in, sampling, step_out).ok()) return;
        ++out->steps;

        std::memcpy(reply.data(), &token, sizeof(token));
        const float f = 0.01f;
        std::memcpy(reply.data() + sizeof(token), &f, sizeof(f));
        const std::uint64_t rng = rt.engine.sequence_rng_state(0);
        std::memcpy(reply.data() + sizeof(token) + sizeof(f), &rng, sizeof(rng));
        udf::core::WeftFrameHeader h{};
        h.frame_type = udf::core::FrameType::Data;
        h.codec = udf::core::FrameCodec::Raw;
        h.session_epoch = epoch;
        h.seq_generation = ++seq;
        h.request_id = 0;
        h.microbatch_id = rx.header.microbatch_id;
        h.rows = 1;
        h.cols = 1;
        h.payload_bytes = static_cast<std::uint32_t>(reply.size());
        if (udf::core::seal_frame_into(h, reply.data(), h.payload_bytes, psk, reply_frame.data(),
                                       reply_frame.size()) == 0U) {
            return;
        }
        if (!t->send_frame(reply_frame.data(), reply_frame.size(),
                           udf::pal::Deadline::after_ms(20000))
                 .ok()) {
            return;
        }
        ++next_mb;
        if (die_after >= 0 && static_cast<int>(out->steps) >= die_after) {
            out->died_on_purpose = true;
            t->close();
            return;
        }
    }
    t->close();
}

// ---- helpers -------------------------------------------------------------------

std::uint16_t free_port() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    socklen_t len = sizeof(addr);
    ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len);
    const std::uint16_t port = ntohs(addr.sin_port);
    ::close(fd);
    return port;
}

/// Concatenates every `"<key>":"..."` value after JSON-unescaping it.
std::string json_strings(const std::string& body, const char* key) {
    const std::string needle = std::string("\"") + key + "\":\"";
    std::string out;
    std::size_t p = 0;
    while ((p = body.find(needle, p)) != std::string::npos) {
        p += needle.size();
        while (p < body.size() && body[p] != '"') {
            if (body[p] == '\\' && p + 1 < body.size()) {
                const char c = body[p + 1];
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else if (c == 'r') out.push_back('\r');
                else if (c == 'u' && p + 5 < body.size()) {
                    const unsigned v = static_cast<unsigned>(
                        std::stoul(body.substr(p + 2, 4), nullptr, 16));
                    if (v < 0x80U) out.push_back(static_cast<char>(v));
                    p += 4;
                } else {
                    out.push_back(c);
                }
                p += 2;
                continue;
            }
            out.push_back(body[p]);
            ++p;
        }
        ++p;
    }
    return out;
}

bool wait_cluster(std::uint16_t port, const char* needle, int attempts = 400) {
    for (int i = 0; i < attempts; ++i) {
        const auto body = body_of(http_get(port, "/v1/system/cluster"));
        if (has(body, needle)) return true;
        if (has(body, "\"state\":\"failed\"")) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return false;
}

std::string chat_json(bool stream) {
    std::string body =
        R"({"model":"m","messages":[{"role":"user","content":"hello world"}],"max_tokens":8)";
    body += stream ? R"(,"stream":true})" : R"(,"stream":false})";
    return body;
}


}  // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / "weft_serve_cluster_test";
    fs::remove_all(tmp);
    write_model_dir(tmp / "m1");

    auto server = udf::pal::create_http_server();
    assert(server != nullptr);
    assert(server->bind_and_listen("127.0.0.1", 0).ok());
    const std::uint16_t port = server->bound_port();

    weft::ServeCliOptions opts;
    opts.models_dir = tmp.string();
    opts.backend = "cpu";
    opts.max_seq_len = 128;
    weft::ModelSupervisor supervisor(opts, server.get());
    weft::WeftServeHandler handler(supervisor, server.get());
    std::thread loop([&]() { (void)server->run_loop(&handler); });

    const std::string psk = "cluster-test-psk";
    const std::string connect_body =
        std::string(R"({"model_dir":"m1","peer_host":"127.0.0.1","peer_port":)") +
        std::to_string(0) + R"(,"psk":")" + psk + R"(","split":"auto","policy":"capacity",
        "wire_codec":"auto","backend":"cpu","vram_budget_mib":512,"max_seq_len":128,
        "max_batch_tokens":64})";
    (void)connect_body;

    auto connect_with = [&](std::uint16_t peer_port) {
        std::string body = R"({"model_dir":"m1","peer_host":"127.0.0.1","peer_port":)";
        body += std::to_string(peer_port);
        body += R"(,"psk":")" + psk;
        body += R"(","split":"auto","policy":"capacity","wire_codec":"auto","backend":"cpu")";
        body += R"(,"vram_budget_mib":512,"max_seq_len":256,"max_batch_tokens":256})";
        return body;
    };

    // ---- 1. async connect while telemetry keeps answering ----------------------
    std::string text_a;
    {
        const std::uint16_t peer = free_port();
        TailOutcome tail;
        std::thread tail_worker(tail_thread, peer, (tmp / "m1").string(), psk, -1, 500, &tail);

        const auto r = http_post(port, "/v1/cluster/connect", connect_with(peer));
        expect(has(status_of(r), "202"), "cluster connect answers 202 Accepted");
        expect(has(body_of(r), "\"status\":\"connecting\""), "connect reports connecting");
        const auto during = http_get(port, "/v1/system/telemetry");
        expect(has(status_of(during), "200"), "telemetry answers during cluster connect");
        expect(has(body_of(during), "\"phase\":\"loading\""), "telemetry reports loading");

        {
            const bool active = wait_cluster(port, "\"mode\":\"hetero_pp_active\"");
            if (!active) {
                std::fprintf(stderr, "[diag] telemetry: %s\n",
                             body_of(http_get(port, "/v1/system/telemetry")).c_str());
            }
            expect(active, "cluster reaches active");
        }
        const auto topo = body_of(http_get(port, "/v1/system/cluster"));
        expect(has(topo, "\"peer_node\":{"), "topology carries the peer node");
        expect(has(topo, "\"has_embed\":true"), "head owns the embedding");
        expect(has(topo, "\"has_lm_head\":false"), "head does not own the lm_head");
        expect(has(topo, "\"alive\":true"), "peer reports alive");
        expect(has(topo, "\"wire_codec\":\""), "topology carries the active codec");
        expect(has(topo, "\"session_epoch\":1"), "session starts on epoch 1");

        // Streaming chat through the pipeline.
        const auto chat = http_post(port, "/v1/chat/completions", chat_json(true));
        expect(has(status_of(chat), "200"), "cluster chat answers 200");
        expect(has(chat, "X-Weft-Cluster-Mode: pp"), "stream states cluster mode pp");
        expect(has(chat, "X-Weft-Session-Epoch: 1"), "stream states the session epoch");
        expect(has(chat, "data: [DONE]"), "cluster stream terminates");
        text_a = json_strings(chat, "content");
        expect(!text_a.empty(), "cluster chat produced text");

        const auto anth = http_post(
            port, "/v1/messages",
            R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hello world"}]})");
        expect(has(status_of(anth), "200"), "cluster messages answers 200");
        expect(has(body_of(anth), "\"type\":\"message\""), "cluster messages body type");
        expect(!json_strings(body_of(anth), "text").empty(), "cluster messages produced text");

        const auto resp = http_post(
            port, "/v1/responses",
            R"({"model":"m","input":"hello world","max_output_tokens":8,"stream":false})");
        expect(has(status_of(resp), "200"), "cluster responses answers 200");
        expect(has(body_of(resp), "\"object\":\"response\""), "cluster responses body");
        expect(!json_strings(body_of(resp), "text").empty(),
               "cluster responses produced text");

        const auto disc = http_post(port, "/v1/cluster/disconnect", "{}");
        expect(has(status_of(disc), "202"), "disconnect answers 202");
        expect(wait_cluster(port, "\"state\":\"empty\""), "cluster returns to single node");
        const auto after = http_post(port, "/v1/chat/completions", chat_json(false));
        expect(has(status_of(after), "503"), "inference after disconnect answers 503");
        tail_worker.join();
        expect(tail.steps > 0, "the tail really executed steps");
    }

    // ---- 2. tail dies mid-stream: degraded local keeps the stream identical ----
    {
        const std::uint16_t peer = free_port();
        TailOutcome tail;
        std::thread tail_worker(tail_thread, peer, (tmp / "m1").string(), psk, 3, 0, &tail);

        const auto r = http_post(port, "/v1/cluster/connect", connect_with(peer));
        expect(has(status_of(r), "202"), "second connect answers 202");
        expect(wait_cluster(port, "\"mode\":\"hetero_pp_active\""), "second connect reaches active");

        const auto chat = http_post(port, "/v1/chat/completions", chat_json(true));
        expect(has(status_of(chat), "200"), "degraded chat answers 200");
        expect(has(chat, "data: [DONE]"), "degraded stream terminates");
        const std::string text_b = json_strings(chat, "content");
        expect(!text_b.empty(), "degraded stream produced text");
        expect(text_a == text_b, "degraded output is byte-identical");
        expect(tail.died_on_purpose, "the tail died on purpose");

        const auto topo = body_of(http_get(port, "/v1/system/cluster"));
        expect(has(topo, "\"mode\":\"degraded_local\""), "topology reports degraded_local");
        expect(has(topo, "\"degraded\":true"), "recovery block reports degraded");
        expect(has(topo, "\"last_fault\":\"closed\""), "recovery names the closed fault");
        expect(has(topo, "\"session_epoch\":2"), "fault bumped the epoch once");
        expect(!has(topo, "\"recovery_ms\":0.000"), "recovery time was measured");
        expect(!has(topo, "\"replayed_tokens\":0"), "replay count was measured");

        const auto disc = http_post(port, "/v1/cluster/disconnect", "{}");
        expect(has(status_of(disc), "202"), "degraded disconnect answers 202");
        expect(wait_cluster(port, "\"state\":\"empty\""), "degraded returns to single node");
        tail_worker.join();
    }

    server->stop();
    loop.join();
    fs::remove_all(tmp);
    if (g_failures == 0) std::fprintf(stderr, "[PASS] test_serve_cluster_pp\n");
    return g_failures == 0 ? 0 : 1;
}
