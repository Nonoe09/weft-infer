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
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "serve/api_anthropic.hpp"
#include "serve/api_openai.hpp"
#include "serve/api_responses.hpp"
#include "serve/protocol_openai.hpp"
#include "serve/text_tool_salvage.hpp"
#include "serve/http_handler.hpp"
#include "serve/model_downloader.hpp"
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

template <typename Pred>
bool wait_until(int timeout_ms, Pred pred) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        if (pred()) return true;
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

bool wait_terminal(const weft::ModelDownloader& dl, const std::string& id,
                   weft::DownloadTaskSnapshot* out, int timeout_ms = 15000) {
    (void)wait_until(timeout_ms, [&]() {
        (void)dl.find(id, out);
        return out->status == "completed" || out->status == "failed" ||
               out->status == "cancelled";
    });
    (void)dl.find(id, out);
    return out->status == "completed" || out->status == "failed" ||
           out->status == "cancelled";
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

void write_gguf_meta(const fs::path& path,
                     const std::vector<std::pair<std::string, std::string>>& kvs) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    auto u32 = [&](std::uint32_t v) {
        const char b[4] = {static_cast<char>(v & 0xFFU), static_cast<char>((v >> 8) & 0xFFU),
                           static_cast<char>((v >> 16) & 0xFFU),
                           static_cast<char>((v >> 24) & 0xFFU)};
        out.write(b, 4);
    };
    auto u64 = [&](std::uint64_t v) {
        for (int i = 0; i < 8; ++i) out.put(static_cast<char>((v >> (8 * i)) & 0xFFU));
    };
    auto str = [&](const std::string& s) {
        u64(s.size());
        out.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    out.write("GGUF", 4);
    u32(3);
    u64(0);
    u64(kvs.size());
    for (const auto& [k, v] : kvs) {
        str(k);
        u32(8);
        str(v);
    }
    // Pad past the default 32-byte GGUF alignment so the reader accepts the zero-tensor header.
    char pad[64] = {};
    out.write(pad, sizeof(pad));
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

bool wait_ready(std::uint16_t port, int timeout_ms = 15000) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        const auto body = body_of(http_get(port, "/v1/system/telemetry"));
        if (body.find("\"phase\":\"ready\"") != std::string::npos) return true;
        if (body.find("\"phase\":\"failed\"") != std::string::npos) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return false;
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

/// Minimal loopback HTTP server for exercising the real curl-backed downloader.
struct LoopbackDownloadServer {
    int listen_fd = -1;
    std::uint16_t port = 0;
    std::atomic<bool> stop{false};
    std::atomic<int> drop_gets{0};
    std::atomic<int> flaky_gets{0};
    std::atomic<std::size_t> last_range_start{0};
    std::mutex workers_mu;
    std::vector<std::thread> workers;
    std::thread thread;

    LoopbackDownloadServer() {
        listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) return;
        int one = 1;
        (void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(listen_fd, 16) != 0) {
            return;
        }
        socklen_t len = sizeof(addr);
        (void)::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &len);
        port = ntohs(addr.sin_port);
        thread = std::thread([this]() { serve(); });
    }

    ~LoopbackDownloadServer() {
        stop.store(true);
        if (listen_fd >= 0 && port != 0) {
            const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(port);
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            if (fd >= 0) {
                (void)::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
                ::close(fd);
            }
        }
        if (thread.joinable()) thread.join();
        std::vector<std::thread> pending;
        {
            std::lock_guard<std::mutex> lk(workers_mu);
            pending.swap(workers);
        }
        for (auto& worker : pending) {
            if (worker.joinable()) worker.join();
        }
        if (listen_fd >= 0) ::close(listen_fd);
    }

    void serve() {
        while (!stop.load()) {
            const int fd = ::accept(listen_fd, nullptr, nullptr);
            if (fd < 0) {
                if (stop.load()) break;
                continue;
            }
            if (stop.load()) {
                ::close(fd);
                break;
            }
            std::thread worker([this, fd]() { handle_client(fd); });
            std::lock_guard<std::mutex> lk(workers_mu);
            workers.emplace_back(std::move(worker));
        }
    }

    void handle_client(int fd) {
        std::string req;
        char buf[2048];
        while (req.find("\r\n\r\n") == std::string::npos) {
            const auto n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<std::size_t>(n));
            if (req.size() > 8192) break;
        }
        const bool is_head = req.rfind("HEAD ", 0) == 0;
        const bool slow = req.find("slow.gguf") != std::string::npos;
        const bool missing = req.find("missing.gguf") != std::string::npos;
        const bool drop = req.find("drop.gguf") != std::string::npos;
        const bool flaky = req.find("flaky.gguf") != std::string::npos;
        const bool stall = req.find("stall") != std::string::npos;
        if (missing) {
            const std::string hdr =
                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            (void)::send(fd, hdr.data(), hdr.size(), 0);
            ::close(fd);
            return;
        }
        if (flaky && !is_head && flaky_gets.fetch_add(1) == 0) {
            const std::string hdr =
                "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            (void)::send(fd, hdr.data(), hdr.size(), 0);
            ::close(fd);
            return;
        }
        const std::size_t body_size = slow ? 1048576U : 262144U;
        std::size_t range_start = 0;
        const std::string range_marker = "Range: bytes=";
        const auto range_pos = req.find(range_marker);
        if (range_pos != std::string::npos) {
            const std::string tail = req.substr(range_pos + range_marker.size());
            range_start =
                static_cast<std::size_t>(std::strtoull(tail.c_str(), nullptr, 10));
            if (range_start > body_size) range_start = body_size;
            if (!is_head) last_range_start.store(range_start);
        }
        bool truncate_first = false;
        if (drop && !is_head) {
            const int hit = drop_gets.fetch_add(1);
            truncate_first = range_start == 0 && hit == 0;
        }
        const bool stall_this = stall && !is_head && range_start == 0;
        std::string hdr;
        if (range_start > 0) {
            hdr = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes " +
                  std::to_string(range_start) + "-" + std::to_string(body_size - 1) + "/" +
                  std::to_string(body_size) + "\r\nContent-Length: " +
                  std::to_string(body_size - range_start) +
                  "\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n";
        } else {
            hdr = "HTTP/1.1 200 OK\r\nContent-Length: " + std::to_string(body_size) +
                  (drop || stall ? "\r\nAccept-Ranges: bytes" : "") +
                  "\r\nConnection: close\r\n\r\n";
        }
        (void)::send(fd, hdr.data(), hdr.size(), 0);
        if (!is_head) {
            const std::string chunk(16384, 'x');
            const std::size_t limit =
                truncate_first ? 65536U : (stall_this ? 1024U : body_size);
            std::size_t pos = (truncate_first || stall_this) ? 0 : range_start;
            while (pos < limit && !stop.load()) {
                const std::size_t take = std::min(chunk.size(), limit - pos);
                const auto n = ::send(fd, chunk.data(), take, 0);
                if (n <= 0) break;
                pos += static_cast<std::size_t>(n);
                if (slow) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
            }
            if (stall_this) {
                // Hold the connection until shutdown so curl reliably hits its low-speed
                // timeout instead of racing a fixed server-side hold duration.
                while (!stop.load()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            }
        }
        ::close(fd);
    }
};

void test_remote_downloader_lifecycle(const fs::path& base) {
    std::signal(SIGPIPE, SIG_IGN);
    LoopbackDownloadServer server;
    expect(server.port != 0, "dl: loopback server bound");
    const fs::path root = base / "dl_lifecycle";
    fs::remove_all(root);
    fs::create_directories(root);
    weft::DownloaderTestOptions dl_opts;
    dl_opts.base_url = "http://127.0.0.1:" + std::to_string(server.port);
    dl_opts.backoff_ms = {50, 50, 50, 50, 50, 50, 50};
    weft::ModelDownloader dl(root.string(), dl_opts);

    expect(!weft::ModelDownloader::valid_repo_id("../repo"), "dl: traversal repo rejected");
    expect(!weft::ModelDownloader::valid_repo_id("https://evil.example/x"),
           "dl: arbitrary URL repo rejected");
    expect(!weft::ModelDownloader::valid_repo_id("127.0.0.1/models"),
           "dl: internal IPv4 repo owner rejected");
    expect(!weft::ModelDownloader::valid_repo_id("localhost/models"),
           "dl: localhost repo owner rejected");
    expect(!weft::ModelDownloader::valid_filename("../../etc/passwd"),
           "dl: traversal filename rejected");
    expect(!weft::ModelDownloader::valid_filename("evil.sh"), "dl: unsafe suffix rejected");
    expect(weft::ModelDownloader::valid_filename("Model-Q4_K_M.gguf"),
           "dl: gguf filename accepted");
    expect(!weft::ModelDownloader::valid_mirror("evil"), "dl: mirror whitelist rejects unknown");
    expect(weft::ModelDownloader::valid_mirror("hf-mirror") &&
               weft::ModelDownloader::valid_mirror("modelscope"),
           "dl: known mirrors accepted");
    expect(!weft::ModelDownloader::disk_space_sufficient(1000, 5000),
           "dl: disk-space precheck rejects insufficient space");
    expect(weft::ModelDownloader::disk_space_sufficient(10ULL * 1024ULL * 1024ULL * 1024ULL,
                                                        1000),
           "dl: disk-space precheck accepts ample space");

    weft::DownloadStartRequest req;
    req.repo_id = "org/repo";
    req.filename = "fast.gguf";
    req.mirror = "hf-mirror";
    req.model_id = "fast";
    const auto started = dl.start(req);
    expect(started.ok && started.code == 202 && !started.task.id.empty(),
           "dl: valid task accepted with task id");
    weft::DownloadTaskSnapshot snap;
    (void)wait_terminal(dl, started.task.id, &snap);
    expect(snap.status == "completed", "dl: task completes and hides temp files");
    expect(fs::is_regular_file(root / "fast.gguf") &&
               fs::file_size(root / "fast.gguf") == 262144U,
           "dl: atomically renamed final file has full size");
    expect(!fs::exists(root / "fast.gguf.part"), "dl: .part renamed away on completion");

    const auto dup = dl.start(req);
    expect(!dup.ok && dup.code == 409, "dl: existing file rejected with 409");

    req.filename = "slow.gguf";
    req.model_id = "slow";
    const auto slow = dl.start(req);
    expect(slow.ok && slow.code == 202, "dl: slow task accepted");
    bool saw_part = false;
    (void)wait_until(15000, [&]() {
        (void)dl.find(slow.task.id, &snap);
        if (fs::exists(root / "slow.gguf.part")) {
            saw_part = true;
            return true;
        }
        return snap.status == "failed" || snap.status == "completed";
    });
    expect(saw_part, "dl: in-flight download writes a .part file");
    weft::DownloadTaskSnapshot cancelled;
    expect(dl.cancel(slow.task.id, &cancelled), "dl: cancel finds active task");
    expect(cancelled.status == "cancelled", "dl: cancel reports cancelled state");
    (void)wait_until(10000, [&]() {
        return !fs::exists(root / "slow.gguf.part") && !fs::exists(root / "slow.gguf") &&
               !fs::exists(root / "slow.gguf.hdr") && !fs::exists(root / "slow.gguf.log");
    });
    expect(!fs::exists(root / "slow.gguf.part") && !fs::exists(root / "slow.gguf") &&
               !fs::exists(root / "slow.gguf.hdr") && !fs::exists(root / "slow.gguf.log"),
           "dl: cancel removes .part and temp files");
    const std::string list_json =
        weft::ModelDownloader::list_json(dl.list(), root.string(), dl.disk_free_bytes());
    expect(has(list_json, "\"models_dir\":") && has(list_json, "\"disk_free_bytes\":") &&
               has(list_json, "\"downloaded_bytes\":") && has(list_json, "\"speed_bps\":"),
           "dl: list payload exposes dir, free disk and progress fields");

    req.filename = "missing.gguf";
    req.model_id = "missing";
    const auto missing = dl.start(req);
    expect(missing.ok && missing.code == 202, "dl: missing task accepted");
    weft::DownloadTaskSnapshot missing_snap;
    (void)wait_terminal(dl, missing.task.id, &missing_snap);
    expect(missing_snap.status == "failed", "dl: 404 file task fails");
    expect(missing_snap.error_code == "mirror_not_found",
           "dl: 404 maps to mirror_not_found error_code");
    const std::string missing_json = weft::ModelDownloader::task_json(missing_snap);
    expect(has(missing_json, "\"error_code\":\"mirror_not_found\""),
           "dl: task JSON carries error_code");
    expect(!fs::exists(root / "missing.gguf.part") && !fs::exists(root / "missing.gguf") &&
               !fs::exists(root / "missing.gguf.log") && !fs::exists(root / "missing.gguf.hdr"),
           "dl: failed task cleans temp files");

    req.filename = "drop.gguf";
    req.model_id = "drop";
    const auto drop = dl.start(req);
    expect(drop.ok && drop.code == 202, "dl: interrupted task accepted");
    weft::DownloadTaskSnapshot drop_snap;
    (void)wait_terminal(dl, drop.task.id, &drop_snap);
    expect(drop_snap.status == "completed", "dl: interrupted transfer resumes and completes");
    expect(server.drop_gets.load() >= 2, "dl: interrupted transfer retried with Range");
    expect(fs::is_regular_file(root / "drop.gguf") &&
               fs::file_size(root / "drop.gguf") == 262144U,
           "dl: resumed file has full size");
    expect(!fs::exists(root / "drop.gguf.part") && !fs::exists(root / "drop.gguf.log") &&
               !fs::exists(root / "drop.gguf.hdr"),
           "dl: resumed task hides temp files");

    req.filename = "flaky.gguf";
    req.model_id = "flaky";
    const auto flaky = dl.start(req);
    expect(flaky.ok && flaky.code == 202, "dl: flaky task accepted");
    weft::DownloadTaskSnapshot flaky_snap;
    (void)wait_terminal(dl, flaky.task.id, &flaky_snap);
    expect(flaky_snap.status == "completed", "dl: transient 502 is retried and completes");
    expect(server.flaky_gets.load() >= 2, "dl: transient 502 triggered another attempt");
    expect(fs::is_regular_file(root / "flaky.gguf") &&
               fs::file_size(root / "flaky.gguf") == 262144U,
           "dl: retried task has full size");
    dl.shutdown();

    // Persistent resume: a timeout failure keeps `.part` + `.part.meta`; resubmitting the
    // same target must send Range from the retained byte offset and finish atomically.
    weft::DownloaderTestOptions stall_opts;
    stall_opts.base_url = "http://127.0.0.1:" + std::to_string(server.port);
    stall_opts.speed_time_sec = 1;
    stall_opts.max_attempts = 1;
    stall_opts.backoff_ms = {0};
    weft::ModelDownloader dl_stall(root.string(), stall_opts);
    req.filename = "stall.gguf";
    req.model_id = "stall";
    const auto stalled = dl_stall.start(req);
    expect(stalled.ok && stalled.code == 202, "dl: timeout fixture accepted");
    weft::DownloadTaskSnapshot stalled_snap;
    (void)wait_terminal(dl_stall, stalled.task.id, &stalled_snap);
    expect(stalled_snap.status == "failed", "dl: stalled transfer fails after timeout");
    expect(stalled_snap.error_code == "transfer_timeout",
           "dl: mid-transfer timeout maps to transfer_timeout");
    expect(stalled_snap.error.find("source: hf-mirror") != std::string::npos,
           "dl: timeout error names the mirror source");
    expect(stalled_snap.downloaded_bytes == 1024U,
           "dl: failed task snapshot keeps retained byte count");
    expect(fs::is_regular_file(root / "stall.gguf.part") &&
               fs::file_size(root / "stall.gguf.part") == 1024U,
           "dl: timeout failure keeps the .part file");
    expect(fs::is_regular_file(root / "stall.gguf.part.meta"),
           "dl: timeout failure writes .part.meta");
    expect(!fs::exists(root / "stall.gguf.hdr") && !fs::exists(root / "stall.gguf.log"),
           "dl: timeout failure still cleans .hdr/.log");
    {
        std::ifstream meta_in(root / "stall.gguf.part.meta", std::ios::binary);
        std::string meta_text((std::istreambuf_iterator<char>(meta_in)),
                              std::istreambuf_iterator<char>());
        expect(has(meta_text, "\"total_bytes\":262144") &&
                   has(meta_text, "\"mirror\":\"hf-mirror\""),
               "dl: .part.meta records total bytes and mirror");
    }
    server.last_range_start.store(0);
    const auto resumed = dl_stall.start(req);
    expect(resumed.ok && resumed.code == 202, "dl: resume task accepted");
    expect(resumed.task.downloaded_bytes == 1024U && resumed.task.total_bytes == 262144U,
           "dl: resumed task immediately exposes existing part bytes and total");
    weft::DownloadTaskSnapshot resumed_snap;
    (void)wait_terminal(dl_stall, resumed.task.id, &resumed_snap);
    expect(resumed_snap.status == "completed", "dl: retained .part resumes to completion");
    expect(server.last_range_start.load() == 1024U,
           "dl: resumed download sent Range from the retained byte offset");
    expect(fs::is_regular_file(root / "stall.gguf") &&
               fs::file_size(root / "stall.gguf") == 262144U,
           "dl: resumed file is assembled at full length");
    expect(!fs::exists(root / "stall.gguf.part") &&
               !fs::exists(root / "stall.gguf.part.meta"),
           "dl: completion clears .part and .part.meta");

    req.filename = "stall_clear.gguf";
    req.model_id = "stall_clear";
    const auto stalled2 = dl_stall.start(req);
    expect(stalled2.ok && stalled2.code == 202, "dl: cleanup fixture accepted");
    weft::DownloadTaskSnapshot stalled2_snap;
    (void)wait_terminal(dl_stall, stalled2.task.id, &stalled2_snap);
    expect(stalled2_snap.status == "failed" &&
               fs::is_regular_file(root / "stall_clear.gguf.part"),
           "dl: second timeout keeps its .part for explicit cleanup");
    weft::DownloadTaskSnapshot cleared;
    expect(dl_stall.cancel(stalled2.task.id, &cleared),
           "dl: explicit cancel on failed task succeeds");
    expect(cleared.status == "cancelled" &&
               !fs::exists(root / "stall_clear.gguf.part") &&
               !fs::exists(root / "stall_clear.gguf.part.meta"),
           "dl: explicit DELETE removes retained .part and .part.meta");
    dl_stall.shutdown();

    // Server-restart scenario: orphan `.part` caches are discovered by list() from metadata.
    write_text(root / "orphan.gguf.part", std::string(1234, 'y'));
    write_text(root / "orphan.gguf.part.meta",
               "{\"filename\":\"orphan.gguf\",\"repo_id\":\"org/repo\","
               "\"model_id\":\"orphan\",\"mirror\":\"modelscope\",\"total_bytes\":9999}\n");
    weft::DownloaderTestOptions scan_opts;
    scan_opts.base_url = "http://127.0.0.1:" + std::to_string(server.port);
    weft::ModelDownloader dl_scan(root.string(), scan_opts);
    bool saw_orphan = false;
    for (const auto& snap_item : dl_scan.list()) {
        if (snap_item.id == "partial_orphan.gguf") {
            saw_orphan = snap_item.status == "partial" &&
                         snap_item.downloaded_bytes == 1234U &&
                         snap_item.total_bytes == 9999U &&
                         snap_item.mirror == "modelscope";
        }
    }
    expect(saw_orphan, "dl: list exposes orphan .part with bytes, total and mirror");
    weft::DownloadTaskSnapshot orphan_cleared;
    expect(dl_scan.cancel("partial_orphan.gguf", &orphan_cleared) &&
               orphan_cleared.status == "cancelled" &&
               !fs::exists(root / "orphan.gguf.part") &&
               !fs::exists(root / "orphan.gguf.part.meta"),
           "dl: cancel cleans an orphan partial entry");
    dl_scan.shutdown();
}

}  // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / "weft_serve_control_test";
    fs::remove_all(tmp);
    write_model_dir(tmp / "m1");
    // Non-base GGUF artifacts: metadata-tagged (neutral filenames) plus filename fallback.
    write_gguf_meta(tmp / "custom-weights.gguf",
                    {{"general.type", "adapter"}, {"adapter.type", "lora"}});
    write_gguf_meta(tmp / "vision-proj.gguf", {{"general.type", "mmproj"}});
    write_text(tmp / "legacy-LoRA.gguf", "not a real gguf");
    write_gguf_meta(tmp / "base-mini.gguf",
                    {{"general.type", "model"}, {"general.architecture", "qwen3"}});
    test_remote_downloader_lifecycle(tmp);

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
    auto wait_engine_idle = [&]() {
        return wait_until(15000, [&]() {
            return !supervisor.loading_progress().active && supervisor.runtimes().empty();
        });
    };
    std::atomic<bool> running{true};
    std::thread loop([&]() { (void)server->run_loop(&handler); });

    // 1. Empty start: control call answers 503, model list is empty.
    {
        const auto r = http_post(port, "/v1/chat/completions", chat_body());
        expect(has(status_of(r), "503"), "empty start answers 503");
        expect(!has(body_of(r), "\"choices\""), "empty start has no completion");
        const auto unresolved = http_post(port, "/v1/tokenize", R"({"text":"hi"})");
        expect(has(status_of(unresolved), "503"), "tokenize without a model answers 503");
        const auto list = http_get(port, "/v1/models/local");
        expect(has(status_of(list), "200") && has(body_of(list), "\"data\":["),
               "local model list works before load");
        const std::string local_body = body_of(list);
        expect(has(local_body, "base-mini.gguf"), "local list keeps base GGUF");
        expect(!has(local_body, "custom-weights.gguf") &&
                   !has(local_body, "vision-proj.gguf") &&
                   !has(local_body, "legacy-LoRA.gguf"),
               "local list hides adapter and mmproj GGUF artifacts");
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
        expect(has(status_of(load), "202"), "load answers 202 Accepted");
        expect(has(body_of(load), "\"status\":\"loading\""), "load reports loading");
        // The reactor must answer while the worker loads: this call would hang if the swap
        // ran inline.
        const auto during = http_get(port, "/v1/system/telemetry");
        expect(has(status_of(during), "200"), "telemetry answers during load");
        expect(has(body_of(during), "loading_stage"), "telemetry exposes loading_stage");
        expect(wait_ready(port), "load reaches ready");

        const auto infer = http_post(port, "/v1/chat/completions", chat_body());
        expect(has(status_of(infer), "200"), "chat completion answers 200");
        expect(has(body_of(infer), "\"choices\""), "chat completion has choices");
        expect(has(infer, "X-Weft-Fidelity: exact"), "inference states fidelity");
        expect(has(infer, "X-Weft-Priority: agent"), "inference states priority");

        const auto telemetry = http_get(port, "/v1/system/telemetry");
        expect(has(body_of(telemetry), "\"loaded\":true"), "telemetry reports loaded");
        if (cycle == 1) {
            const std::string image_body =
                R"({"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"what color?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}],"max_tokens":8})";
            const auto img_resp = http_post(port, "/v1/chat/completions", image_body);
            expect(has(status_of(img_resp), "400"), "text-only model rejects image_url with 400");
            expect(has(body_of(img_resp), "text-only") &&
                       has(body_of(img_resp), "vision"),
                   "400 explains the model has no vision capability");
            const auto health = http_get(port, "/health");
            expect(has(body_of(health), "\"vision\":false"), "health reports vision=false");
            const auto models = http_get(port, "/v1/models");
            expect(has(body_of(models), "\"vision\":false"), "models reports vision=false");
        }

        const auto unload = http_post(port, "/v1/models/unload", "{}");
        expect(has(status_of(unload), "202"), "unload answers 202");
        expect(wait_engine_idle(), "unload drains the runtime");

        const auto after = http_post(port, "/v1/chat/completions", chat_body());
        expect(has(status_of(after), "503"), "inference after unload answers 503");
        // An unloaded runtime must be destroyed, not parked: a leaked copy keeps every
        // device buffer (and, on a real GPU, the whole VRAM allocation) alive.
        expect(supervisor.runtimes().empty(),
               "unload releases the runtime instead of retaining a drained copy");
    }

    // 3b. Context window: an explicit max_seq_len is reported verbatim, and an
    // over-long prompt is refused with 400 context_length_exceeded (never truncated).
    {
        const auto load =
            http_post(port, "/v1/models/load", R"({"model_dir":"m1","max_seq_len":128})");
        expect(has(status_of(load), "202"), "load with max_seq_len override accepted");
        expect(wait_ready(port), "override load reaches ready");

        const auto models = http_get(port, "/v1/models");
        expect(has(body_of(models), "\"context_length\":128"),
               "models reports the effective context_length");
        expect(has(body_of(models), "\"max_model_len\":"),
               "models reports the native max_model_len");
        const auto telemetry = http_get(port, "/v1/system/telemetry");
        expect(has(body_of(telemetry), "\"context\":{"), "telemetry has a context block");
        expect(has(body_of(telemetry), "\"max_seq_len\":128"),
               "telemetry reports the effective max_seq_len");

        std::string long_prompt;
        long_prompt.reserve(1024);
        for (int i = 0; i < 400; ++i) long_prompt += "hello ";
        const std::string overflow =
            std::string(R"({"model":"m","messages":[{"role":"user","content":")") +
            long_prompt + R"("}],"max_tokens":8})";
        const auto too_long = http_post(port, "/v1/chat/completions", overflow);
        expect(has(status_of(too_long), "400"), "over-long prompt answers 400");
        expect(has(body_of(too_long), "context_length_exceeded"),
               "over-long prompt names context_length_exceeded");
        expect(has(body_of(too_long), "invalid_request_error"),
               "over-long prompt reports invalid_request_error");

        (void)http_post(port, "/v1/models/unload", "{}");
        expect(wait_engine_idle(), "context override unload completes");
    }

    // 3b2. Transparent load receipts: explicit over-native context reports the clamp and
    // adjustment; explicit allow_extended_context attaches YaRN; invalid options are 400.
    {
        const auto load = http_post(
            port, "/v1/models/load", R"({"model_dir":"m1","max_seq_len":4096})");
        expect(has(status_of(load), "202"), "over-native load accepted with receipt");
        const std::string receipt = body_of(load);
        expect(has(receipt, "\"requested_max_seq_len\":4096"), "receipt: requested context");
        expect(has(receipt, "\"effective_max_seq_len\":256"), "receipt: effective native 256");
        expect(has(receipt, "\"model_native_max_seq_len\":256"), "receipt: native context");
        expect(has(receipt, "\"clamped_by_native_rope\""), "receipt: native clamp reason");
        expect(has(receipt, "\"adjustments\":["), "receipt: adjustments array");
        expect(wait_ready(port), "receipt load reaches ready");
        const auto health = http_get(port, "/health");
        expect(has(body_of(health), "\"requested_max_seq_len\":4096"), "health: requested");
        expect(has(body_of(health), "\"effective_max_seq_len\":256"), "health: effective");
        expect(has(body_of(health), "\"model_native_max_seq_len\":256"), "health: native");
        expect(has(body_of(health), "\"max_concurrency\":2"), "health: concurrency");
        expect(has(body_of(health), "\"clamped_by_native_rope\""), "health: adjustment");
        const auto telemetry = http_get(port, "/v1/system/telemetry");
        expect(has(body_of(telemetry), "\"requested_max_seq_len\":4096"),
               "telemetry: requested context");
        expect(has(body_of(telemetry), "\"rope_extended\":false"), "telemetry: rope flag");
        expect(has(body_of(telemetry), "\"clamped_by_native_rope\""), "telemetry: adjustment");
        const auto local = http_get(port, "/v1/models/local");
        expect(has(body_of(local), "\"max_context\":256"), "local models: native max_context");
        (void)http_post(port, "/v1/models/unload", "{}");
        expect(wait_engine_idle(), "receipt unload completes");

        const auto ext = http_post(
            port, "/v1/models/load",
            R"({"model_dir":"m1","max_seq_len":512,"allow_extended_context":true,"rope_scaling":"yarn"})");
        expect(has(status_of(ext), "202"), "extended-context load accepted");
        expect(has(body_of(ext), "\"effective_max_seq_len\":512"), "receipt: YaRN effective 512");
        expect(has(body_of(ext), "\"rope_extended\":true"), "receipt: rope_extended true");
        expect(!has(body_of(ext), "clamped_by_native_rope"), "receipt: no native clamp with YaRN");
        expect(wait_ready(port), "extended-context model ready");
        const auto health2 = http_get(port, "/health");
        expect(has(body_of(health2), "\"rope_extended\":true"), "health: rope_extended true");
        expect(has(body_of(health2), "\"effective_max_seq_len\":512"), "health: effective 512");
        (void)http_post(port, "/v1/models/unload", "{}");
        expect(wait_engine_idle(), "extended-context unload completes");

        for (const char* bad : {
                 R"({"model_dir":"m1","max_concurrency":0})",
                 R"({"model_dir":"m1","ram_kv_budget_mb":-1})",
                 R"({"model_dir":"m1","kv_sparse_offload":"auto"})",
                 R"({"model_dir":"m1","kv_sparse_offload":"int8","kv_tiered":true})",
                 R"({"model_dir":"m1","max_seq_len":128,"rope_scaling":"bogus"})",
             }) {
            const auto res = http_post(port, "/v1/models/load", bad);
            expect(has(status_of(res), "400"), "invalid load option rejected with 400");
        }
    }

    // 3c. Exact /v1/tokenize counts, disconnect abort and calibrated advisor.
    {
        const auto load =
            http_post(port, "/v1/models/load", R"({"model_dir":"m1","max_seq_len":256})");
        expect(has(status_of(load), "202"), "load for tokenize answers 202");
        expect(wait_ready(port), "tokenize model ready");

        auto first_count = [](const std::string& body) -> std::uint64_t {
            const std::size_t pos = body.find("\"counts\":[");
            if (pos == std::string::npos) return 0;
            return std::strtoull(body.c_str() + pos + 10, nullptr, 10);
        };
        const auto single = http_post(port, "/v1/tokenize", R"({"text":"hello world"})");
        expect(has(status_of(single), "200"), "tokenize single text answers 200");
        expect(has(body_of(single), "\"counts\":[") && has(body_of(single), "\"model\":"),
               "tokenize response has counts and model");
        const auto single_count = first_count(body_of(single));
        expect(single_count > 0, "tokenize single text count positive");

        const auto batch = http_post(
            port, "/v1/tokenize",
            "{\"texts\":[\"hello world\",\"你好世界 hello\"]}");
        expect(has(status_of(batch), "200"), "tokenize batch answers 200");
        expect(first_count(body_of(batch)) == single_count,
               "tokenize batch keeps per-text exact counts");
        expect(has(body_of(batch), "\"total\":"), "tokenize batch reports total");

        const auto messages = http_post(
            port, "/v1/tokenize",
            R"({"messages":[{"role":"user","content":"hello world"}]})");
        expect(has(status_of(messages), "200"), "tokenize messages answers 200");
        expect(first_count(body_of(messages)) > 0, "tokenize messages counts prompt");
        const auto invalid = http_post(port, "/v1/tokenize", R"({"foo":1})");
        expect(has(status_of(invalid), "400"), "tokenize missing inputs answers 400");

        // Disconnect the SSE client mid-generation and verify the slot is reclaimed.
        {
            const std::string body =
                R"({"model":"m","messages":[{"role":"user","content":"write a long answer"}],"max_tokens":128,"stream":true})";
            const std::string req =
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                "Content-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\n\r\n" + body;
            const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(port);
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            expect(::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0,
                   "sse disconnect client connected");
            std::size_t sent = 0;
            while (sent < req.size()) {
                const ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
                if (n <= 0) break;
                sent += static_cast<std::size_t>(n);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            ::close(fd);
            const bool released = wait_until(15000, [&]() {
                bool slots_zero = true;
                if (auto rt = supervisor.current()) {
                    std::lock_guard<std::mutex> lk(rt->health().mu);
                    const auto& sched = rt->health().sched;
                    slots_zero = (sched.prefill_slots + sched.decode_slots) == 0U;
                }
                return handler.active_count() == 0 && slots_zero;
            });
            expect(released, "client disconnect reclaims the scheduler slot promptly");
            const auto next = http_post(port, "/v1/chat/completions", chat_body());
            expect(has(status_of(next), "200"), "new request works after a disconnect");
        }

        const auto advisor = http_get(port, "/v1/models/advisor");
        expect(has(status_of(advisor), "200"), "GET /v1/models/advisor answers 200");
        expect(has(body_of(advisor), "\"scenes\":["), "advisor returns five scene picks");
        expect(has(body_of(advisor), "\"calibration\":{"), "advisor exposes calibration block");

        (void)http_post(port, "/v1/models/unload", "{}");
        expect(wait_engine_idle(), "tokenize model unload completes");
    }

    // 4. One round trip per protocol on a freshly loaded model.
    {
        const auto load = http_post(port, "/v1/models/load", R"({"model_dir":"m1"})");
        expect(has(status_of(load), "202"), "load for protocol round trips answers 202");
        expect(wait_ready(port), "protocol round trip model ready");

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

        const auto responses_array = http_post(
            port, "/v1/responses",
            R"({"model":"m","instructions":"You are concise.","input":[)"
            R"({"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]},)"
            R"({"type":"function_call","call_id":"call_1","name":"read_file","arguments":"{\"path\":\"/etc/hosts\"}"},)"
            R"({"type":"function_call_output","call_id":"call_1","output":"127.0.0.1 localhost"},)"
            R"({"role":"assistant","content":[{"type":"output_text","text":"ok"}]},)"
            R"({"role":"user","content":[{"type":"input_text","text":"hi again"}]}],)"
            R"("max_output_tokens":8,"stream":false})");
        expect(has(status_of(responses_array), "200"),
               "responses array input with instructions answers 200");
        expect(has(body_of(responses_array), "\"object\":\"response\""),
               "responses array input object");
        expect(has(body_of(responses_array), "\"output_text\""),
               "responses array input output text");

        {
            weft::ParsedOpenAiRequest parsed;
            const std::string body =
                R"({"model":"m","instructions":"You are concise.","input":[)"
                R"({"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]},)"
                R"({"type":"function_call","call_id":"call_1","name":"read_file","arguments":"{\"path\":\"/etc/hosts\"}"},)"
                R"({"type":"function_call_output","call_id":"call_1","output":"127.0.0.1 localhost"},)"
                R"({"role":"assistant","content":[{"type":"output_text","text":"ok"}]}],)"
                R"("tools":[{"type":"function","name":"read_file","description":"Read a file",)"
                R"("parameters":{"type":"object","properties":{"path":{"type":"string"}}}}],)"
                R"("max_output_tokens":8,"stream":false})";
            expect(weft::parse_responses_request(body, udf::core::ChatTemplateKind::ChatML,
                                                 parsed, false),
                   "responses parser accepts flat tools and function history");
            expect(parsed.tools_requested && parsed.tools.size() == 1 &&
                       parsed.tools[0].name == "read_file" &&
                       !parsed.tools[0].input_schema.empty(),
                   "responses parser extracts flat tool definitions");
            expect(has(parsed.prompt_text, "127.0.0.1 localhost") &&
                       has(parsed.prompt_text, "read_file"),
                   "responses function_call/output history reaches prompt");
            expect(parsed.max_tokens == 8U && !parsed.stream,
                   "responses parser honors max_output_tokens/stream");
        }

        const auto responses_missing = http_post(
            port, "/v1/responses", R"({"model":"m","stream":false})");
        expect(has(status_of(responses_missing), "400"),
               "responses missing input answers 400");
        expect(has(body_of(responses_missing), "Missing or empty 'input'"),
               "responses missing input names input");

        const auto background =
            http_post(port, "/v1/chat/completions", chat_body("background"));
        expect(has(background, "X-Weft-Priority: background"), "priority echoed");

        const auto responses_stream = http_post(
            port, "/v1/responses",
            R"({"model":"m","input":"hi","max_output_tokens":4,"stream":true})");
        expect(has(status_of(responses_stream), "200"),
               "responses SSE answers 200");
        expect(has(body_of(responses_stream), "response.created"),
               "responses SSE created event");
        expect(has(body_of(responses_stream), "response.completed"),
               "responses SSE completed event");

        const auto cluster = http_get(port, "/v1/system/cluster");
        const auto cluster_body = body_of(cluster);
        expect(has(cluster_body, "\"mode\":\"single_node\""), "cluster reports single node");
        expect(has(cluster_body, "\"local_node\":{"), "cluster reports the local stage");
        expect(has(cluster_body, "\"peer_node\":null"), "single node has no peer");
        expect(has(cluster_body, "\"link\":{"), "cluster reports the link block");
        expect(has(cluster_body, "\"recovery\":{"), "cluster reports the recovery block");

        const auto unload = http_post(port, "/v1/models/unload", "{}");
        expect(has(status_of(unload), "202"), "final unload accepted");
        expect(wait_engine_idle(), "final unload drains the runtime");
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
        const auto chunk = weft::openai_tool_call_chunk(ids, call, 0);
        expect(has(chunk, "\"tool_calls\""), "tool chunk carries tool_calls");
        expect(has(chunk, "get_weather"), "tool chunk carries the name");

        // Parallel calls: a Mistral-style array and back-to-back objects must both
        // parse into distinct entries, and each rendered chunk needs its own index/id.
        std::vector<weft::ToolCall> parallel;
        expect(weft::extract_tool_calls(
                   R"([{"name":"a","arguments":{"x":1}},{"name":"b","arguments":{"y":2}}])",
                   parallel) == 2,
               "array of tool calls parses into two");
        expect(weft::extract_tool_calls(
                   R"({"name":"c","arguments":{}}{"name":"d","arguments":{}})", parallel) == 2,
               "back-to-back tool calls parse into two");
        expect(parallel.size() == 4 && parallel[0].name == "a" && parallel[1].name == "b" &&
                   parallel[2].name == "c" && parallel[3].name == "d",
               "parallel tool call order preserved");
        std::string first_chunk =
            weft::openai_tool_call_chunk(ids, parallel[0], 0);
        std::string second_chunk =
            weft::openai_tool_call_chunk(ids, parallel[1], 1);
        expect(has(first_chunk, "\"index\":0") && has(second_chunk, "\"index\":1"),
               "streamed tool calls carry incrementing index");
        expect(first_chunk.find("\"id\":\"call_7_0\"") != std::string::npos &&
                   second_chunk.find("\"id\":\"call_7_1\"") != std::string::npos,
               "streamed tool calls carry unique ids");
    }

    // 5b. tool_choice accepts none/auto/required/named and rejects everything else.
    {
        auto parse = [](const std::string& choice) {
            weft::ParsedOpenAiRequest req;
            const std::string body =
                std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],)")
                + R"("tools":[{"type":"function","function":{"name":"f","parameters":{}}}],)"
                + R"("tool_choice":)" + choice + "}";
            const bool ok = weft::parse_openai_request(body, true,
                                                       udf::core::ChatTemplateKind::ChatML, req);
            return std::pair<bool, weft::ParsedOpenAiRequest>{ok, req};
        };
        expect(parse(R"("none")").second.tool_choice_none, "tool_choice none disables tools");
        expect(parse(R"("auto")").second.tools_requested, "tool_choice auto keeps tools");
        expect(parse(R"("required")").second.tool_choice ==
                   weft::ParsedOpenAiRequest::ToolChoice::Required,
               "tool_choice required accepted");
        const auto named =
            parse(R"({"type":"function","function":{"name":"f"}})");
        expect(named.first && named.second.tool_choice ==
                                   weft::ParsedOpenAiRequest::ToolChoice::Named &&
                   named.second.tool_choice_name == "f",
               "tool_choice named function accepted");
        expect(!parse(R"("sometimes")").first, "invalid tool_choice rejected");
        expect(!parse(R"({"type":"function","function":{"name":"missing"}})").first,
               "tool_choice naming an undeclared function rejected");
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


    // 6. Oversized payload is refused before the body is buffered.
    {
        const std::string big =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 20000000\r\n"
            "Connection: close\r\n\r\n";
        const auto r = http_raw(port, big);
        expect(has(status_of(r), "413"), "oversized Content-Length answers 413");
        const auto still = http_get(port, "/health");
        expect(has(status_of(still), "200"), "server survives a refused payload");
    }

    // 7. Two-round tool calling renders a closed loop in the prompt (ChatML + Anthropic).
    {
        weft::ParsedOpenAiRequest parsed;
        const std::string body = R"({
          "messages":[
            {"role":"user","content":"weather in SF?"},
            {"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function",
              "function":{"name":"get_weather","arguments":"{\"city\":\"SF\"}"}}]},
            {"role":"tool","tool_call_id":"call_1","name":"get_weather","content":"18C sunny"}
          ],
          "tools":[{"type":"function","function":{"name":"get_weather",
            "description":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]
        })";
        const bool ok = weft::parse_openai_request(
            body, true, udf::core::ChatTemplateKind::ChatML, parsed);
        expect(ok, "tool history parses");
        expect(has(parsed.prompt_text, "<tool_call>"), "assistant tool_call is rendered");
        expect(has(parsed.prompt_text, "\"name\":\"get_weather\""), "call name is rendered");
        expect(has(parsed.prompt_text, "<tool_response>"), "tool result is rendered");
        expect(has(parsed.prompt_text, "18C sunny"), "tool result content survives");
        expect(has(parsed.prompt_text, "<tools>"), "tool definitions reach the prompt");

        weft::ParsedOpenAiRequest disabled;
        const std::string none_body = R"({"tool_choice":"none",
          "messages":[{"role":"user","content":"hi"}],
          "tools":[{"type":"function","function":{"name":"x","parameters":{}}}]})";
        expect(weft::parse_openai_request(none_body, true,
                                          udf::core::ChatTemplateKind::ChatML, disabled),
               "tool_choice none parses");
        expect(!disabled.tools_requested, "tool_choice none disables tool preamble");

        weft::ParsedOpenAiRequest anthro;
        const std::string anthro_body = R"({
          "max_tokens":64,
          "tools":[{"name":"get_weather","description":"weather",
                    "input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],
          "messages":[
            {"role":"user","content":[{"type":"text","text":"weather in SF?"}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1",
              "name":"get_weather","input":{"city":"SF"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1",
              "content":[{"type":"text","text":"18C sunny"}]}]}
          ]
        })";
        expect(weft::parse_anthropic_request(anthro_body, udf::core::ChatTemplateKind::ChatML,
                                             anthro),
               "anthropic tool history parses");
        expect(has(anthro.prompt_text, "<tool_call>"), "anthropic tool_use is rendered");
        expect(has(anthro.prompt_text, "<tool_response>"), "anthropic tool_result is rendered");

        weft::StreamIds ids;
        ids.request_id = 9;
        ids.created_ts = 12;
        ids.model = "m";
        ids.message_id = "msg_9";
        weft::ToolCall call;
        expect(weft::extract_tool_call(R"([{"name":"get_weather","arguments":{"city":"SF"}}])",
                                       call),
               "mistral array call extracts");
        expect(call.name == "get_weather", "mistral call name");
        const auto tool_tail = weft::anthropic_tool_stop(ids, call, weft::UsageTotals{10, 3, 0});
        expect(has(tool_tail, "\"type\":\"tool_use\""), "anthropic tool_use block");
        expect(has(tool_tail, "input_json_delta"), "anthropic input_json_delta");
        expect(has(tool_tail, "\"stop_reason\":\"tool_use\""), "anthropic stop_reason tool_use");
    }

    // 7b. Qwen2.5 tool protocol: the studio's seven tools must reach the model in the
    // official Hermes shape, otherwise a 7B checkpoint answers in prose instead of
    // emitting <tool_call>. The rendered prompt is printed so the contract stays inspectable.
    {
        const char* tool_names[] = {"project_context", "list_dir",  "read_file", "search_files",
                                    "todo_write",      "edit_file", "write_file"};
        std::string studio_tools;
        for (const char* name : tool_names) {
            if (!studio_tools.empty()) studio_tools += ",";
            studio_tools += "{\"type\":\"function\",\"function\":{\"name\":\"";
            studio_tools += name;
            studio_tools +=
                "\",\"description\":\"tool\",\"parameters\":{\"type\":\"object\","
                "\"properties\":{\"path\":{\"type\":\"string\"}}}}";
        }
        const std::string cn = "在当前目录创建 hello.txt 并写入三行内容";
        const std::string body =
            "{\"messages\":[{\"role\":\"system\",\"content\":\"SYS-RULES\"},"
            "{\"role\":\"user\",\"content\":\"" + cn + "\"}],\"tools\":[" + studio_tools + "]}";

        weft::ParsedOpenAiRequest parsed;
        expect(weft::parse_openai_request(body, true, udf::core::ChatTemplateKind::ChatML, parsed),
               "studio tool request parses");
        const std::string& p = parsed.prompt_text;
        if (std::getenv("WEFT_DUMP_PROMPT") != nullptr) {
            std::printf("[qwen-tool-prompt] %zu bytes\n%s\n---\n", p.size(), p.c_str());
        }
        expect(has(p, "# Tools\n\nYou may call one or more functions to assist with the user query."),
               "qwen prompt opens the official Tools section");
        expect(has(p, "</tools>\n\nFor each function call, return a json object"),
               "qwen prompt closes tools with the official instruction");
        expect(has(p, "{\"name\": <function-name>, \"arguments\": <args-json-object>}"),
               "qwen prompt shows the official call shape");
        expect(has(p, "{\"type\": \"function\", \"function\": {\"name\": \"write_file\""),
               "qwen tools keep the OpenAI function object shape");
        expect(has(p, "<|im_start|>system\nSYS-RULES"), "system text stays in the first turn");
        expect(has(p, "当前目录创建"), "the Chinese instruction is not mangled");
    }

    // 7c. Devolved calls: a checkpoint that prints the call as a fenced block or a bare
    // object still gets executed, and an ordinary code answer is never eaten.
    {
        auto run = [](const std::vector<std::string>& allowed, const std::string& text) {
            weft::TextToolSalvage salvage;
            salvage.reset(allowed);
            std::string content;
            std::string calls;
            salvage.push(text, content, calls);
            salvage.finish(content, calls);
            return std::make_tuple(content, calls, salvage.saw_call());
        };
        const std::vector<std::string> studio = {"project_context", "list_dir", "read_file",
                                                 "search_files",    "todo_write", "edit_file",
                                                 "write_file"};

        // The exact failure the desktop app reported: a ```python block holding the call.
        const std::string python_call =
            "我来创建文件。\n```python\n"
            "{\"name\":\"write_file\",\"arguments\":{\"path\":\"hello.txt\",\"content\":\"a\\nb\\nc\"}}\n"
            "```\n";
        auto [content, calls, saw] = run(studio, python_call);
        expect(saw, "salvage: fenced python call is detected");
        expect(has(calls, "\"write_file\""), "salvage: fenced python call keeps its name");
        expect(has(calls, "hello.txt"), "salvage: fenced python call keeps its arguments");
        expect(!has(content, "write_file"), "salvage: the raw call never reaches the prose");
        expect(!has(content, "```"), "salvage: the fence is stripped with the call");
        expect(has(content, "我来创建文件。"), "salvage: the surrounding prose survives");

        // A ```json block and a bare leading object take the same path.
        auto [json_content, json_calls, json_saw] =
            run(studio, "```json\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.txt\"}}\n```");
        expect(json_saw && has(json_calls, "read_file") && json_content.find("```") == std::string::npos,
               "salvage: fenced json call is promoted and stripped");
        auto [bare_content, bare_calls, bare_saw] =
            run(studio, "  {\"name\":\"list_dir\",\"arguments\":{\"path\":\".\"}}");
        expect(bare_saw && has(bare_calls, "list_dir") && bare_content.find("list_dir") == std::string::npos,
               "salvage: bare leading object is promoted");

        // Anti-collision: the same shapes with a name the request never declared, or with
        // no arguments object, must stay visible prose.
        auto [unknown_content, unknown_calls, unknown_saw] =
            run(studio, "```python\n{\"name\":\"delete_everything\",\"arguments\":{\"path\":\"/\"}}\n```");
        expect(!unknown_saw && unknown_calls.empty(),
               "salvage: an undeclared tool name is never promoted");
        expect(has(unknown_content, "delete_everything") && has(unknown_content, "```"),
               "salvage: the rejected block is replayed verbatim");

        auto [data_content, data_calls, data_saw] =
            run(studio, "```json\n{\"name\": \"hello.txt\", \"lines\": 3}\n```");
        expect(!data_saw && data_calls.empty(), "salvage: a JSON data block is not a call");
        expect(has(data_content, "hello.txt"), "salvage: a JSON data block stays visible");

        auto [code_content, code_calls, code_saw] =
            run(studio, "```python\nprint('hello')\n```");
        expect(!code_saw && code_calls.empty() && has(code_content, "print('hello')"),
               "salvage: an ordinary code block streams through untouched");

        // Streaming reality: the fence markers arrive split across token pieces.
        {
            weft::TextToolSalvage salvage;
            salvage.reset(studio);
            std::string content;
            std::string calls;
            for (const std::string_view piece : {"``", "`python\n{\"name\":\"write_", "file\",\"arguments\":{\"path\":\"x\"}}\n``", "`"}) {
                salvage.push(piece, content, calls);
            }
            salvage.finish(content, calls);
            expect(salvage.saw_call(), "salvage: a call split across pieces is still captured");
            expect(has(calls, "write_file"), "salvage: split pieces reassemble the name");
            expect(content.find("```") == std::string::npos, "salvage: split fence leaves no residue");
        }

        // A truncated block must stay visible rather than disappear.
        {
            weft::TextToolSalvage salvage;
            salvage.reset(studio);
            std::string content;
            std::string calls;
            salvage.push("```json\n{\"name\":\"write_file\"", content, calls);
            salvage.finish(content, calls);
            expect(has(content, "write_file"), "salvage: an unterminated block is flushed as prose");
        }
    }

    // 7b. Thinking protocol: enable_thinking parsing, template injection and reasoning split.
    {
        using udf::core::ChatTemplateKind;
        auto parse = [](const std::string& body, bool thinking_model) {
            weft::ParsedOpenAiRequest req;
            const bool ok = weft::parse_openai_request(body, true, ChatTemplateKind::ChatML,
                                                       req, thinking_model);
            return std::make_pair(ok, req);
        };
        const std::string base =
            R"({"messages":[{"role":"user","content":"hi"}])";
        auto off = parse(base + R"(,"enable_thinking":false})", true);
        expect(off.first && off.second.enable_thinking.has_value() &&
                   !off.second.enable_thinking.value(),
               "thinking: top-level enable_thinking=false parsed");
        expect(has(off.second.prompt_text, "<|im_start|>assistant\n<think>\n</think>\n"),
               "thinking: false injects empty think block after assistant prefix");
        auto on = parse(base + R"(,"enable_thinking":true})", true);
        expect(on.first && on.second.enable_thinking.value_or(false),
               "thinking: enable_thinking=true parsed");
        expect(!has(on.second.prompt_text, "<think>"),
               "thinking: true leaves the prompt unchanged");
        auto nested = parse(
            base + R"(,"chat_template_kwargs":{"enable_thinking":false}})", true);
        expect(nested.first && nested.second.enable_thinking.has_value() &&
                   !nested.second.enable_thinking.value(),
               "thinking: chat_template_kwargs.enable_thinking parsed");
        expect(has(nested.second.prompt_text, "<think>\n</think>\n"),
               "thinking: nested false injects empty think block");
        auto non_thinking = parse(base + R"(,"enable_thinking":false})", false);
        expect(non_thinking.first && !has(non_thinking.second.prompt_text, "<think>"),
               "thinking: non-thinking model ignores enable_thinking=false");
        auto both = parse(
            base + R"(,"chat_template_kwargs":{"enable_thinking":false},"enable_thinking":true})",
            true);
        expect(both.first && both.second.enable_thinking.value_or(false) &&
                   !has(both.second.prompt_text, "<think>"),
               "thinking: top-level flag wins over nested kwargs");
        const auto silent = parse(base + "}", true);
        expect(silent.first && silent.second.max_tokens == weft::kDefaultChatMaxTokens,
               "max_tokens: omitted defaults to kDefaultChatMaxTokens");
        const auto null_tokens = parse(base + R"(,"max_tokens":null})", true);
        expect(null_tokens.first && null_tokens.second.max_tokens == weft::kDefaultChatMaxTokens,
               "max_tokens: null falls back to default");
        const auto tiny_tokens = parse(base + R"(,"max_tokens":8})", true);
        expect(tiny_tokens.first && tiny_tokens.second.max_tokens == 8U,
               "max_tokens: explicit small cap is preserved");
        auto effort_off = parse(base + R"(,"reasoning_effort":"none"})", true);
        expect(effort_off.first && effort_off.second.enable_thinking.has_value() &&
                   !effort_off.second.enable_thinking.value() &&
                   has(effort_off.second.prompt_text, "<think>\n</think>\n"),
               "thinking: reasoning_effort=none disables thinking");
        auto effort_high = parse(base + R"(,"reasoning_effort":"high"})", true);
        expect(effort_high.first && effort_high.second.enable_thinking.value_or(false),
               "thinking: reasoning_effort=high enables thinking");
        auto thinking_off = parse(base + R"(,"thinking":{"type":"disabled"}})", true);
        expect(thinking_off.first && thinking_off.second.enable_thinking.has_value() &&
                   !thinking_off.second.enable_thinking.value(),
               "thinking: object type=disabled parsed");
        auto thinking_on = parse(base + R"(,"thinking":{"type":"enabled"}})", true);
        expect(thinking_on.first && thinking_on.second.enable_thinking.value_or(false),
               "thinking: object type=enabled parsed");
        weft::ParsedOpenAiRequest default_off;
        const bool default_off_ok = weft::parse_openai_request(
            base + "}", true, ChatTemplateKind::ChatML, default_off, true, false);
        expect(default_off_ok && default_off.enable_thinking.has_value() &&
                   !default_off.enable_thinking.value() &&
                   has(default_off.prompt_text, "<think>\n</think>\n"),
               "thinking: load-time default off injects empty think block");
        weft::ParsedOpenAiRequest default_off_non_thinking;
        expect(weft::parse_openai_request(base + "}", true, ChatTemplateKind::ChatML,
                                          default_off_non_thinking, false, false) &&
                   !has(default_off_non_thinking.prompt_text, "<think>"),
               "thinking: load-time default off ignored for non-thinking models");
        weft::ParsedOpenAiRequest anth_default;
        expect(weft::parse_anthropic_request(
                   R"({"messages":[{"role":"user","content":"hi"}]})",
                   ChatTemplateKind::ChatML, anth_default, true) &&
                   anth_default.max_tokens == weft::kDefaultChatMaxTokens,
               "anthropic: omitted max_tokens defaults to kDefaultChatMaxTokens");
        weft::ParsedOpenAiRequest anth_off;
        expect(weft::parse_anthropic_request(
                   R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"disabled"}})",
                   ChatTemplateKind::ChatML, anth_off, true) &&
                   anth_off.enable_thinking.has_value() && !anth_off.enable_thinking.value() &&
                   has(anth_off.prompt_text, "<think>\n</think>\n"),
               "anthropic: thinking type=disabled injects empty think block");
        weft::ParsedOpenAiRequest anth_effort;
        expect(weft::parse_anthropic_request(
                   R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none","max_tokens":12})",
                   ChatTemplateKind::ChatML, anth_effort, true) &&
                   anth_effort.max_tokens == 12U && anth_effort.enable_thinking.has_value() &&
                   !anth_effort.enable_thinking.value(),
               "anthropic: reasoning_effort=none disables thinking");
        weft::ParsedOpenAiRequest anth_default_off;
        expect(weft::parse_anthropic_request(
                   R"({"messages":[{"role":"user","content":"hi"}]})",
                   ChatTemplateKind::ChatML, anth_default_off, true, false) &&
                   has(anth_default_off.prompt_text, "<think>\n</think>\n"),
               "anthropic: load-time default off applies");
        weft::ParsedOpenAiRequest resp_default;
        expect(weft::parse_responses_request(
                   R"({"input":"hi"})", ChatTemplateKind::ChatML, resp_default, true) &&
                   resp_default.max_tokens == weft::kDefaultChatMaxTokens,
               "responses: omitted max_output_tokens defaults to kDefaultChatMaxTokens");
        weft::ParsedOpenAiRequest resp_off;
        expect(weft::parse_responses_request(
                   R"({"input":"hi","reasoning_effort":"none"})",
                   ChatTemplateKind::ChatML, resp_off, true) &&
                   resp_off.enable_thinking.has_value() && !resp_off.enable_thinking.value() &&
                   has(resp_off.prompt_text, "<think>\n</think>\n"),
               "responses: reasoning_effort=none disables thinking");
        weft::ParsedOpenAiRequest resp_on;
        expect(weft::parse_responses_request(
                   R"({"input":"hi","thinking":{"type":"enabled"}})",
                   ChatTemplateKind::ChatML, resp_on, true) &&
                   resp_on.enable_thinking.value_or(false) &&
                   !has(resp_on.prompt_text, "<think>"),
               "responses: thinking type=enabled keeps thinking on");

        weft::StreamIds ids;
        ids.request_id = 9;
        ids.created_ts = 12;
        ids.model = "m";
        const auto reasoning_chunk = weft::openai_reasoning_chunk(ids, "step 1");
        expect(has(reasoning_chunk, "\"reasoning_content\":\"step 1\""),
               "thinking: SSE chunk carries delta.reasoning_content");
        const std::vector<weft::ToolCall> calls = {
            weft::ToolCall{"", "calc", "{\"x\":4}"}};
        weft::UsageTotals usage{3, 8, 0};
        const auto body = weft::openai_completion_body_ex(
            ids, "answer", "tool_calls", usage, "reason body", &calls);
        expect(has(body, "\"content\":\"answer\""), "thinking: non-stream content body");
        expect(has(body, "\"reasoning_content\":\"reason body\""),
               "thinking: non-stream message.reasoning_content");
        expect(has(body, "\"tool_calls\"") && has(body, "calc"),
               "thinking: think + tool_call coexist in non-stream body");
        const auto models = weft::openai_models_json("m", 4096, 8192, true, true);
        expect(has(models, "\"thinking\":true") && has(models, "\"vision\":true"),
               "thinking: /v1/models advertises thinking capability");
    }

    // 8. API key enforcement on /v1/* only.
    {
        auto auth_server = udf::pal::create_http_server();
        expect(auth_server != nullptr, "auth server created");
        expect(auth_server->bind_and_listen("127.0.0.1", 0).ok(), "auth server binds");
        weft::ServeCliOptions auth_opts;
        auth_opts.models_dir = tmp.string();
        auth_opts.api_key = "s3cret";
        weft::ModelSupervisor auth_supervisor(auth_opts, auth_server.get());
        weft::WeftServeHandler auth_handler(auth_supervisor, auth_server.get(), "s3cret");
        std::thread auth_loop([&]() { (void)auth_server->run_loop(&auth_handler); });
        const std::uint16_t auth_port = auth_server->bound_port();

        const auto denied = http_post(auth_port, "/v1/models/local", "{}");
        expect(has(status_of(denied), "401"), "missing api key gets 401");
        const auto health = http_get(auth_port, "/health");
        expect(has(status_of(health), "200"), "health stays public");

        const std::string ok_req =
            "GET /v1/models/local HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer s3cret\r\n"
            "Connection: close\r\n\r\n";
        expect(has(status_of(http_raw(auth_port, ok_req)), "200"), "bearer key accepted");
        const std::string xkey =
            "GET /v1/models/local HTTP/1.1\r\nHost: x\r\nx-api-key: s3cret\r\n"
            "Connection: close\r\n\r\n";
        expect(has(status_of(http_raw(auth_port, xkey)), "200"), "x-api-key accepted");

        expect(has(status_of(http_post(auth_port, "/v1/models/download",
                                       R"({"repo_id":"org/repo","filename":"x.gguf"})")),
                       "401"),
               "download start requires api key");
        expect(has(status_of(http_get(auth_port, "/v1/models/downloads")), "401"),
               "download list requires api key");
        expect(has(status_of(http_raw(auth_port,
                                       "DELETE /v1/models/downloads/dl_1 HTTP/1.1\r\nHost: x\r\n"
                                       "Connection: close\r\n\r\n")),
                       "401"),
               "download cancel requires api key");

        auto auth_post = [&](const std::string& path, const std::string& body) {
            return http_raw(auth_port, "POST " + path +
                                           " HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer s3cret\r\n"
                                           "Content-Type: application/json\r\nConnection: close\r\n"
                                           "Content-Length: " +
                                           std::to_string(body.size()) + "\r\n\r\n" + body);
        };
        auto auth_get = [&](const std::string& path) {
            return http_raw(auth_port, "GET " + path +
                                           " HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer s3cret\r\n"
                                           "Connection: close\r\n\r\n");
        };
        auto auth_delete = [&](const std::string& path) {
            return http_raw(auth_port, "DELETE " + path +
                                           " HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer s3cret\r\n"
                                           "Connection: close\r\n\r\n");
        };
        const auto dlist = auth_get("/v1/models/downloads");
        expect(has(status_of(dlist), "200") && has(body_of(dlist), "\"models_dir\":") &&
                   has(body_of(dlist), "\"data\":["),
               "download list returns models_dir and tasks");
        write_text(tmp / "http-orphan.gguf.part", std::string(2048, 'z'));
        write_text(tmp / "http-orphan.gguf.part.meta",
                   "{\"filename\":\"http-orphan.gguf\",\"repo_id\":\"org/repo\","
                   "\"model_id\":\"http-orphan\",\"mirror\":\"hf-mirror\",\"total_bytes\":4096}\n");
        const auto partial_list = auth_get("/v1/models/downloads");
        expect(has(body_of(partial_list), "\"id\":\"partial_http-orphan.gguf\"") &&
                   has(body_of(partial_list), "\"downloaded_bytes\":2048") &&
                   has(body_of(partial_list), "\"total_bytes\":4096") &&
                   has(body_of(partial_list), "\"mirror\":\"hf-mirror\""),
               "download list exposes orphan .part bytes, total and mirror");
        const auto partial_del =
            auth_delete("/v1/models/downloads/partial_http-orphan.gguf");
        expect(has(status_of(partial_del), "200") &&
                   has(body_of(partial_del), "\"status\":\"cancelled\"") &&
                   !fs::exists(tmp / "http-orphan.gguf.part") &&
                   !fs::exists(tmp / "http-orphan.gguf.part.meta"),
               "DELETE cleans orphan .part cache through the HTTP API");
        expect(has(status_of(auth_post("/v1/models/download",
                                       R"({"repo_id":"../escape","filename":"x.gguf"})")),
                       "400"),
               "download rejects traversal repo_id");
        expect(has(status_of(auth_post("/v1/models/download",
                                       R"({"repo_id":"org/repo","filename":"../evil.gguf"})")),
                       "400"),
               "download rejects traversal filename");
        expect(has(status_of(auth_post("/v1/models/download",
                                       R"({"repo_id":"org/repo","filename":"evil.sh"})")),
                       "400"),
               "download rejects unsafe suffix");
        expect(has(status_of(auth_post("/v1/models/download",
                                       R"({"repo_id":"org/repo","filename":"x.gguf","mirror":"evil"})")),
                       "400"),
               "download rejects non-whitelisted mirror");
        expect(has(status_of(auth_post("/v1/models/download",
                                       R"({"repo_id":"https://evil.example/x","filename":"x.gguf"})")),
                       "400"),
               "download rejects arbitrary absolute URL");
        expect(has(status_of(auth_delete("/v1/models/downloads/does_not_exist")), "404"),
               "cancel of unknown task answers 404");

        auth_server->stop();
        auth_loop.join();
    }

    // 9. Cross-protocol tool schema canonicalization: key order cannot perturb prompt bytes.
    {
        const char* openai_a =
            R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"read_file","description":"r","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]})";
        const char* openai_b =
            R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"description":"r","name":"read_file","parameters":{"required":["path"],"properties":{"path":{"type":"string"}},"type":"object"}}}]})";
        weft::ParsedOpenAiRequest oa, ob;
        expect(weft::parse_openai_request(openai_a, true, udf::core::ChatTemplateKind::ChatML, oa) &&
                   weft::parse_openai_request(openai_b, true, udf::core::ChatTemplateKind::ChatML, ob) &&
                   oa.prompt_text == ob.prompt_text,
               "canonical: openai tool schema key order is deterministic");

        const char* responses_a =
            R"({"input":"hi","tools":[{"type":"function","name":"read_file","description":"r","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}]})";
        const char* responses_b =
            R"({"input":"hi","tools":[{"type":"function","name":"read_file","description":"r","parameters":{"required":["path"],"properties":{"path":{"type":"string"}},"type":"object"}}]})";
        weft::ParsedOpenAiRequest ra, rb;
        expect(weft::parse_responses_request(responses_a, udf::core::ChatTemplateKind::ChatML, ra, false) &&
                   weft::parse_responses_request(responses_b, udf::core::ChatTemplateKind::ChatML, rb, false) &&
                   ra.prompt_text == rb.prompt_text,
               "canonical: responses tool schema key order is deterministic");

        const char* anth_a =
            R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"read_file","description":"r","input_schema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}]})";
        const char* anth_b =
            R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"read_file","description":"r","input_schema":{"required":["path"],"properties":{"path":{"type":"string"}},"type":"object"}}]})";
        weft::ParsedOpenAiRequest aa, ab;
        expect(weft::parse_anthropic_request(anth_a, udf::core::ChatTemplateKind::ChatML, aa) &&
                   weft::parse_anthropic_request(anth_b, udf::core::ChatTemplateKind::ChatML, ab) &&
                   aa.prompt_text == ab.prompt_text,
               "canonical: anthropic tool schema key order is deterministic");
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
