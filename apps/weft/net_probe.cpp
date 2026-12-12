// Milestone 5A: authenticated link calibration (`weft profile --net-listen/--net-peer`)
// and lightweight pairing (`weft pair`). Both directions are measured over the same
// authenticated connection: the listener never initiates, so macOS inbound firewall
// rules cannot silently block the probe.
//
// Reporting splits wire time from software HMAC time, because the Xeon E5-2680 v4
// has no SHA-NI and HMAC-SHA256 can dominate large-frame RTTs.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "udf/core/cluster_protocol.hpp"
#include "udf/pal/async_transport.hpp"
#include "weft_commands.hpp"

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace weft {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t idx = static_cast<std::size_t>(std::min<double>(
        static_cast<double>(v.size() - 1), p * static_cast<double>(v.size() - 1)));
    return v[idx];
}

constexpr std::size_t kMaxFrame = 8U * 1024U * 1024U;

std::vector<std::uint8_t> make_payload(std::size_t bytes) {
    std::vector<std::uint8_t> p(bytes);
    for (std::size_t i = 0; i < bytes; ++i) p[i] = static_cast<std::uint8_t>((i * 131U) ^ 0x5AU);
    return p;
}

struct LinkStats {
    std::uint32_t bytes = 0;
    int iterations = 0;
    std::vector<double> rtt_ms;
    double seal_ms_total = 0.0;
    double open_ms_total = 0.0;
};

// Control-plane frame used as an ACK: tiny payload so it cannot mask the data path.
bool send_ack(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, std::uint32_t epoch,
              std::uint32_t seq, std::vector<std::uint8_t>& scratch) {
    udf::core::WeftFrameHeader h{};
    h.frame_type = udf::core::FrameType::Control;
    h.session_epoch = epoch;
    h.seq_generation = seq;
    scratch = udf::core::seal_frame(h, nullptr, 0, psk);
    auto r = t.send_frame(scratch.data(), scratch.size(), udf::pal::Deadline::after_ms(2000));
    (void)r;
    return r.ok();
}

bool recv_frame_checked(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk,
                        std::vector<std::uint8_t>& buf, udf::core::OpenedFrame& opened,
                        udf::pal::Deadline deadline) {
    auto r = t.recv_frame(buf, kMaxFrame, deadline);
    if (!r.ok()) {
        std::fprintf(stderr, "netprobe: recv failed: %s\n", udf::pal::io_status_name(r.status));
        return false;
    }
    udf::core::FrameLimits limits{};
    const auto rej = udf::core::open_frame(buf.data(), buf.size(), psk, limits, opened);
    if (rej != udf::core::FrameReject::Ok) {
        std::fprintf(stderr, "netprobe: frame rejected: %s\n",
                     udf::core::frame_reject_name(rej));
        return false;
    }
    return true;
}

void print_table(const char* dir, const std::vector<LinkStats>& stats) {
    std::printf("\n  %s\n", dir);
    std::printf("  %9s %6s %9s %9s %10s %10s %8s\n", "payload", "n", "p50_ms", "p99_ms",
                "MB/s(p50)", "seal_ms/f", "seal%");
    for (const auto& s : stats) {
        const double p50 = percentile(s.rtt_ms, 0.50);
        const double p99 = percentile(s.rtt_ms, 0.99);
        const double mbps = p50 > 0 ? (static_cast<double>(s.bytes) / (1024.0 * 1024.0)) /
                                          (p50 / 1000.0)
                                    : 0.0;
        const double per_frame = s.iterations ? s.seal_ms_total / s.iterations : 0.0;
        std::printf("  %7uK %6d %9.3f %9.3f %10.1f %10.3f %7.1f%%\n", s.bytes / 1024U,
                    s.iterations, p50, p99, mbps, per_frame,
                    p50 > 0 ? 100.0 * per_frame / p50 : 0.0);
    }
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o.push_back('\\');
        o.push_back(c);
    }
    return o;
}

// Insert (or replace) a top-level "network_probe" object in profile.json.
void write_network_probe(const std::string& profile_path, const std::string& json_object) {
    std::string text;
    std::ifstream in(profile_path);
    if (!in) return;
    text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    const std::string key = "\"network_probe\"";
    const auto pos = text.find(key);
    if (pos != std::string::npos) {
        // Replace the existing value: find ':' then the matching braces.
        auto v = text.find(':', pos);
        if (v == std::string::npos) return;
        auto begin = text.find_first_not_of(" \t\r\n", v + 1);
        if (begin == std::string::npos || text[begin] != '{') return;
        int depth = 0;
        std::size_t end = begin;
        for (; end < text.size(); ++end) {
            if (text[end] == '{') ++depth;
            if (text[end] == '}') {
                --depth;
                if (depth == 0) break;
            }
        }
        text = text.substr(0, begin) + json_object + text.substr(end + 1);
    } else {
        const auto close = text.find_last_of('}');
        if (close == std::string::npos) return;
        std::string prefix = text.substr(0, close);
        while (!prefix.empty() && (prefix.back() == '\n' || prefix.back() == ' ')) prefix.pop_back();
        if (!prefix.empty() && prefix.back() != '{') prefix += ",";
        text = prefix + "\n  " + key + " : " + json_object + "\n" + text.substr(close);
    }
    std::ofstream out(profile_path, std::ios::trunc);
    out << text;
}

std::string build_network_json(const std::string& peer, const std::vector<LinkStats>& to_peer,
                               const std::vector<LinkStats>& from_peer, double hmac_p50_ms) {
    std::string j = "{ \"executed\": true, \"transport\": \"tcp-async\", \"peer\": \"" +
                    json_escape(peer) + "\", \"auth\": \"psk-hmac-sha256\", \"curves\": {";
    bool first = true;
    for (int dir = 0; dir < 2; ++dir) {
        const auto& stats = dir == 0 ? to_peer : from_peer;
        for (const auto& s : stats) {
            if (!first) j += ", ";
            first = false;
            const double p50 = percentile(s.rtt_ms, 0.50);
            const double p99 = percentile(s.rtt_ms, 0.99);
            const double mbps = p50 > 0 ? (static_cast<double>(s.bytes) / (1024.0 * 1024.0)) /
                                              (p50 / 1000.0)
                                        : 0.0;
            j += "\"" + std::to_string(s.bytes) + "_" + (dir == 0 ? "up" : "down") +
                 "\": {\"p50_ms\": " + std::to_string(p50) + ", \"p99_ms\": " +
                 std::to_string(p99) + ", \"mb_per_s\": " + std::to_string(mbps) + "}";
        }
    }
    j += "}, \"hmac_ms_per_frame_p50\": " + std::to_string(hmac_p50_ms) + " }";
    return j;
}

std::string default_peers_path() {
    const std::string p = default_cache_profile_path();
    const auto slash = p.find_last_of('/');
    return (slash == std::string::npos ? std::string(".") : p.substr(0, slash)) + "/peers.json";
}

void write_peer_record(const std::string& node_id, const std::string& endpoint,
                       const std::string& digest_hex) {
    const std::string path = default_peers_path();
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream out(path, std::ios::trunc);
    out << "{\n  \"version\": 1,\n  \"peer\": {\n"
        << "    \"node_id\": \"" << json_escape(node_id) << "\",\n"
        << "    \"endpoint\": \"" << json_escape(endpoint) << "\",\n"
        << "    \"protocol_version\": " << udf::core::kFrameVersion << ",\n"
        << "    \"identity_digest\": \"" << json_escape(digest_hex) << "\"\n  }\n}\n";
    out.close();
#if !defined(_WIN32)
    ::chmod(path.c_str(), 0600);
#endif
    std::printf("pair: wrote %s (0600)\n", path.c_str());
}

std::string hex_of(const std::array<std::uint8_t, udf::core::kDigestBytes>& d) {
    static const char* kHex = "0123456789abcdef";
    std::string s;
    for (auto b : d) {
        s.push_back(kHex[b >> 4]);
        s.push_back(kHex[b & 0xF]);
    }
    return s;
}

struct ProbeOptions {
    int listen_port = 0;
    std::string peer;   // host:port
    std::string psk;
    std::string profile_path;
    bool selftest = false;
};

bool parse_opts(int argc, char** argv, ProbeOptions& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--net-listen" && i + 1 < argc) {
            o.listen_port = std::atoi(argv[++i]);
        } else if (a == "--net-peer" && i + 1 < argc) {
            o.peer = argv[++i];
        } else if (a == "--psk" && i + 1 < argc) {
            o.psk = argv[++i];
        } else if (a == "--profile" && i + 1 < argc) {
            o.profile_path = argv[++i];
        } else if (a == "--net-selftest") {
            o.selftest = true;
        }
    }
    return true;
}

std::vector<std::uint32_t> size_list() {
    return {8U * 1024U, 16U * 1024U, 32U * 1024U, 64U * 1024U, 256U * 1024U, 1024U * 1024U,
            4U * 1024U * 1024U};
}
std::vector<int> iter_list() { return {100, 100, 100, 100, 24, 16, 16}; }

// Full calibration between two live endpoints over one authenticated connection.
bool calibrate(udf::pal::IAsyncTransport& connector, udf::pal::IAsyncTransport& listener,
               const std::string& psk_text, std::vector<LinkStats>& up,
               std::vector<LinkStats>& down, double& hmac_p50_ms) {
    const udf::core::Psk psk(psk_text.begin(), psk_text.end());
    const auto plan = std::array<std::uint8_t, udf::core::kDigestBytes>{};

    // --- handshake ---------------------------------------------------------
    udf::core::HandshakeNonce c_nonce{};
    udf::core::HandshakeNonce s_nonce{};
    std::vector<std::uint8_t> hs;
    std::vector<std::uint8_t> rx;
    c_nonce = udf::core::make_nonce(0xA5A5ULL, 0x1234ULL);
    s_nonce = udf::core::make_nonce(0x5A5AULL, 0x4321ULL);

    auto hs_connector = [&]() {
        udf::core::WeftFrameHeader h{};
        h.frame_type = udf::core::FrameType::Control;
        h.session_epoch = 1;
        h.seq_generation = 1;
        std::vector<std::uint8_t> body(32);
        std::memcpy(body.data(), c_nonce.bytes.data(), 32);
        hs = udf::core::seal_frame(h, body.data(), 32, psk);
        return connector.send_frame(hs.data(), hs.size(), udf::pal::Deadline::after_ms(3000)).ok();
    };
    auto hs_listener = [&]() {
        udf::core::OpenedFrame op{};
        if (!recv_frame_checked(listener, psk, rx, op, udf::pal::Deadline::after_ms(3000)))
            return false;
        if (op.payload_bytes != 32) return false;
        std::memcpy(c_nonce.bytes.data(), op.payload, 32);
        const auto resp = udf::core::handshake_response(psk, c_nonce, s_nonce, plan);
        udf::core::WeftFrameHeader h{};
        h.frame_type = udf::core::FrameType::Control;
        h.session_epoch = 1;
        h.seq_generation = 2;
        std::vector<std::uint8_t> body(64);
        std::memcpy(body.data(), s_nonce.bytes.data(), 32);
        std::memcpy(body.data() + 32, resp.data(), 32);
        hs = udf::core::seal_frame(h, body.data(), 64, psk);
        return listener.send_frame(hs.data(), hs.size(), udf::pal::Deadline::after_ms(3000)).ok();
    };

    bool hs_ok = false;
    std::thread lt([&]() { hs_ok = hs_listener(); });
    const bool c_hs = hs_connector();
    lt.join();
    if (!c_hs || !hs_ok) {
        std::fprintf(stderr, "netprobe: handshake exchange failed\n");
        return false;
    }
    udf::core::OpenedFrame op{};
    if (!recv_frame_checked(connector, psk, rx, op, udf::pal::Deadline::after_ms(3000)))
        return false;
    if (op.payload_bytes != 64) return false;
    std::memcpy(s_nonce.bytes.data(), op.payload, 32);
    udf::core::Sha256Digest resp{};
    std::memcpy(resp.data(), op.payload + 32, 32);
    if (!udf::core::verify_handshake(psk, c_nonce, s_nonce, plan, resp)) {
        std::fprintf(stderr, "netprobe: PSK authentication rejected the peer\n");
        return false;
    }
    std::printf("netprobe: PSK handshake OK (peer=%s)\n", connector.peer_name().c_str());

    const auto sizes = size_list();
    const auto iters = iter_list();
    std::uint32_t seq_c = 10;
    std::uint32_t seq_l = 5000;

    // --- M3 -> 3090 (connector sends, listener ACKs) ------------------------
    bool ok = false;
    std::thread down_th([&]() {
        std::vector<std::uint8_t> rx2;
        std::vector<std::uint8_t> ack;
        for (std::size_t s = 0; s < sizes.size(); ++s) {
            for (int i = 0; i < iters[s]; ++i) {
                udf::core::OpenedFrame o{};
                if (!recv_frame_checked(listener, psk, rx2, o, udf::pal::Deadline::after_ms(5000)))
                    return;
                if (!send_ack(listener, psk, 1, ++seq_l, ack)) return;
            }
        }
        for (std::size_t s = 0; s < sizes.size(); ++s) {
            LinkStats st;
            st.bytes = sizes[s];
            st.iterations = iters[s];
            const auto payload = make_payload(sizes[s]);
            for (int i = 0; i < iters[s]; ++i) {
                udf::core::WeftFrameHeader dh{};
                dh.frame_type = udf::core::FrameType::Data;
                dh.session_epoch = 1;
                dh.seq_generation = ++seq_l;
                const auto t_seal0 = Clock::now();
                auto f = udf::core::seal_frame(dh, payload.data(),
                                               static_cast<std::uint32_t>(sizes[s]), psk);
                st.seal_ms_total += ms_since(t_seal0);
                const auto t0 = Clock::now();
                if (!listener.send_frame(f.data(), f.size(),
                                         udf::pal::Deadline::after_ms(5000)).ok())
                    return;
                udf::core::OpenedFrame o{};
                if (!recv_frame_checked(listener, psk, rx2, o, udf::pal::Deadline::after_ms(5000)))
                    return;
                st.rtt_ms.push_back(ms_since(t0));
            }
            down.push_back(st);
        }
        ok = true;
    });
    std::vector<std::uint8_t> frame;
    std::vector<std::uint8_t> rxb;
    for (std::size_t s = 0; s < sizes.size() && hs_ok; ++s) {
        LinkStats st;
        st.bytes = sizes[s];
        st.iterations = iters[s];
        const auto payload = make_payload(sizes[s]);
        for (int i = 0; i < iters[s]; ++i) {
            udf::core::WeftFrameHeader h{};
            h.frame_type = udf::core::FrameType::Data;
            h.session_epoch = 1;
            h.seq_generation = ++seq_c;
            const auto t_seal0 = Clock::now();
            frame = udf::core::seal_frame(h, payload.data(), static_cast<std::uint32_t>(sizes[s]),
                                          psk);
            st.seal_ms_total += ms_since(t_seal0);
            const auto t0 = Clock::now();
            auto sr = connector.send_frame(frame.data(), frame.size(),
                                           udf::pal::Deadline::after_ms(5000));
            if (!sr.ok()) {
                std::fprintf(stderr, "netprobe: up send failed: %s\n",
                             udf::pal::io_status_name(sr.status));
                break;
            }
            udf::core::OpenedFrame o{};
            if (!recv_frame_checked(connector, psk, rxb, o, udf::pal::Deadline::after_ms(5000)))
                break;
            st.rtt_ms.push_back(ms_since(t0));
        }
        up.push_back(st);
    }
    {
        // Always ACK the reverse phase; gating on `ok` would deadlock because the
        // listener thread only flips it after it has finished sending.
        std::vector<std::uint8_t> ack2;
        for (std::size_t s = 0; s < sizes.size(); ++s) {
            for (int i = 0; i < iters[s]; ++i) {
                udf::core::OpenedFrame o{};
                if (!recv_frame_checked(connector, psk, rxb, o,
                                        udf::pal::Deadline::after_ms(5000)))
                    break;
                if (!send_ack(connector, psk, 1, ++seq_c, ack2)) break;
            }
        }
    }
    down_th.join();
    if (!ok) {
        std::fprintf(stderr, "netprobe: reverse direction failed\n");
        return false;
    }
    hmac_p50_ms = 0.0;
    if (!up.empty() && up.front().iterations) {
        hmac_p50_ms = up.front().seal_ms_total / up.front().iterations;
    }
    return true;
}

int run_probe(const ProbeOptions& o) {
    using namespace udf::pal;
    std::string err;
    std::printf("=== weft net calibration (%s) ===\n",
                o.listen_port ? "listen" : (o.selftest ? "selftest" : "peer"));

    std::vector<LinkStats> up, down;
    double hmac_ms = 0.0;
    std::string peer_desc;
    bool ok = false;

    if (o.selftest) {
        const std::uint16_t port = 47411;
        auto listener = create_async_listener("127.0.0.1", port, err);
        if (!listener.ok()) {
            std::fprintf(stderr, "selftest: listener: %s\n", err.c_str());
            return 1;
        }
        auto l = std::move(listener.value());
        auto connector = create_async_connector("127.0.0.1", port, err);
        if (!connector.ok()) {
            std::fprintf(stderr, "selftest: connector: %s\n", err.c_str());
            return 1;
        }
        auto c = std::move(connector.value());
        IoResult acc;
        std::thread at([&]() { acc = l->accept(Deadline::after_ms(3000)); });
        const auto con = c->connect(Deadline::after_ms(3000));
        at.join();
        if (!con.ok() || !acc.ok()) {
            std::fprintf(stderr, "selftest: loopback connect failed\n");
            return 1;
        }
        ok = calibrate(*c, *l, o.psk.empty() ? "selftest-psk" : o.psk, up, down, hmac_ms);
        peer_desc = "loopback";
        c->close();
        l->close();
    } else if (o.listen_port > 0) {
        auto listener = create_async_listener("0.0.0.0", static_cast<std::uint16_t>(o.listen_port),
                                             err);
        if (!listener.ok()) {
            std::fprintf(stderr, "listen: %s\n", err.c_str());
            return 1;
        }
        auto l = std::move(listener.value());
        std::printf("listening on 0.0.0.0:%d (waiting for peer)\n", o.listen_port);
        auto acc = l->accept(Deadline::after_ms(60000));
        if (!acc.ok()) {
            std::fprintf(stderr, "accept failed: %s\n", io_status_name(acc.status));
            return 1;
        }
        std::printf("peer connected from %s\n", l->peer_name().c_str());
        // The listener runs the mirror of the peer loop: it verifies the handshake,
        // then serves inbound data (ACKing each frame) and finally pushes its own.
        const udf::core::Psk psk(o.psk.begin(), o.psk.end());
        const auto plan = std::array<std::uint8_t, udf::core::kDigestBytes>{};
        std::vector<std::uint8_t> rx;
        udf::core::OpenedFrame op{};
        if (!recv_frame_checked(*l, psk, rx, op, Deadline::after_ms(3000))) return 1;
        udf::core::HandshakeNonce c_nonce{}, s_nonce{};
        if (op.payload_bytes != 32) return 1;
        std::memcpy(c_nonce.bytes.data(), op.payload, 32);
        s_nonce = udf::core::make_nonce(0x5A5AULL, 0x4321ULL);
        const auto resp = udf::core::handshake_response(psk, c_nonce, s_nonce, plan);
        udf::core::WeftFrameHeader h{};
        h.frame_type = udf::core::FrameType::Control;
        h.session_epoch = 1;
        h.seq_generation = 2;
        std::vector<std::uint8_t> body(64);
        std::memcpy(body.data(), s_nonce.bytes.data(), 32);
        std::memcpy(body.data() + 32, resp.data(), 32);
        auto hs = udf::core::seal_frame(h, body.data(), 64, psk);
        if (!l->send_frame(hs.data(), hs.size(), Deadline::after_ms(3000)).ok()) return 1;
        std::printf("handshake OK with %s\n", l->peer_name().c_str());

        // Mirror of calibrate(): receive "up" frames and ACK, then send "down" frames.
        const auto sizes = size_list();
        const auto iters = iter_list();
        std::uint32_t seq = 10;
        std::vector<std::uint8_t> ack;
        for (std::size_t s = 0; s < sizes.size(); ++s) {
            for (int i = 0; i < iters[s]; ++i) {
                if (!recv_frame_checked(*l, psk, rx, op, Deadline::after_ms(5000))) return 1;
                if (!send_ack(*l, psk, 1, ++seq, ack)) return 1;
            }
        }
        // Now push data back; the peer ACKs each frame.
        for (std::size_t s = 0; s < sizes.size(); ++s) {
            LinkStats st;
            st.bytes = sizes[s];
            st.iterations = iters[s];
            const auto payload = make_payload(sizes[s]);
            for (int i = 0; i < iters[s]; ++i) {
                udf::core::WeftFrameHeader dh{};
                dh.frame_type = udf::core::FrameType::Data;
                dh.session_epoch = 1;
                dh.seq_generation = ++seq;
                const auto t_seal0 = Clock::now();
                auto f = udf::core::seal_frame(dh, payload.data(),
                                               static_cast<std::uint32_t>(sizes[s]), psk);
                st.seal_ms_total += ms_since(t_seal0);
                const auto t0 = Clock::now();
                if (!l->send_frame(f.data(), f.size(), Deadline::after_ms(5000)).ok()) return 1;
                if (!recv_frame_checked(*l, psk, rx, op, Deadline::after_ms(5000))) return 1;
                st.rtt_ms.push_back(ms_since(t0));
            }
            down.push_back(st);
        }
        ok = true;
        peer_desc = l->peer_name();
        l->close();
    } else {
        // connector side
        std::string host = o.peer;
        std::uint16_t port = 0;
        const auto colon = host.rfind(':');
        if (colon == std::string::npos) {
            std::fprintf(stderr, "--net-peer expects host:port\n");
            return 1;
        }
        port = static_cast<std::uint16_t>(std::atoi(host.substr(colon + 1).c_str()));
        host = host.substr(0, colon);
        auto connector = create_async_connector(host, port, err);
        if (!connector.ok()) {
            std::fprintf(stderr, "connect: %s\n", err.c_str());
            return 1;
        }
        auto c = std::move(connector.value());
        const auto con = c->connect(Deadline::after_ms(5000));
        if (!con.ok()) {
            std::fprintf(stderr, "connect failed: %s\n", io_status_name(con.status));
            return 1;
        }
        // Handshake + both directions handled by calibrate() with a loopback-free
        // listener adapter: the peer side is the remote listener, so we drive our
        // own receive loop inside calibrate().
        // For the connector role we run calibrate() only for the handshake part and
        // the up direction, mirroring the listener flow below.
        const udf::core::Psk psk(o.psk.begin(), o.psk.end());
        const auto plan = std::array<std::uint8_t, udf::core::kDigestBytes>{};
        auto c_nonce = udf::core::make_nonce(0xA5A5ULL, 0x1234ULL);
        udf::core::WeftFrameHeader h{};
        h.frame_type = udf::core::FrameType::Control;
        h.session_epoch = 1;
        h.seq_generation = 1;
        std::vector<std::uint8_t> body(32);
        std::memcpy(body.data(), c_nonce.bytes.data(), 32);
        auto hs = udf::core::seal_frame(h, body.data(), 32, psk);
        if (!c->send_frame(hs.data(), hs.size(), Deadline::after_ms(3000)).ok()) return 1;
        std::vector<std::uint8_t> rx;
        udf::core::OpenedFrame op{};
        if (!recv_frame_checked(*c, psk, rx, op, Deadline::after_ms(3000))) return 1;
        if (op.payload_bytes != 64) return 1;
        udf::core::HandshakeNonce s_nonce{};
        std::memcpy(s_nonce.bytes.data(), op.payload, 32);
        udf::core::Sha256Digest resp{};
        std::memcpy(resp.data(), op.payload + 32, 32);
        if (!udf::core::verify_handshake(psk, c_nonce, s_nonce, plan, resp)) {
            std::fprintf(stderr, "PSK authentication rejected the peer\n");
            return 1;
        }
        std::printf("handshake OK with %s\n", c->peer_name().c_str());

        const auto sizes = size_list();
        const auto iters = iter_list();
        std::uint32_t seq = 10;
        std::vector<std::uint8_t> ack;
        for (std::size_t s = 0; s < sizes.size(); ++s) {
            LinkStats st;
            st.bytes = sizes[s];
            st.iterations = iters[s];
            const auto payload = make_payload(sizes[s]);
            for (int i = 0; i < iters[s]; ++i) {
                udf::core::WeftFrameHeader dh{};
                dh.frame_type = udf::core::FrameType::Data;
                dh.session_epoch = 1;
                dh.seq_generation = ++seq;
                const auto t_seal0 = Clock::now();
                auto f = udf::core::seal_frame(dh, payload.data(),
                                               static_cast<std::uint32_t>(sizes[s]), psk);
                st.seal_ms_total += ms_since(t_seal0);
                const auto t0 = Clock::now();
                if (!c->send_frame(f.data(), f.size(), Deadline::after_ms(5000)).ok()) return 1;
                if (!recv_frame_checked(*c, psk, rx, op, Deadline::after_ms(5000))) return 1;
                st.rtt_ms.push_back(ms_since(t0));
            }
            up.push_back(st);
        }
        // Reverse: peer pushes data, we ACK.
        for (std::size_t s = 0; s < sizes.size(); ++s) {
            LinkStats st;
            st.bytes = sizes[s];
            st.iterations = iters[s];
            for (int i = 0; i < iters[s]; ++i) {
                if (!recv_frame_checked(*c, psk, rx, op, Deadline::after_ms(5000))) return 1;
                if (!send_ack(*c, psk, 1, ++seq, ack)) return 1;
            }
            down.push_back(st);
        }
        ok = true;
        peer_desc = c->peer_name();
        c->close();
    }

    if (!ok) {
        std::fprintf(stderr, "calibration failed\n");
        return 1;
    }
    print_table("M3 -> 3090 (this side sends)", up);
    print_table("3090 -> M3 (this side receives)", down);

    if (!o.profile_path.empty()) {
        write_network_probe(o.profile_path,
                            build_network_json(peer_desc, up, down, hmac_ms));
        std::printf("\nnetwork_probe written to %s\n", o.profile_path.c_str());
    }
    if (!o.psk.empty() && !o.peer.empty()) {
        std::array<std::uint8_t, udf::core::kDigestBytes> d{};
        const auto h = udf::core::sha256(reinterpret_cast<const std::uint8_t*>(o.peer.data()),
                                         o.peer.size());
        std::memcpy(d.data(), h.data(), d.size());
        write_peer_record("weft-node", o.peer, hex_of(d));
    }
    return 0;
}

}  // namespace

bool is_net_probe_invocation(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--net-listen" || a == "--net-peer" || a == "--net-selftest") return true;
    }
    return false;
}

int cmd_net_probe(int argc, char** argv) {
    ProbeOptions o;
    parse_opts(argc, argv, o);
    if (o.profile_path.empty()) o.profile_path = default_cache_profile_path();
    return run_probe(o);
}

}  // namespace weft
