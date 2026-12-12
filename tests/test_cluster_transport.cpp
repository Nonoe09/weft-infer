// Milestone 5A: cluster frame protocol, PSK handshake, credit flow control and
// the non-blocking TCP transport. Also audits that core/ stays free of OS,
// socket and OpenSSL headers.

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

namespace {

int g_failures = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

udf::core::Psk make_psk(const char* text) {
    return udf::core::Psk(text, text + std::strlen(text));
}

udf::core::WeftFrameHeader make_header(std::uint32_t epoch, std::uint32_t seq,
                                       std::uint32_t payload_bytes,
                                       udf::core::FrameType type = udf::core::FrameType::Data) {
    udf::core::WeftFrameHeader h{};
    h.session_epoch = epoch;
    h.seq_generation = seq;
    h.frame_type = type;
    h.payload_bytes = payload_bytes;
    h.rows = 8;
    h.cols = 64;
    h.token_begin = 0;
    h.token_end = 8;
    return h;
}

void test_sha256_vectors() {
    // FIPS-180 test vectors.
    const std::string abc = "abc";
    const auto d1 = udf::core::sha256(reinterpret_cast<const std::uint8_t*>(abc.data()),
                                      abc.size());
    const std::uint8_t expect1[32] = {0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41,
                                      0x40, 0xde, 0x5d, 0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3,
                                      0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00,
                                      0x15, 0xad};
    expect(std::memcmp(d1.data(), expect1, 32) == 0, "sha256(abc) matches FIPS-180");

    const std::string empty;
    const auto d2 = udf::core::sha256(reinterpret_cast<const std::uint8_t*>(empty.data()), 0);
    const std::uint8_t expect2[32] = {0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb,
                                      0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4,
                                      0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52,
                                      0xb8, 0x55};
    expect(std::memcmp(d2.data(), expect2, 32) == 0, "sha256(\"\") matches FIPS-180");
}

void test_handshake_and_tamper() {
    const auto psk = make_psk("correct horse battery staple");
    const auto wrong = make_psk("truncated horse battery staple");
    const auto client = udf::core::make_nonce(0x1234ULL, 0xABCDULL);
    const auto server = udf::core::make_nonce(0xFFFFULL, 0x0001ULL);
    std::array<std::uint8_t, udf::core::kDigestBytes> plan{};
    plan[0] = 7;
    plan[5] = 42;

    const auto response = udf::core::handshake_response(psk, client, server, plan);
    expect(udf::core::verify_handshake(psk, client, server, plan, response),
           "handshake accepts the right PSK");
    auto mutated = response;
    mutated[3] ^= 0xFFU;
    expect(!udf::core::verify_handshake(psk, client, server, plan, mutated),
           "handshake rejects a mutated response");
    expect(!udf::core::verify_handshake(wrong, client, server, plan, response),
           "handshake rejects a wrong PSK");
}

void test_frame_roundtrip_and_negative() {
    const auto psk = make_psk("psk-5a");
    std::vector<std::uint8_t> payload(2048);
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<std::uint8_t>(i * 31U);
    }
    udf::core::FrameLimits limits{};

    auto frame = udf::core::seal_frame(make_header(3, 1, 2048), payload.data(), 2048, psk);
    udf::core::OpenedFrame opened{};
    expect(udf::core::open_frame(frame.data(), frame.size(), psk, limits, opened) ==
               udf::core::FrameReject::Ok,
           "sealed frame opens");
    expect(opened.payload_bytes == 2048 && std::memcmp(opened.payload, payload.data(), 2048) == 0,
           "payload survives the round trip");

    // Tampered payload -> auth tag mismatch.
    auto tampered = frame;
    tampered[4 + udf::core::kFrameHeaderBytes + 10] ^= 0x01U;
    expect(udf::core::open_frame(tampered.data(), tampered.size(), psk, limits, opened) ==
               udf::core::FrameReject::BadAuthTag,
           "tampered payload rejected");

    // Wrong PSK.
    const auto other = make_psk("psk-5b");
    expect(udf::core::open_frame(frame.data(), frame.size(), other, limits, opened) ==
               udf::core::FrameReject::BadAuthTag,
           "frame from another PSK rejected");

    // Bad magic.
    auto bad_magic = frame;
    bad_magic[4] = 0;
    expect(udf::core::open_frame(bad_magic.data(), bad_magic.size(), psk, limits, opened) ==
               udf::core::FrameReject::BadMagic,
           "bad magic rejected");

    // Version mismatch.
    auto bad_version = frame;
    bad_version[4 + 4] = 9;
    expect(udf::core::open_frame(bad_version.data(), bad_version.size(), psk, limits, opened) ==
               udf::core::FrameReject::BadVersion,
           "bad version rejected");

    // Declared length larger than the buffer (half frame).
    expect(udf::core::open_frame(frame.data(), frame.size() - 16, psk, limits, opened) ==
               udf::core::FrameReject::ShortFrame,
           "half frame rejected");

    // Oversized payload declaration.
    udf::core::FrameLimits small{};
    small.max_payload_bytes = 1024;
    expect(udf::core::open_frame(frame.data(), frame.size(), psk, small, opened) ==
               udf::core::FrameReject::OversizePayload,
           "oversize payload rejected");

    // Replay guard: stale epoch, replay, then a fresh sequence.
    udf::core::ReplayGuard guard;
    expect(guard.observe(5, 10) == udf::core::FrameReject::Ok, "first frame accepted");
    expect(guard.observe(5, 10) == udf::core::FrameReject::ReplayedFrame, "replay rejected");
    expect(guard.observe(5, 9) == udf::core::FrameReject::ReplayedFrame, "old seq rejected");
    expect(guard.observe(5, 11) == udf::core::FrameReject::Ok, "next seq accepted");
    expect(guard.observe(4, 99) == udf::core::FrameReject::StaleEpoch, "stale epoch rejected");
    expect(guard.observe(6, 1) == udf::core::FrameReject::Ok, "new epoch accepted");

    // Credit window: bytes and slots both bound.
    udf::core::CreditWindow credit(4096, 2);
    expect(credit.acquire(2048), "credit: first allocation");
    expect(credit.acquire(2048), "credit: second allocation");
    expect(!credit.acquire(1), "credit: slot limit enforced");
    credit.release(2048);
    expect(credit.acquire(2048), "credit: slot recycled");
    expect(!credit.acquire(8192), "credit: byte limit enforced");
}

void test_transport_loopback_and_failures() {
    using namespace udf::pal;
    std::string err;
    auto listener = create_async_listener("127.0.0.1", 47311, err);
    expect(listener.ok(), "listener created");
    if (!listener.ok()) return;
    auto server = std::move(listener.value());

    auto connector = create_async_connector("127.0.0.1", 47311, err);
    expect(connector.ok(), "connector created");
    if (!connector.ok()) return;
    auto client = std::move(connector.value());

    IoResult acc;
    std::thread th([&]() { acc = server->accept(Deadline::after_ms(2000)); });
    const IoResult con = client->connect(Deadline::after_ms(2000));
    th.join();
    expect(con.ok() && acc.ok(), "loopback connect + accept");
    if (!con.ok() || !acc.ok()) return;

    const auto psk = make_psk("loopback-psk");
    std::vector<std::uint8_t> payload(8192, 0x5A);
    auto frame = udf::core::seal_frame(make_header(1, 1, 8192), payload.data(), 8192, psk);

    IoResult sent, recv;
    std::thread sender([&]() { sent = client->send_frame(frame.data(), frame.size(),
                                                        Deadline::after_ms(2000)); });
    std::vector<std::uint8_t> got;
    recv = server->recv_frame(got, 1U << 20, Deadline::after_ms(2000));
    sender.join();
    expect(sent.ok() && recv.ok(), "frame send/recv");
    expect(got.size() == frame.size(), "received byte count matches");
    udf::core::OpenedFrame opened{};
    expect(udf::core::open_frame(got.data(), got.size(), psk, udf::core::FrameLimits{}, opened) ==
               udf::core::FrameReject::Ok,
           "transport frame opens after the wire round trip");

    // Half frame: write only part of the frame, receiver must report Truncated.
    std::thread partial([&]() {
        IoResult s2 = client->send_frame(frame.data(), 16, Deadline::after_ms(500));
        (void)s2;
        client->close();
    });
    std::vector<std::uint8_t> half;
    const IoResult trunc = server->recv_frame(half, 1U << 20, Deadline::after_ms(2000));
    partial.join();
    expect(trunc.status == IoStatus::Truncated || trunc.status == IoStatus::Closed,
           "half frame surfaces as truncated/closed, never a hang");

    // Replay of a sequence number is rejected by the guard on the receiving side.
    udf::core::ReplayGuard guard;
    expect(guard.observe(1, 1) == udf::core::FrameReject::Ok, "transport seq accepted once");
    expect(guard.observe(1, 1) == udf::core::FrameReject::ReplayedFrame,
           "transport seq replay rejected");

    // Timeout path: a fresh connector with nobody listening must time out, not hang.
    auto lonely = create_async_connector("127.0.0.1", 47399, err);
    if (lonely.ok()) {
        auto solo = std::move(lonely.value());
        const auto t0 = std::chrono::steady_clock::now();
        const IoResult r = solo->connect(Deadline::after_ms(250));
        const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        expect(r.status == IoStatus::Timeout || r.status == IoStatus::Error,
               "connect without peer fails fast");
        expect(dt < 3000, "connect deadline respected");
        solo->cancel();
    }

    // Cancelled receive returns promptly.
    IoResult cancelled;
    std::thread cancel_th([&]() { cancelled = server->recv_frame(half, 1U << 20,
                                                                 Deadline::after_ms(5000)); });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    server->cancel();
    cancel_th.join();
    expect(cancelled.status == IoStatus::Cancelled || cancelled.status == IoStatus::Closed ||
               cancelled.status == IoStatus::Truncated,
           "cancel unblocks a pending receive");
    server->close();
    client->close();
}

void test_core_isolation() {
    // core/ must stay free of OS / socket / TLS dependencies.
    namespace fs = std::filesystem;
    const char* banned[] = {"<sys/socket.h>", "<netinet/", "<arpa/", "<unistd.h>", "<poll.h>",
                            "<winsock2.h>", "<openssl/", "<thread>", "<filesystem>"};
    int offenders = 0;
    const fs::path root = fs::path(__FILE__).parent_path().parent_path() / "core";
    if (!fs::exists(root)) {
        std::fprintf(stderr, "FAIL: core/ tree not found at %s\n", root.string().c_str());
        ++g_failures;
        return;
    }
    for (const auto& entry : fs::recursive_directory_iterator(root)) {
        if (!entry.is_regular_file()) continue;
        const auto ext = entry.path().extension().string();
        if (ext != ".hpp" && ext != ".cpp" && ext != ".h") continue;
        std::ifstream in(entry.path());
        std::string line;
        while (std::getline(in, line)) {
            for (const char* b : banned) {
                if (line.find(b) != std::string::npos && line.find("//") == std::string::npos) {
                    std::fprintf(stderr, "FAIL: core leak %s in %s\n", b,
                                 entry.path().string().c_str());
                    ++offenders;
                }
            }
        }
    }
    expect(offenders == 0, "core/ has no OS/socket/TLS includes");
}

}  // namespace

int main() {
    test_sha256_vectors();
    test_handshake_and_tamper();
    test_frame_roundtrip_and_negative();
    test_transport_loopback_and_failures();
    test_core_isolation();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d cluster transport checks failed\n", g_failures);
        return 1;
    }
    std::printf("cluster_transport: all checks passed\n");
    return 0;
}
