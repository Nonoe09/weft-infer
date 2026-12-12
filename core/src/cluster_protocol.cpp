#include "udf/core/cluster_protocol.hpp"

#include <algorithm>
#include <cstring>

namespace udf::core {
namespace {

constexpr std::uint32_t kSha256K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
    0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
    0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
    0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
    0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

inline std::uint32_t rotr(std::uint32_t x, int n) noexcept {
    return (x >> n) | (x << (32 - n));
}

void sha256_block(std::uint32_t st[8], const std::uint8_t* p) noexcept {
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<std::uint32_t>(p[i * 4]) << 24) |
               (static_cast<std::uint32_t>(p[i * 4 + 1]) << 16) |
               (static_cast<std::uint32_t>(p[i * 4 + 2]) << 8) |
               static_cast<std::uint32_t>(p[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    std::uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; ++i) {
        const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const std::uint32_t ch = (e & f) ^ (~e & g);
        const std::uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
        const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

inline void put_u16(std::uint8_t* b, std::size_t off, std::uint16_t v) noexcept {
    b[off] = static_cast<std::uint8_t>(v);
    b[off + 1] = static_cast<std::uint8_t>(v >> 8);
}
inline void put_u32(std::uint8_t* b, std::size_t off, std::uint32_t v) noexcept {
    for (int i = 0; i < 4; ++i) b[off + i] = static_cast<std::uint8_t>(v >> (8 * i));
}
inline void put_u64(std::uint8_t* b, std::size_t off, std::uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) b[off + i] = static_cast<std::uint8_t>(v >> (8 * i));
}
inline std::uint16_t get_u16(const std::uint8_t* b, std::size_t off) noexcept {
    return static_cast<std::uint16_t>(b[off]) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(b[off + 1]) << 8);
}
inline std::uint32_t get_u32(const std::uint8_t* b, std::size_t off) noexcept {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(b[off + i]) << (8 * i);
    return v;
}
inline std::uint64_t get_u64(const std::uint8_t* b, std::size_t off) noexcept {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(b[off + i]) << (8 * i);
    return v;
}

}  // namespace

const char* frame_reject_name(FrameReject r) noexcept {
    switch (r) {
        case FrameReject::Ok: return "ok";
        case FrameReject::ShortFrame: return "short_frame";
        case FrameReject::BadMagic: return "bad_magic";
        case FrameReject::BadVersion: return "bad_version";
        case FrameReject::BadLength: return "bad_length";
        case FrameReject::OversizePayload: return "oversize_payload";
        case FrameReject::StaleEpoch: return "stale_epoch";
        case FrameReject::ReplayedFrame: return "replayed_frame";
        case FrameReject::BadAuthTag: return "bad_auth_tag";
        case FrameReject::BadCodec: return "bad_codec";
    }
    return "unknown";
}

void encode_header(const WeftFrameHeader& h, std::uint8_t out[kFrameHeaderBytes]) noexcept {
    std::memset(out, 0, kFrameHeaderBytes);
    put_u32(out, 0, h.magic);
    put_u16(out, 4, h.version);
    out[6] = static_cast<std::uint8_t>(h.frame_type);
    out[7] = static_cast<std::uint8_t>(h.codec);
    put_u32(out, 8, h.session_epoch);
    put_u64(out, 12, h.request_id);
    put_u32(out, 20, h.seq_generation);
    put_u16(out, 24, h.microbatch_id);
    out[26] = h.dtype;
    out[27] = h.flags;
    put_u32(out, 28, h.token_begin);
    put_u32(out, 32, h.token_end);
    put_u32(out, 36, h.stage_begin);
    put_u32(out, 40, h.stage_end);
    put_u32(out, 44, h.rows);
    put_u32(out, 48, h.cols);
    put_u32(out, 52, h.payload_bytes);
    std::memcpy(out + 56, h.plan_digest.data(), kDigestBytes);
    std::memcpy(out + 72, h.model_digest.data(), kDigestBytes);
    std::memcpy(out + 88, h.auth_tag.data(), kAuthTagBytes);
}

FrameReject decode_header(const std::uint8_t* in, std::size_t len,
                          WeftFrameHeader& h) noexcept {
    if (len < kFrameHeaderBytes) return FrameReject::ShortFrame;
    h.magic = get_u32(in, 0);
    if (h.magic != kFrameMagic) return FrameReject::BadMagic;
    h.version = get_u16(in, 4);
    if (h.version != kFrameVersion) return FrameReject::BadVersion;
    h.frame_type = static_cast<FrameType>(in[6]);
    h.codec = static_cast<FrameCodec>(in[7]);
    if (h.frame_type != FrameType::Control && h.frame_type != FrameType::Data) {
        return FrameReject::BadCodec;
    }
    h.session_epoch = get_u32(in, 8);
    h.request_id = get_u64(in, 12);
    h.seq_generation = get_u32(in, 20);
    h.microbatch_id = get_u16(in, 24);
    h.dtype = in[26];
    h.flags = in[27];
    h.token_begin = get_u32(in, 28);
    h.token_end = get_u32(in, 32);
    h.stage_begin = get_u32(in, 36);
    h.stage_end = get_u32(in, 40);
    h.rows = get_u32(in, 44);
    h.cols = get_u32(in, 48);
    h.payload_bytes = get_u32(in, 52);
    std::memcpy(h.plan_digest.data(), in + 56, kDigestBytes);
    std::memcpy(h.model_digest.data(), in + 72, kDigestBytes);
    std::memcpy(h.auth_tag.data(), in + 88, kAuthTagBytes);
    return FrameReject::Ok;
}

Sha256Digest sha256(const std::uint8_t* data, std::size_t len) noexcept {
    std::uint32_t st[8] = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                           0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    std::uint8_t block[64];
    std::size_t off = 0;
    while (len - off >= 64) {
        sha256_block(st, data + off);
        off += 64;
    }
    const std::size_t rem = len - off;
    std::memset(block, 0, sizeof(block));
    if (rem) std::memcpy(block, data + off, rem);
    block[rem] = 0x80U;
    if (rem >= 56) {
        sha256_block(st, block);
        std::memset(block, 0, sizeof(block));
    }
    const std::uint64_t bits = static_cast<std::uint64_t>(len) * 8U;
    for (int i = 0; i < 8; ++i) {
        block[63 - i] = static_cast<std::uint8_t>(bits >> (8 * i));
    }
    sha256_block(st, block);
    Sha256Digest out{};
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<std::uint8_t>(st[i] >> 24);
        out[i * 4 + 1] = static_cast<std::uint8_t>(st[i] >> 16);
        out[i * 4 + 2] = static_cast<std::uint8_t>(st[i] >> 8);
        out[i * 4 + 3] = static_cast<std::uint8_t>(st[i]);
    }
    return out;
}

Sha256Digest hmac_sha256(const Psk& key, const std::uint8_t* data, std::size_t len) noexcept {
    std::uint8_t k[64];
    std::memset(k, 0, sizeof(k));
    if (key.size() > 64) {
        const Sha256Digest d = sha256(key.data(), key.size());
        std::memcpy(k, d.data(), d.size());
    } else if (!key.empty()) {
        std::memcpy(k, key.data(), key.size());
    }
    std::uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; ++i) {
        ipad[i] = static_cast<std::uint8_t>(k[i] ^ 0x36U);
        opad[i] = static_cast<std::uint8_t>(k[i] ^ 0x5cU);
    }
    std::vector<std::uint8_t> inner;
    inner.reserve(64 + len);
    inner.insert(inner.end(), ipad, ipad + 64);
    if (len) inner.insert(inner.end(), data, data + len);
    const Sha256Digest inner_d = sha256(inner.data(), inner.size());
    std::uint8_t outer[64 + 32];
    std::memcpy(outer, opad, 64);
    std::memcpy(outer + 64, inner_d.data(), inner_d.size());
    return sha256(outer, sizeof(outer));
}

bool constant_time_equal(const std::uint8_t* a, const std::uint8_t* b, std::size_t n) noexcept {
    std::uint8_t acc = 0;
    for (std::size_t i = 0; i < n; ++i) acc = static_cast<std::uint8_t>(acc | (a[i] ^ b[i]));
    return acc == 0;
}

HandshakeNonce make_nonce(std::uint64_t lo, std::uint64_t hi) noexcept {
    std::uint8_t buf[16];
    for (int i = 0; i < 8; ++i) buf[i] = static_cast<std::uint8_t>(lo >> (8 * i));
    for (int i = 0; i < 8; ++i) buf[8 + i] = static_cast<std::uint8_t>(hi >> (8 * i));
    const Sha256Digest d = sha256(buf, sizeof(buf));
    HandshakeNonce out{};
    std::memcpy(out.bytes.data(), d.data(), d.size());
    return out;
}

Sha256Digest handshake_response(const Psk& psk, const HandshakeNonce& client,
                                const HandshakeNonce& server,
                                const std::array<std::uint8_t, kDigestBytes>& plan) {
    std::uint8_t buf[8 + 32 + 32 + kDigestBytes];
    std::memcpy(buf, "weft-hs1", 8);
    std::memcpy(buf + 8, client.bytes.data(), 32);
    std::memcpy(buf + 40, server.bytes.data(), 32);
    std::memcpy(buf + 72, plan.data(), kDigestBytes);
    return hmac_sha256(psk, buf, sizeof(buf));
}

bool verify_handshake(const Psk& psk, const HandshakeNonce& client,
                      const HandshakeNonce& server,
                      const std::array<std::uint8_t, kDigestBytes>& plan,
                      const Sha256Digest& response) noexcept {
    const Sha256Digest expect = handshake_response(psk, client, server, plan);
    return constant_time_equal(expect.data(), response.data(), expect.size());
}

FrameReject ReplayGuard::observe(std::uint32_t session_epoch,
                                 std::uint32_t seq_generation) noexcept {
    if (!have_epoch_) {
        have_epoch_ = true;
        epoch_ = session_epoch;
        seq_ = seq_generation;
        return FrameReject::Ok;
    }
    if (session_epoch < epoch_) return FrameReject::StaleEpoch;
    if (session_epoch > epoch_) {
        epoch_ = session_epoch;
        seq_ = seq_generation;
        return FrameReject::Ok;
    }
    if (seq_generation <= seq_) return FrameReject::ReplayedFrame;
    seq_ = seq_generation;
    return FrameReject::Ok;
}

bool CreditWindow::acquire(std::uint64_t bytes) noexcept {
    if (bytes > bytes_available_ || slots_in_use_ >= slots_total_) return false;
    bytes_available_ -= bytes;
    ++slots_in_use_;
    return true;
}

void CreditWindow::release(std::uint64_t bytes) noexcept {
    bytes_available_ = std::min(bytes_total_, bytes_available_ + bytes);
    if (slots_in_use_) --slots_in_use_;
}

std::size_t seal_frame_into(const WeftFrameHeader& h, const std::uint8_t* payload,
                              std::uint32_t payload_bytes, const Psk& psk,
                              std::uint8_t* out, std::size_t capacity) noexcept {
    const std::size_t need = 4 + kFrameHeaderBytes + payload_bytes;
    if (!out || capacity < need || (payload_bytes && !payload)) return 0;
    std::uint8_t* body = out + 4;
    WeftFrameHeader hh = h;
    hh.magic = kFrameMagic;
    hh.version = kFrameVersion;
    hh.payload_bytes = payload_bytes;
    hh.auth_tag = {};
    encode_header(hh, body);
    if (payload_bytes) std::memcpy(body + kFrameHeaderBytes, payload, payload_bytes);
    // Hash the contiguous header+payload already staged in `out`, so sealing does
    // not need a second copy of a multi-megabyte prefill frame.
    const Sha256Digest tag = hmac_sha256(psk, body, kFrameHeaderBytes + payload_bytes);
    hh.auth_tag = {};
    std::memcpy(hh.auth_tag.data(), tag.data(), kAuthTagBytes);
    encode_header(hh, body);
    const std::uint32_t total = static_cast<std::uint32_t>(need - 4);
    for (int i = 0; i < 4; ++i) out[i] = static_cast<std::uint8_t>(total >> (8 * i));
    return need;
}

std::vector<std::uint8_t> seal_frame(const WeftFrameHeader& h, const std::uint8_t* payload,
                                     std::uint32_t payload_bytes, const Psk& psk) {
    std::vector<std::uint8_t> frame(4 + kFrameHeaderBytes + payload_bytes);
    std::uint8_t* body = frame.data() + 4;
    WeftFrameHeader hh = h;
    hh.magic = kFrameMagic;
    hh.version = kFrameVersion;
    hh.payload_bytes = payload_bytes;
    hh.auth_tag = {};
    encode_header(hh, body);
    if (payload_bytes && payload) {
        std::memcpy(body + kFrameHeaderBytes, payload, payload_bytes);
    }
    // Tag covers the header with the tag field cleared plus the payload.
    std::vector<std::uint8_t> mac_input(body, body + kFrameHeaderBytes + payload_bytes);
    const Sha256Digest tag = hmac_sha256(psk, mac_input.data(), mac_input.size());
    hh.auth_tag = {};
    std::memcpy(hh.auth_tag.data(), tag.data(), kAuthTagBytes);
    encode_header(hh, body);
    const std::uint32_t total = static_cast<std::uint32_t>(frame.size() - 4);
    for (int i = 0; i < 4; ++i) frame[i] = static_cast<std::uint8_t>(total >> (8 * i));
    return frame;
}

FrameReject open_frame(const std::uint8_t* data, std::size_t len, const Psk& psk,
                       const FrameLimits& limits, OpenedFrame& out) noexcept {
    if (len < 4) return FrameReject::ShortFrame;
    const std::uint32_t declared = get_u32(data, 0);
    if (declared < kFrameHeaderBytes) return FrameReject::BadLength;
    if (declared > limits.max_payload_bytes + kFrameHeaderBytes) {
        return FrameReject::OversizePayload;
    }
    if (len - 4 < declared) return FrameReject::ShortFrame;  // half frame / EOF mid-frame

    const std::uint8_t* body = data + 4;
    WeftFrameHeader h{};
    const FrameReject hr = decode_header(body, declared, h);
    if (hr != FrameReject::Ok) return hr;
    if (h.payload_bytes != declared - kFrameHeaderBytes) return FrameReject::BadLength;
    if (h.payload_bytes > limits.max_payload_bytes) return FrameReject::OversizePayload;
    if (h.rows > limits.max_rows || h.cols > limits.max_cols) return FrameReject::BadLength;

    // Recompute the tag over the header with the tag cleared.
    std::vector<std::uint8_t> mac_input(body, body + declared);
    const std::array<std::uint8_t, kAuthTagBytes> tag = h.auth_tag;
    std::memset(mac_input.data() + 88, 0, kAuthTagBytes);
    const Sha256Digest expect = hmac_sha256(psk, mac_input.data(), mac_input.size());
    if (!constant_time_equal(expect.data(), tag.data(), kAuthTagBytes)) {
        return FrameReject::BadAuthTag;
    }
    out.header = h;
    out.payload = body + kFrameHeaderBytes;
    out.payload_bytes = h.payload_bytes;
    return FrameReject::Ok;
}

}  // namespace udf::core
