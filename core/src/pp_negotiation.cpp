#include "udf/core/pp_negotiation.hpp"

#include <algorithm>
#include <cstring>

#include "udf/core/stage_contract_io.hpp"

namespace udf::core {
namespace {

constexpr char kMagic[4] = {'W', 'F', 'N', '1'};
constexpr std::uint8_t kMaxNodeId = 31U;

void put_u8(std::vector<std::uint8_t>& out, std::uint8_t v) { out.push_back(v); }

void put_u16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
}

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFU));
}

void put_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFU));
}

void put_f64(std::vector<std::uint8_t>& out, double v) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u64(out, bits);
}

class Reader {
public:
    Reader(const std::uint8_t* data, std::size_t len) : data_(data), len_(len) {}
    [[nodiscard]] bool bytes(void* dst, std::size_t n) {
        if (pos_ + n > len_) return false;
        std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
        return true;
    }
    [[nodiscard]] bool u8(std::uint8_t& v) {
        if (pos_ + 1 > len_) return false;
        v = data_[pos_++];
        return true;
    }
    [[nodiscard]] bool u16(std::uint16_t& v) {
        if (pos_ + 2 > len_) return false;
        v = static_cast<std::uint16_t>(data_[pos_] | (data_[pos_ + 1] << 8));
        pos_ += 2;
        return true;
    }
    [[nodiscard]] bool u32(std::uint32_t& v) {
        if (pos_ + 4 > len_) return false;
        v = 0;
        for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(data_[pos_ + i]) << (8 * i);
        pos_ += 4;
        return true;
    }
    [[nodiscard]] bool u64(std::uint64_t& v) {
        if (pos_ + 8 > len_) return false;
        v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(data_[pos_ + i]) << (8 * i);
        pos_ += 8;
        return true;
    }
    [[nodiscard]] bool f64(double& v) {
        std::uint64_t bits = 0;
        if (!u64(bits)) return false;
        std::memcpy(&v, &bits, sizeof(v));
        return true;
    }
    [[nodiscard]] std::size_t remaining() const noexcept { return len_ - pos_; }

private:
    const std::uint8_t* data_;
    std::size_t len_;
    std::size_t pos_ = 0;
};

}  // namespace

std::vector<std::uint8_t> encode_pp_hello(const PpHellow& hello) {
    std::vector<std::uint8_t> out;
    out.reserve(256);
    out.insert(out.end(), kMagic, kMagic + sizeof(kMagic));
    put_u16(out, kPpHelloVersion);

    const auto contract_bytes = encode_stage_contract(hello.contract);
    put_u16(out, static_cast<std::uint16_t>(contract_bytes.size()));
    out.insert(out.end(), contract_bytes.begin(), contract_bytes.end());

    const auto node_len = static_cast<std::uint8_t>(
        std::min<std::size_t>(hello.node.node_id.size(), kMaxNodeId));
    put_u8(out, node_len);
    out.insert(out.end(), hello.node.node_id.begin(),
               hello.node.node_id.begin() + node_len);
    put_u64(out, hello.node.usable_memory_bytes);
    put_u64(out, hello.node.vram_budget_bytes);
    put_f64(out, hello.node.layer_ms);
    put_f64(out, hello.node.lm_head_ms);
    put_u64(out, hello.node.vocab_bytes);
    put_u32(out, hello.node.max_concurrency);
    put_u32(out, hello.node.wire_flags);
    put_u32(out, static_cast<std::uint32_t>(hello.node.backend));

    put_f64(out, hello.link.decode_rtt_ms);
    put_f64(out, hello.link.decode_bytes_per_token);
    put_f64(out, hello.link.decode_bw_bytes_per_ms);
    put_f64(out, hello.link.prefill_bytes);
    put_f64(out, hello.link.prefill_bw_bytes_per_ms);
    put_f64(out, hello.link.embed_ms);

    put_u32(out, hello.policy);
    put_u32(out, static_cast<std::uint32_t>(hello.requested_split));
    put_u32(out, hello.total_layers);
    return out;
}

bool decode_pp_hello(const std::uint8_t* data, std::size_t len, PpHellow& out) noexcept {
    if (!data) return false;
    Reader r(data, len);
    char magic[4] = {};
    if (!r.bytes(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        return false;
    }
    std::uint16_t version = 0;
    if (!r.u16(version) || version != kPpHelloVersion) return false;

    std::uint16_t contract_len = 0;
    if (!r.u16(contract_len) || contract_len > r.remaining()) return false;
    std::vector<std::uint8_t> contract_bytes(contract_len);
    if (contract_len > 0U && !r.bytes(contract_bytes.data(), contract_len)) return false;

    PpHellow hello{};
    if (!decode_stage_contract(contract_bytes.data(), contract_bytes.size(), hello.contract)) {
        return false;
    }

    std::uint8_t node_len = 0;
    if (!r.u8(node_len) || node_len > kMaxNodeId || node_len > r.remaining()) return false;
    hello.node.node_id.resize(node_len);
    if (node_len > 0U && !r.bytes(hello.node.node_id.data(), node_len)) return false;

    if (!r.u64(hello.node.usable_memory_bytes) || !r.u64(hello.node.vram_budget_bytes) ||
        !r.f64(hello.node.layer_ms) || !r.f64(hello.node.lm_head_ms) ||
        !r.u64(hello.node.vocab_bytes) || !r.u32(hello.node.max_concurrency) ||
        !r.u32(hello.node.wire_flags)) {
        return false;
    }
    std::uint32_t backend = 0;
    if (!r.u32(backend) || backend > static_cast<std::uint32_t>(PpBackendKind::Cuda)) return false;
    hello.node.backend = static_cast<PpBackendKind>(backend);

    if (!r.f64(hello.link.decode_rtt_ms) || !r.f64(hello.link.decode_bytes_per_token) ||
        !r.f64(hello.link.decode_bw_bytes_per_ms) || !r.f64(hello.link.prefill_bytes) ||
        !r.f64(hello.link.prefill_bw_bytes_per_ms) || !r.f64(hello.link.embed_ms)) {
        return false;
    }

    std::uint32_t split = 0;
    if (!r.u32(hello.policy) || !r.u32(split) || !r.u32(hello.total_layers)) return false;
    if (hello.policy > 1U) return false;
    hello.requested_split = static_cast<std::int32_t>(split);
    if (r.remaining() != 0U) return false;
    if (hello.node.layer_ms <= 0.0 || hello.node.lm_head_ms < 0.0 ||
        hello.link.decode_bw_bytes_per_ms <= 0.0 || hello.link.prefill_bw_bytes_per_ms <= 0.0) {
        return false;
    }
    out = std::move(hello);
    return true;
}

}  // namespace udf::core
