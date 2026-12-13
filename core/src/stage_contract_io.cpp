#include "udf/core/stage_contract_io.hpp"

#include <algorithm>
#include <cstring>

#include "udf/core/cluster_protocol.hpp"
#include "udf/core/gguf_model.hpp"

namespace udf::core {
namespace {

constexpr char kMagic[4] = {'W', 'F', 'C', '1'};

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

class Reader {
public:
    Reader(const std::uint8_t* data, std::size_t len) : data_(data), len_(len) {}

    [[nodiscard]] bool bytes(void* dst, std::size_t n) {
        if (pos_ + n > len_) return false;
        std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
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
    [[nodiscard]] bool u8(std::uint8_t& v) {
        if (pos_ + 1 > len_) return false;
        v = data_[pos_];
        ++pos_;
        return true;
    }
    [[nodiscard]] std::size_t remaining() const noexcept { return len_ - pos_; }

private:
    const std::uint8_t* data_;
    std::size_t len_;
    std::size_t pos_ = 0;
};

std::array<std::uint8_t, 16> digest_prefix(const Sha256Digest& d) {
    std::array<std::uint8_t, 16> out{};
    std::memcpy(out.data(), d.data(), out.size());
    return out;
}

}  // namespace

std::vector<std::uint8_t> encode_stage_contract(const StageContract& contract) {
    std::vector<std::uint8_t> out;
    out.reserve(96);
    out.insert(out.end(), kMagic, kMagic + sizeof(kMagic));
    put_u16(out, kStageContractVersion);
    out.insert(out.end(), contract.model_digest.begin(), contract.model_digest.end());
    out.insert(out.end(), contract.tokenizer_digest.begin(), contract.tokenizer_digest.end());
    const std::uint8_t qlen =
        static_cast<std::uint8_t>(std::min<std::size_t>(contract.quant_method.size(), 31U));
    out.push_back(qlen);
    out.insert(out.end(), contract.quant_method.begin(),
               contract.quant_method.begin() + qlen);
    put_u32(out, contract.bits);
    put_u32(out, contract.group_size);
    put_u32(out, contract.wire_codec);
    put_u32(out, contract.hidden_size);
    put_u32(out, contract.total_layers);
    put_u32(out, contract.stage_begin);
    put_u32(out, contract.stage_end);
    return out;
}

bool decode_stage_contract(const std::uint8_t* data, std::size_t len,
                           StageContract& out) noexcept {
    if (!data) return false;
    Reader r(data, len);
    char magic[4] = {};
    if (!r.bytes(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        return false;
    }
    std::uint16_t version = 0;
    if (!r.u16(version) || version != kStageContractVersion) return false;

    StageContract c{};
    if (!r.bytes(c.model_digest.data(), c.model_digest.size())) return false;
    if (!r.bytes(c.tokenizer_digest.data(), c.tokenizer_digest.size())) return false;
    std::uint8_t qlen = 0;
    if (!r.u8(qlen) || qlen > 31U || qlen > r.remaining()) return false;
    std::vector<char> q(qlen);
    if (qlen > 0U && !r.bytes(q.data(), qlen)) return false;
    c.quant_method.assign(q.begin(), q.end());
    if (!r.u32(c.bits) || !r.u32(c.group_size) || !r.u32(c.wire_codec) ||
        !r.u32(c.hidden_size) || !r.u32(c.total_layers) || !r.u32(c.stage_begin) ||
        !r.u32(c.stage_end)) {
        return false;
    }
    if (r.remaining() != 0U) return false;
    if (c.stage_end < c.stage_begin || c.wire_codec == 0U || c.hidden_size == 0U) return false;
    out = std::move(c);
    return true;
}

std::array<std::uint8_t, 16> compute_model_digest(const ModelConfig& cfg,
                                                  const SafetensorsWeightLoader& weights) {
    std::vector<std::uint8_t> buf;
    buf.reserve(4096);
    const char tag[] = "weft-model-v1";
    buf.insert(buf.end(), tag, tag + sizeof(tag) - 1);
    put_u32(buf, static_cast<std::uint32_t>(cfg.arch));
    put_u32(buf, cfg.vocab_size);
    put_u32(buf, cfg.hidden_size);
    put_u32(buf, cfg.intermediate_size);
    put_u32(buf, cfg.num_hidden_layers);
    put_u32(buf, cfg.num_attention_heads);
    put_u32(buf, cfg.num_key_value_heads);
    put_u32(buf, cfg.head_dim);
    put_u32(buf, cfg.num_experts);
    put_u32(buf, cfg.num_experts_per_tok);
    put_u32(buf, cfg.moe_intermediate_size);
    put_u32(buf, cfg.group_size);
    put_u32(buf, static_cast<std::uint32_t>(cfg.quant_zero_mode));
    put_u16(buf, static_cast<std::uint16_t>(cfg.tie_word_embeddings ? 1 : 0));
    put_u16(buf, static_cast<std::uint16_t>(cfg.use_qkv_bias ? 1 : 0));
    put_u16(buf, static_cast<std::uint16_t>(cfg.use_qk_norm ? 1 : 0));

    // `list_tensors()` follows the header's JSON object iteration, which differs
    // between libc++ and libstdc++; sort canonically so both nodes hash the same
    // bytes for the same checkpoint.
    auto tensors = weights.list_tensors();
    std::sort(tensors.begin(), tensors.end(), [](const auto& a, const auto& b) {
        if (a.name != b.name) return a.name < b.name;
        if (a.dtype_name != b.dtype_name) return a.dtype_name < b.dtype_name;
        if (a.shape != b.shape) return a.shape < b.shape;
        return a.byte_size < b.byte_size;
    });
    for (const auto& t : tensors) {
        put_u16(buf, static_cast<std::uint16_t>(std::min<std::size_t>(t.name.size(), 0xFFFFU)));
        buf.insert(buf.end(), t.name.begin(), t.name.end());
        put_u16(buf, static_cast<std::uint16_t>(
                         std::min<std::size_t>(t.dtype_name.size(), 0xFFFFU)));
        buf.insert(buf.end(), t.dtype_name.begin(), t.dtype_name.end());
        put_u32(buf, static_cast<std::uint32_t>(t.shape.size()));
        for (auto d : t.shape) put_u64(buf, d);
        put_u64(buf, t.byte_size);
        put_u32(buf, static_cast<std::uint32_t>(t.source_format));
    }
    return digest_prefix(sha256(buf.data(), buf.size()));
}

std::array<std::uint8_t, 16> compute_model_digest(const ModelConfig& cfg,
                                                  const GgufModelLoader& loader) {
    std::vector<std::uint8_t> buf;
    buf.reserve(4096);
    const char tag[] = "weft-gguf-model-v1";
    buf.insert(buf.end(), tag, tag + sizeof(tag) - 1);
    put_u32(buf, static_cast<std::uint32_t>(cfg.arch));
    put_u32(buf, cfg.vocab_size);
    put_u32(buf, cfg.hidden_size);
    put_u32(buf, cfg.intermediate_size);
    put_u32(buf, cfg.num_hidden_layers);
    put_u32(buf, cfg.num_attention_heads);
    put_u32(buf, cfg.num_key_value_heads);
    put_u32(buf, cfg.head_dim);
    put_u32(buf, cfg.num_experts);
    put_u32(buf, cfg.num_experts_per_tok);
    put_u32(buf, cfg.moe_intermediate_size);
    put_u16(buf, static_cast<std::uint16_t>(cfg.tie_word_embeddings ? 1 : 0));
    put_u16(buf, static_cast<std::uint16_t>(cfg.use_qkv_bias ? 1 : 0));
    put_u16(buf, static_cast<std::uint16_t>(cfg.use_qk_norm ? 1 : 0));
    auto tensors = loader.reader().tensors();
    std::sort(tensors.begin(), tensors.end(), [](const auto& a, const auto& b) {
        if (a.name != b.name) return a.name < b.name;
        if (a.type != b.type) return a.type < b.type;
        if (a.dims != b.dims) return a.dims < b.dims;
        return a.byte_size < b.byte_size;
    });
    for (const auto& t : tensors) {
        put_u16(buf, static_cast<std::uint16_t>(std::min<std::size_t>(t.name.size(), 0xFFFFU)));
        buf.insert(buf.end(), t.name.begin(), t.name.end());
        put_u32(buf, static_cast<std::uint32_t>(t.type));
        put_u32(buf, t.n_dims);
        for (std::uint32_t i = 0; i < t.n_dims; ++i) put_u64(buf, t.dims[i]);
        put_u64(buf, t.byte_size);
    }
    return digest_prefix(sha256(buf.data(), buf.size()));
}

std::array<std::uint8_t, 16> compute_tokenizer_digest(std::string_view json) {
    if (json.empty()) return {};
    return digest_prefix(
        sha256(reinterpret_cast<const std::uint8_t*>(json.data()), json.size()));
}

}  // namespace udf::core
