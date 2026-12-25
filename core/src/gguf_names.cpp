#include "udf/core/gguf.hpp"

#include <string>

namespace udf::core {

namespace {

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

/// Splits `blk.<N>.<suffix>`; returns false for any other shape.
bool split_layer_name(std::string_view raw, std::uint32_t& layer, std::string_view& suffix) {
    constexpr std::string_view kPrefix = "blk.";
    if (!starts_with(raw, kPrefix)) {
        return false;
    }
    std::size_t pos = kPrefix.size();
    std::uint64_t value = 0;
    bool digits = false;
    while (pos < raw.size() && raw[pos] >= '0' && raw[pos] <= '9') {
        value = value * 10U + static_cast<std::uint64_t>(raw[pos] - '0');
        ++pos;
        digits = true;
        if (value > 0xFFFFU) {
            return false;
        }
    }
    if (!digits || pos >= raw.size() || raw[pos] != '.') {
        return false;
    }
    layer = static_cast<std::uint32_t>(value);
    suffix = raw.substr(pos + 1);
    return true;
}

std::string layer_prefix(std::uint32_t layer) {
    return "model.layers." + std::to_string(layer);
}

Status map_layer_suffix(std::uint32_t layer, std::string_view suffix, std::string& out) {
    const std::string lp = layer_prefix(layer);
    struct Mapping {
        std::string_view gguf;
        std::string_view internal;
    };
    // Kept explicit: every row is a promise the engine can execute, and an unknown
    // suffix must fail loudly rather than be guessed.
    static constexpr Mapping kDense[] = {
        {"attn_norm.weight", ".input_layernorm.weight"},
        {"ffn_norm.weight", ".post_attention_layernorm.weight"},
        {"post_attention_norm.weight", ".post_attention_layernorm.weight"},
        {"attn_q.weight", ".self_attn.q_proj.weight"},
        {"attn_q.bias", ".self_attn.q_proj.bias"},
        {"attn_k.weight", ".self_attn.k_proj.weight"},
        {"attn_k.bias", ".self_attn.k_proj.bias"},
        {"attn_v.weight", ".self_attn.v_proj.weight"},
        {"attn_v.bias", ".self_attn.v_proj.bias"},
        {"attn_o.weight", ".self_attn.o_proj.weight"},
        {"attn_o.bias", ".self_attn.o_proj.bias"},
        // Newer convert_hf_to_gguf.py spells the same tensor attn_output.
        {"attn_output.weight", ".self_attn.o_proj.weight"},
        {"attn_output.bias", ".self_attn.o_proj.bias"},
        {"attn_q_norm.weight", ".self_attn.q_norm.weight"},
        {"attn_k_norm.weight", ".self_attn.k_norm.weight"},
        // Linear recurrent (Gated DeltaNet / SSM) layer tensors.
        {"attn_qkv.weight", ".linear_attn.in_proj_qkv.weight"},
        {"attn_gate.weight", ".linear_attn.in_proj_z.weight"},
        {"ssm_alpha.weight", ".linear_attn.in_proj_a.weight"},
        {"ssm_beta.weight", ".linear_attn.in_proj_b.weight"},
        {"ssm_ba.weight", ".linear_attn.in_proj_ba.weight"},
        {"ssm_conv1d.weight", ".linear_attn.conv1d.weight"},
        {"ssm_a", ".linear_attn.A_log"},
        {"ssm_dt.bias", ".linear_attn.dt_bias"},
        {"ssm_norm.weight", ".linear_attn.norm.weight"},
        {"ssm_out.weight", ".linear_attn.out_proj.weight"},
        {"ffn_gate.weight", ".mlp.gate_proj.weight"},
        {"ffn_gate.bias", ".mlp.gate_proj.bias"},
        {"ffn_up.weight", ".mlp.up_proj.weight"},
        {"ffn_up.bias", ".mlp.up_proj.bias"},
        {"ffn_down.weight", ".mlp.down_proj.weight"},
        {"ffn_down.bias", ".mlp.down_proj.bias"},
        {"ffn_gate_inp.weight", ".mlp.gate.weight"},
        {"ffn_gate_shexp.weight", ".mlp.shared_expert.gate_proj.weight"},
        {"ffn_up_shexp.weight", ".mlp.shared_expert.up_proj.weight"},
        {"ffn_down_shexp.weight", ".mlp.shared_expert.down_proj.weight"},
        {"ffn_gate_inp_shexp.weight", ".mlp.shared_expert_gate.weight"},
    };
    for (const auto& row : kDense) {
        if (suffix == row.gguf) {
            out = lp + std::string(row.internal);
            return Status::Ok();
        }
    }
    // MoE experts are a single 3-D tensor. The canonical name keeps the expert
    // index as a template; `GgufModelLoader` slices it per expert on lookup.
    if (suffix == "ffn_gate_exps.weight") {
        out = lp + ".mlp.experts.gate_proj.weight";
        return Status::Ok();
    }
    if (suffix == "ffn_up_exps.weight") {
        out = lp + ".mlp.experts.up_proj.weight";
        return Status::Ok();
    }
    if (suffix == "ffn_down_exps.weight") {
        out = lp + ".mlp.experts.down_proj.weight";
        return Status::Ok();
    }
    return Status::NotSupported("Unknown GGUF tensor suffix '" + std::string(suffix) +
                                "' in blk." + std::to_string(layer));
}

} // namespace

bool is_gguf_non_lm_auxiliary_tensor(std::string_view raw) noexcept {
    return starts_with(raw, "v.") || starts_with(raw, "mm.") || starts_with(raw, "vision.");
}

bool parse_gguf_split_filename(std::string_view filename, GgufSplitFilename& out) noexcept {
    // Expected suffix pattern: -XXXXX-of-YYYYY.gguf (19 chars before end if suffix is ".gguf")
    constexpr std::string_view kGgufExt = ".gguf";
    if (filename.size() < 19U + kGgufExt.size()) {
        return false;
    }
    if (filename.substr(filename.size() - kGgufExt.size()) != kGgufExt) {
        return false;
    }
    const std::size_t stem_end = filename.size() - kGgufExt.size();
    // "-00001-of-00003" is 15 chars: '-' (1) + 5 digits + "-of-" (4) + 5 digits
    constexpr std::size_t kTagLen = 15;
    if (stem_end <= kTagLen) {
        return false;
    }
    const std::size_t tag_start = stem_end - kTagLen;
    const std::string_view tag = filename.substr(tag_start, kTagLen);
    if (tag[0] != '-' || tag.substr(6, 4) != "-of-") {
        return false;
    }
    auto parse_5 = [](std::string_view s, std::uint32_t& val) noexcept -> bool {
        if (s.size() != 5) return false;
        std::uint32_t v = 0;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
            v = v * 10U + static_cast<std::uint32_t>(c - '0');
        }
        val = v;
        return true;
    };
    std::uint32_t idx = 0;
    std::uint32_t cnt = 0;
    if (!parse_5(tag.substr(1, 5), idx) || !parse_5(tag.substr(10, 5), cnt)) {
        return false;
    }
    if (cnt < 2 || idx == 0 || idx > cnt) {
        return false;
    }
    out.prefix = std::string(filename.substr(0, tag_start));
    out.index_1based = idx;
    out.count = cnt;
    out.suffix = std::string(kGgufExt);
    return true;
}

std::string format_gguf_split_filename(const GgufSplitFilename& info,
                                       std::uint32_t index_1based) {
    char buf[32];
    auto fmt5 = [](char* dst, std::uint32_t v) {
        for (int i = 4; i >= 0; --i) {
            dst[i] = static_cast<char>('0' + (v % 10U));
            v /= 10U;
        }
    };
    buf[0] = '-';
    fmt5(buf + 1, index_1based);
    buf[6] = '-';
    buf[7] = 'o';
    buf[8] = 'f';
    buf[9] = '-';
    fmt5(buf + 10, info.count);
    buf[15] = '\0';
    return info.prefix + buf + info.suffix;
}

Status normalize_gguf_tensor_name(std::string_view raw, std::string& out) {
    out.clear();
    if (raw == "token_embd.weight") {
        out = "model.embed_tokens.weight";
        return Status::Ok();
    }
    if (raw == "output_norm.weight") {
        out = "model.norm.weight";
        return Status::Ok();
    }
    if (raw == "output.weight") {
        out = "lm_head.weight";
        return Status::Ok();
    }
    std::uint32_t layer = 0;
    std::string_view suffix;
    if (split_layer_name(raw, layer, suffix)) {
        return map_layer_suffix(layer, suffix, out);
    }
    return Status::NotSupported("Unknown GGUF tensor name '" + std::string(raw) + "'");
}

} // namespace udf::core
