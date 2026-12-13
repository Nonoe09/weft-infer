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
