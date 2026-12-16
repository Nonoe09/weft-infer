#include "udf/core/hf_model_loader.hpp"

#include <cctype>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace udf::core {

namespace {

struct HfJsonVal {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::int64_t int_val = 0;
    std::string str_val;
    std::vector<HfJsonVal> arr_val;
    std::unordered_map<std::string, std::unique_ptr<HfJsonVal>> obj_val;
};

class HfJsonParser {
public:
    explicit HfJsonParser(std::string_view src) : s_(src) {}

    bool parse(HfJsonVal& out) {
        skip_ws();
        if (!parse_value(out)) {
            return false;
        }
        skip_ws();
        return pos_ == s_.size();
    }

private:
    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool parse_value(HfJsonVal& out) {
        skip_ws();
        if (pos_ >= s_.size()) {
            return false;
        }
        const char ch = s_[pos_];
        if (ch == '{') return parse_object(out);
        if (ch == '[') return parse_array(out);
        if (ch == '"') {
            out.kind = HfJsonVal::Kind::String;
            return parse_string(out.str_val);
        }
        if (ch == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out.kind = HfJsonVal::Kind::Bool;
            out.bool_val = true;
            return true;
        }
        if (ch == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out.kind = HfJsonVal::Kind::Bool;
            out.bool_val = false;
            return true;
        }
        if (ch == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out.kind = HfJsonVal::Kind::Null;
            return true;
        }
        if (ch == '-' || std::isdigit(static_cast<unsigned char>(ch))) {
            return parse_number(out);
        }
        return false;
    }

    bool parse_object(HfJsonVal& out) {
        out.kind = HfJsonVal::Kind::Object;
        ++pos_;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_ws();
            std::string k;
            if (pos_ >= s_.size() || s_[pos_] != '"' || !parse_string(k)) {
                return false;
            }
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                return false;
            }
            ++pos_;
            auto v = std::make_unique<HfJsonVal>();
            if (!parse_value(*v)) {
                return false;
            }
            out.obj_val.emplace(std::move(k), std::move(v));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
    }

    bool parse_array(HfJsonVal& out) {
        out.kind = HfJsonVal::Kind::Array;
        ++pos_;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            HfJsonVal v;
            if (!parse_value(v)) return false;
            out.arr_val.push_back(std::move(v));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
    }

    bool parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return false;
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(HfJsonVal& out) {
        const std::size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        bool is_float = false;
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (std::isdigit(static_cast<unsigned char>(c))) {
                ++pos_;
            } else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
                if (c == '+' || c == '-') {
                    const char prev = s_[pos_ - 1];
                    if (prev != 'e' && prev != 'E') break;
                }
                is_float = true;
                ++pos_;
            } else {
                break;
            }
        }
        if (pos_ == start) return false;
        const std::string token(s_.substr(start, pos_ - start));
        out.kind = HfJsonVal::Kind::Number;
        out.num_val = std::strtod(token.c_str(), nullptr);
        out.int_val = is_float ? static_cast<std::int64_t>(out.num_val)
                               : std::strtoll(token.c_str(), nullptr, 10);
        return true;
    }

    std::string_view s_;
    std::size_t pos_ = 0;
};

const HfJsonVal* find_obj(const HfJsonVal& obj, const std::string& key) {
    if (obj.kind != HfJsonVal::Kind::Object) return nullptr;
    const auto it = obj.obj_val.find(key);
    return (it == obj.obj_val.end()) ? nullptr : it->second.get();
}

std::uint32_t get_u32(const HfJsonVal& obj, const std::string& key, std::uint32_t def) {
    if (const auto* v = find_obj(obj, key); v && v->kind == HfJsonVal::Kind::Number) {
        return static_cast<std::uint32_t>(v->int_val);
    }
    return def;
}

float get_f32(const HfJsonVal& obj, const std::string& key, float def) {
    if (const auto* v = find_obj(obj, key); v && v->kind == HfJsonVal::Kind::Number) {
        return static_cast<float>(v->num_val);
    }
    return def;
}

bool get_bool(const HfJsonVal& obj, const std::string& key, bool def) {
    if (const auto* v = find_obj(obj, key); v && v->kind == HfJsonVal::Kind::Bool) {
        return v->bool_val;
    }
    return def;
}

std::string get_str(const HfJsonVal& obj, const std::string& key, std::string def) {
    if (const auto* v = find_obj(obj, key); v && v->kind == HfJsonVal::Kind::String) {
        return v->str_val;
    }
    return def;
}

} // namespace

Status parse_hf_config_json(std::string_view json_text,
                            ModelConfig& out_cfg,
                            HfQuantMetadata& out_quant) {
    HfJsonVal root;
    HfJsonParser parser(json_text);
    if (!parser.parse(root) || root.kind != HfJsonVal::Kind::Object) {
        return Status::InvalidArgument("Malformed HuggingFace config.json");
    }

    out_cfg = ModelConfig{};
    out_quant = HfQuantMetadata{};

    const std::string model_type = get_str(root, "model_type", "qwen2");
    out_cfg.model_name = model_type;
    if (model_type == "qwen3_moe" || model_type == "qwen2_moe" || model_type == "mixtral") {
        out_cfg.arch = ModelArchKind::SparseMoE;
    } else if (model_type == "qwen2" || model_type == "qwen3" || model_type == "llama" ||
               model_type == "mistral") {
        out_cfg.arch = ModelArchKind::Dense;
    } else {
        return Status::NotSupported("Unsupported HuggingFace model_type: " + model_type);
    }

    out_cfg.vocab_size = get_u32(root, "vocab_size", 151936);
    out_cfg.hidden_size = get_u32(root, "hidden_size", 0);
    out_cfg.intermediate_size = get_u32(root, "intermediate_size", 0);
    out_cfg.num_hidden_layers = get_u32(root, "num_hidden_layers", 0);
    out_cfg.num_attention_heads = get_u32(root, "num_attention_heads", 0);
    out_cfg.num_key_value_heads = get_u32(root, "num_key_value_heads", out_cfg.num_attention_heads);

    if (out_cfg.num_attention_heads > 0 && out_cfg.hidden_size > 0) {
        out_cfg.head_dim = get_u32(root, "head_dim", out_cfg.hidden_size / out_cfg.num_attention_heads);
    }

    out_cfg.rms_norm_eps = get_f32(root, "rms_norm_eps", 1e-6f);
    out_cfg.rope_theta = get_f32(root, "rope_theta", 1000000.0f);
    out_cfg.max_position_embeddings = get_u32(root, "max_position_embeddings", 32768);
    out_cfg.tie_word_embeddings = get_bool(root, "tie_word_embeddings", false);

    if (model_type == "qwen2" || model_type == "qwen2_moe") {
        out_cfg.use_qkv_bias = get_bool(root, "attention_bias", true);
        out_cfg.use_qk_norm = false;
    } else if (model_type == "qwen3" || model_type == "qwen3_moe") {
        out_cfg.use_qkv_bias = get_bool(root, "attention_bias", false);
        out_cfg.use_qk_norm = true;
    } else {
        // Llama 3 / Mistral / Mixtral: no QKV bias, no QK-norm.
        out_cfg.use_qkv_bias = get_bool(root, "attention_bias", false);
        out_cfg.use_qk_norm = false;
    }

    // RoPE scaling: Llama 3.1/3.3 use the piecewise "llama3" variant.
    if (const auto* rs = find_obj(root, "rope_scaling");
        rs && rs->kind == HfJsonVal::Kind::Object) {
        const std::string rope_type = get_str(*rs, "rope_type", get_str(*rs, "type", ""));
        if (rope_type == "llama3") {
            out_cfg.rope_scaling.kind = RopeScalingKind::Llama3;
            out_cfg.rope_scaling.factor = get_f32(*rs, "factor", 8.0f);
            out_cfg.rope_scaling.low_freq_factor = get_f32(*rs, "low_freq_factor", 1.0f);
            out_cfg.rope_scaling.high_freq_factor = get_f32(*rs, "high_freq_factor", 4.0f);
            out_cfg.rope_scaling.original_max_position_embeddings =
                get_u32(*rs, "original_max_position_embeddings", 8192);
        } else if (rope_type == "linear" || rope_type == "yarn") {
            out_cfg.rope_scaling.kind =
                rope_type == "linear" ? RopeScalingKind::Linear : RopeScalingKind::Yarn;
            out_cfg.rope_scaling.factor = get_f32(*rs, "factor", 2.0f);
            out_cfg.rope_scaling.beta_fast = get_f32(*rs, "beta_fast", 32.0f);
            out_cfg.rope_scaling.beta_slow = get_f32(*rs, "beta_slow", 1.0f);
            out_cfg.rope_scaling.original_max_position_embeddings =
                get_u32(*rs, "original_max_position_embeddings",
                        out_cfg.max_position_embeddings);
        }
    }

    if (out_cfg.arch == ModelArchKind::SparseMoE) {
        out_cfg.num_experts =
            get_u32(root, "num_experts", get_u32(root, "num_local_experts", 0));
        out_cfg.num_experts_per_tok = get_u32(root, "num_experts_per_tok", 0);
        // Mixtral reuses `intermediate_size` for the per-expert FFN width.
        out_cfg.moe_intermediate_size =
            get_u32(root, "moe_intermediate_size",
                    model_type == "mixtral" ? get_u32(root, "intermediate_size", 0) : 0);
        out_cfg.shared_expert_intermediate_size =
            get_u32(root, "shared_expert_intermediate_size", 0);
        out_cfg.norm_topk_prob = get_bool(root, "norm_topk_prob", true);
    }

    if (const auto* qc = find_obj(root, "quantization_config");
        qc && qc->kind == HfJsonVal::Kind::Object) {
        out_quant.quant_method = get_str(*qc, "quant_method", "");
        out_quant.bits = get_u32(*qc, "bits", 4);
        out_quant.group_size = get_u32(*qc, "group_size", 128);
        out_quant.zero_point = get_bool(*qc, "zero_point", true);
        out_quant.sym = get_bool(*qc, "sym", false);
        out_quant.desc_act = get_bool(*qc, "desc_act", false);

        if (out_quant.bits != 4) {
            return Status::NotSupported("Only 4-bit quantized checkpoints are supported in MVP");
        }
        out_cfg.group_size = out_quant.group_size;
        if (out_quant.quant_method == "awq") {
            out_cfg.quant_zero_mode = QuantZeroMode::AsymmetricPerGroup;
        } else if (out_quant.quant_method == "gptq") {
            if (out_quant.desc_act) {
                return Status::NotSupported(
                    "GPTQ checkpoints with desc_act=true are not supported in MVP");
            }
            out_cfg.quant_zero_mode =
                out_quant.sym ? QuantZeroMode::Symmetric8 : QuantZeroMode::AsymmetricPerGroup;
        }
    }

    return validate_model_config(out_cfg);
}

HfModelLoader::HfModelLoader(ByteRegionOpener opener)
    : opener_(opener), weights_(std::move(opener)) {}

Status HfModelLoader::open(const std::string& model_dir) {
    if (!opener_) {
        return Status::InvalidArgument("ByteRegionOpener callback must not be null");
    }
    const std::string sep =
        (!model_dir.empty() && (model_dir.back() == '/' || model_dir.back() == '\\')) ? "" : "/";
    const std::string cfg_path = model_dir + sep + "config.json";

    auto cfg_reg = opener_(cfg_path);
    if (!cfg_reg.ok()) {
        return cfg_reg.status();
    }
    const std::string_view cfg_view(
        reinterpret_cast<const char*>(cfg_reg.value()->data()), cfg_reg.value()->size());
    if (auto st = parse_hf_config_json(cfg_view, config_, quant_); !st.ok()) {
        return st;
    }

    if (auto st = weights_.open(model_dir); !st.ok()) {
        return st;
    }

    // Refine architectural flags from actual Safetensors weight tensors.
    if (config_.num_hidden_layers > 0) {
        const std::string p0 = "model.layers.0.self_attn.";
        config_.use_qkv_bias = (weights_.find_tensor(p0 + "q_proj.bias") != nullptr);
        config_.use_qk_norm = (weights_.find_tensor(p0 + "q_norm.weight") != nullptr &&
                               weights_.find_tensor(p0 + "k_norm.weight") != nullptr);
        // `tie_word_embeddings` is authoritative: an untied model that ships no
        // lm_head.weight is a broken checkpoint, never a silently tied one.
        // apply_layer_slice() and the backends reject it explicitly.
        if (config_.arch == ModelArchKind::SparseMoE &&
            weights_.find_tensor("model.layers.0.mlp.shared_expert.gate_proj.qweight") == nullptr) {
            config_.shared_expert_intermediate_size = 0;
        }
    }

    return validate_model_config(config_);
}


Status HfModelLoader::apply_layer_slice(const LayerSliceSpec& spec) {
    if (spec.stage_end <= spec.stage_begin) {
        return Status::InvalidArgument("Layer slice is empty");
    }
    if (spec.stage_end > config_.num_hidden_layers) {
        return Status::InvalidArgument("Layer slice exceeds the model depth");
    }

    const bool have_embed = weights_.find_tensor("model.embed_tokens.weight") != nullptr;
    const bool have_lm_head = weights_.find_tensor("lm_head.weight") != nullptr;
    bool load_embed = spec.load_embed;
    bool load_lm_head = spec.load_lm_head;

    if (load_lm_head) {
        if (have_lm_head) {
            // Untied model with an explicit head: nothing else to fetch.
        } else if (config_.tie_word_embeddings) {
            // Tied model: the shared table must be materialised on this stage or
            // lm_head would have no weights at all.
            if (!have_embed) {
                return Status::NotFound(
                    "lm_head requested but neither lm_head.weight nor "
                    "model.embed_tokens.weight exists");
            }
            load_embed = true;
        } else {
            return Status::NotFound(
                "lm_head requested but lm_head.weight is missing and embeddings are "
                "not tied; refusing to alias silently");
        }
    }
    if (load_embed && !have_embed) {
        return Status::NotFound("model.embed_tokens.weight missing for this stage");
    }

    const std::uint32_t local_layers = spec.stage_end - spec.stage_begin;
    weights_.set_layer_slice(spec.stage_begin, local_layers, load_embed, load_lm_head);
    // Backends size their arenas / KV plans from num_hidden_layers, so it must
    // report the local count or a stage would reserve memory for foreign layers.
    config_.num_hidden_layers = local_layers;
    stage_begin_ = spec.stage_begin;
    local_layers_ = local_layers;
    load_embed_ = load_embed;
    load_lm_head_ = load_lm_head;
    return Status::Ok();
}

} // namespace udf::core
