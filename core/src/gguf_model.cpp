#include "udf/core/gguf_model.hpp"

#include <algorithm>
#include <limits>

#include "udf/core/gguf_quant.hpp"

namespace udf::core {

namespace {

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool parse_uint(std::string_view s, std::size_t& pos, std::uint32_t& out) noexcept {
    std::uint64_t value = 0;
    bool digits = false;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        value = value * 10U + static_cast<std::uint64_t>(s[pos] - '0');
        ++pos;
        digits = true;
        if (value > 0xFFFFU) {
            return false;
        }
    }
    out = static_cast<std::uint32_t>(value);
    return digits;
}

struct MetaView {
    const GgufReader& reader;
    std::string arch;

    std::uint64_t u64(std::string_view suffix, std::uint64_t fallback) const {
        std::uint64_t value = 0;
        const std::string key = arch.empty() ? std::string(suffix)
                                             : arch + "." + std::string(suffix);
        return reader.meta_u64(key, value) ? value : fallback;
    }
    double f64(std::string_view suffix, double fallback) const {
        double value = 0.0;
        const std::string key = arch.empty() ? std::string(suffix)
                                             : arch + "." + std::string(suffix);
        return reader.meta_f64(key, value) ? value : fallback;
    }
    std::string str(std::string_view suffix, std::string fallback) const {
        std::string value;
        const std::string key = arch.empty() ? std::string(suffix)
                                             : arch + "." + std::string(suffix);
        return reader.meta_string(key, value) ? value : std::move(fallback);
    }
};

} // namespace

Status GgufModelLoader::open(const std::uint8_t* data, std::size_t size) {
    tensors_.clear();
    normalized_.clear();
    name_to_idx_.clear();
    stage_begin_ = 0;
    sliced_ = false;
    load_embed_ = true;
    load_lm_head_ = true;
    total_layers_ = 0;
    skipped_aux_tensors_ = 0;

    if (auto st = reader_.open(data, size); !st.ok()) {
        return st;
    }
    return init_from_reader();
}

Status GgufModelLoader::open_sharded(const std::vector<GgufShardView>& shards,
                                     const std::vector<std::string>& shard_labels) {
    tensors_.clear();
    normalized_.clear();
    name_to_idx_.clear();
    stage_begin_ = 0;
    sliced_ = false;
    load_embed_ = true;
    load_lm_head_ = true;
    total_layers_ = 0;
    skipped_aux_tensors_ = 0;

    if (auto st = reader_.open_sharded(shards, shard_labels); !st.ok()) {
        return st;
    }
    return init_from_reader();
}

Status GgufModelLoader::init_from_reader() {
    if (!reader_.meta_string("general.architecture", architecture_) || architecture_.empty()) {
        return Status::InvalidArgument("GGUF is missing general.architecture");
    }

    const auto& raw_tensors = reader_.tensors();
    tensors_.reserve(raw_tensors.size());
    normalized_.reserve(raw_tensors.size());
    for (const auto& raw : raw_tensors) {
        if (is_gguf_non_lm_auxiliary_tensor(raw.name)) {
            ++skipped_aux_tensors_;
            continue;
        }
        std::string name;
        if (auto st = normalize_gguf_tensor_name(raw.name, name); !st.ok()) {
            return st;
        }
        if (!name_to_idx_.emplace(name, normalized_.size()).second) {
            return Status::InvalidArgument("GGUF has duplicate canonical tensor name '" + name +
                                           "'");
        }
        tensors_.push_back(raw);
        normalized_.push_back(std::move(name));
    }

    MetaView meta{reader_, architecture_};
    cfg_ = ModelConfig{};
    cfg_.model_name = architecture_;
    cfg_.num_hidden_layers = static_cast<std::uint32_t>(meta.u64("block_count", 0));
    cfg_.hidden_size = static_cast<std::uint32_t>(meta.u64("embedding_length", 0));
    cfg_.num_attention_heads = static_cast<std::uint32_t>(meta.u64("attention.head_count", 0));
    cfg_.num_key_value_heads = static_cast<std::uint32_t>(
        meta.u64("attention.head_count_kv", cfg_.num_attention_heads));
    cfg_.intermediate_size = static_cast<std::uint32_t>(meta.u64("feed_forward_length", 0));
    cfg_.rope_theta = static_cast<float>(meta.f64("rope.freq_base", 1000000.0));
    cfg_.rms_norm_eps =
        static_cast<float>(meta.f64("attention.layer_norm_rms_epsilon", 1e-6));
    cfg_.max_position_embeddings = static_cast<std::uint32_t>(meta.u64("context_length", 32768));
    cfg_.group_size = 32; // GGUF has no AWQ group; 32 keeps every realistic hidden width valid.

    if (cfg_.num_attention_heads != 0 && cfg_.hidden_size != 0) {
        cfg_.head_dim = cfg_.hidden_size / cfg_.num_attention_heads;
    }
    const auto key_length = static_cast<std::uint32_t>(meta.u64("attention.key_length", 0));
    if (key_length != 0) {
        cfg_.head_dim = key_length;
    }

    if (architecture_ == "mixtral" || architecture_ == "qwen2moe" ||
        architecture_ == "qwen3moe" || architecture_ == "qwen2_moe" ||
        architecture_ == "qwen3_moe") {
        cfg_.arch = ModelArchKind::SparseMoE;
        cfg_.num_experts = static_cast<std::uint32_t>(meta.u64("expert_count", 0));
        cfg_.num_experts_per_tok =
            static_cast<std::uint32_t>(meta.u64("expert_used_count", 0));
        // MoE GGUFs store the expert FFN width separately from the dense
        // feed_forward_length; accept both spellings and fall back to the dense
        // width only when the metadata is absent (older conversions).
        const std::uint32_t expert_ff = static_cast<std::uint32_t>(
            meta.u64("expert_feed_forward_length", 0));
        cfg_.moe_intermediate_size =
            expert_ff != 0U ? expert_ff : cfg_.intermediate_size;
        std::uint32_t shared_ff = static_cast<std::uint32_t>(
            meta.u64("expert_shared_feed_forward_length", 0));
        if (shared_ff == 0U) {
            shared_ff = static_cast<std::uint32_t>(
                meta.u64("shared_expert_feed_forward_length", 0));
        }
        cfg_.shared_expert_intermediate_size = shared_ff;
        cfg_.norm_topk_prob = true;
    } else {
        cfg_.arch = ModelArchKind::Dense;
    }

    // Vocabulary: the tokenizer array is authoritative; fall back to token_embd rows.
    if (const auto* tokens = reader_.find_meta("tokenizer.ggml.tokens");
        tokens && tokens->type == GgufValueType::Array) {
        cfg_.vocab_size = static_cast<std::uint32_t>(tokens->array.size());
    } else if (const auto* emb = find_raw("model.embed_tokens.weight");
               emb && emb->n_dims == 2) {
        cfg_.vocab_size = static_cast<std::uint32_t>(emb->dims[1]);
    }

    if (const auto* type = reader_.find_meta("rope.scaling.type");
        type && type->type == GgufValueType::String) {
        const std::string_view kind = type->as_string();
        if (kind == "llama3") {
            cfg_.rope_scaling.kind = RopeScalingKind::Llama3;
            cfg_.rope_scaling.factor = static_cast<float>(meta.f64("rope.scaling.factor", 8.0));
            cfg_.rope_scaling.low_freq_factor =
                static_cast<float>(meta.f64("rope.scaling.low_freq_factor", 1.0));
            cfg_.rope_scaling.high_freq_factor =
                static_cast<float>(meta.f64("rope.scaling.high_freq_factor", 4.0));
            cfg_.rope_scaling.original_max_position_embeddings = static_cast<std::uint32_t>(
                meta.u64("rope.scaling.original_context_length", 8192));
        } else if (kind == "linear" || kind == "yarn") {
            cfg_.rope_scaling.kind =
                kind == "linear" ? RopeScalingKind::Linear : RopeScalingKind::Yarn;
            cfg_.rope_scaling.factor = static_cast<float>(meta.f64("rope.scaling.factor", 2.0));
            cfg_.rope_scaling.beta_fast =
                static_cast<float>(meta.f64("rope.scaling.beta_fast", 32.0));
            cfg_.rope_scaling.beta_slow =
                static_cast<float>(meta.f64("rope.scaling.beta_slow", 1.0));
            cfg_.rope_scaling.original_max_position_embeddings = static_cast<std::uint32_t>(
                meta.u64("rope.scaling.original_context_length", cfg_.max_position_embeddings));
        } else if (!kind.empty() && kind != "none") {
            return Status::NotSupported("GGUF rope scaling '" + std::string(kind) +
                                        "' is not supported yet");
        }
    }

    if (const auto* sections = reader_.find_meta(architecture_ + ".rope.dimension_sections");
        sections && sections->type == GgufValueType::Array && sections->array.size() >= 3) {
        const std::uint32_t s0 = static_cast<std::uint32_t>(sections->array[0].as_u64());
        const std::uint32_t s1 = static_cast<std::uint32_t>(sections->array[1].as_u64());
        const std::uint32_t s2 = static_cast<std::uint32_t>(sections->array[2].as_u64());
        const std::uint32_t s3 = sections->array.size() >= 4
                                     ? static_cast<std::uint32_t>(sections->array[3].as_u64())
                                     : 0U;
        cfg_.rope_sections = {s0, s1, s2, s3};
        if (s0 + s1 + s2 == cfg_.head_dim / 2U && s0 > 0 && s1 > 0) {
            cfg_.use_mrope = true;
            cfg_.mrope_s0 = s0;
            cfg_.mrope_s1 = s1;
        }
    }

    // Hybrid linear-recurrent + full-attention metadata (generic prefix lookup).
    cfg_.full_attention_interval =
        static_cast<std::uint32_t>(meta.u64("full_attention_interval", 0));
    cfg_.ssm_conv_kernel = static_cast<std::uint32_t>(meta.u64("ssm.conv_kernel", 0));
    cfg_.ssm_state_size = static_cast<std::uint32_t>(meta.u64("ssm.state_size", 0));
    cfg_.ssm_group_count = static_cast<std::uint32_t>(meta.u64("ssm.group_count", 0));
    cfg_.ssm_time_step_rank = static_cast<std::uint32_t>(meta.u64("ssm.time_step_rank", 0));
    cfg_.ssm_inner_size = static_cast<std::uint32_t>(meta.u64("ssm.inner_size", 0));
    const std::uint32_t rope_dim = static_cast<std::uint32_t>(meta.u64("rope.dimension_count", 0));
    if (rope_dim > 0U && rope_dim < cfg_.head_dim) {
        cfg_.rotary_dim = rope_dim;
    }
    if (architecture_ == "qwen35" || architecture_ == "qwen35moe") {
        cfg_.rope_is_imrope = true;
    }

    // Inspect the first full-attention layer for qkv bias, qk norm, and gated Q output.
    const std::uint32_t first_attn_layer =
        cfg_.full_attention_interval > 0U ? (cfg_.full_attention_interval - 1U) : 0U;
    const std::string attn0 = "model.layers." + std::to_string(first_attn_layer) + ".self_attn.";
    cfg_.use_qkv_bias = find_raw(attn0 + "q_proj.bias") != nullptr;
    cfg_.use_qk_norm = find_raw(attn0 + "q_norm.weight") != nullptr &&
                       find_raw(attn0 + "k_norm.weight") != nullptr;
    if (const auto* q_info = find_raw(attn0 + "q_proj.weight"); q_info && q_info->n_dims == 2) {
        const std::uint64_t expected_q =
            static_cast<std::uint64_t>(cfg_.num_attention_heads) * cfg_.head_dim;
        if (q_info->dims[1] == 2ULL * expected_q) {
            cfg_.has_attn_output_gate = true;
        }
    }
    cfg_.tie_word_embeddings = find_raw("lm_head.weight") == nullptr &&
                               find_raw("model.embed_tokens.weight") != nullptr;

    total_layers_ = cfg_.num_hidden_layers;
    if (auto st = validate_model_config(cfg_); !st.ok()) {
        return st;
    }

    std::string tmpl;
    (void)reader_.meta_string("tokenizer.chat_template", tmpl);
    chat_kind_ = detect_chat_template(architecture_, tmpl);
    return Status::Ok();
}

const GgufTensorInfo* GgufModelLoader::find_raw(const std::string& normalized_name) const noexcept {
    const auto it = name_to_idx_.find(normalized_name);
    return it == name_to_idx_.end() ? nullptr : &tensors_[it->second];
}

std::string GgufModelLoader::remap_layer_name(std::string_view name) const {
    static constexpr std::string_view kPrefix = "model.layers.";
    if (!sliced_ || !starts_with(name, kPrefix)) {
        return std::string(name);
    }
    std::size_t pos = kPrefix.size();
    std::uint32_t local = 0;
    if (!parse_uint(name, pos, local) || pos >= name.size() || name[pos] != '.' ||
        local >= cfg_.num_hidden_layers) {
        return std::string(name);
    }
    return std::string(kPrefix) + std::to_string(stage_begin_ + local) +
           std::string(name.substr(pos));
}

const GgufTensorInfo* GgufModelLoader::find_expert_slice(const std::string& name) const {
    static constexpr std::string_view kPrefix = "model.layers.";
    static constexpr std::string_view kExperts = ".mlp.experts.";
    if (!starts_with(name, kPrefix)) {
        return nullptr;
    }
    const std::size_t exp_pos = name.find(kExperts);
    if (exp_pos == std::string::npos) {
        return nullptr;
    }
    std::size_t pos = exp_pos + kExperts.size();
    std::uint32_t expert = 0;
    if (!parse_uint(name, pos, expert) || pos >= name.size() || name[pos] != '.') {
        return nullptr;
    }
    const std::string_view proj = std::string_view(name).substr(pos + 1);
    if (proj != "gate_proj.weight" && proj != "up_proj.weight" &&
        proj != "down_proj.weight") {
        return nullptr;
    }
    const std::string base_name =
        name.substr(0, exp_pos) + std::string(kExperts) + std::string(proj);
    const GgufTensorInfo* base = find_raw(base_name);
    if (!base || base->n_dims != 3 || expert >= base->dims[2]) {
        return nullptr;
    }
    const std::size_t row_bytes = gguf_row_bytes(base->type, base->dims[0]);
    if (row_bytes == 0) {
        return nullptr;
    }
    const std::uint64_t slice_bytes = static_cast<std::uint64_t>(row_bytes) * base->dims[1];
    expert_tmp_ = *base;
    expert_tmp_.name = name;
    expert_tmp_.n_dims = 2;
    expert_tmp_.dims = {base->dims[0], base->dims[1], 0, 0};
    expert_tmp_.data_offset =
        base->data_offset + static_cast<std::uint64_t>(expert) * slice_bytes;
    expert_tmp_.element_count = base->dims[0] * base->dims[1];
    expert_tmp_.byte_size = slice_bytes;
    return &expert_tmp_;
}

const GgufTensorInfo* GgufModelLoader::find_tensor(const std::string& normalized_name) const {
    const std::string resolved = remap_layer_name(normalized_name);
    const auto it = name_to_idx_.find(resolved);
    if (it != name_to_idx_.end()) {
        return &tensors_[it->second];
    }
    return find_expert_slice(resolved);
}

GgufTensorInfo GgufModelLoader::tensor_info_or(const std::string& name, bool* found) const {
    const GgufTensorInfo* info = find_tensor(name);
    if (found) {
        *found = info != nullptr;
    }
    return info ? *info : GgufTensorInfo{};
}

Result<const std::uint8_t*> GgufModelLoader::tensor_view(const std::string& name,
                                                        GgufTensorInfo* out) const {
    const GgufTensorInfo* info = find_tensor(name);
    if (!info) {
        return Status::NotFound("GGUF tensor not found: " + name);
    }
    if (out) {
        *out = *info;
    }
    const std::uint8_t* ptr = reader_.tensor_data(*info);
    if (!ptr) {
        return Status::InvalidArgument("GGUF tensor byte range is outside the mapped file: " +
                                       name);
    }
    return ptr;
}

Status GgufModelLoader::apply_layer_slice(const LayerSliceSpec& spec) {
    if (spec.stage_end <= spec.stage_begin || spec.stage_end > total_layers_) {
        return Status::InvalidArgument("Layer slice is empty or exceeds the model depth");
    }
    const bool have_embed = find_raw("model.embed_tokens.weight") != nullptr;
    const bool have_lm_head = find_raw("lm_head.weight") != nullptr;
    bool load_embed = spec.load_embed;
    bool load_lm_head = spec.load_lm_head;
    if (load_lm_head) {
        if (have_lm_head) {
            // Explicit head wins.
        } else if (cfg_.tie_word_embeddings) {
            if (!have_embed) {
                return Status::NotFound(
                    "lm_head requested but the tied embedding table is missing");
            }
            load_embed = true;
        } else {
            return Status::NotFound(
                "lm_head requested but output.weight is missing on an untied model");
        }
    }
    if (load_embed && !have_embed) {
        return Status::NotFound("model.embed_tokens.weight is missing for this stage");
    }
    stage_begin_ = spec.stage_begin;
    sliced_ = true;
    load_embed_ = load_embed;
    load_lm_head_ = load_lm_head;
    cfg_.num_hidden_layers = spec.stage_end - spec.stage_begin;
    return Status::Ok();
}

Status GgufModelLoader::init_tokenizer(BpeTokenizer& out) const {
    std::string model;
    if (!reader_.meta_string("tokenizer.ggml.model", model)) {
        model.clear();
    }
    if (model == "llama" || model == "spm" || model == "t5" || model == "unigram") {
        return Status::NotSupported("GGUF tokenizer model '" + model +
                                    "' is SentencePiece/Unigram; only byte-level BPE "
                                    "(gpt2) is supported");
    }
    if (!model.empty() && model != "gpt2") {
        return Status::NotSupported("Unsupported GGUF tokenizer model '" + model + "'");
    }
    const auto* tokens = reader_.find_meta("tokenizer.ggml.tokens");
    if (!tokens || tokens->type != GgufValueType::Array ||
        tokens->array_type != GgufValueType::String) {
        return Status::InvalidArgument("GGUF is missing tokenizer.ggml.tokens");
    }
    std::vector<std::string> token_strings;
    token_strings.reserve(tokens->array.size());
    for (const auto& v : tokens->array) {
        if (v.type != GgufValueType::String) {
            return Status::InvalidArgument("tokenizer.ggml.tokens is not a string array");
        }
        token_strings.push_back(v.str);
    }

    std::vector<std::string> merges;
    if (const auto* m = reader_.find_meta("tokenizer.ggml.merges");
        m && m->type == GgufValueType::Array) {
        if (m->array_type != GgufValueType::String) {
            return Status::InvalidArgument("tokenizer.ggml.merges is not a string array");
        }
        merges.reserve(m->array.size());
        for (const auto& v : m->array) {
            merges.push_back(v.str);
        }
    }

    std::vector<std::int32_t> types;
    if (const auto* t = reader_.find_meta("tokenizer.ggml.token_type");
        t && t->type == GgufValueType::Array) {
        types.reserve(t->array.size());
        for (const auto& v : t->array) {
            types.push_back(static_cast<std::int32_t>(v.as_u64()));
        }
    }

    std::int32_t bos = -1;
    std::int32_t eos = -1;
    std::uint64_t id = 0;
    if (reader_.meta_u64("tokenizer.ggml.bos_token_id", id) && id < token_strings.size()) {
        bos = static_cast<std::int32_t>(id);
    }
    if (reader_.meta_u64("tokenizer.ggml.eos_token_id", id) && id < token_strings.size()) {
        eos = static_cast<std::int32_t>(id);
    }
    return out.load_from_gguf_vocab(token_strings, merges, types, bos, eos);
}

} // namespace udf::core
