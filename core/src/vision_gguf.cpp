#include "udf/core/vision.hpp"

#include <cmath>
#include <cstring>

#include "udf/core/gguf_quant.hpp"

namespace udf::core {

namespace {

bool meta_u32(const GgufReader& r, const char* key, std::uint32_t& out) {
    std::uint64_t v = 0;
    if (!r.meta_u64(key, v)) return false;
    out = static_cast<std::uint32_t>(v);
    return true;
}

bool load_dense_f32(const GgufReader& r, std::string_view name, std::size_t expected,
                    std::vector<float>& out) {
    const GgufTensorInfo* info = r.find_tensor(name);
    if (!info) return false;
    if (info->element_count != expected) return false;
    const std::uint8_t* data = r.tensor_data(*info);
    if (!data) return false;
    out.resize(expected);
    if (ggml_type_is_quantized(info->type) || info->type == GgmlType::F32 ||
        info->type == GgmlType::F16 || info->type == GgmlType::BF16) {
        return dequantize_row(info->type, data, out.data(), expected);
    }
    return false;
}

// GGUF 2-D tensor dims are [cols(in), rows(out)]; data is row-major [rows][cols].
bool load_f16_matrix(const GgufReader& r, std::string_view name, std::uint32_t rows,
                     std::uint32_t cols, VisionTensorF16& out) {
    const GgufTensorInfo* info = r.find_tensor(name);
    if (!info || info->n_dims != 2) return false;
    if (info->dims[0] != cols || info->dims[1] != rows) return false;
    const std::uint8_t* data = r.tensor_data(*info);
    if (!data) return false;
    out.rows = rows;
    out.cols = cols;
    out.data.assign(static_cast<std::size_t>(rows) * cols, 0);
    if (info->type == GgmlType::F16) {
        std::memcpy(out.data.data(), data, out.data.size() * sizeof(std::uint16_t));
        return true;
    }
    const std::size_t row_bytes = gguf_row_bytes(info->type, cols);
    if (row_bytes == 0) return false;
    std::vector<float> row_f32(cols);
    for (std::uint32_t r0 = 0; r0 < rows; ++r0) {
        if (!dequantize_row(info->type, data + static_cast<std::size_t>(r0) * row_bytes,
                            row_f32.data(), cols)) {
            return false;
        }
        std::uint16_t* dst = out.data.data() + static_cast<std::size_t>(r0) * cols;
        for (std::uint32_t c = 0; c < cols; ++c) dst[c] = gguf_f32_to_fp16(row_f32[c]);
    }
    return true;
}

bool load_vec(const GgufReader& r, std::string_view name, std::size_t expected,
              std::vector<float>& out) {
    const GgufTensorInfo* info = r.find_tensor(name);
    if (!info || info->element_count != expected) return false;
    const std::uint8_t* data = r.tensor_data(*info);
    if (!data) return false;
    out.resize(expected);
    return dequantize_row(info->type, data, out.data(), expected);
}

} // namespace

Status VisionModel::load_from_mmproj(const GgufReader& reader) {
    VisionConfig c;
    std::string projector;
    if (!reader.meta_string("clip.projector_type", projector) &&
        !reader.meta_string("general.projector_type", projector)) {
        return Status::InvalidArgument("mmproj is missing clip.projector_type");
    }
    if (projector.find("qwen2.5vl") == std::string::npos &&
        projector.find("qwen2_5vl") == std::string::npos && projector != "qwen2.5vl_merger") {
        return Status::NotSupported("Unsupported vision projector type: " + projector);
    }
    meta_u32(reader, "clip.vision.patch_size", c.patch_size);
    meta_u32(reader, "clip.vision.embedding_length", c.hidden_size);
    meta_u32(reader, "clip.vision.feed_forward_length", c.intermediate_size);
    meta_u32(reader, "clip.vision.block_count", c.num_layers);
    meta_u32(reader, "clip.vision.attention.head_count", c.num_heads);
    meta_u32(reader, "clip.vision.projection_dim", c.out_hidden_size);
    if (meta_u32(reader, "clip.vision.spatial_merge_size", c.spatial_merge_size)) {
        // explicit key when present
    }
    std::uint32_t n_wa = 0;
    const bool have_nwa = meta_u32(reader, "clip.vision.n_wa_pattern", n_wa) && n_wa > 0;
    std::uint32_t win = 0;
    if (meta_u32(reader, "clip.vision.window_size", win) && win > 0) {
        c.window_size = win;
    } else if (have_nwa) {
        c.window_size = n_wa * c.patch_size;
    }
    double f = 0.0;
    if (reader.meta_f64("clip.vision.attention.layer_norm_epsilon", f)) c.eps = static_cast<float>(f);
    if (reader.meta_f64("clip.vision.rope.freq_base", f)) c.rope_theta = static_cast<float>(f);
    bool use_silu = true;
    if (const auto* v = reader.find_meta("clip.use_silu"); v && v->type == GgufValueType::Bool)
        use_silu = v->b;
    c.use_silu = use_silu;
    if (const auto* mean = reader.find_meta("clip.vision.image_mean");
        mean && mean->type == GgufValueType::Array && mean->array.size() == 3) {
        for (int i = 0; i < 3; ++i) c.image_mean[i] = static_cast<float>(mean->array[i].as_f64());
    }
    if (const auto* sd = reader.find_meta("clip.vision.image_std");
        sd && sd->type == GgufValueType::Array && sd->array.size() == 3) {
        for (int i = 0; i < 3; ++i) c.image_std[i] = static_cast<float>(sd->array[i].as_f64());
    }
    if (const auto* full = reader.find_meta("clip.vision.fullatt_block_indexes");
        full && full->type == GgufValueType::Array) {
        for (const auto& v : full->array) c.fullatt_block_indexes.push_back(static_cast<std::uint32_t>(v.as_u64()));
    } else if (have_nwa) {
        for (std::uint32_t i = 0; i < c.num_layers; ++i)
            if (((i + 1U) % n_wa) == 0U) c.fullatt_block_indexes.push_back(i);
    }
    if (c.hidden_size == 0 || c.num_heads == 0 || c.num_layers == 0 || c.out_hidden_size == 0 ||
        c.hidden_size % c.num_heads != 0 || (c.hidden_size / c.num_heads) % 2 != 0) {
        return Status::InvalidArgument("mmproj vision config is incomplete or malformed");
    }
    cfg = c;
    layers.assign(c.num_layers, VisionLayerWeights{});

    const std::uint32_t p = c.patch_size;
    const std::uint32_t patch_in = 3U * p * p;
    std::vector<float> pe0, pe1;
    const std::size_t pe_elems = static_cast<std::size_t>(p) * p * 3U * c.hidden_size;
    if (!load_dense_f32(reader, "v.patch_embd.weight", pe_elems, pe0) ||
        !load_dense_f32(reader, "v.patch_embd.weight.1", pe_elems, pe1)) {
        return Status::InvalidArgument("mmproj is missing Conv3D patch_embd weights");
    }
    patch_w.rows = c.hidden_size;
    patch_w.cols = patch_in;
    patch_w.data.assign(static_cast<std::size_t>(c.hidden_size) * patch_in, 0);
    for (std::uint32_t o = 0; o < c.hidden_size; ++o) {
        for (std::uint32_t ch = 0; ch < 3; ++ch) {
            for (std::uint32_t ph = 0; ph < p; ++ph) {
                for (std::uint32_t pw = 0; pw < p; ++pw) {
                    const std::size_t src = (((static_cast<std::size_t>(o) * 3U + ch) * p + ph) * p + pw);
                    const std::size_t dst = static_cast<std::size_t>(o) * patch_in +
                                            ((static_cast<std::size_t>(ch) * p + ph) * p + pw);
                    patch_w.data[dst] = gguf_f32_to_fp16(pe0[src] + pe1[src]);
                }
            }
        }
    }
    pe0.clear();
    pe1.clear();

    const std::uint32_t H = c.hidden_size;
    for (std::uint32_t i = 0; i < c.num_layers; ++i) {
        const std::string base = "v.blk." + std::to_string(i) + ".";
        auto& lw = layers[i];
        if (!load_f16_matrix(reader, base + "attn_q.weight", H, H, lw.attn_q_w) ||
            !load_f16_matrix(reader, base + "attn_k.weight", H, H, lw.attn_k_w) ||
            !load_f16_matrix(reader, base + "attn_v.weight", H, H, lw.attn_v_w) ||
            !load_f16_matrix(reader, base + "attn_out.weight", H, H, lw.attn_out_w) ||
            !load_f16_matrix(reader, base + "ffn_gate.weight", c.intermediate_size, H, lw.ffn_gate_w) ||
            !load_f16_matrix(reader, base + "ffn_up.weight", c.intermediate_size, H, lw.ffn_up_w) ||
            !load_f16_matrix(reader, base + "ffn_down.weight", H, c.intermediate_size, lw.ffn_down_w)) {
            return Status::InvalidArgument("mmproj is missing vision block weights at layer " + std::to_string(i));
        }
        if (!load_vec(reader, base + "attn_q.bias", H, lw.attn_q_b) ||
            !load_vec(reader, base + "attn_k.bias", H, lw.attn_k_b) ||
            !load_vec(reader, base + "attn_v.bias", H, lw.attn_v_b) ||
            !load_vec(reader, base + "attn_out.bias", H, lw.attn_out_b) ||
            !load_vec(reader, base + "ffn_gate.bias", c.intermediate_size, lw.ffn_gate_b) ||
            !load_vec(reader, base + "ffn_up.bias", c.intermediate_size, lw.ffn_up_b) ||
            !load_vec(reader, base + "ffn_down.bias", H, lw.ffn_down_b) ||
            !load_vec(reader, base + "ln1.weight", H, lw.ln1_w) ||
            !load_vec(reader, base + "ln2.weight", H, lw.ln2_w)) {
            return Status::InvalidArgument("mmproj is missing vision block norms/biases at layer " + std::to_string(i));
        }
    }
    if (!load_vec(reader, "v.post_ln.weight", H, post_ln_w) ||
        !load_f16_matrix(reader, "mm.0.weight", c.merge_unit() * H, c.merge_unit() * H, mm0_w) ||
        !load_vec(reader, "mm.0.bias", c.merge_unit() * H, mm0_b) ||
        !load_f16_matrix(reader, "mm.2.weight", c.out_hidden_size, c.merge_unit() * H, mm2_w) ||
        !load_vec(reader, "mm.2.bias", c.out_hidden_size, mm2_b)) {
        return Status::InvalidArgument("mmproj is missing patch merger weights");
    }
    return Status::Ok();
}

} // namespace udf::core
