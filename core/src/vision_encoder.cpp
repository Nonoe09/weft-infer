#include "udf/core/vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "udf/core/gguf_quant.hpp"

namespace udf::core {

namespace {

float silu(float x) noexcept { return x / (1.0f + std::exp(-x)); }

// C[M,N] = A[M,K] (f32) * W[N,K]^T (f16) + bias[N] (f32, optional).
void gemm_f32_f16(const float* a, const VisionTensorF16& w, const std::vector<float>& bias,
                  float* c, std::uint32_t m) {
    const std::uint32_t n = w.rows;
    const std::uint32_t k = w.cols;
    std::vector<float> row(k);
    std::vector<float> acc(m);
    for (std::uint32_t j = 0; j < n; ++j) {
        const std::uint16_t* wr = w.data.data() + static_cast<std::size_t>(j) * k;
        for (std::uint32_t x = 0; x < k; ++x) row[x] = gguf_fp16_to_f32(wr[x]);
        std::fill(acc.begin(), acc.end(), bias.empty() ? 0.0f : bias[j]);
        for (std::uint32_t i = 0; i < m; ++i) {
            const float* ar = a + static_cast<std::size_t>(i) * k;
            float sum = 0.0f;
            for (std::uint32_t x = 0; x < k; ++x) sum += ar[x] * row[x];
            acc[i] += sum;
        }
        for (std::uint32_t i = 0; i < m; ++i) c[static_cast<std::size_t>(i) * n + j] = acc[i];
    }
}

void rmsnorm_rows(const float* x, const std::vector<float>& w, float eps, float* out,
                  std::uint32_t rows, std::uint32_t hidden) {
    for (std::uint32_t r = 0; r < rows; ++r) {
        const float* src = x + static_cast<std::size_t>(r) * hidden;
        float ss = 0.0f;
        for (std::uint32_t d = 0; d < hidden; ++d) ss += src[d] * src[d];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(hidden) + eps);
        float* dst = out + static_cast<std::size_t>(r) * hidden;
        for (std::uint32_t d = 0; d < hidden; ++d) dst[d] = src[d] * inv * w[d];
    }
}

void apply_vision_rope(float* head, const float* freqs, std::uint32_t head_dim) {
    const std::uint32_t half = head_dim / 2U;
    for (std::uint32_t d = 0; d < half; ++d) {
        const float angle = freqs[d];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = head[d];
        const float x1 = head[d + half];
        head[d] = x0 * c - x1 * s;
        head[d + half] = x1 * c + x0 * s;
    }
}

std::size_t find_segment(const std::vector<std::uint32_t>& cu, std::uint32_t token) {
    for (std::size_t i = 0; i + 1 < cu.size(); ++i) {
        if (token >= cu[i] && token < cu[i + 1]) return i;
    }
    return cu.size() >= 2 ? cu.size() - 2 : 0;
}

} // namespace

Status vision_encode_cpu(const VisionModel& model, const VisionImageInput& input,
                         std::vector<float>& out_features) {
    if (!model.is_valid() || input.grid.t == 0 || input.grid.h == 0 || input.grid.w == 0) {
        return Status::InvalidArgument("Invalid vision model or image grid");
    }
    const VisionConfig& cfg = model.cfg;
    const std::uint32_t H = cfg.hidden_size;
    const std::uint32_t hd = H / cfg.num_heads;
    const std::uint32_t n_patches = input.grid.t * input.grid.h * input.grid.w;
    const std::uint32_t unit = cfg.merge_unit();
    if (n_patches == 0 || n_patches % unit != 0) {
        return Status::InvalidArgument("Patch count is not divisible by spatial merge unit");
    }
    const std::uint32_t n_units = n_patches / unit;
    const std::uint32_t hidden_out = cfg.out_hidden_size;
    const VisionLayout lay = build_vision_layout(cfg, input.grid);
    if (lay.window_index.size() != n_units ||
        lay.rope_freqs.size() != static_cast<std::size_t>(n_patches) * (hd / 2U)) {
        return Status::InternalError("Vision layout mismatch");
    }

    // 1. Patch embedding (merged-grid order).
    std::vector<float> patch_emb(static_cast<std::size_t>(n_patches) * H);
    if (model.patch_w.rows != H || model.patch_w.cols != input.patches.size() / n_patches) {
        return Status::InvalidArgument("Patch embedding shape mismatch");
    }
    std::vector<float> prefill_w(static_cast<std::size_t>(H) * model.patch_w.cols);
    for (std::size_t i = 0; i < prefill_w.size(); ++i)
        prefill_w[i] = gguf_fp16_to_f32(model.patch_w.data[i]);
    for (std::uint32_t p = 0; p < n_patches; ++p) {
        const float* src = input.patches.data() + static_cast<std::size_t>(p) * model.patch_w.cols;
        float* dst = patch_emb.data() + static_cast<std::size_t>(p) * H;
        for (std::uint32_t o = 0; o < H; ++o) {
            const float* wr = prefill_w.data() + static_cast<std::size_t>(o) * model.patch_w.cols;
            float sum = 0.0f;
            for (std::uint32_t x = 0; x < model.patch_w.cols; ++x) sum += wr[x] * src[x];
            dst[o] = sum;
        }
    }
    prefill_w.clear();

    // 2. Reorder patches (at merged-unit granularity) into window order.
    std::vector<float> x(static_cast<std::size_t>(n_patches) * H);
    for (std::uint32_t wp = 0; wp < n_units; ++wp) {
        const std::uint32_t src_unit = lay.window_index[wp];
        std::memcpy(x.data() + static_cast<std::size_t>(wp) * unit * H,
                    patch_emb.data() + static_cast<std::size_t>(src_unit) * unit * H,
                    static_cast<std::size_t>(unit) * H * sizeof(float));
    }
    patch_emb.clear();

    std::vector<float> normed(static_cast<std::size_t>(n_patches) * H);
    std::vector<float> q(static_cast<std::size_t>(n_patches) * H);
    std::vector<float> k(static_cast<std::size_t>(n_patches) * H);
    std::vector<float> v(static_cast<std::size_t>(n_patches) * H);
    std::vector<float> attn(static_cast<std::size_t>(n_patches) * H);
    std::vector<float> proj(static_cast<std::size_t>(n_patches) * H);
    std::vector<float> gate(static_cast<std::size_t>(n_patches) * cfg.intermediate_size);
    std::vector<float> up(static_cast<std::size_t>(n_patches) * cfg.intermediate_size);
    std::vector<float> act(static_cast<std::size_t>(n_patches) * cfg.intermediate_size);
    std::vector<float> down(static_cast<std::size_t>(n_patches) * H);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    for (std::uint32_t layer_idx = 0; layer_idx < model.layers.size(); ++layer_idx) {
        const auto& lw = model.layers[layer_idx];
        rmsnorm_rows(x.data(), lw.ln1_w, cfg.eps, normed.data(), n_patches, H);
        gemm_f32_f16(normed.data(), lw.attn_q_w, lw.attn_q_b, q.data(), n_patches);
        gemm_f32_f16(normed.data(), lw.attn_k_w, lw.attn_k_b, k.data(), n_patches);
        gemm_f32_f16(normed.data(), lw.attn_v_w, lw.attn_v_b, v.data(), n_patches);
        for (std::uint32_t t = 0; t < n_patches; ++t) {
            const float* freqs = lay.rope_freqs.data() + static_cast<std::size_t>(t) * (hd / 2U);
            for (std::uint32_t h = 0; h < cfg.num_heads; ++h) {
                apply_vision_rope(q.data() + static_cast<std::size_t>(t) * H + h * hd, freqs, hd);
                apply_vision_rope(k.data() + static_cast<std::size_t>(t) * H + h * hd, freqs, hd);
            }
        }
        const bool fullatt = std::find(cfg.fullatt_block_indexes.begin(),
                                       cfg.fullatt_block_indexes.end(),
                                       layer_idx) != cfg.fullatt_block_indexes.end();
        const auto& cu = fullatt ? lay.cu_seqlens : lay.cu_window_seqlens;
        std::vector<float> scores;
        for (std::uint32_t h = 0; h < cfg.num_heads; ++h) {
            for (std::uint32_t t = 0; t < n_patches; ++t) {
                const std::size_t seg = find_segment(cu, t);
                const std::uint32_t begin = cu[seg];
                const std::uint32_t end = cu[seg + 1];
                scores.resize(end - begin);
                float max_s = -1e30f;
                const float* qh = q.data() + static_cast<std::size_t>(t) * H + h * hd;
                for (std::uint32_t s = begin; s < end; ++s) {
                    const float* kh = k.data() + static_cast<std::size_t>(s) * H + h * hd;
                    float dot = 0.0f;
                    for (std::uint32_t d = 0; d < hd; ++d) dot += qh[d] * kh[d];
                    const float sc = dot * scale;
                    scores[s - begin] = sc;
                    max_s = std::max(max_s, sc);
                }
                float denom = 0.0f;
                for (std::uint32_t s = begin; s < end; ++s) {
                    const float e = std::exp(scores[s - begin] - max_s);
                    scores[s - begin] = e;
                    denom += e;
                }
                float* oh = attn.data() + static_cast<std::size_t>(t) * H + h * hd;
                for (std::uint32_t d = 0; d < hd; ++d) oh[d] = 0.0f;
                const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
                for (std::uint32_t s = begin; s < end; ++s) {
                    const float p = scores[s - begin] * inv;
                    const float* vh = v.data() + static_cast<std::size_t>(s) * H + h * hd;
                    for (std::uint32_t d = 0; d < hd; ++d) oh[d] += p * vh[d];
                }
            }
        }
        gemm_f32_f16(attn.data(), lw.attn_out_w, lw.attn_out_b, proj.data(), n_patches);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
        rmsnorm_rows(x.data(), lw.ln2_w, cfg.eps, normed.data(), n_patches, H);
        gemm_f32_f16(normed.data(), lw.ffn_gate_w, lw.ffn_gate_b, gate.data(), n_patches);
        gemm_f32_f16(normed.data(), lw.ffn_up_w, lw.ffn_up_b, up.data(), n_patches);
        for (std::size_t i = 0; i < act.size(); ++i) act[i] = silu(gate[i]) * up[i];
        gemm_f32_f16(act.data(), lw.ffn_down_w, lw.ffn_down_b, down.data(), n_patches);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += down[i];
    }

    // 3. Patch merger.
    rmsnorm_rows(x.data(), model.post_ln_w, cfg.eps, normed.data(), n_patches, H);
    const std::uint32_t merged_in = unit * H;
    std::vector<float> merged_a(static_cast<std::size_t>(n_units) * merged_in);
    gemm_f32_f16(normed.data(), model.mm0_w, model.mm0_b, merged_a.data(), n_units);
    for (float& val : merged_a) {
        val = 0.5f * val * (1.0f + std::erf(val / std::sqrt(2.0f)));
    }
    std::vector<float> window_out(static_cast<std::size_t>(n_units) * hidden_out);
    gemm_f32_f16(merged_a.data(), model.mm2_w, model.mm2_b, window_out.data(), n_units);
    out_features.assign(static_cast<std::size_t>(n_units) * hidden_out, 0.0f);
    for (std::uint32_t orig = 0; orig < n_units; ++orig) {
        const std::uint32_t wp = lay.reverse_index[orig];
        std::memcpy(out_features.data() + static_cast<std::size_t>(orig) * hidden_out,
                    window_out.data() + static_cast<std::size_t>(wp) * hidden_out,
                    static_cast<std::size_t>(hidden_out) * sizeof(float));
    }
    return Status::Ok();
}

} // namespace udf::core
