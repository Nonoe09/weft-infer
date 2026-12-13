#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/paged_kv_layout.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/scratchpad.hpp"
#include "udf/pal/mapped_file.hpp"
#include "udf/pal/sys_probe.hpp"

// Global allocation hook used solely to verify zero heap allocations inside MvpEngine::step().
namespace {
thread_local bool t_track_allocs = false;
std::atomic<std::size_t> g_tracked_alloc_count{0};

struct AllocationScopeGuard {
    AllocationScopeGuard() {
        g_tracked_alloc_count.store(0, std::memory_order_relaxed);
        t_track_allocs = true;
    }
    ~AllocationScopeGuard() { t_track_allocs = false; }
    std::size_t count() const noexcept {
        return g_tracked_alloc_count.load(std::memory_order_relaxed);
    }
};
} // namespace

void* operator new(std::size_t sz) {
    if (t_track_allocs) {
        g_tracked_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

void* operator new[](std::size_t sz) {
    return ::operator new(sz);
}

void operator delete[](void* p) noexcept {
    std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept {
    std::free(p);
}

namespace {

// Deterministic LCG helper for reproducible synthetic tensor weights.
float deterministic_float(std::uint64_t& seed, float scale) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::int32_t centered = static_cast<std::int32_t>((seed >> 33) % 2001ULL) - 1000;
    return static_cast<float>(centered) * (scale / 1000.0f);
}

std::uint8_t deterministic_nibble(std::uint64_t& seed) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint8_t>((seed >> 32) & 0x0FU);
}

struct TensorBuilderEntry {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> bytes;
};

class SafetensorsFixtureWriter {
public:
    void add_f32(const std::string& name,
                 const std::vector<std::uint64_t>& shape,
                 const std::vector<float>& vals) {
        TensorBuilderEntry e;
        e.name = name;
        e.dtype = "F32";
        e.shape = shape;
        e.bytes.resize(vals.size() * sizeof(float));
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries_.push_back(std::move(e));
    }

    void add_f16(const std::string& name,
                 const std::vector<std::uint64_t>& shape,
                 const std::vector<std::uint16_t>& vals) {
        TensorBuilderEntry e;
        e.name = name;
        e.dtype = "F16";
        e.shape = shape;
        e.bytes.resize(vals.size() * sizeof(std::uint16_t));
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries_.push_back(std::move(e));
    }

    void add_i32(const std::string& name,
                 const std::vector<std::uint64_t>& shape,
                 const std::vector<std::int32_t>& vals) {
        TensorBuilderEntry e;
        e.name = name;
        e.dtype = "I32";
        e.shape = shape;
        e.bytes.resize(vals.size() * sizeof(std::int32_t));
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries_.push_back(std::move(e));
    }

    void write_file(const std::filesystem::path& path) const {
        std::ostringstream hdr;
        hdr << "{";
        std::uint64_t offset = 0;
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (i > 0) hdr << ",";
            hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
            for (std::size_t d = 0; d < e.shape.size(); ++d) {
                if (d > 0) hdr << ",";
                hdr << e.shape[d];
            }
            const std::uint64_t end_off = offset + e.bytes.size();
            hdr << "],\"data_offsets\":[" << offset << "," << end_off << "]}";
            offset = end_off;
        }
        hdr << "}";
        std::string hdr_str = hdr.str();
        while ((hdr_str.size() % 8) != 0) {
            hdr_str.push_back(' ');
        }
        const std::uint64_t hdr_len = hdr_str.size();

        std::ofstream ofs(path, std::ios::binary);
        assert(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
        for (const auto& e : entries_) {
            ofs.write(reinterpret_cast<const char*>(e.bytes.data()),
                      static_cast<std::streamsize>(e.bytes.size()));
        }
    }

private:
    std::vector<TensorBuilderEntry> entries_;
};

// Dequantized FP32 linear matrix [out_features, in_features] for independent oracle comparison.
struct OracleLinear {
    std::uint32_t in_f = 0;
    std::uint32_t out_f = 0;
    std::vector<float> weight; // [out_f, in_f]
    std::vector<float> bias;   // [out_f] or empty
};

OracleLinear add_quant_linear_to_fixture(SafetensorsFixtureWriter& fw,
                                         const std::string& prefix,
                                         std::uint32_t in_f,
                                         std::uint32_t out_f,
                                         std::uint32_t group_size,
                                         bool awq_mode,
                                         bool with_bias,
                                         std::uint64_t& seed) {
    const std::uint32_t groups = in_f / group_size;
    std::vector<std::uint8_t> raw_q(static_cast<std::size_t>(out_f) * in_f);
    std::vector<std::uint16_t> scales_f16(static_cast<std::size_t>(groups) * out_f);
    std::vector<std::uint8_t> zeros(static_cast<std::size_t>(groups) * out_f, 8);

    for (std::uint32_t n = 0; n < out_f; ++n) {
        for (std::uint32_t k = 0; k < in_f; ++k) {
            raw_q[static_cast<std::size_t>(n) * in_f + k] = deterministic_nibble(seed);
        }
    }
    for (std::uint32_t g = 0; g < groups; ++g) {
        for (std::uint32_t n = 0; n < out_f; ++n) {
            const float s = 0.02f + std::abs(deterministic_float(seed, 0.04f));
            scales_f16[static_cast<std::size_t>(g) * out_f + n] = udf::backends::f32_to_fp16_bits(s);
            if (awq_mode) {
                zeros[static_cast<std::size_t>(g) * out_f + n] =
                    static_cast<std::uint8_t>(4U + (deterministic_nibble(seed) % 9U));
            }
        }
    }

    OracleLinear oracle;
    oracle.in_f = in_f;
    oracle.out_f = out_f;
    oracle.weight.resize(static_cast<std::size_t>(out_f) * in_f);
    for (std::uint32_t n = 0; n < out_f; ++n) {
        for (std::uint32_t g = 0; g < groups; ++g) {
            const float sc =
                udf::backends::fp16_bits_to_f32(scales_f16[static_cast<std::size_t>(g) * out_f + n]);
            const int zp = zeros[static_cast<std::size_t>(g) * out_f + n];
            for (std::uint32_t k = 0; k < group_size; ++k) {
                const std::uint32_t col = g * group_size + k;
                const int q = raw_q[static_cast<std::size_t>(n) * in_f + col];
                oracle.weight[static_cast<std::size_t>(n) * in_f + col] =
                    static_cast<float>(q - zp) * sc;
            }
        }
    }

    fw.add_f16(prefix + ".scales", {groups, out_f}, scales_f16);

    if (awq_mode) {
        constexpr std::uint32_t kAwqRev[8] = {0, 4, 1, 5, 2, 6, 3, 7};
        const std::uint32_t n_packs = out_f / 8;
        std::vector<std::int32_t> qweight(static_cast<std::size_t>(in_f) * n_packs, 0);
        for (std::uint32_t k = 0; k < in_f; ++k) {
            for (std::uint32_t nb = 0; nb < n_packs; ++nb) {
                std::uint32_t word = 0;
                for (std::uint32_t c = 0; c < 8; ++c) {
                    const std::uint8_t q =
                        raw_q[static_cast<std::size_t>(nb * 8 + c) * in_f + k];
                    word |= (static_cast<std::uint32_t>(q & 0x0FU) << (kAwqRev[c] * 4U));
                }
                qweight[static_cast<std::size_t>(k) * n_packs + nb] = static_cast<std::int32_t>(word);
            }
        }
        std::vector<std::int32_t> qzeros(static_cast<std::size_t>(groups) * n_packs, 0);
        for (std::uint32_t g = 0; g < groups; ++g) {
            for (std::uint32_t nb = 0; nb < n_packs; ++nb) {
                std::uint32_t word = 0;
                for (std::uint32_t c = 0; c < 8; ++c) {
                    const std::uint8_t zp = zeros[static_cast<std::size_t>(g) * out_f + nb * 8 + c];
                    word |= (static_cast<std::uint32_t>(zp & 0x0FU) << (kAwqRev[c] * 4U));
                }
                qzeros[static_cast<std::size_t>(g) * n_packs + nb] = static_cast<std::int32_t>(word);
            }
        }
        fw.add_i32(prefix + ".qweight", {in_f, n_packs}, qweight);
        fw.add_i32(prefix + ".qzeros", {groups, n_packs}, qzeros);
    } else {
        const std::uint32_t k_packs = in_f / 8;
        std::vector<std::int32_t> qweight(static_cast<std::size_t>(k_packs) * out_f, 0);
        for (std::uint32_t kb = 0; kb < k_packs; ++kb) {
            for (std::uint32_t n = 0; n < out_f; ++n) {
                std::uint32_t word = 0;
                for (std::uint32_t j = 0; j < 8; ++j) {
                    const std::uint8_t q =
                        raw_q[static_cast<std::size_t>(n) * in_f + kb * 8 + j];
                    word |= (static_cast<std::uint32_t>(q & 0x0FU) << (j * 4U));
                }
                qweight[static_cast<std::size_t>(kb) * out_f + n] = static_cast<std::int32_t>(word);
            }
        }
        fw.add_i32(prefix + ".qweight", {k_packs, out_f}, qweight);
    }

    if (with_bias) {
        oracle.bias.resize(out_f);
        for (std::uint32_t n = 0; n < out_f; ++n) {
            oracle.bias[n] = deterministic_float(seed, 0.1f);
        }
        fw.add_f32(prefix + ".bias", {out_f}, oracle.bias);
    }
    return oracle;
}

struct OracleLayer {
    std::vector<float> input_norm;
    OracleLinear q_proj, k_proj, v_proj, o_proj;
    std::vector<float> q_norm, k_norm;
    std::vector<float> post_norm;
    OracleLinear gate_proj, up_proj, down_proj;
    std::vector<float> moe_router;
    struct Exp {
        OracleLinear gate_proj, up_proj, down_proj;
    };
    std::vector<Exp> experts;
};

struct OracleModel {
    udf::core::ModelConfig cfg;
    std::vector<float> embed_tokens;
    std::vector<OracleLayer> layers;
    std::vector<float> final_norm;
    std::vector<float> lm_head;
};

OracleModel build_synthetic_model(const std::filesystem::path& path,
                                  udf::core::ModelArchKind arch,
                                  bool awq_mode,
                                  bool use_qkv_bias,
                                  bool use_qk_norm,
                                  std::uint64_t seed) {
    OracleModel om;
    auto& cfg = om.cfg;
    cfg.arch = arch;
    cfg.vocab_size = 384;
    cfg.hidden_size = 256;
    cfg.intermediate_size = 512;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 64;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.0f;
    cfg.use_qkv_bias = use_qkv_bias;
    cfg.use_qk_norm = use_qk_norm;
    cfg.num_experts = (arch == udf::core::ModelArchKind::SparseMoE) ? 4 : 0;
    cfg.num_experts_per_tok = (arch == udf::core::ModelArchKind::SparseMoE) ? 2 : 0;
    cfg.moe_intermediate_size = (arch == udf::core::ModelArchKind::SparseMoE) ? 256 : 0;
    cfg.group_size = 128;
    cfg.quant_zero_mode = awq_mode ? udf::core::QuantZeroMode::AsymmetricPerGroup
                                   : udf::core::QuantZeroMode::Symmetric8;

    SafetensorsFixtureWriter fw;
    auto gen_vec = [&](std::size_t n, float scale) {
        std::vector<float> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = deterministic_float(seed, scale);
        return v;
    };
    auto gen_ones_perturbed = [&](std::size_t n) {
        std::vector<float> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = 1.0f + deterministic_float(seed, 0.1f);
        return v;
    };

    om.embed_tokens = gen_vec(static_cast<std::size_t>(cfg.vocab_size) * cfg.hidden_size, 0.5f);
    om.final_norm = gen_ones_perturbed(cfg.hidden_size);
    om.lm_head = gen_vec(static_cast<std::size_t>(cfg.vocab_size) * cfg.hidden_size, 0.25f);
    fw.add_f32("model.embed_tokens.weight", {cfg.vocab_size, cfg.hidden_size}, om.embed_tokens);
    fw.add_f32("model.norm.weight", {cfg.hidden_size}, om.final_norm);
    fw.add_f32("lm_head.weight", {cfg.vocab_size, cfg.hidden_size}, om.lm_head);

    const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
    const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    om.layers.resize(cfg.num_hidden_layers);
    for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string lp = "model.layers." + std::to_string(l);
        auto& ol = om.layers[l];
        ol.input_norm = gen_ones_perturbed(cfg.hidden_size);
        ol.post_norm = gen_ones_perturbed(cfg.hidden_size);
        fw.add_f32(lp + ".input_layernorm.weight", {cfg.hidden_size}, ol.input_norm);
        fw.add_f32(lp + ".post_attention_layernorm.weight", {cfg.hidden_size}, ol.post_norm);

        ol.q_proj = add_quant_linear_to_fixture(
            fw, lp + ".self_attn.q_proj", cfg.hidden_size, q_dim, 128, awq_mode, use_qkv_bias, seed);
        ol.k_proj = add_quant_linear_to_fixture(
            fw, lp + ".self_attn.k_proj", cfg.hidden_size, kv_dim, 128, awq_mode, use_qkv_bias, seed);
        ol.v_proj = add_quant_linear_to_fixture(
            fw, lp + ".self_attn.v_proj", cfg.hidden_size, kv_dim, 128, awq_mode, use_qkv_bias, seed);
        ol.o_proj = add_quant_linear_to_fixture(
            fw, lp + ".self_attn.o_proj", q_dim, cfg.hidden_size, 128, awq_mode, false, seed);

        if (use_qk_norm) {
            ol.q_norm = gen_ones_perturbed(cfg.head_dim);
            ol.k_norm = gen_ones_perturbed(cfg.head_dim);
            fw.add_f32(lp + ".self_attn.q_norm.weight", {cfg.head_dim}, ol.q_norm);
            fw.add_f32(lp + ".self_attn.k_norm.weight", {cfg.head_dim}, ol.k_norm);
        }

        if (arch == udf::core::ModelArchKind::Dense) {
            ol.gate_proj = add_quant_linear_to_fixture(
                fw, lp + ".mlp.gate_proj", cfg.hidden_size, cfg.intermediate_size, 128, awq_mode, false, seed);
            ol.up_proj = add_quant_linear_to_fixture(
                fw, lp + ".mlp.up_proj", cfg.hidden_size, cfg.intermediate_size, 128, awq_mode, false, seed);
            ol.down_proj = add_quant_linear_to_fixture(
                fw, lp + ".mlp.down_proj", cfg.intermediate_size, cfg.hidden_size, 128, awq_mode, false, seed);
        } else {
            ol.moe_router = gen_vec(static_cast<std::size_t>(cfg.num_experts) * cfg.hidden_size, 0.3f);
            fw.add_f32(lp + ".mlp.gate.weight", {cfg.num_experts, cfg.hidden_size}, ol.moe_router);
            ol.experts.resize(cfg.num_experts);
            for (std::uint32_t e = 0; e < cfg.num_experts; ++e) {
                const std::string ep = lp + ".mlp.experts." + std::to_string(e);
                ol.experts[e].gate_proj = add_quant_linear_to_fixture(
                    fw, ep + ".gate_proj", cfg.hidden_size, cfg.moe_intermediate_size, 128, awq_mode, false, seed);
                ol.experts[e].up_proj = add_quant_linear_to_fixture(
                    fw, ep + ".up_proj", cfg.hidden_size, cfg.moe_intermediate_size, 128, awq_mode, false, seed);
                ol.experts[e].down_proj = add_quant_linear_to_fixture(
                    fw, ep + ".down_proj", cfg.moe_intermediate_size, cfg.hidden_size, 128, awq_mode, false, seed);
            }
        }
    }

    fw.write_file(path);
    return om;
}

// Independent textbook FP32 forward oracle on dequantized weights (no W4A8 quantization).
std::vector<float> run_fp32_oracle_last_logits(const OracleModel& om,
                                               const std::vector<std::int32_t>& tokens) {
    const auto& cfg = om.cfg;
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t H = cfg.hidden_size;
    const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
    const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    auto rmsnorm = [&](const std::vector<float>& x, const std::vector<float>& w, std::uint32_t rows,
                       std::uint32_t dim) {
        std::vector<float> out(x.size());
        for (std::uint32_t r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (std::uint32_t c = 0; c < dim; ++c) {
                const float v = x[r * dim + c];
                ss += v * v;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / dim + cfg.rms_norm_eps));
            for (std::uint32_t c = 0; c < dim; ++c) {
                out[r * dim + c] = x[r * dim + c] * inv * w[c];
            }
        }
        return out;
    };

    auto matmul = [](const std::vector<float>& x, const OracleLinear& lin, std::uint32_t rows) {
        std::vector<float> out(static_cast<std::size_t>(rows) * lin.out_f);
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t n = 0; n < lin.out_f; ++n) {
                float acc = lin.bias.empty() ? 0.0f : lin.bias[n];
                for (std::uint32_t k = 0; k < lin.in_f; ++k) {
                    acc += x[r * lin.in_f + k] * lin.weight[n * lin.in_f + k];
                }
                out[r * lin.out_f + n] = acc;
            }
        }
        return out;
    };

    auto apply_rope_head = [&](float* head, std::uint32_t pos, const std::vector<float>& norm_w) {
        if (!norm_w.empty()) {
            double ss = 0.0;
            for (std::uint32_t d = 0; d < cfg.head_dim; ++d) ss += head[d] * head[d];
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / cfg.head_dim + cfg.rms_norm_eps));
            for (std::uint32_t d = 0; d < cfg.head_dim; ++d) head[d] = head[d] * inv * norm_w[d];
        }
        const std::uint32_t half = cfg.head_dim / 2;
        for (std::uint32_t d = 0; d < half; ++d) {
            const float freq = 1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * d) / cfg.head_dim);
            const float ang = static_cast<float>(pos) * freq;
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = head[d], x1 = head[d + half];
            head[d] = x0 * c - x1 * s;
            head[d + half] = x1 * c + x0 * s;
        }
    };

    std::vector<float> hidden(T * H);
    for (std::uint32_t t = 0; t < T; ++t) {
        std::memcpy(hidden.data() + t * H,
                    om.embed_tokens.data() + static_cast<std::size_t>(tokens[t]) * H,
                    H * sizeof(float));
    }

    for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& ol = om.layers[l];
        auto x_norm = rmsnorm(hidden, ol.input_norm, T, H);
        auto q = matmul(x_norm, ol.q_proj, T);
        auto k = matmul(x_norm, ol.k_proj, T);
        auto v = matmul(x_norm, ol.v_proj, T);

        for (std::uint32_t t = 0; t < T; ++t) {
            for (std::uint32_t h = 0; h < cfg.num_attention_heads; ++h) {
                apply_rope_head(&q[t * q_dim + h * cfg.head_dim], t, ol.q_norm);
            }
            for (std::uint32_t kh = 0; kh < cfg.num_key_value_heads; ++kh) {
                apply_rope_head(&k[t * kv_dim + kh * cfg.head_dim], t, ol.k_norm);
            }
        }

        std::vector<float> attn_out(T * q_dim, 0.0f);
        const std::uint32_t gqa = cfg.num_attention_heads / cfg.num_key_value_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        for (std::uint32_t t = 0; t < T; ++t) {
            for (std::uint32_t qh = 0; qh < cfg.num_attention_heads; ++qh) {
                const std::uint32_t kvh = qh / gqa;
                std::vector<float> scores(t + 1);
                float mx = -1e30f;
                for (std::uint32_t p = 0; p <= t; ++p) {
                    float dot = 0.0f;
                    for (std::uint32_t d = 0; d < cfg.head_dim; ++d) {
                        dot += q[t * q_dim + qh * cfg.head_dim + d] *
                               k[p * kv_dim + kvh * cfg.head_dim + d];
                    }
                    scores[p] = dot * scale;
                    mx = std::max(mx, scores[p]);
                }
                double sum_e = 0.0;
                for (std::uint32_t p = 0; p <= t; ++p) {
                    scores[p] = std::exp(scores[p] - mx);
                    sum_e += scores[p];
                }
                for (std::uint32_t p = 0; p <= t; ++p) {
                    const float w = static_cast<float>(scores[p] / sum_e);
                    for (std::uint32_t d = 0; d < cfg.head_dim; ++d) {
                        attn_out[t * q_dim + qh * cfg.head_dim + d] +=
                            w * v[p * kv_dim + kvh * cfg.head_dim + d];
                    }
                }
            }
        }

        auto o_out = matmul(attn_out, ol.o_proj, T);
        for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] += o_out[i];
        auto m_in = rmsnorm(hidden, ol.post_norm, T, H);

        if (cfg.arch == udf::core::ModelArchKind::Dense) {
            auto g = matmul(m_in, ol.gate_proj, T);
            auto u = matmul(m_in, ol.up_proj, T);
            std::vector<float> sg(g.size());
            for (std::size_t i = 0; i < g.size(); ++i) {
                sg[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
            }
            auto d_out = matmul(sg, ol.down_proj, T);
            for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] += d_out[i];
        } else {
            for (std::uint32_t t = 0; t < T; ++t) {
                std::vector<float> r_logits(cfg.num_experts);
                float mx = -1e30f;
                for (std::uint32_t e = 0; e < cfg.num_experts; ++e) {
                    float acc = 0.0f;
                    for (std::uint32_t c = 0; c < H; ++c) {
                        acc += m_in[t * H + c] * ol.moe_router[e * H + c];
                    }
                    r_logits[e] = acc;
                    mx = std::max(mx, acc);
                }
                double sum_e = 0.0;
                for (std::uint32_t e = 0; e < cfg.num_experts; ++e) {
                    r_logits[e] = std::exp(r_logits[e] - mx);
                    sum_e += r_logits[e];
                }
                for (auto& p : r_logits) p /= static_cast<float>(sum_e);

                std::vector<std::uint32_t> sel_id(cfg.num_experts_per_tok);
                std::vector<float> sel_w(cfg.num_experts_per_tok);
                float wsum = 0.0f;
                for (std::uint32_t k_i = 0; k_i < cfg.num_experts_per_tok; ++k_i) {
                    std::uint32_t best = 0;
                    for (std::uint32_t e = 1; e < cfg.num_experts; ++e) {
                        if (r_logits[e] > r_logits[best]) best = e;
                    }
                    sel_id[k_i] = best;
                    sel_w[k_i] = r_logits[best];
                    wsum += r_logits[best];
                    r_logits[best] = -2.0f;
                }
                if (cfg.norm_topk_prob && wsum > 0.0f) {
                    for (auto& w : sel_w) w /= wsum;
                }

                std::vector<float> tok_x(m_in.begin() + t * H, m_in.begin() + (t + 1) * H);
                for (std::uint32_t k_i = 0; k_i < cfg.num_experts_per_tok; ++k_i) {
                    const auto& ex = ol.experts[sel_id[k_i]];
                    auto g = matmul(tok_x, ex.gate_proj, 1);
                    auto u = matmul(tok_x, ex.up_proj, 1);
                    std::vector<float> sg(g.size());
                    for (std::size_t i = 0; i < g.size(); ++i) {
                        sg[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
                    }
                    auto d = matmul(sg, ex.down_proj, 1);
                    for (std::uint32_t c = 0; c < H; ++c) {
                        hidden[t * H + c] += sel_w[k_i] * d[c];
                    }
                }
            }
        }
    }

    std::vector<float> last_tok(hidden.begin() + (T - 1) * H, hidden.end());
    auto final_h = rmsnorm(last_tok, om.final_norm, 1, H);
    std::vector<float> logits(cfg.vocab_size, 0.0f);
    for (std::uint32_t v = 0; v < cfg.vocab_size; ++v) {
        float acc = 0.0f;
        for (std::uint32_t c = 0; c < H; ++c) {
            acc += final_h[c] * om.lm_head[v * H + c];
        }
        logits[v] = acc;
    }
    return logits;
}

void verify_logits_parity(const std::vector<float>& oracle, const float* actual, std::size_t n) {
    double dot = 0.0, n_o = 0.0, n_a = 0.0, diff = 0.0;
    std::size_t best_o = 0, best_a = 0;
    for (std::size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(oracle[i]) * actual[i];
        n_o += static_cast<double>(oracle[i]) * oracle[i];
        n_a += static_cast<double>(actual[i]) * actual[i];
        const double d = static_cast<double>(oracle[i]) - actual[i];
        diff += d * d;
        if (oracle[i] > oracle[best_o]) best_o = i;
        if (actual[i] > actual[best_a]) best_a = i;
    }
    const double cos_sim = dot / (std::sqrt(n_o) * std::sqrt(n_a));
    const double rel_l2 = std::sqrt(diff / n_o);
    assert(cos_sim > 0.995);
    assert(rel_l2 < 0.06);
    assert(best_o == best_a);
}

void run_end_to_end_fixture_test(const std::filesystem::path& file_path,
                                 udf::core::ModelArchKind arch,
                                 bool awq_mode,
                                 bool use_qkv_bias,
                                 bool use_qk_norm,
                                 std::uint64_t seed) {
    const auto om = build_synthetic_model(file_path, arch, awq_mode, use_qkv_bias, use_qk_norm, seed);
    const std::vector<std::int32_t> prompt = {3, 17, 42, 99};
    const auto oracle_logits = run_fp32_oracle_last_logits(om, prompt);

    udf::core::SafetensorsWeightLoader loader([](const std::string& p)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(p);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    });
    assert(loader.open(file_path.string()).ok());

    auto session = udf::backends::create_cpu_execution_session();
    assert(session->load_from_safetensors(om.cfg, loader, 32).ok());

    udf::core::MvpEngine engine;
    assert(engine.initialize(om.cfg, session->model_weights(), session.get(), 32, 2, 64).ok());

    // Prefill step + 9 Decode steps must allocate ZERO heap memory.
    std::vector<std::int32_t> pos_vec = {0, 1, 2, 3};
    std::vector<std::int32_t> slot_vec = {0, 0, 0, 0};
    std::int32_t last_idx = 3;
    std::int32_t seq_slot = 0;
    std::int32_t next_tok = 0;

    udf::core::SamplingParams greedy;
    greedy.temperature = 0.0f;

    std::size_t step_allocs = 0;
    {
        AllocationScopeGuard guard;

        udf::core::StepBatchInput in;
        in.token_ids = prompt.data();
        in.positions = pos_vec.data();
        in.token_seq_slots = slot_vec.data();
        in.num_tokens = static_cast<std::uint32_t>(prompt.size());
        in.last_token_indices = &last_idx;
        in.active_seq_slots = &seq_slot;
        in.num_seqs = 1;

        udf::core::StepBatchOutput out{&next_tok, 1};
        assert(engine.step(in, greedy, out).ok());

        // Inspect logits directly from pre-allocated scratchpad buffer (offset valid pre-next-step).
        // Verify logits parity against independent FP32 oracle.
        // We access logits via sampling + separate check below; first verify 9 decode steps!
        for (std::int32_t step_i = 0; step_i < 9; ++step_i) {
            std::int32_t dec_pos = 4 + step_i;
            std::int32_t dec_zero = 0;
            udf::core::StepBatchInput din;
            din.token_ids = &next_tok;
            din.positions = &dec_pos;
            din.token_seq_slots = &seq_slot;
            din.num_tokens = 1;
            din.last_token_indices = &dec_zero;
            din.active_seq_slots = &seq_slot;
            din.num_seqs = 1;
            udf::core::StepBatchOutput dout{&next_tok, 1};
            assert(engine.step(din, greedy, dout).ok());
        }
        step_allocs = guard.count();
    }
    assert(step_allocs == 0);

    // Re-run clean single-prompt prefill to verify logits numerical parity against FP32 oracle.
    udf::core::MvpEngine engine2;
    assert(engine2.initialize(om.cfg, session->model_weights(), session.get(), 32, 2, 64).ok());
    std::vector<std::int32_t> full_seq = prompt;
    auto gen = engine2.generate_tokens(prompt, 3, greedy);
    assert(gen.ok() && gen.value().size() == 3);

    // Compare first greedy token and run direct logit capture via custom wrapper check:
    std::int32_t oracle_best = 0;
    for (std::uint32_t v = 1; v < om.cfg.vocab_size; ++v) {
        if (oracle_logits[v] > oracle_logits[oracle_best]) oracle_best = static_cast<std::int32_t>(v);
    }
    assert(gen.value()[0] == oracle_best);

    // Also run prompt + 1 generated token through FP32 oracle to verify multi-step KV & RoPE consistency!
    std::vector<std::int32_t> step2_tokens = prompt;
    step2_tokens.push_back(gen.value()[0]);
    const auto oracle_step2 = run_fp32_oracle_last_logits(om, step2_tokens);
    std::int32_t oracle_best2 = 0;
    for (std::uint32_t v = 1; v < om.cfg.vocab_size; ++v) {
        if (oracle_step2[v] > oracle_step2[oracle_best2]) oracle_best2 = static_cast<std::int32_t>(v);
    }
    assert(gen.value()[1] == oracle_best2);

    // Also run direct logits L2/cosine check by capturing lm_head_logits via IKernelExecutor on last step:
    class LogitCapturingExecutor final : public udf::core::IKernelExecutor {
    public:
        explicit LogitCapturingExecutor(udf::core::IKernelExecutor* inner, std::vector<float>& cap)
            : inner_(inner), captured_(cap) {}
        std::size_t activation_elem_bytes() const noexcept override {
            return inner_->activation_elem_bytes();
        }
        udf::core::Status embedding_lookup(const udf::core::DeviceSlice& a, const std::int32_t* b,
                                             void* c, std::uint32_t d, std::uint32_t e) override {
            return inner_->embedding_lookup(a, b, c, d, e);
        }
        udf::core::Status rmsnorm_residual(const void* a, void* b, const udf::core::DeviceSlice& c,
                                             void* d, float e, std::uint32_t f, std::uint32_t g) override {
            return inner_->rmsnorm_residual(a, b, c, d, e, f, g);
        }
        udf::core::Status linear_quant(const void* a, const udf::core::QuantLinearHandle& b,
                                         void* c, std::uint32_t d) override {
            return inner_->linear_quant(a, b, c, d);
        }
        udf::core::Status qk_norm_rope_and_append_kv(
            void* a, void* b, const void* c, const udf::core::DeviceSlice& d,
            const udf::core::DeviceSlice& e, void* f, void* g, const std::int32_t* h,
            const std::int32_t* i, const std::int32_t* j, std::uint32_t k, std::uint32_t l,
            std::uint32_t m, std::uint32_t n, std::uint32_t o, std::uint32_t p, float q,
            float r, const float* s) override {
            return inner_->qk_norm_rope_and_append_kv(
                a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s);
        }
        udf::core::Status paged_attention(const void* a, const void* b, const void* c,
                                            const std::int32_t* d, const std::int32_t* e,
                                            const std::int32_t* f, const std::int32_t* g, void* h,
                                            std::uint32_t i, std::uint32_t j, std::uint32_t k,
                                            std::uint32_t l, std::uint32_t m, std::uint32_t n) override {
            return inner_->paged_attention(a, b, c, d, e, f, g, h, i, j, k, l, m, n);
        }
        udf::core::Status swiglu(const void* a, const void* b, void* c, std::uint32_t d,
                                   std::uint32_t e) override {
            return inner_->swiglu(a, b, c, d, e);
        }
        udf::core::Status add_residual(const void* a, void* b, std::uint32_t c) override {
            return inner_->add_residual(a, b, c);
        }
        udf::core::Status moe_router_topk(const void* a, const udf::core::DeviceSlice& b,
                                            std::int32_t* c, float* d, std::uint32_t e,
                                            std::uint32_t f, std::uint32_t g, std::uint32_t h,
                                            bool i) override {
            return inner_->moe_router_topk(a, b, c, d, e, f, g, h, i);
        }
        udf::core::Status moe_grouped_forward_and_combine(
            const void* a, const std::vector<udf::core::ExpertWeightsHandles>& b,
            const std::int32_t* c, const float* d, void* e, void* f, void* g, void* h,
            std::uint32_t i, std::uint32_t j, std::uint32_t k, std::uint32_t l) override {
            return inner_->moe_grouped_forward_and_combine(a, b, c, d, e, f, g, h, i, j, k, l);
        }
        udf::core::Status moe_shared_expert_add(
            const void* a, const udf::core::ExpertWeightsHandles& b,
            const udf::core::DeviceSlice& c, void* d, void* e, void* f, void* g,
            std::uint32_t h, std::uint32_t i, std::uint32_t j) override {
            return inner_->moe_shared_expert_add(a, b, c, d, e, f, g, h, i, j);
        }
        udf::core::Status gather_rows(const void* a, const std::int32_t* b, void* c,
                                        std::uint32_t d, std::uint32_t e) override {
            return inner_->gather_rows(a, b, c, d, e);
        }
        udf::core::Status lm_head_logits(const void* a, const udf::core::DeviceSlice& b,
                                           float* c, std::uint32_t d, std::uint32_t e,
                                           std::uint32_t f) override {
            auto st = inner_->lm_head_logits(a, b, c, d, e, f);
            captured_.assign(c, c + static_cast<std::size_t>(d) * f);
            return st;
        }
        udf::core::Status sample_batch(const float* a, std::uint32_t b, std::uint32_t c,
                                         const std::int32_t* const* d, const std::uint32_t* e,
                                         const udf::core::SamplingParams& f, std::uint64_t* g,
                                         std::int32_t* h) override {
            return inner_->sample_batch(a, b, c, d, e, f, g, h);
        }

    private:
        udf::core::IKernelExecutor* inner_;
        std::vector<float>& captured_;
    };

    std::vector<float> captured_logits;
    LogitCapturingExecutor cap_exec(session.get(), captured_logits);
    udf::core::MvpEngine engine3;
    assert(engine3.initialize(om.cfg, session->model_weights(), &cap_exec, 32, 2, 64).ok());
    assert(engine3.generate_tokens(prompt, 1, greedy).ok());
    verify_logits_parity(oracle_logits, captured_logits.data(), om.cfg.vocab_size);
}

void test_sharded_safetensors_and_sampler() {
    const auto dir = std::filesystem::temp_directory_path() / "udf_test_sharded_st";
    std::filesystem::create_directories(dir);

    SafetensorsFixtureWriter s1, s2;
    s1.add_f32("tensor_a", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    s2.add_f32("tensor_b", {4}, {5.0f, 6.0f, 7.0f, 8.0f});
    s1.write_file(dir / "model-00001-of-00002.safetensors");
    s2.write_file(dir / "model-00002-of-00002.safetensors");

    {
        std::ofstream idx(dir / "model.safetensors.index.json");
        idx << "{\"weight_map\":{\"tensor_a\":\"model-00001-of-00002.safetensors\","
            << "\"tensor_b\":\"model-00002-of-00002.safetensors\"}}";
    }

    udf::core::SafetensorsWeightLoader loader([](const std::string& p)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(p);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    });
    assert(loader.open(dir.string()).ok());
    assert(loader.list_tensors().size() == 2);

    auto va = loader.tensor_view("tensor_a");
    auto vb = loader.tensor_view("tensor_b");
    assert(va.ok() && vb.ok());
    const float* fa = reinterpret_cast<const float*>(va.value());
    const float* fb = reinterpret_cast<const float*>(vb.value());
    assert(std::abs(fa[3] - 4.0f) < 1e-6f);
    assert(std::abs(fb[2] - 7.0f) < 1e-6f);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    // SPSC lock-free ring buffer multi-thread test + Top-K/Top-P sampling determinism test.
    udf::core::SpscRingBuffer<std::int32_t, 64> ring;
    std::thread prod([&]() {
        for (int i = 1; i <= 100; ++i) {
            while (!ring.try_push(i)) {
                std::this_thread::yield();
            }
        }
    });
    for (int expected = 1; expected <= 100; ++expected) {
        std::int32_t v = 0;
        while (!ring.try_pop(v)) {
            std::this_thread::yield();
        }
        assert(v == expected);
    }
    prod.join();

    udf::core::SamplerScratch scratch;
    scratch.reserve(8);
    float logits[8] = {0.1f, 0.2f, 3.0f, 2.8f, -1.0f, 0.0f, 0.5f, 0.4f};
    std::int32_t hist[1] = {2};
    udf::core::SamplingParams sp;
    sp.temperature = 0.8f;
    sp.top_k = 3;
    sp.top_p = 0.9f;
    sp.repetition_penalty = 2.0f;
    std::uint64_t rng1 = 12345, rng2 = 12345;
    const auto tok1 = udf::core::sample_next_token(logits, 8, hist, 1, sp, rng1, scratch);
    const auto tok2 = udf::core::sample_next_token(logits, 8, hist, 1, sp, rng2, scratch);
    assert(tok1 == tok2);
    assert(tok1 >= 0 && tok1 < 8);
}

void test_fp16_simd_gemm_and_thread_policy() {
    auto sys = udf::pal::create_sys_probe();
    assert(sys != nullptr);
    auto topo_res = sys->probe_cpu_topology();
    assert(topo_res.ok());
    const auto& topo = topo_res.value();

    // 1. Verify vectorized FP16 row conversion + 4-row unrolled FP16xFP32 GEMM against scalar oracle.
    constexpr std::uint32_t kBatch = 3;
    constexpr std::uint32_t kRows = 19;
    constexpr std::uint32_t kCols = 135; // Deliberately tests 16-col, 8-col, and scalar tail paths.
    constexpr std::uint32_t kRowBegin = 2;
    constexpr std::uint32_t kRowEnd = 17; // 15 rows -> tests 4-row unroll + 3-row remainder.

    std::uint64_t seed = 987654321ULL;
    std::vector<std::uint16_t> w_f16(static_cast<std::size_t>(kRows) * kCols);
    std::vector<float> x_f32(static_cast<std::size_t>(kBatch) * kCols);
    for (auto& h : w_f16) {
        h = udf::backends::f32_to_fp16_bits(deterministic_float(seed, 1.5f));
    }
    for (auto& xv : x_f32) {
        xv = deterministic_float(seed, 1.2f);
    }

    std::vector<float> wide_row(kCols, 0.0f);
    udf::backends::fp16_row_to_f32(w_f16.data(), wide_row.data(), kCols);
    for (std::uint32_t c = 0; c < kCols; ++c) {
        assert(std::abs(wide_row[c] - udf::backends::fp16_bits_to_f32(w_f16[c])) < 1e-6f);
    }

    std::vector<float> y_ref(static_cast<std::size_t>(kBatch) * kRows, -777.0f);
    std::vector<float> y_simd(static_cast<std::size_t>(kBatch) * kRows, -777.0f);
    udf::backends::fp16_weights_f32_gemm_ref(
        w_f16.data(), x_f32.data(), y_ref.data(), kBatch, kRows, kCols, kRowBegin, kRowEnd);
    const char* kernel = udf::backends::fp16_weights_f32_gemm_dispatch(
        topo.isa, w_f16.data(), x_f32.data(), y_simd.data(), kBatch, kRows, kCols, kRowBegin, kRowEnd);
    assert(kernel != nullptr);

    for (std::uint32_t b = 0; b < kBatch; ++b) {
        for (std::uint32_t r = 0; r < kRows; ++r) {
            const float ref_v = y_ref[static_cast<std::size_t>(b) * kRows + r];
            const float act_v = y_simd[static_cast<std::size_t>(b) * kRows + r];
            if (r < kRowBegin || r >= kRowEnd) {
                assert(act_v == -777.0f);
            } else {
                assert(std::abs(ref_v - act_v) < 1e-3f);
            }
        }
    }

    // 2. Verify profile.json recommended_threads / recommended_p_core_only loading + overrides.
    const auto prof_path = std::filesystem::temp_directory_path() / "udf_test_thread_policy.json";
    const std::uint32_t expected_rec_threads =
        (topo.logical_cores >= 2) ? 2U : 1U;
    {
        std::ofstream ofs(prof_path);
        ofs << "{\n"
            << "  \"cpu_compute\": {\n"
            << "    \"recommended_threads\": 2,\n"
            << "    \"recommended_p_core_only\": true\n"
            << "  }\n"
            << "}\n";
    }
    {
        udf::backends::CpuSessionOptions opts;
        opts.profile_path = prof_path.string();
        auto sess = udf::backends::create_cpu_execution_session(opts);
        assert(sess->active_threads() == expected_rec_threads);
        assert(sess->prefer_p_core_only());
    }
    {
        udf::backends::CpuSessionOptions opts;
        opts.profile_path = prof_path.string();
        opts.threads_override = 5;
        opts.p_core_only_override = 0;
        auto sess = udf::backends::create_cpu_execution_session(opts);
        assert(sess->active_threads() == 5);
        assert(!sess->prefer_p_core_only());
    }
    std::error_code ec;
    std::filesystem::remove(prof_path, ec);
}

} // namespace

int main() {
    test_sharded_safetensors_and_sampler();
    test_fp16_simd_gemm_and_thread_policy();

    const auto tmp = std::filesystem::temp_directory_path();
    const auto f_qwen25_awq = tmp / "udf_test_qwen25_awq_dense.safetensors";
    const auto f_qwen3_gptq = tmp / "udf_test_qwen3_gptq_dense.safetensors";
    const auto f_qwen_moe_awq = tmp / "udf_test_qwen_awq_moe.safetensors";

    // 1. Synthetic Qwen2.5-style Dense AWQ (asymmetric qzeros + QKV bias).
    run_end_to_end_fixture_test(
        f_qwen25_awq, udf::core::ModelArchKind::Dense, true, true, false, 1001);
    // 2. Synthetic Qwen3-style Dense GPTQ (symmetric zp=8 + QK-Norm).
    run_end_to_end_fixture_test(
        f_qwen3_gptq, udf::core::ModelArchKind::Dense, false, false, true, 2002);
    // 3. Synthetic AWQ Sparse MoE (4 experts top-2 + asymmetric qzeros + QK-Norm).
    run_end_to_end_fixture_test(
        f_qwen_moe_awq, udf::core::ModelArchKind::SparseMoE, true, false, true, 3003);

    std::error_code ec;
    std::filesystem::remove(f_qwen25_awq, ec);
    std::filesystem::remove(f_qwen3_gptq, ec);
    std::filesystem::remove(f_qwen_moe_awq, ec);

    std::cout << "[PASS] test_mvp_engine\n";
    return 0;
}
