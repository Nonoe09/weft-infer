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
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#  include <dlfcn.h>
#endif

#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/pal/mapped_file.hpp"

namespace {
thread_local bool t_track_allocs = false;
std::atomic<std::size_t> g_tracked_alloc_count{0};
const void* g_self_fbase = nullptr;

struct AllocationScopeGuard {
    AllocationScopeGuard() {
#if defined(__unix__) || defined(__APPLE__)
        if (!g_self_fbase) {
            Dl_info info{};
            if (::dladdr(reinterpret_cast<const void*>(&g_tracked_alloc_count), &info) != 0) {
                g_self_fbase = info.dli_fbase;
            }
        }
#endif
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
#if defined(__unix__) || defined(__APPLE__)
        Dl_info info{};
        if (::dladdr(__builtin_return_address(0), &info) != 0 && info.dli_fbase == g_self_fbase) {
            g_tracked_alloc_count.fetch_add(1, std::memory_order_relaxed);
        }
#else
        g_tracked_alloc_count.fetch_add(1, std::memory_order_relaxed);
#endif
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void* operator new[](std::size_t sz) { return ::operator new(sz); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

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
        while ((hdr_str.size() % 8) != 0) hdr_str.push_back(' ');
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

struct OracleLinear {
    std::uint32_t in_f = 0;
    std::uint32_t out_f = 0;
    std::vector<float> weight;
    std::vector<float> bias;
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

    for (std::size_t i = 0; i < raw_q.size(); ++i) raw_q[i] = deterministic_nibble(seed);
    for (std::size_t i = 0; i < scales_f16.size(); ++i) {
        const float s = 0.02f + std::abs(deterministic_float(seed, 0.04f));
        scales_f16[i] = udf::backends::f32_to_fp16_bits(s);
        if (awq_mode) {
            zeros[i] = static_cast<std::uint8_t>(4U + (deterministic_nibble(seed) % 9U));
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
        for (std::uint32_t n = 0; n < out_f; ++n) oracle.bias[n] = deterministic_float(seed, 0.1f);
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
    auto gen_ones = [&](std::size_t n) {
        std::vector<float> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = 1.0f + deterministic_float(seed, 0.1f);
        return v;
    };

    om.embed_tokens = gen_vec(static_cast<std::size_t>(cfg.vocab_size) * cfg.hidden_size, 0.5f);
    om.final_norm = gen_ones(cfg.hidden_size);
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
        ol.input_norm = gen_ones(cfg.hidden_size);
        ol.post_norm = gen_ones(cfg.hidden_size);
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
            ol.q_norm = gen_ones(cfg.head_dim);
            ol.k_norm = gen_ones(cfg.head_dim);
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
            for (std::uint32_t c = 0; c < dim; ++c) ss += x[r * dim + c] * x[r * dim + c];
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / dim + cfg.rms_norm_eps));
            for (std::uint32_t c = 0; c < dim; ++c) out[r * dim + c] = x[r * dim + c] * inv * w[c];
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
            auto d = matmul(sg, ol.down_proj, T);
            for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] += d[i];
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
                for (auto& v_e : r_logits) {
                    v_e = std::exp(v_e - mx);
                    sum_e += v_e;
                }
                for (auto& v_e : r_logits) v_e = static_cast<float>(v_e / sum_e);

                std::vector<std::uint32_t> sel_id;
                std::vector<float> sel_w;
                float sel_sum = 0.0f;
                for (std::uint32_t k_i = 0; k_i < cfg.num_experts_per_tok; ++k_i) {
                    std::uint32_t best = 0;
                    for (std::uint32_t e = 1; e < cfg.num_experts; ++e) {
                        if (r_logits[e] > r_logits[best]) best = e;
                    }
                    sel_id.push_back(best);
                    sel_w.push_back(r_logits[best]);
                    sel_sum += r_logits[best];
                    r_logits[best] = -1.0f;
                }
                if (cfg.norm_topk_prob && sel_sum > 0.0f) {
                    for (auto& w : sel_w) w /= sel_sum;
                }

                std::vector<float> tok_vec(m_in.begin() + t * H, m_in.begin() + (t + 1) * H);
                for (std::uint32_t k_i = 0; k_i < cfg.num_experts_per_tok; ++k_i) {
                    const auto& ex = ol.experts[sel_id[k_i]];
                    auto g = matmul(tok_vec, ex.gate_proj, 1);
                    auto u = matmul(tok_vec, ex.up_proj, 1);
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
        for (std::uint32_t c = 0; c < H; ++c) acc += final_h[c] * om.lm_head[v * H + c];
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

void run_cuda_fixture_test(const std::filesystem::path& file_path,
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

    udf::backends::CudaSessionOptions copts;
    copts.max_seq_len = 128;
    copts.max_seqs = 8;
    copts.enable_cuda_graphs = true;
    copts.fuse_qkv_gate_up = true;
    auto c_sess = udf::backends::create_cuda_execution_session(copts);
    assert(c_sess != nullptr);
    assert(c_sess->backend_name() == "cuda");
    assert(c_sess->activation_elem_bytes() == sizeof(std::uint16_t));
    assert(c_sess->load_from_safetensors(om.cfg, loader, 32).ok());
    assert(c_sess->wired_budget_bytes() > 0);
    assert(c_sess->allocated_device_bytes() <= c_sess->wired_budget_bytes());

    // 1. Standalone kernel verification for M=1 (decode), M=4, and M=24 (WMMA Tensor Core prefill).
    {
        const auto& q_proj_h = c_sess->model_weights().layers[0].q_proj;
        const auto& q_oracle = om.layers[0].q_proj;
        for (std::uint32_t batch_m : {1U, 4U, 24U}) {
            std::vector<std::uint16_t> x_f16(static_cast<std::size_t>(batch_m) * q_oracle.in_f);
            std::vector<std::uint16_t> y_f16(static_cast<std::size_t>(batch_m) * q_oracle.out_f);
            std::uint64_t lseed = 4242ULL + batch_m;
            for (auto& xv : x_f16) {
                xv = udf::backends::f32_to_fp16_bits(deterministic_float(lseed, 0.5f));
            }
            assert(c_sess->linear_quant(x_f16.data(), q_proj_h, y_f16.data(), batch_m).ok());
            for (std::uint32_t b = 0; b < batch_m; ++b) {
                for (std::uint32_t n = 0; n < q_oracle.out_f; ++n) {
                    float ref = q_oracle.bias.empty() ? 0.0f : q_oracle.bias[n];
                    for (std::uint32_t k = 0; k < q_oracle.in_f; ++k) {
                        ref += udf::backends::fp16_bits_to_f32(x_f16[b * q_oracle.in_f + k]) *
                               q_oracle.weight[n * q_oracle.in_f + k];
                    }
                    const float act = udf::backends::fp16_bits_to_f32(y_f16[b * q_oracle.out_f + n]);
                    assert(std::abs(ref - act) < 0.05f);
                }
            }
        }
    }

    // 2. Bucketed CUDA Graphs (B in {1, 2, 4, 8}) + zero heap allocation inside step().
    udf::core::MvpEngine engine;
    assert(engine.initialize(om.cfg, c_sess->model_weights(), c_sess.get(), 32, 8, 128).ok());

    const std::uint64_t vram_before = c_sess->allocated_device_bytes();
    udf::core::SamplingParams greedy;
    greedy.temperature = 0.0f;

    // Seed all 8 sequence slots with prompt tokens.
    std::vector<std::int32_t> batch_tokens(8, 0);
    for (std::uint32_t s = 0; s < 8; ++s) {
        std::vector<std::int32_t> pos(prompt.size());
        std::vector<std::int32_t> slots(prompt.size(), static_cast<std::int32_t>(s));
        for (std::size_t i = 0; i < prompt.size(); ++i) pos[i] = static_cast<std::int32_t>(i);
        const std::int32_t last_idx = static_cast<std::int32_t>(prompt.size() - 1);
        const std::int32_t seq_slot = static_cast<std::int32_t>(s);
        std::int32_t out_tok = 0;
        udf::core::StepBatchInput pin{
            prompt.data(), pos.data(), slots.data(), static_cast<std::uint32_t>(prompt.size()),
            &last_idx, &seq_slot, 1, nullptr, nullptr};
        udf::core::StepBatchOutput pout{&out_tok, 1};
        assert(engine.step(pin, greedy, pout).ok());
        batch_tokens[s] = out_tok;
    }

    // Exercise Decode buckets B in {1, 2, 4, 8}: 3 steps per bucket -> replays >= 2 per bucket!
    std::vector<std::int32_t> pos_b(8, static_cast<std::int32_t>(prompt.size()));
    std::vector<std::int32_t> slots_b = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<std::int32_t> last_b = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<std::int32_t> out_b(8, 0);

    std::size_t step_allocs = 0;
    const std::uint64_t replays_before = c_sess->graph_replay_count();
    {
        AllocationScopeGuard guard;
        for (std::uint32_t B : {1U, 2U, 4U, 8U}) {
            for (int r = 0; r < 3; ++r) {
                udf::core::StepBatchInput bin{
                    batch_tokens.data(), pos_b.data(), slots_b.data(), B,
                    last_b.data(), slots_b.data(), B, nullptr, nullptr};
                udf::core::StepBatchOutput bout{out_b.data(), B};
                assert(engine.step(bin, greedy, bout).ok());
                for (std::uint32_t s = 0; s < B; ++s) {
                    batch_tokens[s] = out_b[s];
                    pos_b[s] += 1;
                }
            }
        }
        step_allocs = guard.count();
    }
    assert(step_allocs == 0);
    assert(c_sess->allocated_device_bytes() == vram_before);
    const auto arena_stat = c_sess->arena_telemetry();
    assert(arena_stat.total_pages >= 1U);
    assert(arena_stat.peak_kv_slab_pages >= 1U);
    assert(arena_stat.peak_kv_blocks >= om.cfg.num_hidden_layers);
    // For each of B in {1, 2, 4, 8}, 3 decode steps -> step 1 captures, steps 2 & 3 replay (>= 8 total).
    assert(c_sess->graph_replay_count() - replays_before >= 8ULL);

    // 3. Logits & 4-step autoregressive parity against independent FP32 Oracle.
    udf::core::MvpEngine engine_logits;
    assert(engine_logits.initialize(om.cfg, c_sess->model_weights(), c_sess.get(), 32, 8, 128).ok());
    auto cuda_gen = engine_logits.generate_tokens(prompt, 4, greedy);
    assert(cuda_gen.ok() && cuda_gen.value().size() == 4);

    udf::core::MvpEngine engine_prefill;
    assert(engine_prefill.initialize(om.cfg, c_sess->model_weights(), c_sess.get(), 32, 8, 128).ok());
    assert(engine_prefill.generate_tokens(prompt, 1, greedy).ok());
    std::vector<float> cuda_logits(om.cfg.vocab_size);
    assert(c_sess->copy_last_step_logits(cuda_logits.data(), cuda_logits.size()).ok());
    verify_logits_parity(oracle_logits, cuda_logits.data(), om.cfg.vocab_size);

    std::vector<std::int32_t> running = prompt;
    for (std::size_t step_i = 0; step_i < 4; ++step_i) {
        const auto step_oracle = run_fp32_oracle_last_logits(om, running);
        std::size_t best_v = 0;
        for (std::size_t v = 1; v < om.cfg.vocab_size; ++v) {
            if (step_oracle[v] > step_oracle[best_v]) best_v = v;
        }
        assert(cuda_gen.value()[step_i] == static_cast<std::int32_t>(best_v));
        running.push_back(cuda_gen.value()[step_i]);
    }

    // 4. Compare CUDA Graph + Fused QKV/GateUp vs Eager + Unfused + CPU Session.
    udf::backends::CudaSessionOptions eager_opts = copts;
    eager_opts.enable_cuda_graphs = false;
    eager_opts.fuse_qkv_gate_up = false;
    auto c_eager = udf::backends::create_cuda_execution_session(eager_opts);
    assert(c_eager->load_from_safetensors(om.cfg, loader, 32).ok());
    udf::core::MvpEngine eager_engine;
    assert(eager_engine.initialize(om.cfg, c_eager->model_weights(), c_eager.get(), 32, 8, 128).ok());
    auto eager_gen = eager_engine.generate_tokens(prompt, 4, greedy);
    assert(eager_gen.ok() && eager_gen.value() == cuda_gen.value());
    assert(c_eager->graph_replay_count() == 0);

    // 5. Cross-KV-block (>= 16 tokens) Arena paging check under CUDA Graph vs Eager & CPU.
    udf::core::MvpEngine cross_cuda;
    assert(cross_cuda.initialize(om.cfg, c_sess->model_weights(), c_sess.get(), 32, 8, 128).ok());
    auto cross_gen = cross_cuda.generate_tokens(prompt, 20, greedy);
    assert(cross_gen.ok() && cross_gen.value().size() == 20);
    assert(c_sess->arena_telemetry().peak_kv_blocks >= 2U * om.cfg.num_hidden_layers);

    udf::core::MvpEngine cross_eager;
    assert(cross_eager.initialize(om.cfg, c_eager->model_weights(), c_eager.get(), 32, 8, 128).ok());
    auto cross_eager_gen = cross_eager.generate_tokens(prompt, 20, greedy);
    assert(cross_eager_gen.ok() && cross_eager_gen.value() == cross_gen.value());

    const auto last_oracle_20 = [&]() {
        std::vector<std::int32_t> seq = prompt;
        for (int i = 0; i < 19; ++i) seq.push_back(cross_gen.value()[i]);
        return run_fp32_oracle_last_logits(om, seq);
    }();
    std::size_t best_20 = 0;
    for (std::size_t v = 1; v < om.cfg.vocab_size; ++v) {
        if (last_oracle_20[v] > last_oracle_20[best_20]) best_20 = v;
    }
    assert(cross_gen.value()[19] == static_cast<std::int32_t>(best_20));

    auto cpu_sess = udf::backends::create_cpu_execution_session();
    assert(cpu_sess->load_from_safetensors(om.cfg, loader, 32).ok());
    udf::core::MvpEngine cpu_engine;
    assert(cpu_engine.initialize(om.cfg, cpu_sess->model_weights(), cpu_sess.get(), 32, 8, 128).ok());
    auto cpu_gen = cpu_engine.generate_tokens(prompt, 4, greedy);
    assert(cpu_gen.ok());
    assert(cuda_gen.value()[0] == cpu_gen.value()[0]);

    // 5. Stochastic Top-K / Top-P + Repetition Penalty GPU determinism (exercises graph with dynamic meta).
    udf::core::SamplingParams stoch;
    stoch.temperature = 0.8f;
    stoch.top_k = 20;
    stoch.top_p = 0.9f;
    stoch.repetition_penalty = 1.15f;
    stoch.seed = 777;
    auto stoch1 = engine_logits.generate_tokens(prompt, 5, stoch);
    auto stoch2 = engine_logits.generate_tokens(prompt, 5, stoch);
    assert(stoch1.ok() && stoch2.ok());
    assert(stoch1.value().size() == 5);
    assert(stoch1.value() == stoch2.value());
}

} // namespace

int main() {
    if (!udf::backends::is_cuda_device_available()) {
        auto c_sess = udf::backends::create_cuda_execution_session();
        assert(c_sess == nullptr);
        std::cout << "[SKIP] test_cuda_execution (No CUDA GPU device available in current context)\n";
        return 0;
    }

    const auto tmp = std::filesystem::temp_directory_path();
    const auto f_qwen25 = tmp / "udf_cuda_qwen25_awq.safetensors";
    const auto f_qwen3 = tmp / "udf_cuda_qwen3_gptq.safetensors";
    const auto f_moe = tmp / "udf_cuda_moe_awq.safetensors";

    run_cuda_fixture_test(f_qwen25, udf::core::ModelArchKind::Dense, true, true, false, 1101);
    run_cuda_fixture_test(f_qwen3, udf::core::ModelArchKind::Dense, false, false, true, 2202);
    run_cuda_fixture_test(f_moe, udf::core::ModelArchKind::SparseMoE, true, false, true, 3303);

    std::error_code ec;
    std::filesystem::remove(f_qwen25, ec);
    std::filesystem::remove(f_qwen3, ec);
    std::filesystem::remove(f_moe, ec);

    std::cout << "[PASS] test_cuda_execution\n";
    return 0;
}
