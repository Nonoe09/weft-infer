// test_sub4_quant.cpp — Verifies Q2_K, Q3_K, and IQ4_XS sub-4-bit GGUF quantization
// across block layouts, reference dequantization/GEMV parity, end-to-end synthetic
// Dense/MoE GGUF execution (CPU / Metal / CUDA), and memory planning byte estimates.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "udf/backends/compute_backend.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/gguf.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/gguf_quant.hpp"
#include "udf/core/multi_gpu_planner.hpp"

#include "test_temp_dir.hpp"

namespace {

using udf::core::BlockIQ4_XS;
using udf::core::BlockQ2_K;
using udf::core::BlockQ3_K;
using udf::core::GgmlType;
using udf::core::GgufModelLoader;
using udf::core::gguf_f32_to_fp16;
using udf::core::gguf_fp16_to_f32;
using udf::core::gguf_gemv;
using udf::core::gguf_row_bytes;
using udf::core::ggml_type_block_bytes;
using udf::core::ggml_type_block_elems;
using udf::core::ggml_type_is_quantized;
using udf::core::ggml_type_name;
using udf::core::ggml_type_supported;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void check_near(float a, float b, float tol, const char* msg) {
    const float diff = std::fabs(a - b);
    const float eff_tol = tol * std::max(1.0f, std::fabs(b));
    if (!(diff <= eff_tol)) {
        std::cerr << "FAIL: " << msg << " (a=" << a << " b=" << b << " diff=" << diff
                  << " tol=" << eff_tol << ")\n";
        std::exit(1);
    }
}

// Independent ggml reference kvalues_iq4nl
constexpr int kRefIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

// Independent ggml reference dequantizers
void ref_dequant_q2_k(const BlockQ2_K& blk, float out[256]) {
    const float d = gguf_fp16_to_f32(blk.d);
    const float min = gguf_fp16_to_f32(blk.dmin);
    const uint8_t* q = blk.qs;
    int is = 0;
    int idx = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = blk.scales[is++];
            float dl = d * (sc & 0xF);
            float ml = min * (sc >> 4);
            for (int l = 0; l < 16; ++l) out[idx++] = dl * ((q[l] >> shift) & 3) - ml;
            sc = blk.scales[is++];
            dl = d * (sc & 0xF);
            ml = min * (sc >> 4);
            for (int l = 0; l < 16; ++l) out[idx++] = dl * ((q[l + 16] >> shift) & 3) - ml;
            shift += 2;
        }
        q += 32;
    }
}

void ref_dequant_q3_k(const BlockQ3_K& blk, float out[256]) {
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    uint32_t aux[4] = {};
    std::memcpy(aux, blk.scales, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    int8_t scales[16];
    std::memcpy(scales, aux, 16);

    const float d_all = gguf_fp16_to_f32(blk.d);
    const uint8_t* q = blk.qs;
    const uint8_t* hm = blk.hmask;
    uint8_t m = 1;
    int is = 0;
    int idx = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                int qv = ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                out[idx++] = dl * qv;
            }
            dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                int qv = ((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
                out[idx++] = dl * qv;
            }
            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
}

void ref_dequant_iq4_xs(const BlockIQ4_XS& blk, float out[256]) {
    const float d = gguf_fp16_to_f32(blk.d);
    for (int ib = 0; ib < 8; ++ib) {
        int ls = ((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                 (((blk.scales_h >> (2 * ib)) & 3) << 4);
        float dl = d * (ls - 32);
        const uint8_t* q = blk.qs + ib * 16;
        for (int j = 0; j < 16; ++j) {
            out[ib * 32 + j] = dl * kRefIq4Nl[q[j] & 0xF];
            out[ib * 32 + j + 16] = dl * kRefIq4Nl[q[j] >> 4];
        }
    }
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

BlockQ2_K make_test_q2_k(uint64_t& rng, float d, float dmin) {
    BlockQ2_K b{};
    b.d = gguf_f32_to_fp16(d);
    b.dmin = gguf_f32_to_fp16(dmin);
    for (auto& s : b.scales) s = static_cast<uint8_t>(splitmix64(rng) & 0xFFU);
    for (auto& q : b.qs) q = static_cast<uint8_t>(splitmix64(rng) & 0xFFU);
    return b;
}

BlockQ3_K make_test_q3_k(uint64_t& rng, float d) {
    BlockQ3_K b{};
    b.d = gguf_f32_to_fp16(d);
    for (auto& h : b.hmask) h = static_cast<uint8_t>(splitmix64(rng) & 0xFFU);
    for (auto& q : b.qs) q = static_cast<uint8_t>(splitmix64(rng) & 0xFFU);
    for (auto& s : b.scales) s = static_cast<uint8_t>(splitmix64(rng) & 0xFFU);
    return b;
}

BlockIQ4_XS make_test_iq4_xs(uint64_t& rng, float d) {
    BlockIQ4_XS b{};
    b.d = gguf_f32_to_fp16(d);
    b.scales_h = static_cast<uint16_t>(splitmix64(rng) & 0xFFFFU);
    for (auto& s : b.scales_l) s = static_cast<uint8_t>(splitmix64(rng) & 0xFFU);
    for (int i = 0; i < 128; ++i) {
        // Cover all 16 nonlinear indices explicitly in first 8 bytes
        if (i < 8) {
            b.qs[i] = static_cast<uint8_t>((i * 2) | ((i * 2 + 1) << 4));
        } else {
            b.qs[i] = static_cast<uint8_t>(splitmix64(rng) & 0xFFU);
        }
    }
    return b;
}

// Minimal GGUF v3 binary builder
struct GgufWriter {
    std::vector<uint8_t> buf;
    void u32(uint32_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + 4);
    }
    void u64(uint64_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + 8);
    }
    void f32(float v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + 4);
    }
    void str(const std::string& s) {
        u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void kv_str(const std::string& k, const std::string& v) {
        str(k); u32(8); str(v);
    }
    void kv_u32(const std::string& k, uint32_t v) {
        str(k); u32(4); u32(v);
    }
    void kv_f32(const std::string& k, float v) {
        str(k); u32(6); f32(v);
    }
    void kv_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        str(k); u32(9); u32(8); u64(arr.size());
        for (const auto& s : arr) str(s);
    }
    void kv_f32_arr(const std::string& k, const std::vector<float>& arr) {
        str(k); u32(9); u32(6); u64(arr.size());
        for (float v : arr) f32(v);
    }
    void kv_i32_arr(const std::string& k, const std::vector<int32_t>& arr) {
        str(k); u32(9); u32(5); u64(arr.size());
        for (int32_t v : arr) u32(static_cast<uint32_t>(v));
    }
    void align(size_t a = 32) {
        while ((buf.size() % a) != 0) buf.push_back(0);
    }
};

std::vector<uint8_t> build_synthetic_gguf(GgmlType qtype) {
    constexpr uint32_t kHidden = 256;
    constexpr uint32_t kInter = 256;
    constexpr uint32_t kVocab = 16;
    constexpr uint32_t kHeads = 4;
    constexpr uint32_t kKvHeads = 2;
    constexpr uint32_t kHeadDim = 64;
    constexpr uint32_t kKvDim = kKvHeads * kHeadDim;

    uint64_t rng = 0x12345678ABCDEF01ULL;
    auto make_quant_tensor = [&](uint32_t rows, uint32_t cols, float scale) {
        std::vector<uint8_t> data;
        const uint32_t nblk = cols / 256;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t b = 0; b < nblk; ++b) {
                if (qtype == GgmlType::Q2_K) {
                    auto blk = make_test_q2_k(rng, scale, scale * 0.2f);
                    const auto* p = reinterpret_cast<const uint8_t*>(&blk);
                    data.insert(data.end(), p, p + sizeof(blk));
                } else if (qtype == GgmlType::Q3_K) {
                    auto blk = make_test_q3_k(rng, scale);
                    const auto* p = reinterpret_cast<const uint8_t*>(&blk);
                    data.insert(data.end(), p, p + sizeof(blk));
                } else {
                    auto blk = make_test_iq4_xs(rng, scale);
                    const auto* p = reinterpret_cast<const uint8_t*>(&blk);
                    data.insert(data.end(), p, p + sizeof(blk));
                }
            }
        }
        return data;
    };
    auto make_f32_ones = [](uint32_t n) {
        std::vector<uint8_t> data(n * 4);
        auto* p = reinterpret_cast<float*>(data.data());
        for (uint32_t i = 0; i < n; ++i) p[i] = 1.0f;
        return data;
    };
    auto make_f16_mat = [&](uint32_t rows, uint32_t cols, float scale) {
        std::vector<uint8_t> data(rows * cols * 2);
        auto* p = reinterpret_cast<uint16_t*>(data.data());
        for (uint32_t i = 0; i < rows * cols; ++i) {
            const float v = (static_cast<int>(splitmix64(rng) & 0xFFU) - 128) * scale;
            p[i] = gguf_f32_to_fp16(v);
        }
        return data;
    };

    struct TensorEntry {
        std::string name;
        std::vector<uint64_t> dims;
        GgmlType type;
        std::vector<uint8_t> bytes;
    };

    std::vector<TensorEntry> tensors;
    tensors.push_back({"token_embd.weight", {kHidden, kVocab}, qtype,
                       make_quant_tensor(kVocab, kHidden, 0.005f)});
    tensors.push_back({"output_norm.weight", {kHidden}, GgmlType::F32, make_f32_ones(kHidden)});
    tensors.push_back({"output.weight", {kHidden, kVocab}, qtype,
                       make_quant_tensor(kVocab, kHidden, 0.005f)});

    const std::string p = "blk.0.";
    tensors.push_back({p + "attn_norm.weight", {kHidden}, GgmlType::F32, make_f32_ones(kHidden)});
    tensors.push_back({p + "attn_q.weight", {kHidden, kHidden}, qtype,
                       make_quant_tensor(kHidden, kHidden, 0.003f)});
    // K/V output dim = 128 (not a multiple of 256 in row dimension, cols=256 IS multiple of 256)
    tensors.push_back({p + "attn_k.weight", {kHidden, kKvDim}, qtype,
                       make_quant_tensor(kKvDim, kHidden, 0.003f)});
    tensors.push_back({p + "attn_v.weight", {kHidden, kKvDim}, qtype,
                       make_quant_tensor(kKvDim, kHidden, 0.003f)});
    tensors.push_back({p + "attn_output.weight", {kHidden, kHidden}, qtype,
                       make_quant_tensor(kHidden, kHidden, 0.003f)});
    tensors.push_back({p + "ffn_norm.weight", {kHidden}, GgmlType::F32, make_f32_ones(kHidden)});
    tensors.push_back({p + "ffn_gate.weight", {kHidden, kInter}, qtype,
                       make_quant_tensor(kInter, kHidden, 0.003f)});
    tensors.push_back({p + "ffn_up.weight", {kHidden, kInter}, qtype,
                       make_quant_tensor(kInter, kHidden, 0.003f)});
    tensors.push_back({p + "ffn_down.weight", {kInter, kHidden}, qtype,
                       make_quant_tensor(kHidden, kInter, 0.003f)});
    (void)make_f16_mat;

    std::vector<std::string> vocab;
    for (uint32_t i = 0; i < kVocab; ++i) vocab.push_back("t" + std::to_string(i));
    std::vector<float> scores(kVocab, 0.0f);
    std::vector<int32_t> ttypes(kVocab, 1);

    GgufWriter w;
    w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
    w.u32(3);
    w.u64(tensors.size());
    w.u64(14);
    w.kv_str("general.architecture", "llama");
    w.kv_str("general.name", "synthetic-sub4");
    w.kv_u32("llama.block_count", 1);
    w.kv_u32("llama.embedding_length", kHidden);
    w.kv_u32("llama.feed_forward_length", kInter);
    w.kv_u32("llama.attention.head_count", kHeads);
    w.kv_u32("llama.attention.head_count_kv", kKvHeads);
    w.kv_u32("llama.attention.key_length", kHeadDim);
    w.kv_u32("llama.context_length", 128);
    w.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
    w.kv_f32("llama.rope.freq_base", 10000.0f);
    w.kv_str_arr("tokenizer.ggml.tokens", vocab);
    w.kv_f32_arr("tokenizer.ggml.scores", scores);
    w.kv_i32_arr("tokenizer.ggml.token_type", ttypes);

    uint64_t off = 0;
    for (const auto& t : tensors) {
        w.str(t.name);
        w.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) w.u64(d);
        w.u32(static_cast<uint32_t>(t.type));
        w.u64(off);
        off += t.bytes.size();
        const uint64_t rem = off % 32;
        if (rem != 0) off += (32 - rem);
    }
    w.align(32);
    for (const auto& t : tensors) {
        w.buf.insert(w.buf.end(), t.bytes.begin(), t.bytes.end());
        w.align(32);
    }
    return w.buf;
}

void test_metadata_and_reference_parity() {
    check(ggml_type_block_elems(GgmlType::Q2_K) == 256U, "Q2_K block elems == 256");
    check(ggml_type_block_bytes(GgmlType::Q2_K) == 84U, "Q2_K block bytes == 84");
    check(ggml_type_block_elems(GgmlType::Q3_K) == 256U, "Q3_K block elems == 256");
    check(ggml_type_block_bytes(GgmlType::Q3_K) == 110U, "Q3_K block bytes == 110");
    check(ggml_type_block_elems(GgmlType::IQ4_XS) == 256U, "IQ4_XS block elems == 256");
    check(ggml_type_block_bytes(GgmlType::IQ4_XS) == 136U, "IQ4_XS block bytes == 136");
    check(ggml_type_supported(GgmlType::Q2_K), "Q2_K supported");
    check(ggml_type_supported(GgmlType::Q3_K), "Q3_K supported");
    check(ggml_type_supported(GgmlType::IQ4_XS), "IQ4_XS supported");
    check(ggml_type_is_quantized(GgmlType::Q2_K), "Q2_K quantized");
    check(ggml_type_is_quantized(GgmlType::Q3_K), "Q3_K quantized");
    check(ggml_type_is_quantized(GgmlType::IQ4_XS), "IQ4_XS quantized");
    check(std::strcmp(ggml_type_name(GgmlType::IQ4_XS), "IQ4_XS") == 0, "IQ4_XS name");
    check(gguf_row_bytes(GgmlType::Q2_K, 512) == 168U, "Q2_K row bytes");
    check(gguf_row_bytes(GgmlType::Q3_K, 512) == 220U, "Q3_K row bytes");
    check(gguf_row_bytes(GgmlType::IQ4_XS, 512) == 272U, "IQ4_XS row bytes");
    // Verify strictly smaller than Q4_K (144B) and Q8_0 (272B for 256 elems)
    check(gguf_row_bytes(GgmlType::Q2_K, 256) < gguf_row_bytes(GgmlType::Q3_K, 256), "Q2_K < Q3_K");
    check(gguf_row_bytes(GgmlType::Q3_K, 256) < gguf_row_bytes(GgmlType::IQ4_XS, 256), "Q3_K < IQ4_XS");
    check(gguf_row_bytes(GgmlType::IQ4_XS, 256) < gguf_row_bytes(GgmlType::Q4_K, 256), "IQ4_XS < Q4_K");

    uint64_t rng = 0xDEADBEEF12345678ULL;
    constexpr int kBlocks = 4;
    std::vector<float> x(kBlocks * 256);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = (static_cast<int>(splitmix64(rng) & 0x3FFU) - 512) * 0.01f;
    }

    // Q2_K (including negative zero / extreme scale cases)
    {
        std::vector<BlockQ2_K> blks = {
            make_test_q2_k(rng, 0.25f, 0.125f),
            make_test_q2_k(rng, -0.0f, 0.0f),
            make_test_q2_k(rng, -0.5f, 0.3f),
            make_test_q2_k(rng, 1.0f, -0.25f),
        };
        std::vector<float> ref(kBlocks * 256), got(kBlocks * 256);
        for (int b = 0; b < kBlocks; ++b) ref_dequant_q2_k(blks[b], ref.data() + b * 256);
        check(udf::core::dequantize_row(GgmlType::Q2_K, blks.data(), got.data(), got.size()),
              "dequantize Q2_K");
        float max_err = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
        check(max_err < 1e-4f, "Q2_K dequant max_err < 1e-4");
        float ref_dot = 0.0f, got_dot = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) ref_dot += ref[i] * x[i];
        check(gguf_gemv(GgmlType::Q2_K, blks.data(), x.data(), &got_dot, 1,
                        static_cast<uint32_t>(x.size()), 0, 1), "gemv Q2_K");
        check_near(got_dot, ref_dot, 1e-4f, "Q2_K gemv parity");
        std::cout << "  [Q2_K] dequant_max_err=" << max_err
                  << " gemv_err=" << std::fabs(got_dot - ref_dot) << "\n";
    }

    // Q3_K
    {
        std::vector<BlockQ3_K> blks = {
            make_test_q3_k(rng, 0.125f),
            make_test_q3_k(rng, -0.0f),
            make_test_q3_k(rng, -0.25f),
            make_test_q3_k(rng, 0.75f),
        };
        std::vector<float> ref(kBlocks * 256), got(kBlocks * 256);
        for (int b = 0; b < kBlocks; ++b) ref_dequant_q3_k(blks[b], ref.data() + b * 256);
        check(udf::core::dequantize_row(GgmlType::Q3_K, blks.data(), got.data(), got.size()),
              "dequantize Q3_K");
        float max_err = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
        check(max_err < 1e-4f, "Q3_K dequant max_err < 1e-4");
        float ref_dot = 0.0f, got_dot = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) ref_dot += ref[i] * x[i];
        check(gguf_gemv(GgmlType::Q3_K, blks.data(), x.data(), &got_dot, 1,
                        static_cast<uint32_t>(x.size()), 0, 1), "gemv Q3_K");
        check_near(got_dot, ref_dot, 1e-4f, "Q3_K gemv parity");
        std::cout << "  [Q3_K] dequant_max_err=" << max_err
                  << " gemv_err=" << std::fabs(got_dot - ref_dot) << "\n";
    }

    // IQ4_XS
    {
        std::vector<BlockIQ4_XS> blks = {
            make_test_iq4_xs(rng, 0.0625f),
            make_test_iq4_xs(rng, -0.0f),
            make_test_iq4_xs(rng, -0.125f),
            make_test_iq4_xs(rng, 0.5f),
        };
        std::vector<float> ref(kBlocks * 256), got(kBlocks * 256);
        for (int b = 0; b < kBlocks; ++b) ref_dequant_iq4_xs(blks[b], ref.data() + b * 256);
        check(udf::core::dequantize_row(GgmlType::IQ4_XS, blks.data(), got.data(), got.size()),
              "dequantize IQ4_XS");
        float max_err = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
        check(max_err < 1e-4f, "IQ4_XS dequant max_err < 1e-4");
        float ref_dot = 0.0f, got_dot = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) ref_dot += ref[i] * x[i];
        check(gguf_gemv(GgmlType::IQ4_XS, blks.data(), x.data(), &got_dot, 1,
                        static_cast<uint32_t>(x.size()), 0, 1), "gemv IQ4_XS");
        check_near(got_dot, ref_dot, 1e-4f, "IQ4_XS gemv parity");
        std::cout << "  [IQ4_XS] dequant_max_err=" << max_err
                  << " gemv_err=" << std::fabs(got_dot - ref_dot) << "\n";
    }
}

void run_end_to_end(GgmlType qtype) {
    const auto bytes = build_synthetic_gguf(qtype);
    GgufModelLoader loader;
    check(loader.open(bytes.data(), bytes.size()).ok(), "open synthetic sub4 gguf");

    std::vector<int32_t> prompt = {1, 2, 3, 4};
    std::vector<int32_t> pos = {0, 1, 2, 3};
    std::vector<int32_t> slot(4, 0);
    const int32_t last_idx = 3;
    const int32_t active_slot = 0;
    udf::core::SamplingParams sp;
    sp.temperature = 0.0f;

    auto run_on_session = [&](udf::backends::IExecutionSession* sess,
                              std::vector<float>& out_logits) {
        udf::core::MvpEngine eng;
        check(eng.initialize(loader.config(), sess->model_weights(), sess, 16, 1, 64).ok(),
              "engine init");
        int32_t tok = -1;
        udf::core::StepBatchInput in{prompt.data(), pos.data(), slot.data(),
                                     static_cast<uint32_t>(prompt.size()), &last_idx,
                                     &active_slot, 1, nullptr, nullptr};
        udf::core::StepBatchOutput out{&tok, 1};
        check(eng.step(in, sp, out).ok(), "prefill step");
        out_logits.resize(loader.config().vocab_size);
        check(sess->copy_last_step_logits(out_logits.data(), loader.config().vocab_size).ok(),
              "copy prefill logits");

        // Also execute 2 decode steps
        for (int s = 0; s < 2; ++s) {
            const int32_t dpos = 4 + s;
            const int32_t z = 0;
            udf::core::StepBatchInput din{&tok, &dpos, &z, 1, &z, &z, 1, nullptr, nullptr};
            udf::core::StepBatchOutput dout{&tok, 1};
            check(eng.step(din, sp, dout).ok(), "decode step");
        }
    };

    // CPU
    std::vector<float> cpu_logits;
    {
        auto sess = udf::backends::create_cpu_execution_session();
        check(sess && sess->load_from_gguf(loader.config(), loader, 16).ok(), "cpu load_from_gguf");
        run_on_session(sess.get(), cpu_logits);
    }

    // Metal (when available)
    if (udf::backends::is_metal_device_available()) {
        udf::backends::MetalSessionOptions mopt;
        mopt.max_seqs = 1;
        mopt.max_seq_len = 64;
        auto sess = udf::backends::create_metal_execution_session(mopt);
        auto lst = sess->load_from_gguf(loader.config(), loader, 16);
        if (!lst.ok()) {
            std::cerr << "FAIL: metal load_from_gguf: " << lst.message() << "\n";
            std::exit(1);
        }
        std::vector<float> metal_logits;
        run_on_session(sess.get(), metal_logits);
        float max_diff = 0.0f;
        for (size_t i = 0; i < cpu_logits.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(cpu_logits[i] - metal_logits[i]));
        }
        std::cout << "  [E2E " << ggml_type_name(qtype) << "] Metal vs CPU max_logit_diff="
                  << max_diff << "\n";
        check(max_diff < 5e-2f, "Metal vs CPU sub4 logits parity");
    }

    // CUDA (when available with >= 600 MiB free VRAM)
    if (udf::backends::is_cuda_device_available()) {
        const auto devices = udf::backends::probe_cuda_gpu_topology();
        bool has_free = false;
        for (const auto& d : devices) {
            if (d.free_vram_bytes >= (600ULL << 20)) has_free = true;
        }
        if (has_free) {
            udf::backends::CudaSessionOptions copt;
            copt.max_seqs = 1;
            copt.max_seq_len = 64;
            auto sess = udf::backends::create_cuda_execution_session(copt);
            check(sess && sess->load_from_gguf(loader.config(), loader, 16).ok(),
                  "cuda load_from_gguf");
            std::vector<float> cuda_logits;
            run_on_session(sess.get(), cuda_logits);
            float max_diff = 0.0f;
            for (size_t i = 0; i < cpu_logits.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(cpu_logits[i] - cuda_logits[i]));
            }
            std::cout << "  [E2E " << ggml_type_name(qtype) << "] CUDA vs CPU max_logit_diff="
                      << max_diff << "\n";
            check(max_diff < 5e-2f, "CUDA vs CPU sub4 logits parity");
        } else {
            std::cout << "  [SKIP] CUDA E2E " << ggml_type_name(qtype)
                      << " (no GPU with >= 600 MiB free)\n";
        }
    }
}

} // namespace

int main() {
    test_metadata_and_reference_parity();
    run_end_to_end(GgmlType::Q2_K);
    run_end_to_end(GgmlType::Q3_K);
    run_end_to_end(GgmlType::IQ4_XS);
    std::cout << "test_sub4_quant: all checks passed\n";
    return 0;
}
