#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/core/tokenizer.hpp"
#include "udf/pal/mapped_file.hpp"

namespace {

struct RawEntry {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> bytes;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<RawEntry>& entries) {
    std::ostringstream hdr;
    hdr << "{";
    std::uint64_t off = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) hdr << ",";
        hdr << "\"" << entries[i].name << "\":{\"dtype\":\"" << entries[i].dtype << "\",\"shape\":[";
        for (std::size_t d = 0; d < entries[i].shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << entries[i].shape[d];
        }
        const std::uint64_t end = off + entries[i].bytes.size();
        hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
        off = end;
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((hs.size() % 8) != 0) hs.push_back(' ');
    const std::uint64_t hlen = hs.size();
    std::ofstream ofs(path, std::ios::binary);
    assert(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    ofs.write(hs.data(), static_cast<std::streamsize>(hs.size()));
    for (const auto& e : entries) {
        ofs.write(reinterpret_cast<const char*>(e.bytes.data()),
                  static_cast<std::streamsize>(e.bytes.size()));
    }
}

template <typename T>
RawEntry make_entry(const std::string& name,
                    const std::string& dtype,
                    const std::vector<std::uint64_t>& shape,
                    const std::vector<T>& vals) {
    RawEntry e;
    e.name = name;
    e.dtype = dtype;
    e.shape = shape;
    e.bytes.resize(vals.size() * sizeof(T));
    std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
    return e;
}

void test_real_autoawq_and_autogptq_packing() {
    // Independent forward-packing matching AutoAWQ Python:
    //   order_map = [0, 2, 4, 6, 1, 3, 5, 7]
    //   for col in range(N // 8):
    //       for i in range(8):
    //           iweight[:, col] |= intweight[:, col * 8 + order_map[i]] << (i * 4)
    constexpr std::uint32_t K = 128;
    constexpr std::uint32_t N = 16;
    constexpr std::uint32_t G = 128;
    constexpr std::uint32_t kOrderMap[8] = {0, 2, 4, 6, 1, 3, 5, 7};

    std::vector<std::uint8_t> intweight(K * N);
    std::vector<std::uint8_t> zeros(N);
    std::vector<std::uint16_t> scales(N);
    for (std::uint32_t k = 0; k < K; ++k) {
        for (std::uint32_t n = 0; n < N; ++n) {
            intweight[k * N + n] = static_cast<std::uint8_t>((k * 3 + n * 5 + 1) & 0x0FU);
        }
    }
    for (std::uint32_t n = 0; n < N; ++n) {
        zeros[n] = static_cast<std::uint8_t>((n + 2) & 0x0FU);
        scales[n] = udf::backends::f32_to_fp16_bits(0.125f * static_cast<float>(1 + (n % 4)));
    }

    std::vector<std::int32_t> awq_qw(K * (N / 8), 0);
    for (std::uint32_t k = 0; k < K; ++k) {
        for (std::uint32_t col = 0; col < N / 8; ++col) {
            std::uint32_t packed = 0;
            for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint8_t w = intweight[k * N + col * 8 + kOrderMap[i]];
                packed |= (static_cast<std::uint32_t>(w) << (i * 4U));
            }
            awq_qw[k * (N / 8) + col] = static_cast<std::int32_t>(packed);
        }
    }
    std::vector<std::int32_t> awq_qz(N / 8, 0);
    for (std::uint32_t col = 0; col < N / 8; ++col) {
        std::uint32_t packed = 0;
        for (std::uint32_t i = 0; i < 8; ++i) {
            packed |= (static_cast<std::uint32_t>(zeros[col * 8 + kOrderMap[i]]) << (i * 4U));
        }
        awq_qz[col] = static_cast<std::int32_t>(packed);
    }

    const auto tmp_awq = std::filesystem::temp_directory_path() / "udf_test_real_autoawq.safetensors";
    write_safetensors(tmp_awq, {
        make_entry("lin.qweight", "I32", {K, N / 8}, awq_qw),
        make_entry("lin.scales", "F16", {1, N}, scales),
        make_entry("lin.qzeros", "I32", {1, N / 8}, awq_qz),
    });

    auto opener = [](const std::string& p)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(p);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };
    udf::core::SafetensorsWeightLoader loader(opener);
    assert(loader.open(tmp_awq.string()).ok());

    udf::backends::CpuQuantLinearWeight repacked;
    assert(udf::backends::repack_linear_for_cpu(
               loader, "lin", K, N, G, 128, false, repacked)
               .ok());
    assert(repacked.zero_mode == udf::core::QuantZeroMode::AsymmetricPerGroup);

    for (std::uint32_t n = 0; n < N; ++n) {
        assert(repacked.qzeros[n] == zeros[n]);
        const std::uint8_t* row = repacked.packed_w.data() + n * repacked.weight_row_stride_bytes;
        for (std::uint32_t k = 0; k < K; ++k) {
            const std::uint8_t b = row[k / 2];
            const std::uint8_t unpacked = (k % 2 == 0) ? (b & 0x0FU) : (b >> 4);
            assert(unpacked == intweight[k * N + n]);
        }
    }

    // AutoGPTQ packing with historical (zp - 1) qzeros offset (zp in 1..16, e.g. 8 -> 7) and g_idx check.
    std::vector<std::uint8_t> gptq_zeros(N);
    for (std::uint32_t n = 0; n < N; ++n) {
        gptq_zeros[n] = static_cast<std::uint8_t>(1U + (n % 16U));
    }
    std::vector<std::int32_t> gptq_qw((K / 8) * N, 0);
    for (std::uint32_t kb = 0; kb < K / 8; ++kb) {
        for (std::uint32_t n = 0; n < N; ++n) {
            std::uint32_t packed = 0;
            for (std::uint32_t j = 0; j < 8; ++j) {
                packed |= (static_cast<std::uint32_t>(intweight[(kb * 8 + j) * N + n]) << (j * 4U));
            }
            gptq_qw[kb * N + n] = static_cast<std::int32_t>(packed);
        }
    }
    std::vector<std::int32_t> gptq_qz(N / 8, 0);
    for (std::uint32_t nb = 0; nb < N / 8; ++nb) {
        std::uint32_t packed = 0;
        for (std::uint32_t c = 0; c < 8; ++c) {
            const std::uint32_t stored = gptq_zeros[nb * 8 + c] - 1U;
            packed |= (stored << (c * 4U));
        }
        gptq_qz[nb] = static_cast<std::int32_t>(packed);
    }
    std::vector<std::int32_t> id_gidx(K, 0);
    const auto tmp_gptq = std::filesystem::temp_directory_path() / "udf_test_real_autogptq.safetensors";
    write_safetensors(tmp_gptq, {
        make_entry("lin.qweight", "I32", {K / 8, N}, gptq_qw),
        make_entry("lin.scales", "F16", {1, N}, scales),
        make_entry("lin.qzeros", "I32", {1, N / 8}, gptq_qz),
        make_entry("lin.g_idx", "I32", {K}, id_gidx),
    });
    assert(loader.open(tmp_gptq.string()).ok());
    udf::backends::CpuQuantLinearWeight gptq_rep;
    assert(udf::backends::repack_linear_for_cpu(
               loader, "lin", K, N, G, 128, false, gptq_rep)
               .ok());
    for (std::uint32_t n = 0; n < N; ++n) {
        assert(gptq_rep.qzeros[n] == gptq_zeros[n]);
    }

    // Non-identity g_idx (desc_act=true) must be rejected explicitly.
    id_gidx[0] = 1;
    write_safetensors(tmp_gptq, {
        make_entry("lin.qweight", "I32", {K / 8, N}, gptq_qw),
        make_entry("lin.scales", "F16", {1, N}, scales),
        make_entry("lin.qzeros", "I32", {1, N / 8}, gptq_qz),
        make_entry("lin.g_idx", "I32", {K}, id_gidx),
    });
    assert(loader.open(tmp_gptq.string()).ok());
    auto bad_st = udf::backends::repack_linear_for_cpu(
        loader, "lin", K, N, G, 128, false, gptq_rep);
    assert(bad_st.code() == udf::core::StatusCode::NotSupported);

    std::error_code ec;
    std::filesystem::remove(tmp_awq, ec);
    std::filesystem::remove(tmp_gptq, ec);
}

void test_hf_config_parsing_and_tied_embeddings() {
    // 1. Qwen3 Dense config.json with explicit head_dim != hidden_size/num_heads.
    const std::string qwen3_cfg = R"({
      "model_type": "qwen3",
      "vocab_size": 151936,
      "hidden_size": 2048,
      "intermediate_size": 6144,
      "num_hidden_layers": 28,
      "num_attention_heads": 16,
      "num_key_value_heads": 8,
      "head_dim": 128,
      "rms_norm_eps": 1e-06,
      "rope_theta": 1000000.0,
      "tie_word_embeddings": true,
      "quantization_config": {
        "quant_method": "awq",
        "bits": 4,
        "group_size": 128,
        "zero_point": true
      }
    })";
    udf::core::ModelConfig cfg;
    udf::core::HfQuantMetadata qm;
    assert(udf::core::parse_hf_config_json(qwen3_cfg, cfg, qm).ok());
    assert(cfg.arch == udf::core::ModelArchKind::Dense);
    assert(cfg.head_dim == 128);
    assert(cfg.use_qk_norm);
    assert(!cfg.use_qkv_bias);
    assert(cfg.tie_word_embeddings);
    assert(cfg.quant_zero_mode == udf::core::QuantZeroMode::AsymmetricPerGroup);

    // 2. Qwen1.5-MoE-A2.7B (qwen2_moe) with shared_expert_intermediate_size.
    const std::string qwen2_moe_cfg = R"({
      "model_type": "qwen2_moe",
      "vocab_size": 151936,
      "hidden_size": 2048,
      "num_hidden_layers": 24,
      "num_attention_heads": 16,
      "num_key_value_heads": 16,
      "num_experts": 60,
      "num_experts_per_tok": 4,
      "moe_intermediate_size": 1408,
      "shared_expert_intermediate_size": 5632,
      "norm_topk_prob": false,
      "quantization_config": {
        "quant_method": "gptq",
        "bits": 4,
        "group_size": 128,
        "sym": true,
        "desc_act": false
      }
    })";
    assert(udf::core::parse_hf_config_json(qwen2_moe_cfg, cfg, qm).ok());
    assert(cfg.arch == udf::core::ModelArchKind::SparseMoE);
    assert(cfg.num_experts == 60);
    assert(cfg.num_experts_per_tok == 4);
    assert(cfg.shared_expert_intermediate_size == 5632);
    assert(!cfg.norm_topk_prob);
    assert(cfg.quant_zero_mode == udf::core::QuantZeroMode::Symmetric8);

    // 3. Full HF directory load with tie_word_embeddings=true verifying zero duplicate lm_head memory.
    const auto dir = std::filesystem::temp_directory_path() / "udf_test_hf_tied_dir";
    std::filesystem::create_directories(dir);
    {
        std::ofstream ofs(dir / "config.json");
        ofs << R"({
          "model_type": "qwen2",
          "vocab_size": 64,
          "hidden_size": 128,
          "intermediate_size": 256,
          "num_hidden_layers": 1,
          "num_attention_heads": 2,
          "num_key_value_heads": 2,
          "head_dim": 64,
          "tie_word_embeddings": true,
          "quantization_config": { "quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true }
        })";
    }
    std::vector<RawEntry> entries;
    entries.push_back(make_entry("model.embed_tokens.weight", "F16", {64, 128},
                                 std::vector<std::uint16_t>(64 * 128, 0x3800)));
    entries.push_back(make_entry("model.norm.weight", "F16", {128},
                                 std::vector<std::uint16_t>(128, 0x3C00)));
    entries.push_back(make_entry("model.layers.0.input_layernorm.weight", "F16", {128},
                                 std::vector<std::uint16_t>(128, 0x3C00)));
    entries.push_back(make_entry("model.layers.0.post_attention_layernorm.weight", "F16", {128},
                                 std::vector<std::uint16_t>(128, 0x3C00)));
    auto add_gptq_dummy = [&](const std::string& p, std::uint32_t in_f, std::uint32_t out_f) {
        entries.push_back(make_entry(p + ".qweight", "I32", {in_f / 8, out_f},
                                     std::vector<std::int32_t>((in_f / 8) * out_f, 0x11111111)));
        entries.push_back(make_entry(p + ".scales", "F16", {in_f / 128, out_f},
                                     std::vector<std::uint16_t>((in_f / 128) * out_f, 0x3800)));
    };
    add_gptq_dummy("model.layers.0.self_attn.q_proj", 128, 128);
    add_gptq_dummy("model.layers.0.self_attn.k_proj", 128, 128);
    add_gptq_dummy("model.layers.0.self_attn.v_proj", 128, 128);
    add_gptq_dummy("model.layers.0.self_attn.o_proj", 128, 128);
    add_gptq_dummy("model.layers.0.mlp.gate_proj", 128, 256);
    add_gptq_dummy("model.layers.0.mlp.up_proj", 128, 256);
    add_gptq_dummy("model.layers.0.mlp.down_proj", 256, 128);
    write_safetensors(dir / "model.safetensors", entries);

    auto opener = [](const std::string& p)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(p);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };
    udf::core::HfModelLoader hf(opener);
    assert(hf.open(dir.string()).ok());
    assert(hf.config().tie_word_embeddings);
    assert(!hf.config().use_qkv_bias); // Auto-refined to false because q_proj.bias absent!

    auto session = udf::backends::create_cpu_execution_session();
    assert(session->load_from_safetensors(hf.config(), hf.weights(), 8).ok());
    // Must share the exact same memory pointer when tie_word_embeddings=true!
    assert(session->model_weights().lm_head_w.ptr == session->model_weights().embed_tokens.ptr);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

void test_bpe_tokenizer_pretokenize_and_streaming() {
    udf::core::BpeTokenizer tok;

    // 1. Pre-tokenizer state machine checks (matching Qwen2/Qwen3 cl100k rules).
    {
        const auto p1 = tok.pretokenize_qwen2("I'm don't we're you've they'll she'd");
        const std::vector<std::string> exp1 = {
            "I", "'m", " don", "'t", " we", "'re", " you", "'ve", " they", "'ll", " she", "'d"};
        assert(p1 == exp1);

        const auto p2 = tok.pretokenize_qwen2("    def foo(x=123):\n        return 'ok'");
        const std::vector<std::string> exp2 = {
            "   ", " def", " foo", "(x", "=", "1", "2", "3", "):\n",
            "       ", " return", " '", "ok", "'"};
        assert(p2 == exp2);

        const auto p3 = tok.pretokenize_qwen2("你好世界2026! Hello🚀\n");
        const std::vector<std::string> exp3 = {
            "你好世界", "2", "0", "2", "6", "!", " Hello", "🚀\n"};
        assert(p3 == exp3);
    }

    // 2. Build byte-level BPE tokenizer.json (testing both string and ["a","b"] array merges).
    // Include all 256 byte-level UTF-8 base tokens + merged tokens + split multi-byte UTF-8 test!
    std::ostringstream tj;
    tj << R"({"added_tokens":[)"
       << R"({"id":260,"content":"<|endoftext|>","special":true},)"
       << R"({"id":261,"content":"<|im_start|>","special":true},)"
       << R"({"id":262,"content":"<|im_end|>","special":true}],)"
       << R"("model":{"type":"BPE","vocab":{)";

    // Emit the 256 byte-level GPT-2 tokens at IDs 0..255.
    std::vector<std::string> byte_syms(256);
    std::uint32_t extra = 0;
    auto push_cp = [](std::uint32_t cp, std::string& out) {
        if (cp < 0x80U) {
            out.push_back(static_cast<char>(cp));
        } else {
            out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
    };
    auto json_escape = [](const std::string& s) {
        std::string r;
        for (unsigned char c : s) {
            if (c == '"') r += "\\\"";
            else if (c == '\\') r += "\\\\";
            else r.push_back(static_cast<char>(c));
        }
        return r;
    };
    for (int b = 0; b < 256; ++b) {
        const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const std::uint32_t cp = keep ? static_cast<std::uint32_t>(b) : (256U + extra++);
        push_cp(cp, byte_syms[b]);
        if (b > 0) tj << ",";
        tj << "\"" << json_escape(byte_syms[b]) << "\":" << b;
    }

    // Add merged vocab entries:
    // "Ġ" (byte 32) + "H" (72) -> "ĠH" (256)
    // "e" (101) + "l" (108) -> "el" (257)
    // "el" + "l" (108) -> "ell" (258)
    // First 2 bytes of 🚀 (F0 9F 9A 80) -> token 259, last 2 bytes -> 259b? Use byte fallback on 🚀!
    // Wait: test streaming split by keeping 🚀 unmerged (4 separate byte tokens F0, 9F, 9A, 80)
    // OR merging first 2 bytes into 259 so StreamingDecoder buffers partial multi-byte UTF-8!
    tj << ",\"" << byte_syms[32] << "H\":256"
       << ",\"el\":257"
       << ",\"ell\":258"
       << ",\"" << byte_syms[0xF0] << byte_syms[0x9F] << "\":259"
       << R"(},"merges":[)"
       << "\"" << byte_syms[32] << " H\","
       << "[\"e\",\"l\"],"
       << "[\"el\",\"l\"],"
       << "[\"" << byte_syms[0xF0] << "\",\"" << byte_syms[0x9F] << "\"]"
       << R"(]}})";

    const std::string tok_cfg = R"({"eos_token":"<|im_end|>"})";
    assert(tok.load_from_json_bytes(tj.str(), tok_cfg).ok());
    assert(tok.eos_token_id() == 262);
    assert(tok.im_end_token_id() == 262);

    const std::string sample = "<|im_start|>user\n Hell 你好 🚀<|im_end|>";
    auto enc = tok.encode(sample, true);
    assert(enc.ok());
    const auto& ids = enc.value();
    assert(!ids.empty());
    assert(ids.front() == 261); // <|im_start|>
    assert(ids.back() == 262);  // <|im_end|>

    // Verify full roundtrip with and without special tokens.
    auto dec_full = tok.decode(ids, false);
    assert(dec_full.ok() && dec_full.value() == sample);
    auto dec_no_sp = tok.decode(ids, true);
    assert(dec_no_sp.ok() && dec_no_sp.value() == "user\n Hell 你好 🚀");

    // Verify incremental StreamingDecoder holds partial UTF-8 bytes of 🚀 until final byte arrives!
    udf::core::BpeTokenizer::StreamingDecoder sdec(&tok, true);
    std::string streamed;
    // Token 259 = [0xF0, 0x9F], byte 0x9A, byte 0x80
    assert(sdec.push_token(259).empty());
    assert(sdec.push_token(0x9A).empty());
    const std::string emitted = sdec.push_token(0x80);
    assert(emitted == "🚀");
    streamed += emitted + sdec.flush();
    assert(streamed == "🚀");
}

} // namespace

int main() {
    test_real_autoawq_and_autogptq_packing();
    test_hf_config_parsing_and_tied_embeddings();
    test_bpe_tokenizer_pretokenize_and_streaming();
    std::cout << "[PASS] test_hf_loader_and_tokenizer\n";
    return 0;
}
