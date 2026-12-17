// v0.1 Phase A: multi-family model support, chat templates and the model advisor.
//
// Covers:
//   1. llama / mistral / mixtral config parsing (including Llama 3 RoPE scaling and
//      Mixtral's num_local_experts / block_sparse_moe naming).
//   2. The Llama 3 piecewise RoPE table against an independent reference.
//   3. Chat template detection + exact rendering, plus the incremental turn
//      suffix used by the REPL matching the whole-conversation render.
//   4. Real forward passes on synthetic llama and mixtral checkpoints (the Mixtral
//      tensors are written in w1/w2/w3 form so the alias mapping is exercised).
//   5. The hardware advisor's tiering on two very different machines.

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/chat_template.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/model_advisor.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/rope.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/pal/mapped_file.hpp"

namespace {

int g_failures = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

bool close_to(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

// ---------------------------------------------------------------------------
// Synthetic checkpoint writer (GPTQ/AWQ-style INT4 group-128 linears).
// ---------------------------------------------------------------------------
struct RawEntry {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> bytes;
};

template <typename T>
RawEntry make_entry(const std::string& name, const std::string& dtype,
                    std::vector<std::uint64_t> shape, const std::vector<T>& vals) {
    RawEntry e;
    e.name = name;
    e.dtype = dtype;
    e.shape = std::move(shape);
    e.bytes.resize(vals.size() * sizeof(T));
    std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
    return e;
}

void write_safetensors(const std::filesystem::path& path, const std::vector<RawEntry>& entries) {
    std::string header = "{";
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i) header += ",";
        header += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (std::size_t d = 0; d < e.shape.size(); ++d) {
            if (d) header += ",";
            header += std::to_string(e.shape[d]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + e.bytes.size()) + "]}";
        offset += e.bytes.size();
    }
    header += "}";
    while (header.size() % 8 != 0) header += " ";
    std::ofstream ofs(path, std::ios::binary);
    const std::uint64_t header_len = header.size();
    ofs.write(reinterpret_cast<const char*>(&header_len), 8);
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& e : entries) {
        ofs.write(reinterpret_cast<const char*>(e.bytes.data()),
                  static_cast<std::streamsize>(e.bytes.size()));
    }
}

std::uint64_t g_seed = 0xFEEDBEEFULL;

float det_float(float scale) {
    g_seed = g_seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::int32_t centered = static_cast<std::int32_t>((g_seed >> 33) % 2001ULL) - 1000;
    return static_cast<float>(centered) * (scale / 1000.0f);
}

std::uint8_t det_nibble() {
    g_seed = g_seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint8_t>((g_seed >> 32) & 0x0FU);
}

void add_gptq_linear(std::vector<RawEntry>& entries, const std::string& prefix,
                     std::uint32_t in_f, std::uint32_t out_f) {
    const std::uint32_t k_packs = in_f / 8;
    const std::uint32_t groups = in_f / 128;
    std::vector<std::int32_t> qweight(static_cast<std::size_t>(k_packs) * out_f, 0);
    for (std::uint32_t kb = 0; kb < k_packs; ++kb) {
        for (std::uint32_t n = 0; n < out_f; ++n) {
            std::uint32_t word = 0;
            for (std::uint32_t j = 0; j < 8; ++j) {
                word |= static_cast<std::uint32_t>(det_nibble() & 0x0FU) << (j * 4U);
            }
            qweight[static_cast<std::size_t>(kb) * out_f + n] = static_cast<std::int32_t>(word);
        }
    }
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(groups) * out_f);
    for (auto& s : scales) {
        s = udf::backends::f32_to_fp16_bits(0.02f + std::fabs(det_float(0.04f)));
    }
    entries.push_back(make_entry(prefix + ".qweight", "I32", {k_packs, out_f}, qweight));
    entries.push_back(make_entry(prefix + ".scales", "F16", {groups, out_f}, scales));
}

constexpr std::uint32_t kVocab = 128;
constexpr std::uint32_t kHidden = 128;
constexpr std::uint32_t kInter = 256;
constexpr std::uint32_t kLayers = 2;
constexpr std::uint32_t kHeads = 2;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kHeadDim = 64;

// `moe_via_mixtral_names` writes Mixtral's block_sparse_moe / w1,w2,w3 spelling so
// the loader's canonicalisation has to map it onto the internal mlp/experts form.
void write_model_dir(const std::filesystem::path& dir, const std::string& model_type,
                     const std::string& rope_scaling_json, bool moe_via_mixtral_names) {
    std::filesystem::create_directories(dir);
    {
        std::ofstream ofs(dir / "config.json");
        ofs << "{\n"
            << "  \"model_type\": \"" << model_type << "\",\n"
            << "  \"vocab_size\": " << kVocab << ",\n"
            << "  \"hidden_size\": " << kHidden << ",\n"
            << "  \"intermediate_size\": " << kInter << ",\n"
            << "  \"num_hidden_layers\": " << kLayers << ",\n"
            << "  \"num_attention_heads\": " << kHeads << ",\n"
            << "  \"num_key_value_heads\": " << kKvHeads << ",\n"
            << "  \"head_dim\": " << kHeadDim << ",\n"
            << "  \"rms_norm_eps\": 1e-6,\n"
            << "  \"rope_theta\": 1000000.0,\n"
            << "  \"tie_word_embeddings\": true,\n";
        if (!moe_via_mixtral_names) {
            ofs << "  \"quantization_config\": {\"quant_method\": \"gptq\", \"bits\": 4, "
                   "\"group_size\": 128, \"sym\": true},\n";
        } else {
            ofs << "  \"num_local_experts\": 2,\n"
                << "  \"num_experts_per_tok\": 1,\n"
                << "  \"quantization_config\": {\"quant_method\": \"gptq\", \"bits\": 4, "
                   "\"group_size\": 128, \"sym\": true},\n";
        }
        if (!rope_scaling_json.empty()) ofs << "  \"rope_scaling\": " << rope_scaling_json << ",\n";
        // Trailing comma above is invalid; emit a benign last field then close.
        ofs << "  \"attention_bias\": false\n"
            << "}\n";
    }

    g_seed = 0xFEEDBEEFULL;
    std::vector<RawEntry> entries;
    std::vector<std::uint16_t> embed(static_cast<std::size_t>(kVocab) * kHidden);
    for (auto& v : embed) v = udf::backends::f32_to_fp16_bits(det_float(0.5f));
    entries.push_back(make_entry("model.embed_tokens.weight", "F16", {kVocab, kHidden}, embed));
    std::vector<float> final_norm(kHidden);
    for (auto& v : final_norm) v = 1.0f + det_float(0.1f);
    entries.push_back(make_entry("model.norm.weight", "F32", {kHidden}, final_norm));

    const std::uint32_t q_dim = kHeads * kHeadDim;
    const std::uint32_t kv_dim = kKvHeads * kHeadDim;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string lp = "model.layers." + std::to_string(l);
        std::vector<float> in_norm(kHidden), post_norm(kHidden);
        for (auto& v : in_norm) v = 1.0f + det_float(0.1f);
        for (auto& v : post_norm) v = 1.0f + det_float(0.1f);
        entries.push_back(make_entry(lp + ".input_layernorm.weight", "F32", {kHidden}, in_norm));
        entries.push_back(
            make_entry(lp + ".post_attention_layernorm.weight", "F32", {kHidden}, post_norm));
        add_gptq_linear(entries, lp + ".self_attn.q_proj", kHidden, q_dim);
        add_gptq_linear(entries, lp + ".self_attn.k_proj", kHidden, kv_dim);
        add_gptq_linear(entries, lp + ".self_attn.v_proj", kHidden, kv_dim);
        add_gptq_linear(entries, lp + ".self_attn.o_proj", q_dim, kHidden);
        if (moe_via_mixtral_names) {
            std::vector<float> gate(static_cast<std::size_t>(kHidden) * 2);
            for (auto& v : gate) v = det_float(0.05f);
            entries.push_back(make_entry(lp + ".block_sparse_moe.gate.weight", "F32",
                                         {2, kHidden}, gate));
            for (std::uint32_t e = 0; e < 2; ++e) {
                const std::string ep =
                    lp + ".block_sparse_moe.experts." + std::to_string(e);
                add_gptq_linear(entries, ep + ".w1", kHidden, kInter);
                add_gptq_linear(entries, ep + ".w3", kHidden, kInter);
                add_gptq_linear(entries, ep + ".w2", kInter, kHidden);
            }
        } else {
            add_gptq_linear(entries, lp + ".mlp.gate_proj", kHidden, kInter);
            add_gptq_linear(entries, lp + ".mlp.up_proj", kHidden, kInter);
            add_gptq_linear(entries, lp + ".mlp.down_proj", kInter, kHidden);
        }
    }
    write_safetensors(dir / "model.safetensors", entries);
}

udf::core::ByteRegionOpener mapped_opener() {
    return [](const std::string& p)
               -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(p);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };
}

// ---------------------------------------------------------------------------
// 1. Config parsing for the new families.
// ---------------------------------------------------------------------------
void test_family_config_parsing() {
    udf::core::ModelConfig cfg;
    udf::core::HfQuantMetadata quant;
    const std::string llama = R"({
      "model_type": "llama", "vocab_size": 128256, "hidden_size": 4096,
      "intermediate_size": 14336, "num_hidden_layers": 32,
      "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
      "rms_norm_eps": 1e-5, "rope_theta": 500000.0, "tie_word_embeddings": false,
      "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                       "high_freq_factor": 4.0, "original_max_position_embeddings": 8192},
      "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true}
    })";
    expect(udf::core::parse_hf_config_json(llama, cfg, quant).ok(), "llama: config parses");
    expect(cfg.model_name == "llama", "llama: model name kept");
    expect(cfg.arch == udf::core::ModelArchKind::Dense, "llama: dense arch");
    expect(!cfg.use_qkv_bias, "llama: no QKV bias");
    expect(!cfg.use_qk_norm, "llama: no QK norm");
    expect(cfg.rope_scaling.kind == udf::core::RopeScalingKind::Llama3,
           "llama: llama3 RoPE scaling detected");
    expect(close_to(cfg.rope_scaling.factor, 8.0, 1e-9), "llama: rope factor");
    expect(cfg.rope_scaling.original_max_position_embeddings == 8192,
           "llama: original max positions");

    const std::string mistral = R"({
      "model_type": "mistral", "vocab_size": 32768, "hidden_size": 4096,
      "intermediate_size": 14336, "num_hidden_layers": 32,
      "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
      "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": false,
      "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128}
    })";
    expect(udf::core::parse_hf_config_json(mistral, cfg, quant).ok(), "mistral: config parses");
    expect(cfg.arch == udf::core::ModelArchKind::Dense, "mistral: dense arch");
    expect(cfg.rope_scaling.kind == udf::core::RopeScalingKind::None, "mistral: no scaling");

    const std::string mixtral = R"({
      "model_type": "mixtral", "vocab_size": 32000, "hidden_size": 4096,
      "intermediate_size": 14336, "num_hidden_layers": 32,
      "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
      "num_local_experts": 8, "num_experts_per_tok": 2,
      "rms_norm_eps": 1e-5, "rope_theta": 1000000.0, "tie_word_embeddings": false,
      "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true}
    })";
    expect(udf::core::parse_hf_config_json(mixtral, cfg, quant).ok(), "mixtral: config parses");
    expect(cfg.arch == udf::core::ModelArchKind::SparseMoE, "mixtral: sparse MoE arch");
    expect(cfg.num_experts == 8, "mixtral: num_local_experts mapped to num_experts");
    expect(cfg.num_experts_per_tok == 2, "mixtral: top-k experts");
    expect(cfg.moe_intermediate_size == 14336,
           "mixtral: intermediate_size used as the expert width");
}

// ---------------------------------------------------------------------------
// 2. Llama 3 RoPE table.
// ---------------------------------------------------------------------------
double reference_inv_freq(std::uint32_t d, std::uint32_t head_dim, double theta) {
    return 1.0 / std::pow(theta, static_cast<double>(2 * d) / static_cast<double>(head_dim));
}

void test_llama3_rope_table() {
    udf::core::ModelConfig cfg;
    cfg.head_dim = 128;
    cfg.rope_theta = 500000.0f;
    cfg.rope_scaling.kind = udf::core::RopeScalingKind::Llama3;
    cfg.rope_scaling.factor = 8.0f;
    cfg.rope_scaling.low_freq_factor = 1.0f;
    cfg.rope_scaling.high_freq_factor = 4.0f;
    cfg.rope_scaling.original_max_position_embeddings = 8192;

    const auto table = udf::core::compute_rope_inv_freq(cfg);
    expect(table.size() == cfg.head_dim / 2U, "rope: table length is head_dim/2");
    expect(udf::core::rope_scaling_active(cfg), "rope: scaling reported active");

    const double theta = cfg.rope_theta;
    const double factor = 8.0;
    const double low_wavelen = 8192.0 / 1.0;
    const double high_wavelen = 8192.0 / 4.0;
    bool saw_high = false, saw_low = false, saw_smooth = false;
    for (std::uint32_t d = 0; d < cfg.head_dim / 2U; ++d) {
        const double base = reference_inv_freq(d, cfg.head_dim, theta);
        const double wavelen = 2.0 * 3.14159265358979323846 / base;
        double want = base;
        if (wavelen > low_wavelen) {
            want = base / factor;
            saw_low = true;
        } else if (wavelen >= high_wavelen) {
            const double smooth = (8192.0 / wavelen - 1.0) / (4.0 - 1.0);
            const double clamped = smooth < 0.0 ? 0.0 : (smooth > 1.0 ? 1.0 : smooth);
            want = (1.0 - clamped) * base / factor + clamped * base;
            saw_smooth = true;
        } else {
            saw_high = true;
        }
        if (!close_to(table[d], want, 1e-6)) {
            std::fprintf(stderr, "FAIL: rope dim %u got %.9g want %.9g\n", d,
                         static_cast<double>(table[d]), want);
            ++g_failures;
        }
    }
    expect(saw_high && saw_smooth && saw_low, "rope: all three scaling bands are exercised");

    // Without scaling the table is the classic formula.
    udf::core::ModelConfig plain = cfg;
    plain.rope_scaling = {};
    const auto plain_table = udf::core::compute_rope_inv_freq(plain);
    for (std::uint32_t d = 0; d < plain.head_dim / 2U; ++d) {
        if (!close_to(plain_table[d], reference_inv_freq(d, plain.head_dim, theta), 1e-6)) {
            std::fprintf(stderr, "FAIL: plain rope dim %u\n", d);
            ++g_failures;
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Chat templates.
// ---------------------------------------------------------------------------
void test_chat_templates() {
    using udf::core::ChatTemplateKind;
    expect(udf::core::detect_chat_template("llama", R"({"added_tokens":[{"content":"<|eot_id|>"}]})") ==
               ChatTemplateKind::Llama3,
           "templates: llama3 detected from eot token");
    expect(udf::core::detect_chat_template("llama", "{}") == ChatTemplateKind::Raw,
           "templates: llama2 falls back to raw");
    expect(udf::core::detect_chat_template("mixtral", "{}") == ChatTemplateKind::Mistral,
           "templates: mixtral uses mistral");
    expect(udf::core::detect_chat_template("qwen2", "{}") == ChatTemplateKind::ChatML,
           "templates: qwen2 uses chatml");
    expect(udf::core::detect_chat_template("qwen3moe", "{}") == ChatTemplateKind::ChatML,
           "templates: GGUF qwen3moe spelling uses chatml");

    const std::vector<udf::core::ChatMessage> convo = {
        {"user", "Hi"}, {"assistant", "Hello"}, {"user", "Bye"}};

    const auto chatml = udf::core::render_chat_prompt(ChatTemplateKind::ChatML, convo, "SYS");
    expect(chatml ==
               "<|im_start|>system\nSYS<|im_end|>\n"
               "<|im_start|>user\nHi<|im_end|>\n"
               "<|im_start|>assistant\nHello<|im_end|>\n"
               "<|im_start|>user\nBye<|im_end|>\n"
               "<|im_start|>assistant\n",
           "templates: chatml render");

    const auto llama3 = udf::core::render_chat_prompt(ChatTemplateKind::Llama3, convo, "SYS");
    expect(llama3 ==
               "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nSYS<|eot_id|>"
               "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
               "<|start_header_id|>assistant<|end_header_id|>\n\nHello<|eot_id|>"
               "<|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|>"
               "<|start_header_id|>assistant<|end_header_id|>\n\n",
           "templates: llama3 render");

    const auto mistral = udf::core::render_chat_prompt(ChatTemplateKind::Mistral, convo, "SYS");
    expect(mistral ==
               "<s>[INST] SYS\n\nHi [/INST]Hello</s><s>[INST] Bye [/INST]",
           "templates: mistral render");

    // The REPL appends one turn at a time; the concatenation must equal the full render.
    for (auto kind : {ChatTemplateKind::ChatML, ChatTemplateKind::Llama3}) {
        std::string incremental = udf::core::render_chat_system_prefix(kind, "SYS");
        bool first = false;
        for (const auto& m : convo) {
            incremental += udf::core::render_chat_turn_suffix(kind, m.role, m.content, first);
            first = false;
        }
        incremental += udf::core::render_chat_assistant_prefix(kind);
        const auto whole = udf::core::render_chat_prompt(kind, convo, "SYS");
        expect(incremental == whole, "templates: incremental turns equal the full render");
    }
    expect(udf::core::render_chat_system_prefix(ChatTemplateKind::Mistral, "SYS") ==
               "<s>[INST] SYS\n\n",
           "templates: mistral opens the [INST] block with the system prompt");
    expect(udf::core::render_chat_assistant_prefix(ChatTemplateKind::Mistral).empty(),
           "templates: mistral needs no assistant opener");
    expect(std::strcmp(udf::core::chat_turn_end_marker(ChatTemplateKind::Llama3),
                       "<|eot_id|>") == 0,
           "templates: llama3 stop marker");

    // Template-level thinking control: thinking families honour enable_thinking=false,
    // true/nullopt are unchanged, and non-thinking Qwen2.5 / VL models are a no-op.
    expect(udf::core::detect_thinking_model("qwen3", "qwen3-8b", "", false),
           "thinking: qwen3 detected");
    expect(udf::core::detect_thinking_model("deepseek", "DeepSeek-R1-Distill", "", false),
           "thinking: deepseek-r1 detected");
    expect(udf::core::detect_thinking_model("qwq", "QwQ-32B", "", false),
           "thinking: qwq detected");
    expect(!udf::core::detect_thinking_model("qwen2.5", "Qwen2.5-7B-Instruct", "{}", false),
           "thinking: qwen2.5 is non-thinking");
    expect(!udf::core::detect_thinking_model("qwen2.5_vl", "Qwen2.5-VL-7B-Instruct", "{}", false),
           "thinking: qwen2.5-vl is non-thinking");
    const auto baseline = udf::core::render_chat_prompt(ChatTemplateKind::ChatML, convo, "SYS");
    expect(udf::core::render_chat_prompt_thinking(ChatTemplateKind::ChatML, convo, "SYS", true, false) ==
               baseline + "<think>\n</think>\n",
           "thinking: false injects empty think block after assistant prefix");
    expect(udf::core::render_chat_prompt_thinking(ChatTemplateKind::ChatML, convo, "SYS", true, true) ==
               baseline,
           "thinking: true leaves prompt unchanged");
    expect(udf::core::render_chat_prompt_thinking(ChatTemplateKind::ChatML, convo, "SYS", true,
                                                  std::nullopt) == baseline,
           "thinking: auto leaves prompt unchanged");
    expect(udf::core::render_chat_prompt_thinking(ChatTemplateKind::ChatML, convo, "SYS", false, false) ==
               baseline,
           "thinking: non-thinking model ignores false");
}

// ---------------------------------------------------------------------------
// 4. Real forward passes on llama and mixtral checkpoints.
// ---------------------------------------------------------------------------
bool run_forward(const std::filesystem::path& dir, const char* label) {
    udf::core::HfModelLoader loader(mapped_opener());
    if (!loader.open(dir.string()).ok()) {
        std::fprintf(stderr, "FAIL: %s: loader.open\n", label);
        ++g_failures;
        return false;
    }
    auto session = udf::backends::create_cpu_execution_session();
    if (!session || !session->load_from_safetensors(loader.config(), loader.weights(), 8).ok()) {
        std::fprintf(stderr, "FAIL: %s: weights load\n", label);
        ++g_failures;
        return false;
    }
    udf::core::MvpEngine engine;
    if (!engine.initialize(loader.config(), session->model_weights(), session.get(), 8, 1, 64)
             .ok()) {
        std::fprintf(stderr, "FAIL: %s: engine init\n", label);
        ++g_failures;
        return false;
    }

    const std::vector<std::int32_t> prompt = {3, 17, 42};
    std::vector<std::int32_t> positions = {0, 1, 2};
    std::vector<std::int32_t> slots = {0, 0, 0};
    std::int32_t last = 2;
    std::int32_t slot = 0;
    udf::core::SamplingParams greedy;
    greedy.temperature = 0.0f;
    std::int32_t token = 0;
    udf::core::StepBatchInput in{};
    in.token_ids = prompt.data();
    in.positions = positions.data();
    in.token_seq_slots = slots.data();
    in.num_tokens = 3;
    in.last_token_indices = &last;
    in.active_seq_slots = &slot;
    in.num_seqs = 1;
    udf::core::StepBatchOutput out{};
    out.sampled_token_ids = &token;
    out.num_seqs = 1;
    if (!engine.step(in, greedy, out).ok()) {
        std::fprintf(stderr, "FAIL: %s: step\n", label);
        ++g_failures;
        return false;
    }
    bool finite = out.logits != nullptr;
    if (finite) {
        for (std::uint32_t i = 0; i < loader.config().vocab_size; ++i) {
            if (!std::isfinite(out.logits[i])) {
                finite = false;
                break;
            }
        }
    }
    expect(finite, label);
    return finite;
}

// ---------------------------------------------------------------------------
// 5. Advisor.
// ---------------------------------------------------------------------------
void test_advisor() {
    using namespace udf::core;
    constexpr std::uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
    AdvisorHardware laptop;  // ~24 GiB unified, 67 GB/s, no PCIe
    laptop.device_budget_bytes = 19ULL * 1024 * 1024 * 1024;
    laptop.ram_bytes = 24ULL * 1024 * 1024 * 1024;
    laptop.device_bw_gbps = 66.9;
    laptop.cpu_bw_gbps = 66.9;
    laptop.pcie_gbps = 0.0;
    laptop.unified_memory = true;
    laptop.nvme_hot_kv = false;

    const auto small = advise_model(advisor_model_catalog()[0], laptop);
    expect(small.mode == AdvisorMode::FullResident, "advisor: 0.5B is fully resident on 24G");
    expect(small.decode_tok_s > 50.0, "advisor: 0.5B decode estimate is high");

    const auto big = advise_model(advisor_model_catalog()[6], laptop);  // qwen2.5-72b
    expect(big.mode == AdvisorMode::NeedsCluster, "advisor: 72B needs a cluster on 24G");

    // 23 GiB of MoE weights cannot be staged on a 24 GiB unified machine (80% RAM
    // ceiling), so it is a cluster model there rather than a local offload.
    const auto moe = advise_model(advisor_model_catalog()[12], laptop);  // mixtral-8x7b
    expect(moe.mode == AdvisorMode::Unsupported,
           "advisor: unquantized Mixtral checkpoint is marked unloadable");

    // 42 GiB unquantized Mixtral is not loadable by this engine either.
    const auto huge = advise_model(advisor_model_catalog()[13], laptop);  // mixtral-8x22b
    expect(huge.mode == AdvisorMode::Unsupported,
           "advisor: unquantized Mixtral-8x22B is marked unloadable");
    expect(huge.decode_tok_s == 0.0, "advisor: unloadable models have no local estimate");

    // Sparse MoE streams only its active experts, so it must beat a dense model of
    // the same total size (which streams everything) on identical hardware.
    AdvisorModelSpec dense_twin;
    dense_twin.layers = 32;
    dense_twin.kv_heads = 8;
    dense_twin.head_dim = 128;
    dense_twin.weight_bytes_int4 = 24ULL * 1024 * 1024 * 1024;
    dense_twin.active_weight_bytes_int4 = dense_twin.weight_bytes_int4;
    AdvisorModelSpec moe_twin = dense_twin;
    moe_twin.moe = true;
    moe_twin.active_weight_bytes_int4 = 6ULL * 1024 * 1024 * 1024;
    AdvisorHardware roomy;
    roomy.device_budget_bytes = 80ULL * 1024 * 1024 * 1024;
    roomy.ram_bytes = 128ULL * 1024 * 1024 * 1024;
    roomy.device_bw_gbps = 1000.0;
    roomy.cpu_bw_gbps = 40.0;
    roomy.pcie_gbps = 25.0;
    const auto dense_cand = advise_model(dense_twin, roomy);
    const auto moe_cand = advise_model(moe_twin, roomy);
    expect(moe_cand.decode_tok_s > dense_cand.decode_tok_s * 3.0,
           "advisor: MoE active-parameter traffic beats a dense model of equal size");

    AdvisorHardware server;  // RTX 3090-class, discrete
    server.device_budget_bytes = 22ULL * 1024 * 1024 * 1024;
    server.ram_bytes = 128ULL * 1024 * 1024 * 1024;
    server.device_bw_gbps = 900.0;
    server.cpu_bw_gbps = 40.0;
    server.pcie_gbps = 25.0;
    server.unified_memory = false;
    server.nvme_hot_kv = true;

    const auto server_7b = advise_model(advisor_model_catalog()[3], server);
    expect(server_7b.mode == AdvisorMode::FullResident, "advisor: 7B resident on a 3090");
    expect(server_7b.decode_tok_s > small.decode_tok_s,
           "advisor: faster device yields a higher decode estimate");
    expect(server_7b.kv_bytes_per_token_q8 > 0U &&
               server_7b.kv_bytes_per_token_q8 < server_7b.kv_bytes_per_token_fp16 * 55U / 100U,
           "advisor: Q8_0 KV accounting is ~half of FP16");
    expect(server_7b.safe_context_q8 >= server_7b.safe_context,
           "advisor: Q8_0 KV does not reduce the safe context");

    // Oversized dense checkpoints use Hybrid GPU+CPU offload when host RAM can hold
    // the suffix layers; otherwise they need a cluster.
    const auto dense_over = advise_model(advisor_model_catalog()[6], server);  // qwen2.5-72b
    expect(dense_over.mode == AdvisorMode::HybridOffload,
           "advisor: oversized dense uses hybrid offload with 128G host RAM");
    expect(dense_over.offloaded_bytes > 0 && dense_over.resident_bytes > 0,
           "advisor: hybrid splits weights between VRAM and host RAM");
    expect(dense_over.decode_tok_s > 0.0, "advisor: hybrid has an honest local estimate");
    expect(dense_over.kv_mode == "hybrid", "advisor: hybrid marks kv_mode");
    const auto dense_no_ram = advise_model(advisor_model_catalog()[6], laptop);  // 24G RAM
    expect(dense_no_ram.mode == AdvisorMode::NeedsCluster,
           "advisor: oversized dense still needs cluster when host RAM is insufficient");

    // Discrete two-track MoE: most experts stay resident, the cold tail streams
    // over PCIe, so the estimate must stay in the tens of tok/s rather than 0.67.
    // Use a supported MoE spec (the catalogue Mixtral entry is unquantized BF16).
    AdvisorModelSpec supported_moe = advisor_model_catalog()[12];
    supported_moe.engine_supported = true;
    supported_moe.unsupported_reason.clear();
    const auto server_moe = advise_model(supported_moe, server);
    expect(server_moe.mode == AdvisorMode::HeteroMoE, "advisor: 3090 offloads supported MoE experts");
    expect(server_moe.decode_tok_s > 20.0,
           "advisor: two-track MoE estimate is not crippled by the old formula");

    // Sprint 6J: GGUF MoE (Qwen3-30B-A3B) is loadable again and uses hot/cold experts.
    const auto& cat = advisor_model_catalog();
    const auto q30 = std::find_if(cat.begin(), cat.end(), [](const AdvisorModelSpec& m) {
        return m.id == "qwen3-30b-a3b";
    });
    expect(q30 != cat.end() && q30->engine_supported && q30->moe,
           "advisor: GGUF Qwen3-30B-A3B is supported");
    AdvisorHardware tight = server;
    tight.device_budget_bytes = 12ULL * GiB;
    const auto q30_hyb = advise_model(*q30, tight);
    expect(q30_hyb.mode == AdvisorMode::HeteroMoE,
           "advisor: GGUF Qwen3-30B-A3B uses hot/cold MoE on 12G VRAM");
    expect(q30_hyb.decode_tok_s > 0.0 && q30_hyb.safe_context_q8 >= q30_hyb.safe_context,
           "advisor: MoE hybrid estimate and Q8 context are sane");
    expect(q30_hyb.context_floor == 16384U && q30_hyb.safe_context_q8 == 16384U &&
               q30_hyb.hot_experts == 2304U,
           "advisor: context-first MoE planner aligns hot_experts with the GGUF loader");

    // Short-check calibration must not be the only place this lands: 30B-A3B full GPU.
    {
        AdvisorHardware h = server;
        h.calibrated = true;
        h.empirical_bw_efficiency = 0.56;
        h.device_bw_gbps = 792.8;
        h.device_budget_bytes = 24ULL * GiB;
        const auto q30_full = advise_model(*q30, h);
        expect(q30_full.mode == AdvisorMode::FullResident,
               "advisor: Qwen3-30B-A3B is fully resident on 24 GB");
        expect(q30_full.decode_tok_s >= 40.0 && q30_full.decode_tok_s <= 48.0,
               "advisor: Qwen3-30B-A3B full-GPU speed aligns with measured ~47 tok/s");
    }

    const auto report = advise(laptop);
    expect(report.has_recommendation, "advisor: laptop report has picks");
    expect(report.all[report.most_capable].mode != AdvisorMode::NeedsCluster,
           "advisor: the best pick is always locally runnable");
    expect(advisor_model_catalog()[report.most_capable].weight_bytes_int4 <=
               laptop.ram_bytes / 10U * 8U,
           "advisor: the best pick fits 80% of physical RAM");
    expect(advisor_model_catalog()[report.most_capable].id != "mixtral-8x22b",
           "advisor: a 42 GiB MoE is never the local best pick on 24 GiB");
    expect(report.all.size() == advisor_model_catalog().size(), "advisor: every model evaluated");
    expect(report.all[report.fastest].mode != AdvisorMode::Unsupported &&
               report.all[report.most_capable].mode != AdvisorMode::Unsupported &&
               report.all[report.longest_context].mode != AdvisorMode::Unsupported,
           "advisor: picks never select an unloadable checkpoint");
    for (std::size_t i = 0; i < report.all.size(); ++i) {
        if (advisor_model_catalog()[i].engine_supported) continue;
        expect(report.all[i].mode == AdvisorMode::Unsupported,
               "advisor: unsupported catalogue entries are marked Unsupported");
    }
    expect(report.all[report.fastest].decode_tok_s >= report.all[report.longest_context].decode_tok_s,
           "advisor: fastest pick is at least as fast as the long-context pick");
    const auto json = advisor_report_to_json(report, false);
    expect(json.find("\"picks\"") != std::string::npos, "advisor: json has picks");
    expect(json.find("\"mode\":\"FullResident\"") != std::string::npos,
           "advisor: json carries deployment tiers");
    {
        // Launch commands contain quoted arguments; they must be escaped or the document
        // is unparseable (regression: `--prompt "Hello"` broke /v1/system/recommend).
        std::size_t quotes = 0;
        for (std::size_t i = 0; i < json.size(); ++i) {
            if (json[i] == '"' && (i == 0 || json[i - 1] != '\\')) ++quotes;
        }
        expect(quotes % 2U == 0U, "advisor: json quotes are balanced");
        expect(json.find("\\\"Hello\\\"") != std::string::npos,
               "advisor: quoted launch arguments are escaped");
    }

    // Parsing the serialized profile must recover the same budget/bandwidth.
    const HardwareProfile profile = [] {
        HardwareProfile p;
        p.host_memory.total_ram_bytes = 24ULL * 1024 * 1024 * 1024;
        p.host_memory.unified_wired_limit_bytes = 19ULL * 1024 * 1024 * 1024;
        GpuDeviceReport dev;
        dev.info.backend = BackendKind::Metal;
        dev.info.name = "Apple M3";
        dev.info.probe_status = ProbeStatus::Measured;
        dev.info.memory_architecture = MemoryArchitecture::Unified;
        dev.info.safe_working_set_bytes = 19ULL * 1024 * 1024 * 1024;
        dev.compute.effective_vram_bw_gbps = 66.9;
        p.gpu_devices.push_back(dev);
        p.cpu_compute.all_core_gemv_bw_gbps = 66.9;
        return p;
    }();
    const HardwareProfile round_trip = profile;
    const auto from_struct = advisor_hardware_from_profile(round_trip);
    expect(from_struct.backend == "metal", "advisor: profile struct maps to metal");
    expect(from_struct.device_budget_bytes == 19ULL * 1024 * 1024 * 1024,
           "advisor: profile struct budget");
    const auto text = serialize_profile_to_json(profile, false);
    const auto from_json = advisor_hardware_from_profile_json(text);
    expect(from_json.backend == "metal", "advisor: profile json maps to metal");
    expect(from_json.device_budget_bytes == from_struct.device_budget_bytes,
           "advisor: json budget matches the struct path");
    expect(close_to(from_json.device_bw_gbps, 66.9, 1e-6), "advisor: json bandwidth");

    // Checkpoint 6D: conservative defaults, measured calibration and 5 scene picks.
    const double cuda_q4 = default_bandwidth_efficiency("cuda", "q4_k");
    expect(cuda_q4 >= 0.55 && cuda_q4 <= 0.65,
           "advisor: CUDA Q4_K default efficiency is conservative (0.55-0.65)");
    expect(default_bandwidth_efficiency("metal", "q4_k") < 1.0,
           "advisor: metal default efficiency never claims 100%");
    {
        AdvisorHardware h;
        h.device_budget_bytes = 22ULL * 1024 * 1024 * 1024;
        h.ram_bytes = 64ULL * 1024 * 1024 * 1024;
        h.device_bw_gbps = 900.0;
        h.cpu_bw_gbps = 40.0;
        h.pcie_gbps = 25.0;
        h.backend = "cuda";
        h.nvme_hot_kv = true;
        const auto uncalibrated = advise_model(advisor_model_catalog()[7], h);
        expect(!uncalibrated.calibrated, "advisor: uncalibrated until a sample exists");
        h.calibrated = true;
        h.empirical_bw_efficiency = 0.30;
        const auto calibrated = advise_model(advisor_model_catalog()[7], h);
        expect(calibrated.calibrated, "advisor: calibrated flag propagates");
        expect(calibrated.decode_tok_s < uncalibrated.decode_tok_s,
               "advisor: measured efficiency scales the predicted tok/s");
    }
    {
        struct Tier {
            double vram_gib;
            double min_general_params;
        };
        const Tier tiers[] = {{8.0, 7.0}, {16.0, 14.0}, {24.0, 14.0}, {48.0, 32.0}};
        for (const auto& tier : tiers) {
            AdvisorHardware h;
            h.device_budget_bytes = static_cast<std::uint64_t>(tier.vram_gib * 0.92 *
                                                               static_cast<double>(GiB));
            h.ram_bytes = 128ULL * 1024 * 1024 * 1024;
            h.device_bw_gbps = 900.0;
            h.cpu_bw_gbps = 40.0;
            h.pcie_gbps = 25.0;
            h.backend = "cuda";
            h.nvme_hot_kv = true;
            const auto report = advise(h);
            expect(report.scenes.size() == 5, "advisor: five scene picks present");
            for (const auto& scene : report.scenes) {
                expect(scene.available, "advisor: every scene has a local pick");
                expect(scene.recommended_ctx >= 2048U, "advisor: safe recommended ctx");
                expect(!scene.model_id.empty(), "advisor: scene names a model");
                bool supported = false;
                for (const auto& spec : advisor_model_catalog()) {
                    if (spec.id == scene.model_id) supported = spec.engine_supported;
                }
                expect(supported, "advisor: scene pick is loadable by this engine");
            }
            const auto find_scene = [&](const char* name) -> const AdvisorScenePick& {
                for (const auto& s : report.scenes) {
                    if (s.scene == name) return s;
                }
                return report.scenes.at(0);
            };
            const auto& general = find_scene("general");
            expect(general.model_id != "qwen2.5-0.5b" &&
                       general.model_id != "qwen2.5-1.5b",
                   "advisor: 24GB+ general scene never picks a toy checkpoint");
            if (tier.vram_gib >= 8.0) {
                expect(general.decode_tok_s > 0.0, "advisor: scene speed positive");
            }
        }
        AdvisorHardware h24;
        h24.device_budget_bytes = static_cast<std::uint64_t>(24.0 * 0.92 * static_cast<double>(GiB));
        h24.ram_bytes = 128ULL * 1024 * 1024 * 1024;
        h24.device_bw_gbps = 900.0;
        h24.cpu_bw_gbps = 40.0;
        h24.pcie_gbps = 25.0;
        h24.backend = "cuda";
        h24.nvme_hot_kv = true;
        const auto r24 = advise(h24);
        for (const auto& scene : r24.scenes) {
            const auto& spec = [&]() -> const AdvisorModelSpec& {
                for (const auto& s : advisor_model_catalog()) {
                    if (s.id == scene.model_id) return s;
                }
                return advisor_model_catalog().at(0);
            }();
            const std::uint64_t used = spec.weight_bytes_int4 + spec.mmproj_bytes +
                                       2ULL * 2ULL * static_cast<std::uint64_t>(spec.layers) *
                                           spec.kv_heads * spec.head_dim * scene.recommended_ctx;
            expect(used <= h24.device_budget_bytes,
                   "advisor: 24GB scene pick fits the VRAM budget");
        }
        const auto& general24 = [&]() -> const AdvisorScenePick& {
            for (const auto& s : r24.scenes) {
                if (s.scene == "general") return s;
            }
            return r24.scenes.at(0);
        }();
        expect(general24.model_id != "qwen2.5-0.5b",
               "advisor: 24GB 3090 general pick is not 0.5B");
        expect(general24.recommended_ctx >= 16384U,
               "advisor: 24GB general pick gets a workable context");
        expect(advisor_model_catalog()[r24.fastest].id != "qwen2.5-0.5b",
               "advisor: 24GB fastest pick is not a 0.5B toy");
        expect(advisor_model_catalog()[r24.longest_context].id != "qwen2.5-0.5b",
               "advisor: 24GB longest-context pick prefers the larger tied model");
        const auto& reasoning24 = [&]() -> const AdvisorScenePick& {
            for (const auto& s : r24.scenes) {
                if (s.scene == "reasoning") return s;
            }
            return r24.scenes.at(0);
        }();
        expect(general24.model_id != reasoning24.model_id,
               "advisor: 24GB general and reasoning scenes do not collapse to one model");
        const auto& coding24 = [&]() -> const AdvisorScenePick& {
            for (const auto& s : r24.scenes) {
                if (s.scene == "coding") return s;
            }
            return r24.scenes.at(0);
        }();
        expect(coding24.model_id == "qwen2.5-coder-14b" ||
                   coding24.model_id == "qwen2.5-coder-7b",
               "advisor: 24GB coding scene prefers a coder checkpoint");
    }
    {
        // Multi-GPU heterogeneous 10G + 12G + 448G RAM: large MoE models become HeteroMoE
        // rather than falsely reporting NeedsCluster when evaluated on aggregate VRAM.
        const auto& catalog = advisor_model_catalog();
        const auto find_spec = [&](const char* id) -> const AdvisorModelSpec& {
            for (const auto& s : catalog) {
                if (s.id == id) return s;
            }
            return catalog.at(0);
        };
        const auto& q30 = find_spec("qwen3-30b-a3b");
        const auto& q235 = find_spec("qwen3-235b-a22b");
        expect(q235.id == "qwen3-235b-a22b" && q235.moe,
               "advisor: qwen3-235b-a22b entry present in catalog");

        AdvisorHardware single10;
        single10.device_budget_bytes = 9ULL * GiB;
        single10.ram_bytes = 448ULL * GiB;
        single10.device_bw_gbps = 760.0;
        single10.cpu_bw_gbps = 60.0;
        single10.pcie_gbps = 24.0;
        single10.backend = "cuda";
        const auto s235 = advise_model(q235, single10);
        expect(s235.mode == AdvisorMode::NeedsCluster,
               "advisor: single 10G cannot fit qwen3-235b-a22b active set");

        GpuDeviceInfo g0;
        g0.device_id = 0;
        g0.name = "GPU 10G";
        g0.sm_major = 8;
        g0.sm_minor = 6;
        g0.total_vram_bytes = 10ULL * GiB;
        g0.free_vram_bytes = 9500ULL * 1024ULL * 1024ULL;
        g0.est_bandwidth_gbps = 760.0;
        g0.p2p_peer_mask = (1ULL << 1);
        g0.eligible = true;

        GpuDeviceInfo g1;
        g1.device_id = 1;
        g1.name = "GPU 12G";
        g1.sm_major = 8;
        g1.sm_minor = 9;
        g1.total_vram_bytes = 12ULL * GiB;
        g1.free_vram_bytes = 11500ULL * 1024ULL * 1024ULL;
        g1.est_bandwidth_gbps = 360.0;
        g1.p2p_peer_mask = (1ULL << 0);
        g1.eligible = true;

        AdvisorHardware mgpu;
        mgpu.device_budget_bytes = 20ULL * GiB;
        mgpu.ram_bytes = 448ULL * GiB;
        mgpu.device_bw_gbps = 540.0;
        mgpu.cpu_bw_gbps = 60.0;
        mgpu.pcie_gbps = 24.0;
        mgpu.backend = "cuda";
        mgpu.device_name = "GPU 10G + GPU 12G";
        mgpu.nvme_hot_kv = true;
        mgpu.gpu_count = 2;
        mgpu.gpus = {g0, g1};

        const auto m30 = advise_model(q30, mgpu);
        expect(m30.mode == AdvisorMode::FullResident || m30.mode == AdvisorMode::HeteroMoE,
               "advisor: 10G+12G+448G runs qwen3-30b-a3b locally");
        expect(m30.decode_tok_s > 0.0, "advisor: 10G+12G qwen3-30b-a3b tok/s positive");

        const auto m235 = advise_model(q235, mgpu);
        expect(m235.mode == AdvisorMode::HeteroMoE,
               "advisor: 10G+12G+448G unlocks qwen3-235b-a22b as HeteroMoE");
        expect(m235.decode_tok_s > 0.0, "advisor: 10G+12G qwen3-235b-a22b tok/s positive");
        expect(m235.hot_experts > 0U, "advisor: 10G+12G qwen3-235b-a22b reserves hot experts");
        expect(m235.gpu_layers == 94U, "advisor: 10G+12G qwen3-235b-a22b places all attn layers on GPU");

        const std::string rep_json = advisor_report_to_json(advise(mgpu), false);
        expect(rep_json.find("\"gpu_count\":2") != std::string::npos,
               "advisor json: emits gpu_count=2");
        expect(rep_json.find("\"gpus\":[") != std::string::npos,
               "advisor json: emits gpus array");
        expect(rep_json.find("\"qwen3-235b-a22b\"") != std::string::npos,
               "advisor json: includes qwen3-235b-a22b");
    }
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path root = fs::temp_directory_path(ec) / "udf_model_advisor_templates";
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    test_family_config_parsing();
    test_llama3_rope_table();
    test_chat_templates();
    test_advisor();

    const fs::path llama_dir = root / "llama3";
    write_model_dir(llama_dir, "llama",
                    R"({"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                        "high_freq_factor": 4.0, "original_max_position_embeddings": 8192})",
                    false);
    run_forward(llama_dir, "llama (llama3 rope scaling): forward produces finite logits");

    const fs::path mistral_dir = root / "mistral";
    write_model_dir(mistral_dir, "mistral", "", false);
    run_forward(mistral_dir, "mistral: forward produces finite logits");

    const fs::path mixtral_dir = root / "mixtral";
    write_model_dir(mixtral_dir, "mixtral", "", true);
    {
        udf::core::HfModelLoader probe(mapped_opener());
        expect(probe.open(mixtral_dir.string()).ok(), "mixtral: loader opens");
        expect(probe.weights().find_tensor("model.layers.0.mlp.experts.0.gate_proj.qweight") != nullptr,
               "mixtral: w1 aliases to gate_proj");
        expect(probe.weights().find_tensor("model.layers.0.mlp.experts.1.down_proj.qweight") != nullptr,
               "mixtral: w2 aliases to down_proj");
        expect(probe.weights().find_tensor("model.layers.0.mlp.gate.weight") != nullptr,
               "mixtral: block_sparse_moe gate aliases to mlp.gate");
    }
    run_forward(mixtral_dir, "mixtral (w1/w2/w3): forward produces finite logits");

    fs::remove_all(root, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "%d model advisor/template checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_model_advisor_and_templates\n");
    return 0;
}
