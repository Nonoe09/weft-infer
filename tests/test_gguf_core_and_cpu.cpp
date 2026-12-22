// Checkpoint 3A: pure C++20 GGUF parsing, Q4_0/Q8_0/Q4_K/Q6_K reference kernels,
// an embedded BPE tokenizer and a CPU end-to-end single-file GGUF run.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <new>
#include <numeric>
#include <string>
#include <vector>

#include "gguf_test_support.hpp"

#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/gguf_quant.hpp"
#include "udf/core/reasoning_stream.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/pal/mapped_file.hpp"

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};

} // namespace

void* operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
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

using udf::core::GgmlType;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::abort();
    }
}

float deterministic_float(std::uint64_t& seed, float scale) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::int32_t centered = static_cast<std::int32_t>((seed >> 33) % 2001ULL) - 1000;
    return static_cast<float>(centered) * (scale / 1000.0f);
}

// ---------------------------------------------------------------------------
// Reader round-trip and hostile input.

std::vector<std::uint8_t> make_all_kv_file(std::uint32_t version, std::uint64_t alignment) {
    gguf_test::Builder b(version);
    b.set_alignment(alignment);
    b.kv_u8("t.u8", 200);
    b.kv_i8("t.i8", -7);
    b.kv_u16("t.u16", 60000);
    b.kv_i16("t.i16", -1234);
    b.kv_u32("t.u32", 0xF1234567U);
    b.kv_i32("t.i32", -1234567);
    b.kv_f32("t.f32", 3.5f);
    b.kv_u64("t.u64", 0x123456789ABCDEF0ULL);
    b.kv_i64("t.i64", -9000000000LL);
    b.kv_f64("t.f64", -2.25);
    b.kv_bool("t.bool", true);
    b.kv_string("t.str", "hello gguf");
    b.kv_array_string("t.arr_s", {"a", "bb", "ccc"});
    b.kv_array_i32("t.arr_i", {-3, -2, -1, 0, 1});
    b.kv_array_u32("t.arr_u", {1, 2, 3, 4});

    b.tensor("t.f32", static_cast<std::uint32_t>(GgmlType::F32), {4},
             std::vector<std::uint8_t>(16, 0x11));
    b.tensor("t.f16", static_cast<std::uint32_t>(GgmlType::F16), {4},
             std::vector<std::uint8_t>(8, 0x22));
    b.tensor("t.bf16", static_cast<std::uint32_t>(GgmlType::BF16), {4},
             std::vector<std::uint8_t>(8, 0x33));
    b.tensor("t.q4_0", static_cast<std::uint32_t>(GgmlType::Q4_0), {32},
             std::vector<std::uint8_t>(18, 0x44));
    b.tensor("t.q5_0", static_cast<std::uint32_t>(GgmlType::Q5_0), {32},
             std::vector<std::uint8_t>(22, 0x45));
    b.tensor("t.q8_0", static_cast<std::uint32_t>(GgmlType::Q8_0), {32},
             std::vector<std::uint8_t>(34, 0x55));
    b.tensor("t.q4_k", static_cast<std::uint32_t>(GgmlType::Q4_K), {256},
             std::vector<std::uint8_t>(144, 0x66));
    b.tensor("t.q6_k", static_cast<std::uint32_t>(GgmlType::Q6_K), {256},
             std::vector<std::uint8_t>(210, 0x77));
    return b.build();
}

void test_reader_roundtrip() {
    for (std::uint32_t version : {2U, 3U}) {
        const auto bytes = make_all_kv_file(version, 64);
        udf::core::GgufReader reader;
        expect(reader.open(bytes.data(), bytes.size()).ok(), "v2/v3 file should parse");
        expect(reader.version() == version, "version round-trip");
        expect(reader.alignment() == 64, "custom alignment");
        expect(reader.data_start() % 64 == 0, "data start aligned");

        const auto* u8 = reader.find_meta("t.u8");
        expect(u8 && u8->as_u64() == 200, "U8 metadata");
        const auto* i8 = reader.find_meta("t.i8");
        expect(i8 && i8->i == -7, "I8 metadata");
        const auto* u16 = reader.find_meta("t.u16");
        expect(u16 && u16->as_u64() == 60000, "U16 metadata");
        const auto* i16 = reader.find_meta("t.i16");
        expect(i16 && i16->i == -1234, "I16 metadata");
        const auto* u32 = reader.find_meta("t.u32");
        expect(u32 && u32->as_u64() == 0xF1234567U, "U32 metadata");
        const auto* i32 = reader.find_meta("t.i32");
        expect(i32 && i32->i == -1234567, "I32 metadata");
        const auto* f32 = reader.find_meta("t.f32");
        expect(f32 && std::fabs(f32->as_f64() - 3.5) < 1e-6, "F32 metadata");
        const auto* u64 = reader.find_meta("t.u64");
        expect(u64 && u64->as_u64() == 0x123456789ABCDEF0ULL, "U64 metadata");
        const auto* i64 = reader.find_meta("t.i64");
        expect(i64 && i64->i == -9000000000LL, "I64 metadata");
        const auto* f64 = reader.find_meta("t.f64");
        expect(f64 && std::fabs(f64->as_f64() + 2.25) < 1e-12, "F64 metadata");
        const auto* boolean = reader.find_meta("t.bool");
        expect(boolean && boolean->b, "BOOL metadata");
        const auto* str = reader.find_meta("t.str");
        expect(str && str->as_string() == "hello gguf", "STRING metadata");
        const auto* arrs = reader.find_meta("t.arr_s");
        expect(arrs && arrs->array.size() == 3 && arrs->array[2].str == "ccc",
               "string array metadata");
        const auto* arri = reader.find_meta("t.arr_i");
        expect(arri && arri->array.size() == 5 && arri->array[0].i == -3,
               "i32 array metadata");
        const auto* arru = reader.find_meta("t.arr_u");
        expect(arru && arru->array.size() == 4 && arru->array[3].as_u64() == 4,
               "u32 array metadata");

        const auto* q4k = reader.find_tensor("t.q4_k");
        expect(q4k && q4k->byte_size == 144 && q4k->element_count == 256, "Q4_K descriptor");
        const auto* q6k = reader.find_tensor("t.q6_k");
        expect(q6k && q6k->byte_size == 210, "Q6_K descriptor");
        expect(reader.tensor_data(*q6k) != nullptr, "Q6_K bytes in range");
        expect(reader.tensor_bytes(*q6k).ok(), "tensor_bytes succeeds");
    }
}

void test_reader_rejects() {
    const auto valid = make_all_kv_file(3, 32);
    udf::core::GgufReader reader;

    auto bad_magic = valid;
    bad_magic[0] ^= 0xFFU;
    expect(!reader.open(bad_magic.data(), bad_magic.size()).ok(), "bad magic rejected");

    auto bad_version = valid;
    bad_version[4] = 1;
    bad_version[5] = 0;
    bad_version[6] = 0;
    bad_version[7] = 0;
    expect(!reader.open(bad_version.data(), bad_version.size()).ok(), "version 1 rejected");

    auto truncated = valid;
    truncated.resize(truncated.size() - 5);
    expect(!reader.open(truncated.data(), truncated.size()).ok(), "truncated file rejected");
    truncated.resize(valid.size() / 2);
    expect(!reader.open(truncated.data(), truncated.size()).ok(), "half file rejected");

    {
        gguf_test::Builder b(3);
        b.kv_array_overflow("t.overflow");
        b.tensor("x", static_cast<std::uint32_t>(GgmlType::F16), {4},
                 std::vector<std::uint8_t>(8, 0));
        const auto bytes = b.build();
        expect(!reader.open(bytes.data(), bytes.size()).ok(), "overflow array rejected");
    }
    {
        gguf_test::Builder b(3);
        b.set_alignment(3);
        b.tensor("x", static_cast<std::uint32_t>(GgmlType::F16), {4},
                 std::vector<std::uint8_t>(8, 0));
        const auto bytes = b.build();
        expect(!reader.open(bytes.data(), bytes.size()).ok(), "illegal alignment rejected");
    }
    {
        gguf_test::Builder b(3);
        b.tensor_at("x", static_cast<std::uint32_t>(GgmlType::F16), {4},
                    std::vector<std::uint8_t>(8, 0), 1ULL << 40);
        const auto bytes = b.build();
        expect(!reader.open(bytes.data(), bytes.size()).ok(), "offset past EOF rejected");
    }
    {
        gguf_test::Builder b(3);
        b.tensor("x", 99, {4}, std::vector<std::uint8_t>(8, 0));
        const auto bytes = b.build();
        expect(!reader.open(bytes.data(), bytes.size()).ok(), "unknown tensor type rejected");
    }
    {
        gguf_test::Builder b(3);
        b.tensor("x", static_cast<std::uint32_t>(GgmlType::Q4_1), {32},
                 std::vector<std::uint8_t>(20, 0));
        const auto bytes = b.build();
        expect(!reader.open(bytes.data(), bytes.size()).ok(), "unsupported Q4_1 rejected");
    }
    {
        gguf_test::Builder b(3);
        b.tensor("x", static_cast<std::uint32_t>(GgmlType::F16), {0},
                 std::vector<std::uint8_t>(0, 0));
        const auto bytes = b.build();
        expect(!reader.open(bytes.data(), bytes.size()).ok(), "zero dimension rejected");
    }
    {
        gguf_test::Builder b(3);
        b.tensor("x", static_cast<std::uint32_t>(GgmlType::F16), {2, 2},
                 std::vector<std::uint8_t>(8, 0));
        b.tensor("x", static_cast<std::uint32_t>(GgmlType::F16), {2, 2},
                 std::vector<std::uint8_t>(8, 0));
        const auto bytes = b.build();
        expect(!reader.open(bytes.data(), bytes.size()).ok(), "duplicate tensor rejected");
    }
}

// ---------------------------------------------------------------------------
// Names, tied embeddings and MoE expert slicing.

std::vector<std::uint8_t> make_min_model(bool with_output, bool with_experts) {
    gguf_test::Builder b(3);
    b.kv_string("general.architecture", "qwen2");
    b.kv_u32("qwen2.block_count", 1);
    b.kv_u32("qwen2.embedding_length", 256);
    b.kv_u32("qwen2.attention.head_count", 8);
    b.kv_u32("qwen2.attention.head_count_kv", 4);
    b.kv_u32("qwen2.feed_forward_length", 256);
    b.kv_u32("qwen2.context_length", 128);
    b.kv_f32("qwen2.rope.freq_base", 10000.0f);
    b.kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    b.kv_array_string("tokenizer.ggml.tokens", {"<s>", "</s>"});
    b.kv_array_i32("tokenizer.ggml.token_type", {3, 3});
    b.kv_string("tokenizer.ggml.model", "gpt2");
    const std::vector<float> zeros(256 * 2, 0.0f);
    b.tensor("token_embd.weight", static_cast<std::uint32_t>(GgmlType::F16), {256, 2},
             gguf_test::f16_bytes(zeros));
    if (with_output) {
        b.tensor("output.weight", static_cast<std::uint32_t>(GgmlType::F16), {256, 2},
                 gguf_test::f16_bytes(zeros));
    }
    if (with_experts) {
        const std::vector<float> exps(256 * 256 * 4, 0.0f);
        b.tensor("blk.0.ffn_gate_exps.weight", static_cast<std::uint32_t>(GgmlType::F16),
                 {256, 256, 4}, gguf_test::f16_bytes(exps));
    }
    return b.build();
}

void test_unsupported_type_is_precise() {
    // Community GGUFs sometimes mix in formats we do not decode (e.g. Q8_K, id 15).
    // The loader must name the tensor and the ggml type so the Models panel can point
    // at the exact weight instead of a generic "load failed".
    gguf_test::Builder b(3);
    b.kv_string("general.architecture", "qwen2");
    b.kv_u32("qwen2.block_count", 1);
    b.kv_u32("qwen2.embedding_length", 256);
    b.kv_u32("qwen2.attention.head_count", 4);
    b.kv_u32("qwen2.attention.head_count_kv", 2);
    b.kv_u32("qwen2.feed_forward_length", 256);
    b.tensor("token_embd.weight", static_cast<std::uint32_t>(GgmlType::Q8_K), {256, 2},
             std::vector<std::uint8_t>(292 * 2, 0));
    const auto bytes = b.build();
    udf::core::GgufReader reader;
    const auto st = reader.open(bytes.data(), bytes.size());
    expect(!st.ok(), "Q8_K tensor is rejected");
    const std::string msg = st.message();
    expect(msg.find("token_embd.weight") != std::string::npos,
           "unsupported type error names the tensor");
    expect(msg.find("Q8_K") != std::string::npos,
           "unsupported type error names the ggml type");
    expect(msg.find("15") != std::string::npos,
           "unsupported type error carries the ggml type id");
}

void test_think_split_matches_serve() {
    // The serve handler drives one ReasoningStream for every backend, so a GGUF model
    // that emits <think> blocks splits exactly like an AWQ one. Assert the splitter the
    // GGUF path uses produces the same content/reasoning pair.
    using namespace udf::core;
    const std::string text = "Sure.<think>internal 2+2=4</think> The answer is 4.";
    ReasoningStream stream;
    stream.reset(ReasoningMarkers::ThinkTag);
    std::string content, reasoning;
    for (std::size_t i = 0; i < text.size(); i += 5) {
        stream.push(std::string_view(text).substr(i, 5), content, reasoning);
    }
    stream.finish(content, reasoning);
    expect(stream.saw_reasoning(), "think: reasoning detected");
    expect(reasoning.find("internal 2+2=4") != std::string::npos, "think: body routed");
    expect(content.find("<think>") == std::string::npos, "think: markers stripped");
    expect(content.find("The answer is 4.") != std::string::npos, "think: answer kept");
}

void test_names_and_tied_embedding() {
    std::string out;
    expect(udf::core::normalize_gguf_tensor_name("token_embd.weight", out).ok() &&
               out == "model.embed_tokens.weight",
           "token_embd name");
    expect(udf::core::normalize_gguf_tensor_name("output_norm.weight", out).ok() &&
               out == "model.norm.weight",
           "output_norm name");
    expect(udf::core::normalize_gguf_tensor_name("output.weight", out).ok() &&
               out == "lm_head.weight",
           "output name");
    expect(udf::core::normalize_gguf_tensor_name("blk.3.attn_q.weight", out).ok() &&
               out == "model.layers.3.self_attn.q_proj.weight",
           "attn_q name");
    expect(udf::core::normalize_gguf_tensor_name("blk.1.ffn_gate.weight", out).ok() &&
               out == "model.layers.1.mlp.gate_proj.weight",
           "ffn_gate name");
    expect(udf::core::normalize_gguf_tensor_name("blk.0.attn_q_norm.weight", out).ok() &&
               out == "model.layers.0.self_attn.q_norm.weight",
           "q_norm name");
    expect(udf::core::normalize_gguf_tensor_name("blk.2.ffn_gate_exps.weight", out).ok() &&
               out == "model.layers.2.mlp.experts.gate_proj.weight",
           "MoE expert template name");
    expect(!udf::core::normalize_gguf_tensor_name("blk.0.mystery.weight", out).ok(),
           "unknown tensor name rejected");

    {
        const auto bytes = make_min_model(false, false);
        udf::core::GgufModelLoader loader;
        expect(loader.open(bytes.data(), bytes.size()).ok(), "tied model opens");
        expect(loader.config().tie_word_embeddings, "missing output.weight infers tied");
        expect(loader.find_tensor("lm_head.weight") == nullptr, "no explicit lm_head");
        udf::core::LayerSliceSpec spec;
        spec.stage_begin = 0;
        spec.stage_end = 1;
        spec.load_embed = true;
        spec.load_lm_head = true;
        expect(loader.apply_layer_slice(spec).ok(), "tied stage slice resolves lm_head");
        expect(loader.loads_embed(), "tied stage loads the shared table");
    }
    {
        const auto bytes = make_min_model(true, true);
        udf::core::GgufModelLoader loader;
        expect(loader.open(bytes.data(), bytes.size()).ok(), "expert model opens");
        expect(!loader.config().tie_word_embeddings, "explicit output is untied");
        const auto* base = loader.find_tensor("model.layers.0.mlp.experts.gate_proj.weight");
        expect(base && base->n_dims == 3 && base->dims[2] == 4, "expert template tensor");
        const auto* e2 = loader.find_tensor("model.layers.0.mlp.experts.2.gate_proj.weight");
        expect(e2 && e2->n_dims == 2 && e2->dims[0] == 256 && e2->dims[1] == 256,
               "expert slice shape");
        const std::uint64_t row_bytes = 256 * sizeof(std::uint16_t);
        expect(e2->data_offset == base->data_offset + 2 * 256 * row_bytes,
               "expert slice offset");
        expect(e2->byte_size == 256 * row_bytes, "expert slice size");
        expect(loader.find_tensor("model.layers.0.mlp.experts.4.gate_proj.weight") == nullptr,
               "expert index out of range rejected");
    }
    {
        // Qwen3-MoE GGUF metadata: expert width and shared-expert width live in
        // dedicated keys, and the architecture uses ChatML.
        gguf_test::Builder b(3);
        b.kv_string("general.architecture", "qwen3moe");
        b.kv_u32("qwen3moe.block_count", 1);
        b.kv_u32("qwen3moe.embedding_length", 256);
        b.kv_u32("qwen3moe.attention.head_count", 8);
        b.kv_u32("qwen3moe.attention.head_count_kv", 4);
        b.kv_u32("qwen3moe.feed_forward_length", 512);
        b.kv_u32("qwen3moe.expert_count", 4);
        b.kv_u32("qwen3moe.expert_used_count", 2);
        b.kv_u32("qwen3moe.expert_feed_forward_length", 128);
        b.kv_u32("qwen3moe.expert_shared_feed_forward_length", 64);
        b.kv_u32("qwen3moe.context_length", 1024);
        const auto bytes = b.build();
        udf::core::GgufModelLoader loader;
        const auto st = loader.open(bytes.data(), bytes.size());
        if (!st.ok()) std::cerr << "qwen3moe open: " << st.message() << "\n";
        expect(st.ok(), "qwen3moe GGUF opens");
        expect(loader.config().arch == udf::core::ModelArchKind::SparseMoE,
               "qwen3moe is SparseMoE");
        expect(loader.config().moe_intermediate_size == 128,
               "qwen3moe expert width uses expert_feed_forward_length");
        expect(loader.config().shared_expert_intermediate_size == 64,
               "qwen3moe shared expert width parsed");
        expect(loader.chat_template_kind() == udf::core::ChatTemplateKind::ChatML,
               "qwen3moe uses ChatML");
    }
}

// ---------------------------------------------------------------------------
// Quantised kernels.

void test_quant_kernels() {
    std::uint64_t seed = 1234567;
    for (GgmlType type : {GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0, GgmlType::Q4_K,
                          GgmlType::Q5_K, GgmlType::Q6_K}) {
        const std::uint32_t cols =
            udf::core::ggml_type_block_elems(type) == 256 ? 1024U : 512U;
        const std::uint32_t rows = 4;
        std::vector<float> matrix(static_cast<std::size_t>(rows) * cols);
        for (std::size_t i = 0; i < matrix.size(); ++i) {
            matrix[i] = deterministic_float(seed, 0.8f);
        }
        // A zero block must stay exactly zero.
        const std::uint32_t block_elems = udf::core::ggml_type_block_elems(type);
        for (std::uint32_t j = 0; j < block_elems; ++j) {
            matrix[j] = 0.0f;
        }
        const auto blocks = gguf_test::pack_rows(type, matrix, rows, cols);
        expect(!blocks.empty(), "packed blocks");

        std::vector<float> dequant(matrix.size());
        const std::size_t row_bytes = udf::core::gguf_row_bytes(type, cols);
        for (std::uint32_t r = 0; r < rows; ++r) {
            expect(udf::core::dequantize_row(
                       type, blocks.data() + static_cast<std::size_t>(r) * row_bytes,
                       dequant.data() + static_cast<std::size_t>(r) * cols, cols),
                   "dequantize row");
        }
        std::vector<float> x(cols);
        for (std::uint32_t j = 0; j < cols; ++j) {
            x[j] = deterministic_float(seed, 0.5f);
        }
        std::vector<float> ref(rows, 0.0f);
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t j = 0; j < cols; ++j) {
                ref[r] += dequant[static_cast<std::size_t>(r) * cols + j] * x[j];
            }
        }
        std::vector<float> fused(rows, 0.0f);
        expect(udf::core::gguf_gemv(type, blocks.data(), x.data(), fused.data(), rows, cols, 0,
                                    rows),
               "fused gemv");
        float max_err = 0.0f;
        for (std::uint32_t r = 0; r < rows; ++r) {
            max_err = std::max(max_err, std::fabs(ref[r] - fused[r]));
        }
        expect(max_err < 1e-4f, "fused GEMV within float rounding");

        // Zero-allocation hot path.
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        expect(udf::core::gguf_gemv(type, blocks.data(), x.data(), fused.data(), rows, cols, 0,
                                    rows),
               "gemv under allocation probe");
        g_track_allocs.store(false, std::memory_order_relaxed);
        expect(g_alloc_count.load(std::memory_order_relaxed) == 0,
               "GGUF GEMV must not allocate");
    }

    {
        // Q4_0 low/high nibble layout: low is element 0..15, high is 16..31.
        std::vector<std::uint8_t> block(18, 0);
        gguf_test::store_f16(block, 0, 2.0f);
        block[2] = 0x1F; // low nibble 15 -> +7, high nibble 1 -> -7
        float out[32];
        expect(udf::core::dequantize_row_q4_0(block.data(), out, 32), "Q4_0 layout dequant");
        expect(std::fabs(out[0] - 14.0f) < 1e-6f, "Q4_0 low nibble first half");
        expect(std::fabs(out[16] + 14.0f) < 1e-6f, "Q4_0 high nibble second half");
    }

    {
        // Q5_0 high-bit plane feeds bit 4: element 0 sets it, element 16 clears it.
        std::vector<std::uint8_t> block(22, 0);
        gguf_test::store_f16(block, 0, 2.0f);
        block[2] = 0x01;  // qh bit 0 high for element 0; bit 16 clear for element 16
        block[6] = 0x1F;  // low nibble 15, high nibble 1
        float out[32];
        expect(udf::core::dequantize_row_q5_0(block.data(), out, 32), "Q5_0 layout dequant");
        expect(std::fabs(out[0] - 30.0f) < 1e-6f, "Q5_0 element 0 combines both planes");
        expect(std::fabs(out[16] + 30.0f) < 1e-6f, "Q5_0 element 16 uses its own high bit");
    }

    {
        // Q4_K 6-bit scale/min unpack: distinct values for all eight sub-blocks.
        const std::array<std::uint8_t, 8> sc = {1, 2, 3, 4, 5, 6, 7, 63};
        const std::array<std::uint8_t, 8> mn = {0, 1, 2, 3, 4, 5, 6, 7};
        std::uint8_t scales[12] = {};
        for (int j = 0; j < 4; ++j) {
            scales[j] = static_cast<std::uint8_t>((sc[j] & 63U) | (((sc[j + 4] >> 4) & 3U) << 6));
            scales[4 + j] =
                static_cast<std::uint8_t>((mn[j] & 63U) | (((mn[j + 4] >> 4) & 3U) << 6));
            scales[8 + j] = static_cast<std::uint8_t>((sc[j + 4] & 0x0FU) |
                                                      ((mn[j + 4] & 0x0FU) << 4));
        }
        std::vector<std::uint8_t> block(144, 0);
        gguf_test::store_f16(block, 0, 1.0f);  // d
        gguf_test::store_f16(block, 2, 1.0f);  // dmin
        std::memcpy(block.data() + 4, scales, 12);
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) {
                const std::uint8_t lo = static_cast<std::uint8_t>((l + g) % 16);
                const std::uint8_t hi = static_cast<std::uint8_t>((l * 2 + g) % 16);
                block[16 + g * 32 + l] = static_cast<std::uint8_t>(lo | (hi << 4));
            }
        }
        float out[256];
        expect(udf::core::dequantize_row_q4_k(block.data(), out, 256), "Q4_K unpack dequant");
        bool matches = true;
        for (int g = 0; g < 4; ++g) {
            for (int half = 0; half < 2; ++half) {
                const int sub = g * 2 + half;
                for (int l = 0; l < 32; ++l) {
                    const int q = half == 0 ? (l + g) % 16 : (l * 2 + g) % 16;
                    const float expected = 1.0f * static_cast<float>(sc[sub]) *
                                               static_cast<float>(q) -
                                           1.0f * static_cast<float>(mn[sub]);
                    const int idx = g * 64 + half * 32 + l;
                    if (std::fabs(out[idx] - expected) > 1e-6f) matches = false;
                }
            }
        }
        expect(matches, "Q4_K 6-bit scale/min unpack matches ggml");
    }

    {
        // Q5_K 5th bit plane: bit 2g feeds the low half, bit 2g+1 the high half
        // of each 64-element group; nibbles live in qs, weight = d*s*q - dmin*m.
        const std::array<std::uint8_t, 8> sc = {1, 2, 3, 4, 5, 6, 7, 63};
        const std::array<std::uint8_t, 8> mn = {0, 1, 2, 3, 4, 5, 6, 7};
        std::uint8_t scales[12] = {};
        for (int k = 0; k < 4; ++k) {
            scales[k] = static_cast<std::uint8_t>((sc[k] & 63U) | ((sc[k + 4] >> 4) << 6));
            scales[4 + k] =
                static_cast<std::uint8_t>((mn[k] & 63U) | ((mn[k + 4] >> 4) << 6));
            scales[8 + k] = static_cast<std::uint8_t>((sc[k + 4] & 0x0FU) |
                                                      ((mn[k + 4] & 0x0FU) << 4));
        }
        std::vector<std::uint8_t> block(176, 0);
        gguf_test::store_f16(block, 0, 1.0f);  // d
        gguf_test::store_f16(block, 2, 1.0f);  // dmin
        std::memcpy(block.data() + 4, scales, 12);
        std::uint8_t qh[32] = {};
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) {
                const std::uint8_t lo = static_cast<std::uint8_t>((l + g) % 16);
                const std::uint8_t hi = static_cast<std::uint8_t>((l * 2 + g) % 16);
                block[48 + g * 32 + l] = static_cast<std::uint8_t>(lo | (hi << 4));
                if (((l + g) & 1) != 0) qh[l] |= static_cast<std::uint8_t>(1U << (2 * g));
                if (((l * 2 + g) & 2) != 0)
                    qh[l] |= static_cast<std::uint8_t>(1U << (2 * g + 1));
            }
        }
        std::memcpy(block.data() + 16, qh, 32);
        float out[256];
        expect(udf::core::dequantize_row_q5_k(block.data(), out, 256),
               "Q5_K unpack dequant");
        bool matches = true;
        for (int g = 0; g < 4; ++g) {
            for (int half = 0; half < 2; ++half) {
                const int sub = g * 2 + half;
                for (int l = 0; l < 32; ++l) {
                    const int nib = half == 0 ? (l + g) % 16 : (l * 2 + g) % 16;
                    const bool high_bit =
                        half == 0 ? (((l + g) & 1) != 0) : (((l * 2 + g) & 2) != 0);
                    const int q = nib + (high_bit ? 16 : 0);
                    const float expected = 1.0f * static_cast<float>(sc[sub]) *
                                               static_cast<float>(q) -
                                           1.0f * static_cast<float>(mn[sub]);
                    const int idx = g * 64 + half * 32 + l;
                    if (std::fabs(out[idx] - expected) > 1e-6f) matches = false;
                }
            }
        }
        expect(matches, "Q5_K bit plane and scale/min unpack matches ggml");
    }
}

// ---------------------------------------------------------------------------
// Embedded tokenizer.

std::vector<std::string> tiny_tokens() {
    return {"<s>", "</s>", "<|im_start|>", "<|im_end|>", "h", "e", "l", "o", "he",
            "hel", "hell", "hello", "\xC4\xA0", "w", "orld", "world", "\xC4\xA0world",
            "a", "b", "c", "d", "f", "g", "i", "j", "k", "m", "n", "p", "q", "r",
            "s", "t", "u", "v", "x", "y", "z", ".", ",", "!", "?", ":", ";", "-",
            "+", "=", "/", "or", "orl"};
}

std::vector<std::int32_t> tiny_types() {
    std::vector<std::int32_t> types(tiny_tokens().size(), 1);
    types[0] = types[1] = types[2] = types[3] = 3;
    return types;
}

std::vector<std::string> tiny_merges() {
    return {"h e", "he l", "hel l", "hell o", "w orld", "\xC4\xA0 world",
            "o r", "or l", "orl d"};
}

void test_embedded_tokenizer() {
    const auto tokens = tiny_tokens();
    const auto types = tiny_types();
    const auto merges = tiny_merges();

    gguf_test::Builder b(3);
    b.kv_string("general.architecture", "qwen2");
    b.kv_u32("qwen2.block_count", 1);
    b.kv_u32("qwen2.embedding_length", 256);
    b.kv_u32("qwen2.attention.head_count", 8);
    b.kv_u32("qwen2.attention.head_count_kv", 4);
    b.kv_u32("qwen2.feed_forward_length", 256);
    b.kv_u32("qwen2.context_length", 128);
    b.kv_f32("qwen2.rope.freq_base", 10000.0f);
    b.kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    b.kv_string("tokenizer.ggml.model", "gpt2");
    b.kv_array_string("tokenizer.ggml.tokens", tokens);
    b.kv_array_i32("tokenizer.ggml.token_type", types);
    b.kv_array_string("tokenizer.ggml.merges", merges);
    b.kv_u32("tokenizer.ggml.bos_token_id", 0);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);
    const std::vector<float> zeros(256 * static_cast<std::size_t>(tokens.size()), 0.0f);
    b.tensor("token_embd.weight", static_cast<std::uint32_t>(GgmlType::F16),
             {256, tokens.size()}, gguf_test::f16_bytes(zeros));
    b.tensor("output.weight", static_cast<std::uint32_t>(GgmlType::F16),
             {256, tokens.size()}, gguf_test::f16_bytes(zeros));
    const auto bytes = b.build();

    udf::core::GgufModelLoader model;
    expect(model.open(bytes.data(), bytes.size()).ok(), "tokenizer model opens");
    udf::core::BpeTokenizer tokenizer;
    expect(model.init_tokenizer(tokenizer).ok(), "embedded tokenizer loads");
    expect(tokenizer.bos_token_id() == 0, "BOS id");
    expect(tokenizer.eos_token_id() == 1, "EOS id");

    const auto hello = tokenizer.encode("hello", true);
    expect(hello.ok() && hello.value() == std::vector<std::int32_t>{11}, "encode hello");
    const auto hello_world = tokenizer.encode("hello world", true);
    expect(hello_world.ok() &&
               hello_world.value() == std::vector<std::int32_t>({11, 16}),
           "encode hello world");
    const auto decoded = tokenizer.decode({11, 16}, false);
    expect(decoded.ok() && decoded.value() == "hello world", "decode round-trip");
    const auto special = tokenizer.encode("<|im_start|>hello", true);
    expect(special.ok() && special.value().size() == 2 && special.value()[0] == 2,
           "special token encode");

    // SentencePiece models must fail loudly, never silently mis-segment.
    gguf_test::Builder spm_builder(3);
    spm_builder.kv_string("general.architecture", "qwen2");
    spm_builder.kv_u32("qwen2.block_count", 1);
    spm_builder.kv_u32("qwen2.embedding_length", 256);
    spm_builder.kv_u32("qwen2.attention.head_count", 8);
    spm_builder.kv_u32("qwen2.attention.head_count_kv", 4);
    spm_builder.kv_u32("qwen2.feed_forward_length", 256);
    spm_builder.kv_u32("qwen2.context_length", 128);
    spm_builder.kv_f32("qwen2.rope.freq_base", 10000.0f);
    spm_builder.kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    spm_builder.kv_string("tokenizer.ggml.model", "llama");
    spm_builder.kv_array_string("tokenizer.ggml.tokens", tokens);
    spm_builder.kv_array_i32("tokenizer.ggml.token_type", types);
    const std::vector<float> spm_zeros(256 * static_cast<std::size_t>(tokens.size()), 0.0f);
    spm_builder.tensor("token_embd.weight", static_cast<std::uint32_t>(GgmlType::F16),
                       {256, tokens.size()}, gguf_test::f16_bytes(spm_zeros));
    spm_builder.tensor("output.weight", static_cast<std::uint32_t>(GgmlType::F16),
                       {256, tokens.size()}, gguf_test::f16_bytes(spm_zeros));
    const auto spm_bytes = spm_builder.build();
    udf::core::GgufModelLoader spm;
    expect(spm.open(spm_bytes.data(), spm_bytes.size()).ok(), "spm model parses");
    udf::core::BpeTokenizer reject;
    expect(!spm.init_tokenizer(reject).ok(), "SentencePiece tokenizer rejected");
}

// ---------------------------------------------------------------------------
// End-to-end synthetic model.

struct RefLayer {
    std::vector<float> input_norm, q, k, v, o, post_norm, gate, up, down;
};

struct RefModel {
    std::uint32_t hidden = 256;
    std::uint32_t heads = 8;
    std::uint32_t kv_heads = 4;
    std::uint32_t head_dim = 32;
    std::uint32_t layers = 2;
    std::uint32_t inter = 256;
    std::uint32_t vocab = 48;
    std::vector<float> embed;
    std::vector<float> final_norm;
    std::vector<RefLayer> layer;
    std::vector<float> lm_head;
};

RefModel build_ref_model() {
    RefModel m;
    m.vocab = static_cast<std::uint32_t>(tiny_tokens().size());
    std::uint64_t seed = 0xC0FFEE1234ULL;
    const auto q_dim = m.heads * m.head_dim;
    const auto kv_dim = m.kv_heads * m.head_dim;
    m.embed.resize(static_cast<std::size_t>(m.vocab) * m.hidden);
    for (auto& v : m.embed) v = deterministic_float(seed, 0.12f);
    m.final_norm.resize(m.hidden);
    for (std::size_t i = 0; i < m.final_norm.size(); ++i) {
        m.final_norm[i] = 1.0f + deterministic_float(seed, 0.02f);
    }
    m.lm_head.resize(static_cast<std::size_t>(m.vocab) * m.hidden);
    for (auto& v : m.lm_head) v = deterministic_float(seed, 0.25f);
    m.layer.resize(m.layers);
    for (auto& l : m.layer) {
        auto fill = [&](std::vector<float>& out, std::size_t rows, std::size_t cols,
                        float scale) {
            out.resize(rows * cols);
            for (auto& v : out) v = deterministic_float(seed, scale);
        };
        fill(l.input_norm, m.hidden, 1, 0.02f);
        for (auto& v : l.input_norm) v = 1.0f + v;
        fill(l.q, q_dim, m.hidden, 0.18f);
        fill(l.k, kv_dim, m.hidden, 0.18f);
        fill(l.v, kv_dim, m.hidden, 0.18f);
        fill(l.o, m.hidden, q_dim, 0.18f);
        fill(l.post_norm, m.hidden, 1, 0.02f);
        for (auto& v : l.post_norm) v = 1.0f + v;
        fill(l.gate, m.inter, m.hidden, 0.16f);
        fill(l.up, m.inter, m.hidden, 0.16f);
        fill(l.down, m.hidden, m.inter, 0.16f);
    }
    return m;
}

std::string hf_config_json(const RefModel& m) {
    return "{\"model_type\":\"qwen2\",\"vocab_size\":" + std::to_string(m.vocab) +
           ",\"hidden_size\":" + std::to_string(m.hidden) +
           ",\"intermediate_size\":" + std::to_string(m.inter) +
           ",\"num_hidden_layers\":" + std::to_string(m.layers) +
           ",\"num_attention_heads\":" + std::to_string(m.heads) +
           ",\"num_key_value_heads\":" + std::to_string(m.kv_heads) +
           ",\"head_dim\":" + std::to_string(m.head_dim) +
           ",\"rms_norm_eps\":1e-06,\"rope_theta\":10000.0,"
           "\"max_position_embeddings\":128,\"tie_word_embeddings\":false,"
           "\"attention_bias\":false}";
}

void write_hf_model(const std::filesystem::path& dir, const RefModel& m) {
    using gguf_test::SfEntry;
    const auto q_dim = m.heads * m.head_dim;
    const auto kv_dim = m.kv_heads * m.head_dim;
    std::vector<SfEntry> entries;
    auto add = [&](const std::string& name, std::size_t rows, std::size_t cols,
                   const std::vector<float>& values) {
        entries.push_back({name, "F16", {rows, cols}, gguf_test::f16_bytes(values)});
    };
    add("model.embed_tokens.weight", m.vocab, m.hidden, m.embed);
    for (std::uint32_t i = 0; i < m.layers; ++i) {
        const auto& l = m.layer[i];
        const std::string p = "model.layers." + std::to_string(i);
        add(p + ".input_layernorm.weight", m.hidden, 1, l.input_norm);
        add(p + ".self_attn.q_proj.weight", q_dim, m.hidden, l.q);
        add(p + ".self_attn.k_proj.weight", kv_dim, m.hidden, l.k);
        add(p + ".self_attn.v_proj.weight", kv_dim, m.hidden, l.v);
        add(p + ".self_attn.o_proj.weight", m.hidden, q_dim, l.o);
        add(p + ".post_attention_layernorm.weight", m.hidden, 1, l.post_norm);
        add(p + ".mlp.gate_proj.weight", m.inter, m.hidden, l.gate);
        add(p + ".mlp.up_proj.weight", m.inter, m.hidden, l.up);
        add(p + ".mlp.down_proj.weight", m.hidden, m.inter, l.down);
    }
    add("model.norm.weight", m.hidden, 1, m.final_norm);
    add("lm_head.weight", m.vocab, m.hidden, m.lm_head);
    expect(gguf_test::write_safetensors((dir / "model.safetensors").string(), entries),
           "write HF safetensors");
    expect(gguf_test::write_text((dir / "config.json").string(), hf_config_json(m)),
           "write HF config");
}

void add_tokenizer_kv(gguf_test::Builder& b) {
    b.kv_string("tokenizer.ggml.model", "gpt2");
    b.kv_array_string("tokenizer.ggml.tokens", tiny_tokens());
    b.kv_array_i32("tokenizer.ggml.token_type", tiny_types());
    b.kv_array_string("tokenizer.ggml.merges", tiny_merges());
    b.kv_u32("tokenizer.ggml.bos_token_id", 0);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);
}

std::vector<std::uint8_t> build_gguf_model(const RefModel& m, bool with_output = true) {
    gguf_test::Builder b(3);
    b.kv_string("general.architecture", "qwen2");
    b.kv_u32("qwen2.block_count", m.layers);
    b.kv_u32("qwen2.embedding_length", m.hidden);
    b.kv_u32("qwen2.attention.head_count", m.heads);
    b.kv_u32("qwen2.attention.head_count_kv", m.kv_heads);
    b.kv_u32("qwen2.feed_forward_length", m.inter);
    b.kv_u32("qwen2.context_length", 128);
    b.kv_f32("qwen2.rope.freq_base", 10000.0f);
    b.kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    add_tokenizer_kv(b);

    const auto q_dim = m.heads * m.head_dim;
    const auto kv_dim = m.kv_heads * m.head_dim;
    auto add = [&](const std::string& name, GgmlType type, std::size_t in, std::size_t out,
                   const std::vector<float>& values) {
        b.tensor(name, static_cast<std::uint32_t>(type), {in, out},
                 gguf_test::pack_rows(type, values, out, in));
    };
    b.tensor("token_embd.weight", static_cast<std::uint32_t>(GgmlType::F16),
             {m.hidden, m.vocab}, gguf_test::f16_bytes(m.embed));
    for (std::uint32_t i = 0; i < m.layers; ++i) {
        const auto& l = m.layer[i];
        const std::string p = "blk." + std::to_string(i) + ".";
        b.tensor(p + "attn_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
                 {m.hidden}, gguf_test::f16_bytes(l.input_norm));
        add(p + "attn_q.weight", GgmlType::Q8_0, m.hidden, q_dim, l.q);
        add(p + "attn_k.weight", GgmlType::Q8_0, m.hidden, kv_dim, l.k);
        add(p + "attn_v.weight", GgmlType::Q6_K, m.hidden, kv_dim, l.v);
        add(p + "attn_o.weight", GgmlType::Q8_0, q_dim, m.hidden, l.o);
        b.tensor(p + "ffn_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
                 {m.hidden}, gguf_test::f16_bytes(l.post_norm));
        add(p + "ffn_gate.weight", GgmlType::Q8_0, m.hidden, m.inter, l.gate);
        add(p + "ffn_up.weight", GgmlType::Q8_0, m.hidden, m.inter, l.up);
        add(p + "ffn_down.weight", GgmlType::Q4_K, m.inter, m.hidden, l.down);
    }
    b.tensor("output_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
             {m.hidden}, gguf_test::f16_bytes(m.final_norm));
    if (with_output) {
        add("output.weight", GgmlType::Q6_K, m.hidden, m.vocab, m.lm_head);
    }
    return b.build();
}

using RegionPtr = std::unique_ptr<udf::core::IByteRegion>;

udf::core::Result<RegionPtr> map_region(const std::string& path) {
    auto r = udf::pal::open_mapped_file_ro(path);
    if (!r.ok()) return r.status();
    return RegionPtr(std::move(r.value()));
}

udf::core::ByteRegionOpener make_opener() {
    return [](const std::string& path) -> udf::core::Result<RegionPtr> {
        auto r = udf::pal::open_mapped_file_ro(path);
        if (!r.ok()) return r.status();
        return RegionPtr(std::move(r.value()));
    };
}

std::unique_ptr<udf::backends::IExecutionSession> make_cpu_session() {
    udf::backends::CpuSessionOptions opts;
    opts.max_seq_len = 128;
    opts.max_seqs = 1;
    return udf::backends::create_cpu_execution_session(opts);
}

std::vector<float> prefill_logits(udf::backends::IExecutionSession& session,
                                  const udf::core::ModelConfig& cfg,
                                  const std::vector<std::int32_t>& prompt) {
    udf::core::MvpEngine engine;
    expect(engine.initialize(cfg, session.model_weights(), &session,
                             static_cast<std::uint32_t>(std::max<std::size_t>(prompt.size(), 7)),
                             1, 128)
               .ok(),
           "logit engine init");
    std::vector<std::int32_t> positions(prompt.size());
    for (std::size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<std::int32_t>(i);
    std::vector<std::int32_t> slots(prompt.size(), 0);
    const std::int32_t last = static_cast<std::int32_t>(prompt.size() - 1);
    const std::int32_t slot = 0;
    const std::int32_t* hist = prompt.data();
    std::uint32_t hist_len = static_cast<std::uint32_t>(prompt.size());
    udf::core::StepBatchInput in;
    in.token_ids = prompt.data();
    in.positions = positions.data();
    in.token_seq_slots = slots.data();
    in.num_tokens = static_cast<std::uint32_t>(prompt.size());
    in.last_token_indices = &last;
    in.active_seq_slots = &slot;
    in.num_seqs = 1;
    in.history_ptrs = &hist;
    in.history_lens = &hist_len;
    in.return_all_logits = true;
    udf::core::SamplingParams sampling;
    sampling.temperature = 0.0f;
    udf::core::StepBatchOutput out;
    expect(engine.step(in, sampling, out).ok(), "prefill logits step");
    const std::size_t offset =
        static_cast<std::size_t>(prompt.size() - 1) * cfg.vocab_size;
    return std::vector<float>(out.logits + offset, out.logits + offset + cfg.vocab_size);
}

std::vector<std::int32_t> greedy_generate(udf::backends::IExecutionSession& session,
                                          const udf::core::ModelConfig& cfg,
                                          const std::vector<std::int32_t>& prompt,
                                          std::uint32_t max_new) {
    udf::core::MvpEngine engine;
    expect(engine.initialize(cfg, session.model_weights(), &session,
                             static_cast<std::uint32_t>(std::max<std::size_t>(prompt.size(), 7)),
                             1, 128)
               .ok(),
           "generation engine init");
    udf::core::SamplingParams sampling;
    sampling.temperature = 0.0f;
    auto generated = engine.generate_tokens(prompt, max_new, sampling, -1);
    expect(generated.ok(), "greedy generate");
    return generated.value();
}

float cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(dot / (std::sqrt(na * nb) + 1e-30));
}

void test_end_to_end() {
    const auto root = std::filesystem::temp_directory_path() / "udf_gguf_core_cpu";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "hf");
    const auto hf_dir = root / "hf";
    const auto gguf_path = root / "model.gguf";

    const RefModel ref = build_ref_model();
    write_hf_model(hf_dir, ref);
    const auto gguf_bytes = build_gguf_model(ref);
    {
        std::ofstream ofs(gguf_path, std::ios::binary);
        expect(ofs.is_open(), "write gguf file");
        ofs.write(reinterpret_cast<const char*>(gguf_bytes.data()),
                  static_cast<std::streamsize>(gguf_bytes.size()));
        expect(static_cast<bool>(ofs), "gguf file flushed");
    }

    // HF F16 reference session.
    udf::core::HfModelLoader hf(make_opener());
    expect(hf.open(hf_dir.string()).ok(), "HF F16 loader");
    auto hf_session = make_cpu_session();
    expect(hf_session->load_from_safetensors(hf.config(), hf.weights(), 8).ok(),
           "HF F16 CPU load");

    // Single-file GGUF session through the real PAL mmap boundary.
    auto region = map_region(gguf_path.string());
    expect(region.ok(), "mmap GGUF");
    udf::core::GgufModelLoader gguf;
    expect(gguf.open(region.value()->data(), region.value()->size()).ok(), "GGUF model open");
    expect(gguf.config().num_hidden_layers == ref.layers, "GGUF layer count");
    udf::core::BpeTokenizer tokenizer;
    expect(gguf.init_tokenizer(tokenizer).ok(), "GGUF tokenizer init");
    auto gguf_session = make_cpu_session();
    expect(gguf_session->load_from_gguf(gguf.config(), gguf, 8).ok(), "GGUF CPU load");

    const auto prompt = tokenizer.encode("hello", true);
    expect(prompt.ok() && !prompt.value().empty(), "prompt encode");
    const auto prompt_tokens = prompt.value();

    const auto hf_logits = prefill_logits(*hf_session, hf.config(), prompt_tokens);
    const auto gguf_logits = prefill_logits(*gguf_session, gguf.config(), prompt_tokens);
    const float sim = cosine(hf_logits, gguf_logits);
    expect(sim > 0.97f, "GGUF logits cosine vs F16 reference");

    const auto hf_tokens = greedy_generate(*hf_session, hf.config(), prompt_tokens, 4);
    const auto gguf_tokens = greedy_generate(*gguf_session, gguf.config(), prompt_tokens, 4);
    expect(!gguf_tokens.empty(), "GGUF generated tokens");
    expect(hf_tokens.size() == gguf_tokens.size() &&
               std::equal(hf_tokens.begin(), hf_tokens.end(), gguf_tokens.begin()),
           "GGUF greedy tokens match F16 reference");

    // LayerSliceSpec: load only global layer 1 and serve it as local layer 0.
    auto slice_region = map_region(gguf_path.string());
    expect(slice_region.ok(), "mmap GGUF for slice");
    udf::core::GgufModelLoader sliced;
    expect(sliced.open(slice_region.value()->data(), slice_region.value()->size()).ok(),
           "slice model open");
    udf::core::LayerSliceSpec spec;
    spec.stage_begin = 1;
    spec.stage_end = 2;
    spec.load_embed = true;
    spec.load_lm_head = true;
    expect(sliced.apply_layer_slice(spec).ok(), "apply layer slice");
    auto sliced_session = make_cpu_session();
    expect(sliced_session->load_from_gguf(sliced.config(), sliced, 8).ok(),
           "sliced GGUF CPU load");
    expect(sliced_session->model_weights().layers.size() == 1, "one local layer");
    const auto sliced_tokens =
        greedy_generate(*sliced_session, sliced.config(), prompt_tokens, 2);
    expect(!sliced_tokens.empty(), "sliced model decodes");

    // Tied embeddings: missing output.weight must fall back to token_embd for lm_head.
    {
        const auto tied_path = root / "tied.gguf";
        const auto tied_bytes = build_gguf_model(ref, false);
        std::ofstream ofs(tied_path, std::ios::binary);
        expect(ofs.is_open(), "write tied gguf");
        ofs.write(reinterpret_cast<const char*>(tied_bytes.data()),
                  static_cast<std::streamsize>(tied_bytes.size()));
        expect(static_cast<bool>(ofs), "tied gguf flushed");
        ofs.close();
        auto tied_region = map_region(tied_path.string());
        expect(tied_region.ok(), "mmap tied GGUF");
        udf::core::GgufModelLoader tied;
        const auto tied_status = tied.open(tied_region.value()->data(),
                                           tied_region.value()->size());
        if (!tied_status.ok()) std::cerr << "tied open: " << tied_status.message() << "\n";
        expect(tied_status.ok(), "tied model open");
        expect(tied.config().tie_word_embeddings, "tied config flag");
        expect(tied.find_tensor("lm_head.weight") == nullptr, "tied has no lm_head tensor");
        auto tied_session = make_cpu_session();
        expect(tied_session->load_from_gguf(tied.config(), tied, 8).ok(), "tied CPU load");
        expect(tied_session->model_weights().lm_head_w.ptr != nullptr,
               "tied lm_head aliases token_embd");
        const auto tied_tokens =
            greedy_generate(*tied_session, tied.config(), prompt_tokens, 1);
        expect(!tied_tokens.empty(), "tied model decodes");
    }

    // Head/tail role: skip embed and lm_head; the loader must not materialise them.
    auto head_region = map_region(gguf_path.string());
    expect(head_region.ok(), "mmap GGUF for role slice");
    udf::core::GgufModelLoader head;
    expect(head.open(head_region.value()->data(), head_region.value()->size()).ok(),
           "role slice open");
    udf::core::LayerSliceSpec head_spec;
    head_spec.stage_begin = 0;
    head_spec.stage_end = 1;
    head_spec.load_embed = false;
    head_spec.load_lm_head = false;
    expect(head.apply_layer_slice(head_spec).ok(), "apply role slice");
    auto head_session = make_cpu_session();
    expect(head_session->load_from_gguf(head.config(), head, 8).ok(), "role slice load");
    expect(!head.loads_embed() && !head.loads_lm_head(), "role slice flags");
    expect(head_session->model_weights().embed_tokens.ptr == nullptr,
           "role slice skips embedding");
    expect(head_session->model_weights().lm_head_w.ptr == nullptr,
           "role slice skips lm_head");
    expect(head_session->model_weights().layers.size() == 1, "role slice local layer count");

    if (std::getenv("UDF_KEEP_GGUF") == nullptr) {
        std::filesystem::remove_all(root);
    } else {
        std::cout << "kept synthetic GGUF at " << gguf_path.string() << "\n";
    }
}

} // namespace

void test_sprint6j_cpu_q8_gemv() {
    const GgmlType types[] = {GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K,
                              GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q5_0};
    const std::uint32_t cols = 512U;
    const std::uint32_t rows = 7U;
    std::uint64_t seed = 0x6A5EED1234ULL;
    std::vector<float> weights(static_cast<std::size_t>(rows) * cols);
    for (auto& v : weights) v = deterministic_float(seed, 0.25f);
    std::vector<float> acts(static_cast<std::size_t>(16U) * cols);
    for (auto& v : acts) v = deterministic_float(seed, 0.8f);
    for (GgmlType type : types) {
        const auto bytes = gguf_test::pack_rows(type, weights, rows, cols);
        udf::backends::CpuGgufLinearWeight w;
        w.type = type;
        w.layout = udf::core::QuantLinearLayout::GgufBlocks;
        w.in_features = cols;
        w.out_features = rows;
        w.row_stride_bytes = udf::core::gguf_row_bytes(type, cols);
        w.data = bytes.data();
        expect(!bytes.empty() && w.row_stride_bytes > 0, "q8-gemv packed weight");
        for (std::uint32_t m : {1U, 2U, 4U, 8U, 16U}) {
            udf::backends::CpuQ8ActivationBuffer qact;
            udf::backends::prepare_cpu_q8_activation(acts.data(), m, cols, qact);
            expect(qact.rows == m && qact.cols == cols, "q8-gemv activation prepared");
            std::vector<float> got(static_cast<std::size_t>(m) * rows, 0.0f);
            expect(udf::backends::cpu_gguf_linear_gemv_q8(w, qact, got.data(), 0U, rows),
                   "q8-gemv kernel succeeds");
            // Reference: dequantized weights dot reconstructed Q8 activations
            // computed exactly with the scalar float path.
            std::vector<float> xq(static_cast<std::size_t>(m) * cols);
            const std::uint32_t nblk = cols / 32U;
            for (std::uint32_t b = 0; b < m; ++b) {
                for (std::uint32_t blk = 0; blk < nblk; ++blk) {
                    const float d = qact.scales[b * nblk + blk];
                    for (std::uint32_t i = 0; i < 32U; ++i) {
                        xq[b * cols + blk * 32U + i] =
                            d * static_cast<float>(qact.qs[b * cols + blk * 32U + i]);
                    }
                }
            }
            std::vector<float> ref(static_cast<std::size_t>(m) * rows, 0.0f);
            expect(udf::backends::cpu_gguf_linear_gemv(w, xq.data(), ref.data(), m, 0U, rows),
                   "q8-gemv scalar reference succeeds");
            float max_err = 0.0f;
            for (std::size_t i = 0; i < got.size(); ++i) {
                max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
            }
            if (max_err >= 1e-3f) {
                std::cerr << "q8-gemv type=" << static_cast<int>(type) << " M=" << m
                          << " max_err=" << max_err << "\n";
            }
            expect(max_err < 1e-3f, "q8-gemv SIMD matches scalar reference < 1e-3");
        }
        // Row-padded repack keeps numerical output identical.
        auto original = w;
        udf::backends::CpuGgufLinearWeight repacked;
        repacked = w;
        expect(udf::backends::repack_gguf_linear_for_cpu(repacked, 64U).ok(),
               "q8-gemv repack succeeds");
        expect(repacked.row_stride_bytes % 64U == 0U, "repacked row stride aligned");
        udf::backends::CpuQ8ActivationBuffer qact;
        udf::backends::prepare_cpu_q8_activation(acts.data(), 4U, cols, qact);
        std::vector<float> y0(4U * rows), y1(4U * rows);
        expect(udf::backends::cpu_gguf_linear_gemv_q8(original, qact, y0.data(), 0U, rows),
               "q8-gemv original succeeds");
        expect(udf::backends::cpu_gguf_linear_gemv_q8(repacked, qact, y1.data(), 0U, rows),
               "q8-gemv repacked succeeds");
        for (std::size_t i = 0; i < y0.size(); ++i) {
            expect(std::fabs(y0[i] - y1[i]) < 1e-5f, "repack preserves output");
        }
    }
    std::cout << "[PASS] test_sprint6j_cpu_q8_gemv\n";
}

int main() {
    test_reader_roundtrip();
    test_reader_rejects();
    test_unsupported_type_is_precise();
    test_think_split_matches_serve();
    test_names_and_tied_embedding();
    test_quant_kernels();
    test_embedded_tokenizer();
    test_end_to_end();
    test_sprint6j_cpu_q8_gemv();
    std::cout << "test_gguf_core_and_cpu: all checks passed\n";
    return 0;
}
