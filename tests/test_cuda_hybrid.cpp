// Sprint 6H: CUDA GGUF Dense Hybrid GPU+CPU offload boundary and numeric parity.
// Exercises gpu_layers = 1, L/2, L-1 and full GPU on a synthetic multi-layer model.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "gguf_test_support.hpp"

#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/gguf_quant.hpp"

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

std::vector<std::string> tiny_tokens() {
    return {"<s>", "</s>", "<|im_start|>", "<|im_end|>", "h", "e", "l", "o", "he", "hel",
            "hell", "hello", " w", "orld", " world", "a", "b", "c", "d", "f", "g", "i",
            "j", "k", "m", "n", "p", "q", "r", "s", "t", "u", "v", "x", "y", "z", ".", ",",
            "!", "?", ":", ";", "-", "+", "=", "/", "or", "orl", "d"};
}

struct RefLayer {
    std::vector<float> input_norm, q, k, v, o, post_norm, gate, up, down;
};

struct RefModel {
    std::uint32_t hidden = 256, heads = 4, kv_heads = 2, head_dim = 64, layers = 5,
                 inter = 512;
    std::uint32_t vocab = static_cast<std::uint32_t>(tiny_tokens().size());
    std::vector<float> embed, final_norm, lm_head;
    std::vector<RefLayer> layer;
};

RefModel build_ref_model() {
    RefModel m;
    std::uint64_t seed = 0xC0FFEE1234ULL;
    const auto q_dim = m.heads * m.head_dim;
    const auto kv_dim = m.kv_heads * m.head_dim;
    m.embed.resize(static_cast<std::size_t>(m.vocab) * m.hidden);
    for (auto& v : m.embed) v = deterministic_float(seed, 0.12f);
    m.final_norm.resize(m.hidden);
    for (auto& v : m.final_norm) v = 1.0f + deterministic_float(seed, 0.02f);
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

std::vector<std::uint8_t> build_gguf(const RefModel& m) {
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
    b.kv_string("tokenizer.ggml.model", "gpt2");
    b.kv_array_string("tokenizer.ggml.tokens", tiny_tokens());
    b.kv_array_i32("tokenizer.ggml.token_type",
                   std::vector<std::int32_t>(tiny_tokens().size(), 1));
    b.kv_u32("tokenizer.ggml.bos_token_id", 0);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);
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
        add(p + "attn_k.weight", GgmlType::Q4_0, m.hidden, kv_dim, l.k);
        add(p + "attn_v.weight", GgmlType::Q6_K, m.hidden, kv_dim, l.v);
        add(p + "attn_o.weight", GgmlType::Q8_0, q_dim, m.hidden, l.o);
        b.tensor(p + "ffn_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
                 {m.hidden}, gguf_test::f16_bytes(l.post_norm));
        add(p + "ffn_gate.weight", GgmlType::Q5_0, m.hidden, m.inter, l.gate);
        add(p + "ffn_up.weight", GgmlType::F16, m.hidden, m.inter, l.up);
        add(p + "ffn_down.weight", GgmlType::Q4_K, m.inter, m.hidden, l.down);
    }
    b.tensor("output_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
             {m.hidden}, gguf_test::f16_bytes(m.final_norm));
    add("output.weight", GgmlType::Q6_K, m.hidden, m.vocab, m.lm_head);
    return b.build();
}

struct RunResult {
    std::vector<float> logits;
    std::vector<std::int32_t> tokens;
};

RunResult run_variant(const std::vector<std::uint8_t>& bytes, const RefModel& ref,
                      std::int32_t gpu_layers, std::vector<std::int32_t> prompt) {
    udf::core::GgufModelLoader loader;
    expect(loader.open(bytes.data(), bytes.size()).ok(), "hybrid fixture opens");
    udf::backends::CudaSessionOptions o;
    o.max_seq_len = 128;
    o.max_seqs = 1;
    o.enable_cuda_graphs = false;
    o.cpu_threads_override = 4;
    o.gpu_layers = gpu_layers;
    auto session = udf::backends::create_cuda_execution_session(o);
    expect(session != nullptr, "hybrid cuda session created");
    expect(session->load_from_gguf(loader.config(), loader, 32).ok(), "hybrid gguf load");
    const auto off = session->offload_telemetry();
    const std::uint32_t expect_gpu = gpu_layers < 0
                                         ? ref.layers
                                         : static_cast<std::uint32_t>(gpu_layers);
    expect(off.total_layers == ref.layers, "offload total_layers");
    expect(off.gpu_layers == expect_gpu, "offload gpu_layers");
    const bool expect_hybrid = expect_gpu > 0U && expect_gpu < ref.layers;
    expect(off.active == expect_hybrid, "offload active flag");
    if (expect_hybrid) expect(off.ram_weights_mb > 0.0, "offload host weight bytes");

    udf::core::MvpEngine engine;
    expect(engine.initialize(loader.config(), session->model_weights(), session.get(), 32, 1, 128).ok(),
           "hybrid engine initialize");
    udf::core::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.seed = 42;
    RunResult result;
    result.logits.assign(ref.vocab, 0.0f);

    udf::core::StepBatchInput in;
    std::vector<std::int32_t> positions(prompt.size());
    std::vector<std::int32_t> slots(prompt.size(), 0);
    for (std::size_t i = 0; i < prompt.size(); ++i) positions[i] = static_cast<std::int32_t>(i);
    const std::int32_t last_idx = static_cast<std::int32_t>(prompt.size() - 1);
    const std::int32_t seq_slot = 0;
    const std::int32_t* hist_ptr = prompt.data();
    const std::uint32_t hist_len = static_cast<std::uint32_t>(prompt.size());
    in.token_ids = prompt.data();
    in.positions = positions.data();
    in.token_seq_slots = slots.data();
    in.num_tokens = static_cast<std::uint32_t>(prompt.size());
    in.last_token_indices = &last_idx;
    in.active_seq_slots = &seq_slot;
    in.num_seqs = 1;
    in.history_ptrs = &hist_ptr;
    in.history_lens = &hist_len;
    std::int32_t next = 0;
    udf::core::StepBatchOutput out{&next, 1};
    expect(engine.step(in, sp, out).ok(), "hybrid prefill step");
    expect(session->copy_last_step_logits(result.logits.data(), ref.vocab).ok(),
           "hybrid logits snapshot");
    for (float v : result.logits) expect(std::isfinite(v), "hybrid logits finite");
    result.tokens = engine.generate_tokens(prompt, 6, sp, -1).value();
    return result;
}

}  // namespace

int main() {
    if (!udf::backends::is_cuda_device_available()) {
        std::cout << "test_cuda_hybrid: no CUDA device, skipped\n";
        return 0;
    }
    const RefModel ref = build_ref_model();
    const auto bytes = build_gguf(ref);
    const std::vector<std::int32_t> prompt = {0, 4, 5, 6, 7, 8};
    size_t free_before = 0, total_before = 0;
    expect(cudaMemGetInfo(&free_before, &total_before) == cudaSuccess, "cudaMemGetInfo before");

    RunResult full;
    {
        full = run_variant(bytes, ref, -1, prompt);
    }
    // Split boundaries: layer 1 from CPU suffix, middle split, only lm_head/last layer offloaded.
    const std::vector<std::int32_t> splits = {1, static_cast<std::int32_t>(ref.layers / 2),
                                              static_cast<std::int32_t>(ref.layers - 1), 0};
    for (const auto gl : splits) {
        RunResult r = run_variant(bytes, ref, gl, prompt);
        expect(r.tokens == full.tokens, "hybrid greedy tokens match full GPU");
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < full.logits.size(); ++i)
            max_diff = std::max(max_diff, std::fabs(r.logits[i] - full.logits[i]));
        expect(max_diff < 0.25f, "hybrid logits close to full GPU");
    }
    (void)cudaDeviceSynchronize();
    size_t free_after = 0, total_after = 0;
    expect(cudaMemGetInfo(&free_after, &total_after) == cudaSuccess, "cudaMemGetInfo after");
    expect(free_after + 500ULL * 1024ULL * 1024ULL >= free_before,
           "hybrid sessions release VRAM");
    std::cout << "test_cuda_hybrid: all checks passed\n";
    return 0;
}
