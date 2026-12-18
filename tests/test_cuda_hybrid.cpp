// Sprint 6H: CUDA GGUF Dense Hybrid GPU+CPU offload boundary and numeric parity.
// Exercises gpu_layers = 1, L/2, L-1 and full GPU on a synthetic multi-layer model.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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


// Sprint 6J: synthetic packed Q4_K/Q5_K/Q6_K GGUF MoE fixture for full-GPU vs
// hot/cold hybrid parity, dynamic hot-expert migration and Q8_0 KV compatibility.
struct RefMoe {
    std::uint32_t hidden = 256, heads = 8, kv_heads = 4, head_dim = 32, layers = 2,
                 moe_inter = 256, experts = 4, top_k = 2;
    std::uint32_t vocab = static_cast<std::uint32_t>(tiny_tokens().size());
    std::vector<float> embed, final_norm, lm_head;
    struct Layer {
        std::vector<float> input_norm, q, k, v, o, post_norm, router;
        std::vector<std::vector<float>> gate, up, down;
    };
    std::vector<Layer> layer;
};

RefMoe build_ref_moe() {
    RefMoe m;
    std::uint64_t seed = 0x5EED1234ABCDULL;
    const auto q_dim = m.heads * m.head_dim;
    const auto kv_dim = m.kv_heads * m.head_dim;
    m.embed.resize(static_cast<std::size_t>(m.vocab) * m.hidden);
    for (auto& v : m.embed) v = deterministic_float(seed, 0.10f);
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
        fill(l.router, m.experts, m.hidden, 0.35f);
        l.gate.resize(m.experts);
        l.up.resize(m.experts);
        l.down.resize(m.experts);
        for (std::uint32_t e = 0; e < m.experts; ++e) {
            fill(l.gate[e], m.moe_inter, m.hidden, 0.16f);
            fill(l.up[e], m.moe_inter, m.hidden, 0.16f);
            fill(l.down[e], m.hidden, m.moe_inter, 0.16f);
        }
    }
    return m;
}

std::vector<std::uint8_t> build_gguf_moe(const RefMoe& m) {
    gguf_test::Builder b(3);
    b.kv_string("general.architecture", "qwen2moe");
    b.kv_u32("qwen2moe.block_count", m.layers);
    b.kv_u32("qwen2moe.embedding_length", m.hidden);
    b.kv_u32("qwen2moe.attention.head_count", m.heads);
    b.kv_u32("qwen2moe.attention.head_count_kv", m.kv_heads);
    b.kv_u32("qwen2moe.feed_forward_length", m.moe_inter);
    b.kv_u32("qwen2moe.expert_count", m.experts);
    b.kv_u32("qwen2moe.expert_used_count", m.top_k);
    b.kv_u32("qwen2moe.expert_feed_forward_length", m.moe_inter);
    b.kv_u32("qwen2moe.context_length", 128);
    b.kv_f32("qwen2moe.rope.freq_base", 10000.0f);
    b.kv_f32("qwen2moe.attention.layer_norm_rms_epsilon", 1e-6f);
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
        add(p + "attn_v.weight", GgmlType::Q8_0, m.hidden, kv_dim, l.v);
        add(p + "attn_o.weight", GgmlType::Q4_K, q_dim, m.hidden, l.o);
        b.tensor(p + "ffn_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
                 {m.hidden}, gguf_test::f16_bytes(l.post_norm));
        b.tensor(p + "ffn_gate_inp.weight", static_cast<std::uint32_t>(GgmlType::F32),
                 {m.hidden, m.experts}, gguf_test::f32_bytes(l.router));
        auto add_exps = [&](const std::string& suffix, GgmlType type, std::size_t in,
                            std::size_t out, const std::vector<std::vector<float>>& exps) {
            std::vector<std::uint8_t> bytes;
            for (std::uint32_t e = 0; e < m.experts; ++e) {
                auto one = gguf_test::pack_rows(type, exps[e], out, in);
                bytes.insert(bytes.end(), one.begin(), one.end());
            }
            b.tensor(p + suffix, static_cast<std::uint32_t>(type),
                     {in, out, m.experts}, bytes);
        };
        add_exps("ffn_gate_exps.weight", GgmlType::Q4_K, m.hidden, m.moe_inter, l.gate);
        add_exps("ffn_up_exps.weight", GgmlType::Q5_K, m.hidden, m.moe_inter, l.up);
        add_exps("ffn_down_exps.weight", GgmlType::Q6_K, m.moe_inter, m.hidden, l.down);
    }
    b.tensor("output_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
             {m.hidden}, gguf_test::f16_bytes(m.final_norm));
    add("output.weight", GgmlType::Q6_K, m.hidden, m.vocab, m.lm_head);
    return b.build();
}

struct MoeRunResult {
    std::vector<float> logits;
    std::vector<std::int32_t> tokens;
    udf::backends::OffloadTelemetry off;
};

MoeRunResult run_moe_variant(const std::vector<std::uint8_t>& bytes, const RefMoe& m,
                             bool hybrid, std::uint32_t hot_slots,
                             udf::core::KvCacheQuant kv_quant,
                             const std::vector<std::int32_t>& prompt) {
    udf::core::GgufModelLoader loader;
    expect(loader.open(bytes.data(), bytes.size()).ok(), "moe fixture opens");
    expect(loader.config().arch == udf::core::ModelArchKind::SparseMoE, "moe arch parsed");
    expect(loader.config().num_experts == m.experts &&
               loader.config().moe_intermediate_size == m.moe_inter,
           "moe config parsed");
    udf::backends::CudaSessionOptions o;
    o.max_seq_len = 128;
    o.max_seqs = 1;
    o.enable_cuda_graphs = false;
    o.cpu_threads_override = 4;
    o.kv_quant = kv_quant;
    o.gguf_moe_hybrid = hybrid;
    o.hot_expert_slots = hot_slots;
    auto session = udf::backends::create_cuda_execution_session(o);
    expect(session != nullptr, "moe cuda session created");
    const auto lres = session->load_from_gguf(loader.config(), loader, 32);
    if (!lres.ok()) std::cerr << "moe load error: " << lres.message() << "\n";
    expect(lres.ok(), "moe gguf load");
    MoeRunResult result;
    result.off = session->offload_telemetry();
    udf::core::MvpEngine engine;
    expect(engine.initialize(loader.config(), session->model_weights(), session.get(), 32, 1,
                             128).ok(), "moe engine initialize");
    udf::core::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.seed = 42;
    result.logits.assign(m.vocab, 0.0f);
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
    const auto pst = engine.step(in, sp, out);
    if (!pst.ok()) std::cerr << "moe prefill error: " << pst.message() << "\n";
    expect(pst.ok(), "moe prefill step");
    expect(session->copy_last_step_logits(result.logits.data(), m.vocab).ok(),
           "moe logits snapshot");
    for (float v : result.logits) expect(std::isfinite(v), "moe logits finite");
    result.tokens = engine.generate_tokens(prompt, 12, sp, -1).value();
    result.off = session->offload_telemetry();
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
    // Sprint 6J: packed GGUF MoE full-GPU vs hybrid hot/cold parity + migration +
    // Q8_0 KV compatibility + VRAM release.
    {
        const RefMoe moe = build_ref_moe();
        const auto moe_bytes = build_gguf_moe(moe);
        const std::vector<std::int32_t> mprompt = {0, 4, 5, 6};
        size_t moe_free0 = 0, moe_total0 = 0;
        expect(cudaMemGetInfo(&moe_free0, &moe_total0) == cudaSuccess, "moe mem before");
        MoeRunResult full_moe;
        {
            full_moe = run_moe_variant(moe_bytes, moe, false, 0,
                                       udf::core::KvCacheQuant::Fp16, mprompt);
        }
        expect(!full_moe.off.moe_hybrid, "full GPU MoE not hybrid");
        expect(full_moe.off.gpu_experts == moe.layers * moe.experts &&
                   full_moe.off.total_experts == moe.layers * moe.experts,
               "full GPU MoE telemetry counts");
        expect(full_moe.off.hot_hit_rate == 1.0, "full GPU MoE hit rate 1.0");
        for (const std::uint32_t hot : {0U, 2U}) {
            const auto hyb = run_moe_variant(moe_bytes, moe, true, hot,
                                             udf::core::KvCacheQuant::Fp16, mprompt);
            expect(hyb.off.moe_hybrid && hyb.off.total_experts == moe.layers * moe.experts,
                   "hybrid MoE telemetry");
            expect(hyb.off.ram_expert_mb > 0.0, "hybrid MoE ram expert bytes");
            expect(hyb.off.gpu_experts <= hot, "hybrid MoE hot slot cap respected");
            float max_diff = 0.0f;
            for (std::size_t i = 0; i < full_moe.logits.size(); ++i)
                max_diff = std::max(max_diff, std::fabs(hyb.logits[i] - full_moe.logits[i]));
            if (hyb.tokens != full_moe.tokens || max_diff >= 0.25f) {
                std::cerr << "moe hot=" << hot << " max_diff=" << max_diff << " full_tok:";
                for (auto t : full_moe.tokens) std::cerr << " " << t;
                std::cerr << " hyb_tok:";
                for (auto t : hyb.tokens) std::cerr << " " << t;
                std::cerr << "\nfull_logits:";
                for (std::size_t i = 0; i < 6 && i < full_moe.logits.size(); ++i)
                    std::cerr << " " << full_moe.logits[i];
                std::cerr << "\nhyb_logits:";
                for (std::size_t i = 0; i < 6 && i < hyb.logits.size(); ++i)
                    std::cerr << " " << hyb.logits[i];
                std::cerr << "\n";
            }
            // Full-GPU uses two-level block Q8 activations while the CPU cold path uses
            // the faster single-level Q8 integer kernel; prefill argmax and logits stay close.
            expect(!hyb.tokens.empty() && hyb.tokens.front() == full_moe.tokens.front(),
                   "hybrid MoE first greedy token matches full GPU");
            expect(max_diff < 0.25f, "hybrid MoE logits close to full GPU");
            if (hot == 2U) {
                expect(hyb.off.hot_migrations > 0, "hybrid MoE performs hot migrations");
                expect(hyb.off.hot_hit_rate > 0.0, "hybrid MoE warms hot hit rate");
            }
        }
        auto q8 = run_moe_variant(moe_bytes, moe, true, 2U, udf::core::KvCacheQuant::Q8_0,
                                  mprompt);
        expect(!q8.tokens.empty() && q8.off.moe_hybrid, "hybrid MoE Q8_0 KV runs");
        float q8_diff = 0.0f;
        for (std::size_t i = 0; i < full_moe.logits.size(); ++i)
            q8_diff = std::max(q8_diff, std::fabs(q8.logits[i] - full_moe.logits[i]));
        expect(q8_diff < 0.25f, "hybrid MoE Q8_0 KV logits close to full GPU");
        (void)cudaDeviceSynchronize();
        size_t moe_free1 = 0, moe_total1 = 0;
        expect(cudaMemGetInfo(&moe_free1, &moe_total1) == cudaSuccess, "moe mem after");
        expect(moe_free1 + 500ULL * 1024ULL * 1024ULL >= moe_free0,
               "MoE sessions release VRAM");
    }
    // Sprint 6K: Q8_0 + Tiered + HiRadix global block-ID promotion/demotion on CUDA.
    {
        const RefModel ref = build_ref_model();
        const auto bytes = build_gguf(ref);
        udf::core::GgufModelLoader loader;
        expect(loader.open(bytes.data(), bytes.size()).ok(), "hiradix fixture opens");
        std::vector<std::int32_t> p16 = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
        std::vector<std::int32_t> p17 = p16;
        p17.push_back(20);
        std::vector<std::int32_t> q32(32);
        for (std::uint32_t i = 0; i < 32; ++i) q32[i] = static_cast<std::int32_t>(20 + i);
        auto make_session = [&](bool tiered, const std::string& dir) {
            udf::backends::CudaSessionOptions o;
            o.max_seq_len = 64;
            o.max_seqs = 2;
            o.enable_cuda_graphs = false;
            o.kv_quant = udf::core::KvCacheQuant::Q8_0;
            if (tiered) {
                o.kv_tier.kv_cache_dir = dir;
                o.kv_tier.ram_kv_budget_bytes = 1;
                o.kv_tier.require_direct_io = false;
                o.kv_tier.disk_policy_override = 0;
                o.kv_tier.radix_prefix_cache = true;
                o.kv_tier.sink_blocks = 0;
                o.kv_tier.recent_window_blocks = 0;
                o.kv_tier.tier0_kv_blocks_cap = 2;
            }
            auto s = udf::backends::create_cuda_execution_session(o);
            expect(s != nullptr, "hiradix session created");
            expect(s->load_from_gguf(loader.config(), loader, 32).ok(), "hiradix gguf load");
            return s;
        };
        auto step_tokens = [&](udf::core::MvpEngine& eng, std::uint32_t slot,
                               const std::int32_t* toks, std::uint32_t n, std::uint32_t pos0,
                               const std::int32_t* hist, std::uint32_t hlen,
                               std::vector<float>& logits) {
            std::vector<std::int32_t> pos(n), slots(n, static_cast<std::int32_t>(slot));
            for (std::uint32_t i = 0; i < n; ++i) pos[i] = static_cast<std::int32_t>(pos0 + i);
            const std::int32_t last = static_cast<std::int32_t>(n - 1);
            const std::int32_t s_i = static_cast<std::int32_t>(slot);
            udf::core::StepBatchInput in;
            in.token_ids = toks;
            in.positions = pos.data();
            in.token_seq_slots = slots.data();
            in.num_tokens = n;
            in.last_token_indices = &last;
            in.active_seq_slots = &s_i;
            in.num_seqs = 1;
            in.history_ptrs = &hist;
            in.history_lens = &hlen;
            udf::core::SamplingParams sp;
            sp.temperature = 0.0f;
            sp.seed = 42;
            std::int32_t next = 0;
            udf::core::StepBatchOutput out{&next, 1};
            expect(eng.step(in, sp, out).ok(), "hiradix step");
            (void)logits;
        };
        // Baseline: no tiering, same Q8_0 KV, prefill 16 + decode one token at pos 16.
        std::vector<float> base_logits(ref.vocab, 0.0f);
        {
            auto s = make_session(false, "");
            udf::core::MvpEngine eng;
            expect(eng.initialize(loader.config(), s->model_weights(), s.get(), 32, 2, 64,
                                  udf::core::KvCacheQuant::Q8_0)
                       .ok(),
                   "hiradix baseline engine");
            step_tokens(eng, 0, p16.data(), 16, 0, p16.data(), 16, base_logits);
            step_tokens(eng, 0, &p17[16], 1, 16, p17.data(), 17, base_logits);
            expect(s->copy_last_step_logits(base_logits.data(), ref.vocab).ok(),
                   "hiradix baseline logits");
        }
        const std::filesystem::path dir =
            std::filesystem::temp_directory_path() / "weft_test_cuda_hiradix";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        std::vector<float> hit_logits(ref.vocab, 0.0f);
        std::vector<float> tier_ref(ref.vocab, 0.0f);
        {
            // Tiered HiRadix without eviction uses the general Q8 attention path;
            // it must stay numerically close to the optimized full-resident path.
            auto s = make_session(true, dir.string());
            udf::core::MvpEngine eng;
            expect(eng.initialize(loader.config(), s->model_weights(), s.get(), 32, 2, 64,
                                  udf::core::KvCacheQuant::Q8_0)
                       .ok(),
                   "hiradix noevict engine");
            step_tokens(eng, 0, p16.data(), 16, 0, p16.data(), 16, tier_ref);
            step_tokens(eng, 0, &p17[16], 1, 16, p17.data(), 17, tier_ref);
            expect(s->copy_last_step_logits(tier_ref.data(), ref.vocab).ok(),
                   "hiradix noevict logits");
            float d = 0.0f;
            for (std::size_t i = 0; i < base_logits.size(); ++i) {
                d = std::max(d, std::fabs(tier_ref[i] - base_logits[i]));
            }
            expect(d < 1e-3f,
                   "hiradix tiered Q8 path matches full resident");
        }
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        {
            auto s = make_session(true, dir.string());
            udf::core::MvpEngine eng;
            expect(eng.initialize(loader.config(), s->model_weights(), s.get(), 32, 2, 64,
                                  udf::core::KvCacheQuant::Q8_0)
                       .ok(),
                   "hiradix tiered engine");
            step_tokens(eng, 0, p16.data(), 16, 0, p16.data(), 16, hit_logits);
            const std::int32_t phys0 = eng.seq_block_id(0, 0);
            expect(phys0 >= 0, "hiradix phys block");
            eng.retain_cached_kv_block(phys0);
            eng.release_sequence(0);
            // Different session on slot 1 pushes cached block 0 out of the 2-slot Tier-0.
            step_tokens(eng, 1, q32.data(), 32, 0, q32.data(), 32, hit_logits);
            eng.release_sequence(1);
            auto tel1 = s->arena_telemetry();
            expect(tel1.kv_hiradix_active, "hiradix active telemetry");
            expect(tel1.kv_hiradix_disk_demotions >= 1, "hiradix demotes to NVMe");
            expect(tel1.kv_disk_write_bytes > 0, "hiradix NVMe write bytes");
            // Switch back: shared radix block is promoted from NVMe into Tier-0.
            expect(eng.attach_shared_prefix_blocks(0, &phys0, 1, 16).ok(),
                   "hiradix attach shared prefix");
            step_tokens(eng, 0, &p17[16], 1, 16, p17.data(), 17, hit_logits);
            expect(s->copy_last_step_logits(hit_logits.data(), ref.vocab).ok(),
                   "hiradix hit logits");
            auto tel2 = s->arena_telemetry();
            expect(tel2.kv_hiradix_disk_hits >= 1, "hiradix promotes from NVMe");
            expect(tel2.kv_disk_read_bytes > 0, "hiradix NVMe read bytes");
            float max_diff = 0.0f;
            for (std::size_t i = 0; i < base_logits.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(hit_logits[i] - base_logits[i]));
            }
            expect(max_diff < 1e-3f,
                   "hiradix restored Q8_0 KV logits match full-resident baseline");
            eng.release_sequence(0);
            eng.release_cached_kv_block(phys0);
        }
        std::filesystem::remove_all(dir);
    }
    (void)cudaDeviceSynchronize();
    size_t free_after = 0, total_after = 0;
    expect(cudaMemGetInfo(&free_after, &total_after) == cudaSuccess, "cudaMemGetInfo after");
    expect(free_after + 500ULL * 1024ULL * 1024ULL >= free_before,
           "hybrid sessions release VRAM");
    std::cout << "test_cuda_hybrid: all checks passed\n";
    return 0;
}
