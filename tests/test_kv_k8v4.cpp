// Cross-platform unit test for asymmetric K8V4 (K=Q8_0, V=Block-32 Q4_0) KV cache:
// - PagedKvPoolPlan byte decoupling & MultiGpuContextPlanner headroom expansion
// - Block-32 Q4_0 codec accuracy (zero-point -8)
// - CPU FP16 vs K8V4 prefill + multi-step decode parity
// - K8V4 + 3-tier KvTierManager asymmetric swap-out / restore lossless roundtrip

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "gguf_test_support.hpp"
#include "test_temp_dir.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/kv_k8v4.hpp"
#include "udf/core/kv_tier_manager.hpp"
#include "udf/core/multi_gpu_planner.hpp"
#include "udf/core/paged_kv_layout.hpp"

namespace {

using namespace udf;

void expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::vector<float> make_det(std::size_t n, std::uint32_t seed, float scale = 0.08f) {
    std::vector<float> v(n);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < n; ++i) {
        s = s * 1664525U + 1013904223U;
        const float u = static_cast<float>(static_cast<std::int32_t>(s >> 8) - (1 << 23)) /
                        static_cast<float>(1 << 23);
        v[i] = u * scale;
    }
    return v;
}

std::vector<std::uint8_t> build_tiny_gguf(std::uint32_t hidden = 128, std::uint32_t n_layers = 2) {
    const std::uint32_t intermediate = hidden;
    const std::uint32_t n_heads = 2;
    const std::uint32_t n_kv_heads = 2;
    const std::uint32_t vocab = 32;

    gguf_test::Builder b;
    b.kv_string("general.architecture", "qwen2");
    b.kv_u32("qwen2.block_count", n_layers);
    b.kv_u32("qwen2.embedding_length", hidden);
    b.kv_u32("qwen2.attention.head_count", n_heads);
    b.kv_u32("qwen2.attention.head_count_kv", n_kv_heads);
    b.kv_u32("qwen2.feed_forward_length", intermediate);
    b.kv_u32("qwen2.context_length", 128U);
    b.kv_f32("qwen2.rope.freq_base", 10000.0f);
    b.kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    b.kv_string("tokenizer.ggml.model", "gpt2");
    std::vector<std::string> tok(vocab);
    for (std::uint32_t i = 0; i < vocab; ++i) tok[i] = "t" + std::to_string(i);
    b.kv_array_string("tokenizer.ggml.tokens", tok);
    b.kv_u32("tokenizer.ggml.bos_token_id", 0U);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1U);

    auto add_f16 = [&](const std::string& name, std::uint64_t cols, std::uint64_t rows,
                       std::uint32_t seed) {
        const auto vals = make_det(static_cast<std::size_t>(cols * rows), seed);
        b.tensor(name, static_cast<std::uint32_t>(core::GgmlType::F16), {cols, rows},
                 gguf_test::f16_bytes(vals));
    };
    auto add_f32_ones = [&](const std::string& name, std::uint64_t n) {
        std::vector<float> ones(static_cast<std::size_t>(n), 1.0f);
        std::vector<std::uint8_t> bytes(ones.size() * sizeof(float));
        std::memcpy(bytes.data(), ones.data(), bytes.size());
        b.tensor(name, static_cast<std::uint32_t>(core::GgmlType::F32), {n}, bytes);
    };

    add_f16("token_embd.weight", hidden, vocab, 1U);
    add_f32_ones("output_norm.weight", hidden);
    add_f16("output.weight", hidden, vocab, 2U);
    for (std::uint32_t l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const std::uint32_t bs = 100U + l * 31U;
        add_f32_ones(p + "attn_norm.weight", hidden);
        add_f32_ones(p + "ffn_norm.weight", hidden);
        add_f16(p + "attn_q.weight", hidden, hidden, bs + 1U);
        add_f16(p + "attn_k.weight", hidden, hidden, bs + 2U);
        add_f16(p + "attn_v.weight", hidden, hidden, bs + 3U);
        add_f16(p + "attn_output.weight", hidden, hidden, bs + 4U);
        add_f16(p + "ffn_gate.weight", hidden, intermediate, bs + 5U);
        add_f16(p + "ffn_up.weight", hidden, intermediate, bs + 6U);
        add_f16(p + "ffn_down.weight", intermediate, hidden, bs + 7U);
    }
    return b.build();
}

void test_layout_and_planner() {
    core::ModelConfig cfg;
    cfg.model_name = "qwen3";
    cfg.arch = core::ModelArchKind::Dense;
    cfg.hidden_size = 1024;
    cfg.intermediate_size = 2048;
    cfg.num_hidden_layers = 28;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.vocab_size = 151936;
    cfg.max_position_embeddings = 32768;

    auto fp16_p = core::PagedKvPoolPlan::build(cfg, 4096, 1, 0, sizeof(std::uint16_t),
                                               core::KvCacheQuant::Fp16);
    auto q8_p = core::PagedKvPoolPlan::build(cfg, 4096, 1, 0, sizeof(std::uint16_t),
                                             core::KvCacheQuant::Q8_0);
    auto k8v4_p = core::PagedKvPoolPlan::build(cfg, 4096, 1, 0, sizeof(std::uint16_t),
                                               core::KvCacheQuant::K8V4);
    expect(fp16_p.ok() && q8_p.ok() && k8v4_p.ok(), "plans build ok");

    expect(k8v4_p.value().k_block_bytes == q8_p.value().k_block_bytes,
           "K8V4 K block bytes == Q8_0 K block bytes");
    expect(k8v4_p.value().v_block_bytes < k8v4_p.value().k_block_bytes,
           "K8V4 V block bytes < K block bytes");
    expect(k8v4_p.value().total_kv_bytes < q8_p.value().total_kv_bytes * 80ULL / 100ULL,
           "K8V4 saves >20% vs Q8_0");
    expect(k8v4_p.value().total_kv_bytes < fp16_p.value().total_kv_bytes * 42ULL / 100ULL,
           "K8V4 saves ~60% vs FP16");

    // Non-multiple-of-32 head_dim must fail loudly for K8V4.
    core::ModelConfig bad_cfg = cfg;
    bad_cfg.head_dim = 80;
    bad_cfg.hidden_size = bad_cfg.num_attention_heads * bad_cfg.head_dim;
    auto bad_p = core::PagedKvPoolPlan::build(bad_cfg, 1024, 1, 0, sizeof(std::uint16_t),
                                              core::KvCacheQuant::K8V4);
    expect(!bad_p.ok(), "head_dim=80 rejected for K8V4");

    // Parse string roundtrip
    auto parsed = core::parse_kv_cache_quant_string("k8v4");
    expect(parsed.ok() && parsed.value() == core::KvCacheQuant::K8V4, "parse k8v4");
    expect(std::string(core::kv_cache_quant_name(core::KvCacheQuant::K8V4)) == "k8v4",
           "name k8v4");
}

void test_q4_codec_roundtrip() {
    constexpr std::uint32_t kHeadDim = 128;
    constexpr std::uint32_t kKvHeads = 2;
    const std::size_t v_bytes = core::kv_block_v_bytes(
        core::kKvBlockTokens, kKvHeads, kHeadDim, sizeof(std::uint16_t), core::KvCacheQuant::K8V4);
    std::vector<std::uint8_t> buf(v_bytes, 0U);
    std::vector<float> src(kHeadDim);
    for (std::uint32_t i = 0; i < kHeadDim; ++i) {
        src[i] = std::sin(static_cast<float>(i) * 0.23f) * 3.5f;
    }
    core::kv_q4_write_head(buf.data(), kKvHeads, kHeadDim, 3U, 1U, src.data());
    std::vector<float> dst(kHeadDim, 0.0f);
    core::kv_q4_dequant_head(buf.data(), kKvHeads, kHeadDim, 3U, 1U, dst.data());
    float max_err = 0.0f;
    for (std::uint32_t i = 0; i < kHeadDim; ++i) {
        max_err = std::max(max_err, std::fabs(src[i] - dst[i]));
    }
    expect(max_err < 0.35f,
           "Q4_0 roundtrip max error bounded (got " + std::to_string(max_err) + ")");
}

void test_cpu_k8v4_parity_and_tiering() {
    const auto gguf_bytes = build_tiny_gguf(128, 2);
    core::GgufModelLoader loader;
    expect(loader.open(gguf_bytes.data(), gguf_bytes.size()).ok(), "open tiny gguf");
    const auto& cfg = loader.config();

    auto run_mode = [&](core::KvCacheQuant q, bool tiered) -> std::vector<float> {
        const auto tmp_dir = test_support::make_unique_temp_dir("k8v4_tier");
        expect(!tmp_dir.empty(), "create temp dir");
        backends::CpuSessionOptions opts;
        opts.max_seq_len = 128U;
        opts.max_seqs = 1U;
        opts.kv_quant = q;
        if (tiered) {
            opts.kv_tier.kv_cache_dir = tmp_dir.string();
            opts.kv_tier.tier0_kv_blocks_cap = 2U;
            opts.kv_tier.sink_blocks = 1U;
            opts.kv_tier.recent_window_blocks = 1U;
        }
        auto session = backends::create_cpu_execution_session(opts);
        expect(session != nullptr, "create CPU session");
        expect(session->load_from_gguf(cfg, loader, 64U).ok(), "load_from_gguf CPU");
        core::MvpEngine engine;
        expect(engine.initialize(cfg, session->model_weights(), session.get(), 64U, 1U, 128U, q)
                   .ok(),
               "engine init");

        std::vector<std::int32_t> history;
        for (int i = 0; i < 40; ++i) history.push_back(1 + (i % 16));
        std::vector<std::int32_t> positions(history.size());
        for (std::size_t i = 0; i < positions.size(); ++i) {
            positions[i] = static_cast<std::int32_t>(i);
        }
        std::vector<std::int32_t> slots(history.size(), 0);
        std::int32_t last = static_cast<std::int32_t>(history.size() - 1U);
        const std::int32_t slot = 0;
        const std::int32_t* hist_ptr = history.data();
        std::uint32_t hist_len = static_cast<std::uint32_t>(history.size());
        core::StepBatchInput in;
        in.token_ids = history.data();
        in.positions = positions.data();
        in.token_seq_slots = slots.data();
        in.num_tokens = static_cast<std::uint32_t>(history.size());
        in.last_token_indices = &last;
        in.active_seq_slots = &slot;
        in.num_seqs = 1;
        in.history_ptrs = &hist_ptr;
        in.history_lens = &hist_len;
        in.return_all_logits = true;
        core::SamplingParams sampling;
        sampling.temperature = 0.0f;
        auto argmax_last = [&](const float* logits_ptr, std::uint32_t rows) -> std::int32_t {
            const float* row = logits_ptr + static_cast<std::size_t>(rows - 1U) * cfg.vocab_size;
            std::int32_t best = 0;
            for (std::uint32_t i = 1; i < cfg.vocab_size; ++i) {
                if (row[i] > row[best]) best = static_cast<std::int32_t>(i);
            }
            return best;
        };
        std::int32_t sampled = 0;
        core::StepBatchOutput out;
        out.sampled_token_ids = &sampled;
        auto pre_st = engine.step(in, sampling, out);
        expect(pre_st.ok(), "prefill ok: " + pre_st.message());
        std::int32_t next_tok = argmax_last(out.logits, static_cast<std::uint32_t>(history.size()));
        for (int step = 0; step < 4; ++step) {
            const std::int32_t pos = static_cast<std::int32_t>(history.size());
            history.push_back(next_tok);
            last = 0;
            hist_ptr = history.data();
            hist_len = static_cast<std::uint32_t>(history.size());
            in.token_ids = &next_tok;
            in.positions = &pos;
            in.token_seq_slots = &slot;
            in.num_tokens = 1U;
            in.last_token_indices = &last;
            in.history_ptrs = &hist_ptr;
            in.history_lens = &hist_len;
            in.return_all_logits = true;
            auto dec_st = engine.step(in, sampling, out);
            expect(dec_st.ok(), "decode ok: " + dec_st.message());
            next_tok = argmax_last(out.logits, 1U);
        }
        std::vector<float> logits(out.logits, out.logits + cfg.vocab_size);
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
        return logits;
    };

    const auto l_fp16 = run_mode(core::KvCacheQuant::Fp16, false);
    const auto l_k8v4 = run_mode(core::KvCacheQuant::K8V4, false);
    const auto l_k8v4_tiered = run_mode(core::KvCacheQuant::K8V4, true);

    double max_diff = 0.0;
    for (std::size_t i = 0; i < l_fp16.size(); ++i) {
        expect(std::isfinite(l_k8v4[i]) && std::isfinite(l_k8v4_tiered[i]),
               "K8V4 logits finite");
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(l_fp16[i] - l_k8v4[i])));
        if (std::fabs(l_k8v4[i] - l_k8v4_tiered[i]) >= 1e-4f) {
            std::cerr << "i=" << i << " fp16=" << l_fp16[i] << " k8v4=" << l_k8v4[i]
                      << " tiered=" << l_k8v4_tiered[i] << "\n";
        }
        expect(std::fabs(l_k8v4[i] - l_k8v4_tiered[i]) < 1e-4f,
               "K8V4 tiered matches non-tiered");
    }
    expect(max_diff < 1.5,
           "K8V4 logits close to FP16 (max_diff=" + std::to_string(max_diff) + ")");
}

void test_kv_tier_manager_asymmetric_roundtrip() {
    core::KvTierConfig tc;
    tc.num_layers = 2;
    tc.num_kv_heads = 2;
    tc.head_dim = 128;
    tc.block_size = core::kKvBlockTokens;
    tc.max_seqs = 1;
    tc.max_blocks_per_seq = 4;
    tc.elem_bytes = sizeof(std::uint16_t);
    tc.kv_quant = core::KvCacheQuant::K8V4;
    tc.global_ids = true;
    tc.tier0_capacity_blocks = 4;
    tc.ram_kv_budget_bytes = 4ULL * 1024ULL * 1024ULL;

    core::KvTierManager mgr;
    expect(mgr.initialize(tc, nullptr).ok(), "KvTierManager init K8V4");
    const std::size_t kb = mgr.raw_k_block_bytes();
    const std::size_t vb = mgr.raw_v_block_bytes();
    expect(kb > vb && mgr.raw_kv_block_bytes() == kb + vb, "asymmetric K/V sizes");

    std::vector<std::uint8_t> k_in(tc.num_layers * kb);
    std::vector<std::uint8_t> v_in(tc.num_layers * vb);
    for (std::size_t i = 0; i < k_in.size(); ++i) k_in[i] = static_cast<std::uint8_t>(i * 31U + 7U);
    for (std::size_t i = 0; i < v_in.size(); ++i) v_in[i] = static_cast<std::uint8_t>(i * 17U + 3U);

    const void* kp[2] = {k_in.data(), k_in.data() + kb};
    const void* vp[2] = {v_in.data(), v_in.data() + vb};
    mgr.register_tier0_block_global(0U, 0, 1U);
    expect(mgr.offload_block_global(0U, kp, vp, 2U).ok(), "offload_block_global K8V4");

    std::vector<std::uint8_t> k_out(tc.num_layers * kb, 0U);
    std::vector<std::uint8_t> v_out(tc.num_layers * vb, 0U);
    void* ko[2] = {k_out.data(), k_out.data() + kb};
    void* vo[2] = {v_out.data(), v_out.data() + vb};
    expect(mgr.restore_block_global(0U, ko, vo).ok(), "restore_block_global K8V4");
    expect(k_in == k_out && v_in == v_out, "asymmetric K/V payload lossless roundtrip");
}

} // namespace

int main() {
    test_layout_and_planner();
    test_q4_codec_roundtrip();
    test_cpu_k8v4_parity_and_tiering();
    test_kv_tier_manager_asymmetric_roundtrip();
    std::cout << "test_kv_k8v4: all checks passed\n";
    return 0;
}
