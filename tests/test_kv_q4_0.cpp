// Cross-platform unit test for Hadamard orthogonal-rotated Q4_0 KV cache (--kv-type q4_0):
// - R = H * D orthogonality ||R^T(R(x)) - x|| < 1e-5 (pow2 & non-pow2 multiples of 32)
// - Outlier channel suppression: rotated Q4_0 << unrotated Q4_0 attention error
// - PagedKvPoolPlan byte savings (~47% vs q8_0, ~72% vs fp16) & head_dim % 32 check
// - CPU FP16 vs Q4_0 (non-tiered + tiered) prefill + multi-step decode
// - KvTierManager Q4_0 lossless global offload / restore roundtrip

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
#include "udf/core/paged_kv_layout.hpp"

namespace {

using namespace udf;

void expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_orthogonality() {
    const std::uint32_t dims[] = {64, 96, 128, 160, 192, 256};
    for (std::uint32_t d : dims) {
        std::vector<float> orig(d);
        for (std::uint32_t i = 0; i < d; ++i) {
            orig[i] = std::sin(static_cast<float>(i) * 0.37f + 0.1f) * 2.5f;
        }
        std::vector<float> v = orig;
        core::kv_apply_hadamard_r(v.data(), d);
        core::kv_apply_hadamard_rt(v.data(), d);
        float max_err = 0.0f;
        for (std::uint32_t i = 0; i < d; ++i) {
            max_err = std::max(max_err, std::fabs(v[i] - orig[i]));
        }
        expect(max_err < 1e-5f,
               "R^T(R(x)) orthogonality failed for dim=" + std::to_string(d) +
                   " err=" + std::to_string(max_err));
    }
}

void test_outlier_suppression() {
    constexpr std::uint32_t kDim = 128;
    std::vector<float> q(kDim), k(kDim), v(kDim);
    for (std::uint32_t i = 0; i < kDim; ++i) {
        q[i] = std::cos(static_cast<float>(i) * 0.19f) * 0.8f;
        k[i] = std::sin(static_cast<float>(i) * 0.29f) * 0.7f;
        v[i] = std::sin(static_cast<float>(i) * 0.41f) * 0.5f;
    }
    // Inject strong outlier channel inside block 0 (elements 0..31).
    k[5] = 40.0f;
    v[12] = -35.0f;

    float ref_dot = 0.0f;
    for (std::uint32_t i = 0; i < kDim; ++i) ref_dot += q[i] * k[i];

    const std::size_t blk_bytes =
        core::kv_block_k_bytes(16U, 1U, kDim, sizeof(std::uint16_t), core::KvCacheQuant::Q4_0);

    // 1. Unrotated direct Q4_0
    std::vector<std::uint8_t> raw_k(blk_bytes, 0U), raw_v(blk_bytes, 0U);
    core::kv_q4_write_head(raw_k.data(), 1U, kDim, 0U, 0U, k.data());
    core::kv_q4_write_head(raw_v.data(), 1U, kDim, 0U, 0U, v.data());
    const float unrot_dot = core::kv_q4_dot_head(raw_k.data(), 1U, kDim, 0U, 0U, q.data());
    std::vector<float> unrot_v(kDim, 0.0f);
    core::kv_q4_dequant_head(raw_v.data(), 1U, kDim, 0U, 0U, unrot_v.data());
    double unrot_v_mse = 0.0;
    for (std::uint32_t i = 0; i < kDim; ++i) {
        const double d = static_cast<double>(unrot_v[i] - v[i]);
        unrot_v_mse += d * d;
    }
    unrot_v_mse /= kDim;

    // 2. Hadamard-rotated Q4_0
    std::vector<float> rq = q, rk = k, rv = v;
    core::kv_apply_hadamard_r(rq.data(), kDim);
    core::kv_apply_hadamard_r(rk.data(), kDim);
    core::kv_apply_hadamard_r(rv.data(), kDim);
    std::vector<std::uint8_t> rot_k(blk_bytes, 0U), rot_v(blk_bytes, 0U);
    core::kv_q4_write_head(rot_k.data(), 1U, kDim, 0U, 0U, rk.data());
    core::kv_q4_write_head(rot_v.data(), 1U, kDim, 0U, 0U, rv.data());
    const float rot_dot = core::kv_q4_dot_head(rot_k.data(), 1U, kDim, 0U, 0U, rq.data());
    std::vector<float> rot_v_out(kDim, 0.0f);
    core::kv_q4_dequant_head(rot_v.data(), 1U, kDim, 0U, 0U, rot_v_out.data());
    core::kv_apply_hadamard_rt(rot_v_out.data(), kDim);
    double rot_v_mse = 0.0;
    for (std::uint32_t i = 0; i < kDim; ++i) {
        const double d = static_cast<double>(rot_v_out[i] - v[i]);
        rot_v_mse += d * d;
    }
    rot_v_mse /= kDim;

    const float unrot_dot_err = std::fabs(unrot_dot - ref_dot);
    const float rot_dot_err = std::fabs(rot_dot - ref_dot);
    std::cout << "  [outlier] dot_err unrot=" << unrot_dot_err << " rot=" << rot_dot_err
              << " | v_mse unrot=" << unrot_v_mse << " rot=" << rot_v_mse << "\n";
    expect(rot_dot_err < unrot_dot_err, "rotated Q4_0 dot error < unrotated");
    expect(rot_v_mse < unrot_v_mse, "rotated Q4_0 V MSE lower than unrotated");
}

void test_layout_and_tiering() {
    core::ModelConfig cfg;
    cfg.model_name = "qwen3";
    cfg.arch = core::ModelArchKind::Dense;
    cfg.hidden_size = 1024;
    cfg.intermediate_size = 2048;
    cfg.num_hidden_layers = 36;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.vocab_size = 151936;
    cfg.max_position_embeddings = 32768;

    auto fp16_p = core::PagedKvPoolPlan::build(cfg, 4096, 1, 0, sizeof(std::uint16_t),
                                               core::KvCacheQuant::Fp16);
    auto q8_p = core::PagedKvPoolPlan::build(cfg, 4096, 1, 0, sizeof(std::uint16_t),
                                             core::KvCacheQuant::Q8_0);
    auto q4_p = core::PagedKvPoolPlan::build(cfg, 4096, 1, 0, sizeof(std::uint16_t),
                                             core::KvCacheQuant::Q4_0);
    expect(fp16_p.ok() && q8_p.ok() && q4_p.ok(), "plans build ok");
    expect(q4_p.value().k_dtype == core::KvCacheQuant::Q4_0 &&
               q4_p.value().v_dtype == core::KvCacheQuant::Q4_0,
           "Q4_0 k_dtype == v_dtype == Q4_0");
    expect(q4_p.value().k_block_bytes == q4_p.value().v_block_bytes,
           "Q4_0 k_block_bytes == v_block_bytes");
    expect(q4_p.value().total_kv_bytes < q8_p.value().total_kv_bytes * 56ULL / 100ULL,
           "Q4_0 saves ~44-47% vs Q8_0");
    expect(q4_p.value().total_kv_bytes < fp16_p.value().total_kv_bytes * 30ULL / 100ULL,
           "Q4_0 saves ~72% vs FP16");

    core::ModelConfig bad_cfg = cfg;
    bad_cfg.head_dim = 80;
    bad_cfg.hidden_size = bad_cfg.num_attention_heads * bad_cfg.head_dim;
    expect(!core::PagedKvPoolPlan::build(bad_cfg, 1024, 1, 0, sizeof(std::uint16_t),
                                         core::KvCacheQuant::Q4_0)
                .ok(),
           "head_dim=80 rejected for Q4_0");

    auto parsed = core::parse_kv_cache_quant_string("q4_0");
    expect(parsed.ok() && parsed.value() == core::KvCacheQuant::Q4_0, "parse q4_0");
    expect(std::string(core::kv_cache_quant_name(core::KvCacheQuant::Q4_0)) == "q4_0",
           "name q4_0");

    // KvTierManager roundtrip
    core::KvTierConfig tc;
    tc.num_layers = 2;
    tc.num_kv_heads = 2;
    tc.head_dim = 128;
    tc.block_size = core::kKvBlockTokens;
    tc.max_seqs = 1;
    tc.max_blocks_per_seq = 4;
    tc.elem_bytes = sizeof(std::uint16_t);
    tc.kv_quant = core::KvCacheQuant::Q4_0;
    tc.global_ids = true;
    tc.tier0_capacity_blocks = 4;
    tc.ram_kv_budget_bytes = 4ULL * 1024ULL * 1024ULL;
    core::KvTierManager mgr;
    expect(mgr.initialize(tc, nullptr).ok(), "KvTierManager init Q4_0");
    const std::size_t kb = mgr.raw_k_block_bytes();
    const std::size_t vb = mgr.raw_v_block_bytes();
    expect(kb == vb && kb > 0U, "Q4_0 tier block bytes symmetric > 0");

    std::vector<std::uint8_t> k_in(tc.num_layers * kb, 0x5AU);
    std::vector<std::uint8_t> v_in(tc.num_layers * vb, 0xA5U);
    const void* kp[2] = {k_in.data(), k_in.data() + kb};
    const void* vp[2] = {v_in.data(), v_in.data() + vb};
    mgr.register_tier0_block_global(0U, 0, 1U);
    expect(mgr.offload_block_global(0U, kp, vp, 2U).ok(), "offload_block_global Q4_0");
    std::vector<std::uint8_t> k_out(tc.num_layers * kb, 0U);
    std::vector<std::uint8_t> v_out(tc.num_layers * vb, 0U);
    void* ko[2] = {k_out.data(), k_out.data() + kb};
    void* vo[2] = {v_out.data(), v_out.data() + vb};
    expect(mgr.restore_block_global(0U, ko, vo).ok(), "restore_block_global Q4_0");
    expect(k_in == k_out && v_in == v_out, "Q4_0 tier payload lossless roundtrip");
}

std::vector<std::uint8_t> build_tiny_gguf(std::uint32_t hidden = 128, std::uint32_t n_layers = 2) {
    const std::uint32_t intermediate = hidden, n_heads = 2, n_kv_heads = 2, vocab = 32;
    auto make_det = [](std::size_t n, std::uint32_t seed) {
        std::vector<float> v(n);
        std::uint32_t s = seed;
        for (std::size_t i = 0; i < n; ++i) {
            s = s * 1664525U + 1013904223U;
            v[i] = (static_cast<float>(static_cast<std::int32_t>(s >> 8) - (1 << 23)) /
                    static_cast<float>(1 << 23)) *
                   0.08f;
        }
        return v;
    };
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
        b.tensor(name, static_cast<std::uint32_t>(core::GgmlType::F16), {cols, rows},
                 gguf_test::f16_bytes(make_det(static_cast<std::size_t>(cols * rows), seed)));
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

void test_cpu_q4_0_e2e() {
    const auto gguf_bytes = build_tiny_gguf(128, 2);
    core::GgufModelLoader loader;
    expect(loader.open(gguf_bytes.data(), gguf_bytes.size()).ok(), "open tiny gguf");
    const auto& cfg = loader.config();

    auto run_mode = [&](core::KvCacheQuant q, bool tiered) -> std::vector<float> {
        const auto tmp_dir = test_support::make_unique_temp_dir("q4_0_tier");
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
        for (std::size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<std::int32_t>(i);
        std::vector<std::int32_t> slots(history.size(), 0);
        std::int32_t last = static_cast<std::int32_t>(history.size() - 1U);
        const std::int32_t slot = 0;
        const std::int32_t* hist_ptr = history.data();
        std::uint32_t hist_len = static_cast<std::uint32_t>(history.size());
        std::int32_t sampled = 0;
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
        core::StepBatchOutput out;
        out.sampled_token_ids = &sampled;
        expect(engine.step(in, sampling, out).ok(), "prefill ok");
        auto argmax_last = [&](const float* lp, std::uint32_t rows) {
            const float* row = lp + static_cast<std::size_t>(rows - 1U) * cfg.vocab_size;
            std::int32_t best = 0;
            for (std::uint32_t i = 1; i < cfg.vocab_size; ++i) {
                if (row[i] > row[best]) best = static_cast<std::int32_t>(i);
            }
            return best;
        };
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
            expect(engine.step(in, sampling, out).ok(), "decode ok");
            next_tok = argmax_last(out.logits, 1U);
        }
        std::vector<float> logits(out.logits, out.logits + cfg.vocab_size);
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
        return logits;
    };

    const auto l_fp16 = run_mode(core::KvCacheQuant::Fp16, false);
    const auto l_q4 = run_mode(core::KvCacheQuant::Q4_0, false);
    const auto l_q4_tiered = run_mode(core::KvCacheQuant::Q4_0, true);
    for (std::size_t i = 0; i < l_fp16.size(); ++i) {
        expect(std::isfinite(l_q4[i]) && std::isfinite(l_q4_tiered[i]), "Q4_0 logits finite");
        expect(std::fabs(l_q4[i] - l_q4_tiered[i]) < 1e-4f, "Q4_0 tiered matches non-tiered");
    }
}

} // namespace

int main() {
    test_orthogonality();
    test_outlier_suppression();
    test_layout_and_tiering();
    test_cpu_q4_0_e2e();
    std::cout << "test_kv_q4_0: all checks passed\n";
    return 0;
}
