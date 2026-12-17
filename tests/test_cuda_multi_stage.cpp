#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "cuda_device_pool.hpp"
#include "gguf_test_support.hpp"
#include "test_temp_dir.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/gguf_quant.hpp"
#include "udf/core/scheduler.hpp"
#include "udf/pal/mapped_file.hpp"

namespace {

using udf::backends::CudaSessionOptions;
using udf::backends::IExecutionSession;
using udf::core::ContinuousScheduler;
using udf::core::GgmlType;
using udf::core::GgufModelLoader;
using udf::core::IByteRegion;
using udf::core::MvpEngine;
using udf::core::SamplingParams;
using udf::core::ScheduledRequestSpec;
using udf::core::SchedulerConfig;
using udf::core::StepBatchInput;
using udf::core::StepBatchOutput;
using udf::core::StepEvent;
using udf::core::StepEventKind;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::abort();
    }
}

float det_f(std::uint64_t& seed, float scale) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::int32_t centered = static_cast<std::int32_t>((seed >> 33) % 2001ULL) - 1000;
    return static_cast<float>(centered) * (scale / 1000.0f);
}

std::vector<std::string> vocab_tokens() {
    std::vector<std::string> toks = {
        "<s>", "</s>", "<|im_start|>", "<|im_end|>",
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l",
        "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x",
        "y", "z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "he", "ll", "o", "wo", "rl", "d", "th", "is", "te", "st",
        "mo", "el", "gp", "cu", "da", "kv", "ca", "ch", ".", ",", "!", "?"
    };
    while (toks.size() < 64U) {
        toks.push_back("tk" + std::to_string(toks.size()));
    }
    return toks;
}

void add_tokenizer(gguf_test::Builder& b, const std::vector<std::string>& toks) {
    std::vector<std::int32_t> ttypes(toks.size(), 1);
    ttypes[0] = ttypes[1] = ttypes[2] = ttypes[3] = 3;
    b.kv_string("tokenizer.ggml.model", "gpt2");
    b.kv_array_string("tokenizer.ggml.tokens", toks);
    b.kv_array_i32("tokenizer.ggml.token_type", ttypes);
    b.kv_array_string("tokenizer.ggml.merges", {"h e", "w o"});
    b.kv_u32("tokenizer.ggml.bos_token_id", 0);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);
}

void fill_weights(std::uint64_t& seed, std::vector<float>& out, std::size_t n, float scale,
                  float bias = 0.0f) {
    out.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = bias + det_f(seed, scale);
    }
}

std::vector<std::uint8_t> build_dense_gguf(bool tied_embeddings) {
    const std::uint32_t layers = 4;
    const std::uint32_t hidden = 256;
    const std::uint32_t heads = 8;
    const std::uint32_t kv_heads = 4;
    const std::uint32_t head_dim = hidden / heads;
    const std::uint32_t q_dim = heads * head_dim;
    const std::uint32_t kv_dim = kv_heads * head_dim;
    const std::uint32_t inter = 512;
    const auto toks = vocab_tokens();
    const std::uint32_t vocab = static_cast<std::uint32_t>(toks.size());

    gguf_test::Builder b(3);
    b.kv_string("general.architecture", "qwen2");
    b.kv_u32("qwen2.block_count", layers);
    b.kv_u32("qwen2.embedding_length", hidden);
    b.kv_u32("qwen2.attention.head_count", heads);
    b.kv_u32("qwen2.attention.head_count_kv", kv_heads);
    b.kv_u32("qwen2.feed_forward_length", inter);
    b.kv_u32("qwen2.context_length", 256);
    b.kv_f32("qwen2.rope.freq_base", 10000.0f);
    b.kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    add_tokenizer(b, toks);

    std::uint64_t seed = tied_embeddings ? 0xD1E571ED0001ULL : 0xD1E500000002ULL;
    auto add_q = [&](const std::string& name, GgmlType t, std::size_t in, std::size_t out,
                     float scale) {
        std::vector<float> vals;
        fill_weights(seed, vals, out * in, scale);
        b.tensor(name, static_cast<std::uint32_t>(t), {in, out},
                 gguf_test::pack_rows(t, vals, out, in));
    };

    std::vector<float> embed, fnorm;
    fill_weights(seed, embed, static_cast<std::size_t>(vocab) * hidden, 0.14f);
    fill_weights(seed, fnorm, hidden, 0.03f, 1.0f);
    b.tensor("token_embd.weight", static_cast<std::uint32_t>(GgmlType::F16), {hidden, vocab},
             gguf_test::f16_bytes(embed));

    for (std::uint32_t l = 0; l < layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        std::vector<float> anorm, pnorm;
        fill_weights(seed, anorm, hidden, 0.03f, 1.0f);
        fill_weights(seed, pnorm, hidden, 0.03f, 1.0f);
        b.tensor(p + "attn_norm.weight", static_cast<std::uint32_t>(GgmlType::F16), {hidden},
                 gguf_test::f16_bytes(anorm));
        add_q(p + "attn_q.weight", GgmlType::Q8_0, hidden, q_dim, 0.15f);
        add_q(p + "attn_k.weight", GgmlType::Q8_0, hidden, kv_dim, 0.15f);
        add_q(p + "attn_v.weight", GgmlType::Q8_0, hidden, kv_dim, 0.15f);
        add_q(p + "attn_o.weight", GgmlType::Q8_0, q_dim, hidden, 0.15f);
        b.tensor(p + "ffn_norm.weight", static_cast<std::uint32_t>(GgmlType::F16), {hidden},
                 gguf_test::f16_bytes(pnorm));
        add_q(p + "ffn_gate.weight", GgmlType::Q4_K, hidden, inter, 0.14f);
        add_q(p + "ffn_up.weight", GgmlType::Q8_0, hidden, inter, 0.14f);
        add_q(p + "ffn_down.weight", GgmlType::Q4_K, inter, hidden, 0.14f);
    }

    b.tensor("output_norm.weight", static_cast<std::uint32_t>(GgmlType::F16), {hidden},
             gguf_test::f16_bytes(fnorm));
    if (!tied_embeddings) {
        add_q("output.weight", GgmlType::Q8_0, hidden, vocab, 0.22f);
    }
    return b.build();
}

std::vector<std::uint8_t> build_moe_gguf() {
    const std::uint32_t layers = 4;
    const std::uint32_t hidden = 256;
    const std::uint32_t heads = 8;
    const std::uint32_t kv_heads = 4;
    const std::uint32_t head_dim = hidden / heads;
    const std::uint32_t q_dim = heads * head_dim;
    const std::uint32_t kv_dim = kv_heads * head_dim;
    const std::uint32_t experts = 4;
    const std::uint32_t top_k = 2;
    const std::uint32_t moe_inter = 128;
    const auto toks = vocab_tokens();
    const std::uint32_t vocab = static_cast<std::uint32_t>(toks.size());

    gguf_test::Builder b(3);
    b.kv_string("general.architecture", "qwen3moe");
    b.kv_u32("qwen3moe.block_count", layers);
    b.kv_u32("qwen3moe.embedding_length", hidden);
    b.kv_u32("qwen3moe.attention.head_count", heads);
    b.kv_u32("qwen3moe.attention.head_count_kv", kv_heads);
    b.kv_u32("qwen3moe.feed_forward_length", 512);
    b.kv_u32("qwen3moe.expert_count", experts);
    b.kv_u32("qwen3moe.expert_used_count", top_k);
    b.kv_u32("qwen3moe.expert_feed_forward_length", moe_inter);
    b.kv_u32("qwen3moe.context_length", 256);
    b.kv_f32("qwen3moe.rope.freq_base", 10000.0f);
    b.kv_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    add_tokenizer(b, toks);

    std::uint64_t seed = 0x30E030E09999ULL;
    auto add_q = [&](const std::string& name, GgmlType t, std::size_t in, std::size_t out,
                     float scale) {
        std::vector<float> vals;
        fill_weights(seed, vals, out * in, scale);
        b.tensor(name, static_cast<std::uint32_t>(t), {in, out},
                 gguf_test::pack_rows(t, vals, out, in));
    };
    auto add_exps = [&](const std::string& name, GgmlType t, std::size_t in, std::size_t out,
                        float scale) {
        std::vector<std::uint8_t> all_bytes;
        for (std::uint32_t e = 0; e < experts; ++e) {
            std::vector<float> vals;
            fill_weights(seed, vals, out * in, scale);
            auto packed = gguf_test::pack_rows(t, vals, out, in);
            all_bytes.insert(all_bytes.end(), packed.begin(), packed.end());
        }
        b.tensor(name, static_cast<std::uint32_t>(t), {in, out, experts}, all_bytes);
    };

    std::vector<float> embed, fnorm;
    fill_weights(seed, embed, static_cast<std::size_t>(vocab) * hidden, 0.14f);
    fill_weights(seed, fnorm, hidden, 0.03f, 1.0f);
    b.tensor("token_embd.weight", static_cast<std::uint32_t>(GgmlType::F16), {hidden, vocab},
             gguf_test::f16_bytes(embed));

    for (std::uint32_t l = 0; l < layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        std::vector<float> anorm, pnorm, router;
        fill_weights(seed, anorm, hidden, 0.03f, 1.0f);
        fill_weights(seed, pnorm, hidden, 0.03f, 1.0f);
        fill_weights(seed, router, static_cast<std::size_t>(experts) * hidden, 0.25f);
        b.tensor(p + "attn_norm.weight", static_cast<std::uint32_t>(GgmlType::F16), {hidden},
                 gguf_test::f16_bytes(anorm));
        add_q(p + "attn_q.weight", GgmlType::Q8_0, hidden, q_dim, 0.14f);
        add_q(p + "attn_k.weight", GgmlType::Q8_0, hidden, kv_dim, 0.14f);
        add_q(p + "attn_v.weight", GgmlType::Q8_0, hidden, kv_dim, 0.14f);
        add_q(p + "attn_o.weight", GgmlType::Q8_0, q_dim, hidden, 0.14f);
        b.tensor(p + "ffn_norm.weight", static_cast<std::uint32_t>(GgmlType::F16), {hidden},
                 gguf_test::f16_bytes(pnorm));
        std::vector<std::uint8_t> router_bytes(router.size() * sizeof(float));
        std::memcpy(router_bytes.data(), router.data(), router_bytes.size());
        b.tensor(p + "ffn_gate_inp.weight", static_cast<std::uint32_t>(GgmlType::F32),
                 {hidden, experts}, router_bytes);
        add_exps(p + "ffn_gate_exps.weight", GgmlType::Q4_0, hidden, moe_inter, 0.16f);
        add_exps(p + "ffn_up_exps.weight", GgmlType::Q8_0, hidden, moe_inter, 0.16f);
        add_exps(p + "ffn_down_exps.weight", GgmlType::Q4_0, moe_inter, hidden, 0.16f);
    }

    b.tensor("output_norm.weight", static_cast<std::uint32_t>(GgmlType::F16), {hidden},
             gguf_test::f16_bytes(fnorm));
    add_q("output.weight", GgmlType::Q8_0, hidden, vocab, 0.20f);
    return b.build();
}

struct MappedGguf {
    std::unique_ptr<IByteRegion> region;
    GgufModelLoader loader;
};

MappedGguf write_and_map(const std::filesystem::path& path,
                         const std::vector<std::uint8_t>& bytes) {
    std::ofstream ofs(path, std::ios::binary);
    check(ofs.is_open(), "open fixture gguf for write");
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    ofs.close();

    MappedGguf m;
    auto reg = udf::pal::open_mapped_file_ro(path.string());
    check(reg.ok(), "mmap fixture gguf");
    m.region = std::unique_ptr<IByteRegion>(std::move(reg.value()));
    auto st = m.loader.open(m.region->data(), m.region->size());
    if (!st.ok()) {
        std::cerr << "gguf open failed: " << st.message() << "\n";
    }
    check(st.ok(), "open fixture gguf");
    return m;
}

struct TraceResult {
    std::vector<std::int32_t> tokens;
    std::vector<std::vector<float>> step_logits;
    udf::backends::MultiGpuTelemetry telemetry;
    std::uint64_t graph_replays = 0;
    double elapsed_ms = 0.0;
};

TraceResult run_prefill_and_decode(const CudaSessionOptions& opts,
                                   const GgufModelLoader& loader,
                                   const std::vector<std::int32_t>& prompt,
                                   std::uint32_t decode_steps) {
    auto sess = udf::backends::create_cuda_execution_session(opts);
    check(sess != nullptr, "create cuda session");
    auto load_st = sess->load_from_gguf(loader.config(), loader, opts.max_seq_len);
    if (!load_st.ok()) {
        std::cerr << "load_from_gguf failed: " << load_st.message() << "\n";
    }
    check(load_st.ok(), "load_from_gguf succeeded");

    MvpEngine engine;
    const auto& cfg = loader.config();
    auto init_st = engine.initialize(cfg, sess->model_weights(), sess.get(),
                                     std::max<std::uint32_t>(32U, opts.max_seq_len),
                                     opts.max_seqs, opts.max_seq_len, opts.kv_quant);
    check(init_st.ok(), "engine initialize");

    SamplingParams greedy;
    greedy.temperature = 0.0f;

    TraceResult res;
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::int32_t> pos(prompt.size());
    std::vector<std::int32_t> slots(prompt.size(), 0);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        pos[i] = static_cast<std::int32_t>(i);
    }
    const std::int32_t last_idx = static_cast<std::int32_t>(prompt.size() - 1U);
    const std::int32_t seq_slot = 0;
    std::int32_t next_tok = 0;
    StepBatchInput pin{prompt.data(), pos.data(), slots.data(),
                       static_cast<std::uint32_t>(prompt.size()),
                       &last_idx, &seq_slot, 1U, nullptr, nullptr};
    StepBatchOutput pout{&next_tok, 1U};
    auto pst = engine.step(pin, greedy, pout);
    if (!pst.ok()) {
        std::cerr << "prefill step failed: " << pst.message() << "\n";
    }
    check(pst.ok(), "prefill step ok");
    res.tokens.push_back(next_tok);

    std::vector<float> logits(cfg.vocab_size, 0.0f);
    check(sess->copy_last_step_logits(logits.data(), logits.size()).ok(),
          "copy prefill logits");
    res.step_logits.push_back(logits);

    std::int32_t cur_pos = static_cast<std::int32_t>(prompt.size());
    for (std::uint32_t d = 0; d < decode_steps; ++d) {
        const std::int32_t tok_in = next_tok;
        const std::int32_t logit_idx = 0;
        StepBatchInput din{&tok_in, &cur_pos, &seq_slot, 1U,
                           &logit_idx, &seq_slot, 1U, nullptr, nullptr};
        StepBatchOutput dout{&next_tok, 1U};
        auto dst = engine.step(din, greedy, dout);
        if (!dst.ok()) {
            std::cerr << "decode step failed: " << dst.message() << "\n";
        }
        check(dst.ok(), "decode step ok");
        res.tokens.push_back(next_tok);
        check(sess->copy_last_step_logits(logits.data(), logits.size()).ok(),
              "copy decode logits");
        res.step_logits.push_back(logits);
        ++cur_pos;
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.telemetry = sess->multi_gpu_telemetry();
    res.graph_replays = sess->graph_replay_count();
    return res;
}

float max_logits_diff(const TraceResult& ref, const TraceResult& act, bool check_tokens = true) {
    check(ref.tokens.size() == act.tokens.size(), "token count matches baseline");
    check(ref.step_logits.size() == act.step_logits.size(), "step logits count matches");
    float max_diff = 0.0f;
    for (std::size_t s = 0; s < ref.step_logits.size(); ++s) {
        if (check_tokens) {
            if (ref.tokens[s] != act.tokens[s]) {
                std::cerr << "Step " << s << " token mismatch: ref=" << ref.tokens[s]
                          << " act=" << act.tokens[s] << "\n";
            }
            check(ref.tokens[s] == act.tokens[s], "greedy token id matches baseline");
        }
        check(ref.step_logits[s].size() == act.step_logits[s].size(), "vocab len matches");
        float step_max = 0.0f;
        for (std::size_t v = 0; v < ref.step_logits[s].size(); ++v) {
            const float d = std::fabs(ref.step_logits[s][v] - act.step_logits[s][v]);
            if (d > step_max) step_max = d;
            if (d > max_diff) max_diff = d;
        }
        if (step_max >= 1e-3f) {
            std::cerr << "  step " << s << " max_abs_diff=" << step_max << "\n";
        }
    }
    return max_diff;
}

std::unordered_map<std::uint64_t, std::vector<std::int32_t>> run_continuous_batch_suite(
    const CudaSessionOptions& opts,
    const GgufModelLoader& loader,
    const std::vector<ScheduledRequestSpec>& reqs) {
    auto sess = udf::backends::create_cuda_execution_session(opts);
    check(sess != nullptr, "create cuda session for CB");
    check(sess->load_from_gguf(loader.config(), loader, opts.max_seq_len).ok(),
          "CB load_from_gguf");

    SchedulerConfig scfg;
    scfg.max_active_seqs = 3;
    scfg.engine_max_seqs = opts.max_seqs;
    scfg.max_waiting_requests = 16;
    scfg.max_seq_len = opts.max_seq_len;
    scfg.prefill_chunk_size = 32;
    scfg.interleave_prefill_tokens = 16;
    scfg.decode_steps_per_prefill_chunk = 2;
    scfg.align_decode_buckets = true;
    scfg.enable_radix_cache = true;
    scfg.enable_delay_hit = false;

    MvpEngine eng;
    check(eng.initialize(loader.config(), sess->model_weights(), sess.get(),
                         opts.max_seq_len, scfg.engine_max_seqs, opts.max_seq_len,
                         opts.kv_quant)
              .ok(),
          "CB engine init");

    ContinuousScheduler sched;
    check(sched.initialize(scfg, &eng).ok(), "CB scheduler init");
    for (const auto& r : reqs) {
        check(sched.enqueue_request(r).ok(), "CB enqueue request");
    }

    std::unordered_map<std::uint64_t, std::vector<std::int32_t>> outputs;
    std::unordered_map<std::uint64_t, std::uint32_t> cached_toks;
    std::vector<StepEvent> evs(64);
    for (int iter = 0; iter < 512 && sched.has_pending_work(); ++iter) {
        std::uint32_t cnt = 0;
        auto st = sched.step_once(evs.data(), static_cast<std::uint32_t>(evs.size()), cnt);
        if (!st.ok()) {
            std::cerr << "CB step_once failed: " << st.message() << "\n";
        }
        check(st.ok(), "CB step_once ok");
        for (std::uint32_t i = 0; i < cnt; ++i) {
            const auto& e = evs[i];
            if (e.kind == StepEventKind::Token) {
                outputs[e.request_id].push_back(e.token_id);
                cached_toks[e.request_id] = e.prefix_cached_tokens;
            } else if (e.kind == StepEventKind::Finished) {
                cached_toks[e.request_id] = e.prefix_cached_tokens;
            }
        }
    }
    check(!sched.has_pending_work(), "CB drained all requests");

    // Enqueue a follow-up request sharing the 16-token prefix to verify Radix hit across stages.
    ScheduledRequestSpec hit_req = reqs.front();
    hit_req.request_id = 999;
    hit_req.max_new_tokens = 3;
    check(sched.enqueue_request(hit_req).ok(), "CB enqueue radix followup");
    for (int iter = 0; iter < 256 && sched.has_pending_work(); ++iter) {
        std::uint32_t cnt = 0;
        check(sched.step_once(evs.data(), static_cast<std::uint32_t>(evs.size()), cnt).ok(),
              "CB followup step ok");
        for (std::uint32_t i = 0; i < cnt; ++i) {
            const auto& e = evs[i];
            if (e.kind == StepEventKind::Token) {
                outputs[e.request_id].push_back(e.token_id);
                cached_toks[e.request_id] = e.prefix_cached_tokens;
            } else if (e.kind == StepEventKind::Finished) {
                cached_toks[e.request_id] = e.prefix_cached_tokens;
            }
        }
    }
    check(cached_toks[999] >= 16U, "CB radix followup reused shared prefix block");
    return outputs;
}

std::vector<std::size_t> measure_free_vram(const std::vector<int>& devs) {
    std::vector<std::size_t> free_bytes(devs.size(), 0);
    for (std::size_t i = 0; i < devs.size(); ++i) {
        udf::backends::cuda::ScopedCudaDevice guard(devs[i]);
        check(guard.ok(), "ScopedCudaDevice in measure_free_vram");
        std::size_t f = 0, t = 0;
        check(cudaMemGetInfo(&f, &t) == cudaSuccess, "cudaMemGetInfo");
        free_bytes[i] = f;
    }
    return free_bytes;
}

void assert_no_vram_leak(const std::vector<int>& devs, const std::vector<std::size_t>& before) {
    const auto after = measure_free_vram(devs);
    for (std::size_t i = 0; i < devs.size(); ++i) {
        const std::size_t diff =
            (before[i] > after[i]) ? (before[i] - after[i]) : (after[i] - before[i]);
        if (diff > (32ULL << 20)) {
            std::cerr << "VRAM diff on gpu" << devs[i] << ": before=" << before[i]
                      << " after=" << after[i] << " diff=" << diff << "\n";
        }
        check(diff <= (32ULL << 20), "zero significant VRAM leak after session teardown");
    }
}

void run_suite_for_mode(const std::string& mode_label,
                        const CudaSessionOptions& multi_template,
                        const CudaSessionOptions& base_template,
                        const GgufModelLoader& dense_untied,
                        const GgufModelLoader& dense_tied,
                        const GgufModelLoader& moe_loader,
                        bool expect_graphs) {
    const std::vector<std::int32_t> prompt = {2, 4, 7, 11, 15, 21, 28, 35};
    constexpr std::uint32_t kDecodeSteps = 6;

    // 1a. Pure GPU Dense (Untied)
    {
        CudaSessionOptions bopt = base_template;
        bopt.enable_cuda_graphs = expect_graphs;
        CudaSessionOptions mopt = multi_template;
        mopt.enable_cuda_graphs = expect_graphs;

        const auto base = run_prefill_and_decode(bopt, dense_untied, prompt, kDecodeSteps);
        const auto base2 = run_prefill_and_decode(bopt, dense_untied, prompt, kDecodeSteps);
        const float self_err = max_logits_diff(base, base2);
        std::cout << "  [" << mode_label << "] 1-GPU self-check: max_abs_diff=" << self_err << "\n";
        const auto multi = run_prefill_and_decode(mopt, dense_untied, prompt, kDecodeSteps);
        check(multi.telemetry.active && multi.telemetry.stages.size() == 2U,
              "untied 2 active stages");
        check(!multi.telemetry.lm_head_returns_to_stage0, "untied does not return lm_head");
        check(multi.telemetry.stages[0].layer_end > multi.telemetry.stages[0].layer_start,
              "stage 0 has layers");
        check(multi.telemetry.stages[1].layer_end > multi.telemetry.stages[1].layer_start,
              "stage 1 has layers");
        if (expect_graphs && !multi_template.allow_virtual_multi_stage) {
            check(multi.graph_replays > 0ULL, "physical multi-GPU decode captured/replayed CUDA Graph");
        }
        const float err = max_logits_diff(base, multi, false);
        check(err < 1e-3f, "untied pure dense logits diff < 1e-3");
        std::cout << "  [" << mode_label << "] Pure Dense Untied: max_abs_diff=" << err
                  << " link=" << multi.telemetry.link_mode
                  << " base_ms=" << base.elapsed_ms << " multi_ms=" << multi.elapsed_ms
                  << " graphs=" << multi.graph_replays << "\n";
    }

    // 1b. Pure GPU Dense (Tied Embeddings + multi-token prefill compact slice return)
    {
        check(dense_tied.config().tie_word_embeddings, "dense_tied config has tie_word_embeddings");
        CudaSessionOptions bopt = base_template;
        bopt.enable_cuda_graphs = expect_graphs;
        CudaSessionOptions mopt = multi_template;
        mopt.enable_cuda_graphs = expect_graphs;

        const auto base = run_prefill_and_decode(bopt, dense_tied, prompt, kDecodeSteps);
        const auto multi = run_prefill_and_decode(mopt, dense_tied, prompt, kDecodeSteps);
        check(multi.telemetry.active && multi.telemetry.stages.size() == 2U,
              "tied 2 active stages");
        check(multi.telemetry.lm_head_returns_to_stage0, "tied returns compact slice to stage 0");
        const float err = max_logits_diff(base, multi, false);
        check(err < 1e-3f, "tied pure dense logits diff < 1e-3");
        std::cout << "  [" << mode_label << "] Pure Dense Tied:   max_abs_diff=" << err
                  << " lm_head_to_s0=" << (multi.telemetry.lm_head_returns_to_stage0 ? "yes" : "no")
                  << " base_ms=" << base.elapsed_ms << " multi_ms=" << multi.elapsed_ms << "\n";
    }

    // 2. Dense + CPU Hybrid Multi-Stage (2 GPU layers split across 2 stages + 2 CPU suffix layers)
    {
        CudaSessionOptions bopt = base_template;
        bopt.gpu_layers = 2;
        bopt.enable_cuda_graphs = false;
        CudaSessionOptions mopt = multi_template;
        mopt.gpu_layers = 2;
        mopt.enable_cuda_graphs = false;

        const auto base = run_prefill_and_decode(bopt, dense_untied, prompt, 4);
        const auto multi = run_prefill_and_decode(mopt, dense_untied, prompt, 4);
        check(multi.telemetry.active && multi.telemetry.stages.size() == 2U,
              "hybrid 2 active stages");
        check(multi.telemetry.stages[0].layer_start == 0U &&
                  multi.telemetry.stages[0].layer_end == 1U,
              "hybrid stage 0 layer [0,1)");
        check(multi.telemetry.stages[1].layer_start == 1U &&
                  multi.telemetry.stages[1].layer_end == 2U,
              "hybrid stage 1 layer [1,2)");
        const float err = max_logits_diff(base, multi, false);
        std::cout << "  [" << mode_label << "] Dense+CPU Hybrid:  max_abs_diff=" << err
                  << " (gpu_head=" << (base.telemetry.stages.empty() ? "?" : "yes")
                  << " vs cpu_head) base_ms=" << base.elapsed_ms
                  << " multi_ms=" << multi.elapsed_ms << "\n";
        check(err < 5e-3f, "dense+cpu hybrid logits diff < 5e-3");
    }

    // 3. MoE Hybrid Multi-Stage (per-stage independent hot expert cache + cold CPU experts)
    {
        CudaSessionOptions bopt = base_template;
        bopt.gguf_moe_hybrid = true;
        bopt.hot_expert_slots = 16; // All-hot baseline checks exact GPU operator equivalence across stages
        bopt.enable_cuda_graphs = false;
        CudaSessionOptions mopt = multi_template;
        mopt.gguf_moe_hybrid = true;
        mopt.hot_expert_slots = 4; // Per-stage dynamic hot/cold cache (2 slots per stage)
        mopt.enable_cuda_graphs = false;

        // First verify exact GPU MoE multi-stage equivalence (all experts promoted / resident on both stages)
        CudaSessionOptions mopt_all_hot = mopt;
        mopt_all_hot.hot_expert_slots = 16;
        const auto base_all_hot = run_prefill_and_decode(bopt, moe_loader, prompt, 8);
        const auto multi_all_hot = run_prefill_and_decode(mopt_all_hot, moe_loader, prompt, 8);
        const float err_all_hot = max_logits_diff(base_all_hot, multi_all_hot);
        std::cout << "  [" << mode_label << "] MoE (multi-stage exact): max_abs_diff=" << err_all_hot
                  << "\n";
        check(err_all_hot < 1e-3f, "moe exact multi-stage logits diff < 1e-3");

        // Now exercise dynamic hot/cold cache (4 global vs 2+2 per stage; different eviction timing causes minor F16 vs F32 variance)
        bopt.hot_expert_slots = 4;
        const auto base = run_prefill_and_decode(bopt, moe_loader, prompt, 8);
        const auto multi = run_prefill_and_decode(mopt, moe_loader, prompt, 8);
        check(multi.telemetry.active && multi.telemetry.stages.size() == 2U,
              "moe 2 active stages");
        check(multi.telemetry.stages[0].hot_expert_slots > 0U, "moe stage 0 has hot expert slots");
        check(multi.telemetry.stages[1].hot_expert_slots > 0U, "moe stage 1 has hot expert slots");
        check((multi.telemetry.stages[0].hot_expert_hits +
               multi.telemetry.stages[0].cold_expert_evals) > 0ULL,
              "moe stage 0 evaluated experts");
        check((multi.telemetry.stages[1].hot_expert_hits +
               multi.telemetry.stages[1].cold_expert_evals) > 0ULL,
              "moe stage 1 evaluated experts");
        const float err = max_logits_diff(base, multi, false);
        std::cout << "  [" << mode_label << "] MoE Hybrid:        max_abs_diff=" << err
                  << " s0(hits=" << multi.telemetry.stages[0].hot_expert_hits
                  << ",cold=" << multi.telemetry.stages[0].cold_expert_evals
                  << ",mig=" << multi.telemetry.stages[0].hot_migrations << ")"
                  << " s1(hits=" << multi.telemetry.stages[1].hot_expert_hits
                  << ",cold=" << multi.telemetry.stages[1].cold_expert_evals
                  << ",mig=" << multi.telemetry.stages[1].hot_migrations << ")"
                  << " base_ms=" << base.elapsed_ms << " multi_ms=" << multi.elapsed_ms << "\n";
        check(err < 1e-1f, "moe hybrid hot/cold logits diff bounded < 0.1");
    }

    // 4. Continuous Batching: uneven concurrent lengths + shared 16-token Radix prefix + staggered finish
    {
        std::vector<std::int32_t> p1(20);
        std::vector<std::int32_t> p2(24);
        for (int i = 0; i < 16; ++i) {
            const std::int32_t tok = 4 + ((i * 5) % 48);
            p1[static_cast<std::size_t>(i)] = tok;
            p2[static_cast<std::size_t>(i)] = tok;
        }
        for (int i = 16; i < 20; ++i) p1[static_cast<std::size_t>(i)] = 10 + (i % 30);
        for (int i = 16; i < 24; ++i) p2[static_cast<std::size_t>(i)] = 25 + (i % 30);

        SamplingParams greedy;
        greedy.temperature = 0.0f;
        std::vector<ScheduledRequestSpec> reqs = {
            ScheduledRequestSpec{101ULL, p1, 6U, greedy, {}},
            ScheduledRequestSpec{102ULL, p2, 3U, greedy, {}},
        };

        CudaSessionOptions bopt = base_template;
        bopt.max_seqs = 8;
        bopt.max_seq_len = 128;
        CudaSessionOptions mopt = multi_template;
        mopt.max_seqs = 8;
        mopt.max_seq_len = 128;

        const auto solo_1 = run_prefill_and_decode(bopt, dense_untied, p1, 5);
        const auto solo_2 = run_prefill_and_decode(bopt, dense_untied, p2, 2);
        const auto cb_base = run_continuous_batch_suite(bopt, dense_untied, reqs);
        const auto cb_multi = run_continuous_batch_suite(mopt, dense_untied, reqs);

        auto print_vec = [](const char* lbl, const std::vector<std::int32_t>& v) {
            std::cerr << "  " << lbl << ": [";
            for (std::size_t i = 0; i < v.size(); ++i) {
                std::cerr << (i ? "," : "") << v[i];
            }
            std::cerr << "]\n";
        };
        if (cb_multi.at(101ULL) != cb_base.at(101ULL) ||
            cb_multi.at(102ULL) != cb_base.at(102ULL) ||
            cb_multi.at(999ULL) != cb_base.at(999ULL)) {
            print_vec("solo_1", solo_1.tokens);
            print_vec("solo_2", solo_2.tokens);
            print_vec("cb_base[101]", cb_base.at(101ULL));
            print_vec("cb_multi[101]", cb_multi.at(101ULL));
            print_vec("cb_base[102]", cb_base.at(102ULL));
            print_vec("cb_multi[102]", cb_multi.at(102ULL));
            print_vec("cb_base[999]", cb_base.at(999ULL));
            print_vec("cb_multi[999]", cb_multi.at(999ULL));
        }
        check(cb_multi.at(101ULL) == cb_base.at(101ULL), "CB req101 matches single-GPU CB");
        check(cb_multi.at(102ULL) == cb_base.at(102ULL), "CB req102 matches single-GPU CB");
        check(cb_multi.at(999ULL) == cb_base.at(999ULL), "CB followup req999 matches single-GPU CB");
        check(cb_multi.at(101ULL) == solo_1.tokens, "CB req101 matches solo execution");
        check(cb_multi.at(102ULL) == solo_2.tokens, "CB req102 matches solo execution");
        std::cout << "  [" << mode_label
                  << "] Continuous Batch:  exact parity across req101(len=" << cb_multi.at(101ULL).size()
                  << "), req102(len=" << cb_multi.at(102ULL).size()
                  << "), followup999(len=" << cb_multi.at(999ULL).size() << ")\n";
    }
}

} // namespace

int main() {
    std::cout << std::unitbuf;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::cout << "[SKIP] test_cuda_multi_stage (no CUDA GPU device available)\n";
        return 0;
    }

    auto probed = udf::backends::cuda::CudaDevicePool::probe_all_devices();
    check(probed.ok() && !probed.value().empty(), "probe CUDA devices");
    std::vector<udf::core::GpuDeviceInfo> candidates;
    for (const auto& d : probed.value()) {
        std::cout << "  probed gpu" << d.device_id << ": " << d.name
                  << " sm_" << d.sm_major << d.sm_minor
                  << " free=" << (d.free_vram_bytes >> 20) << " MiB"
                  << " p2p_mask=0x" << std::hex << d.p2p_peer_mask << std::dec << "\n";
        if (d.sm_version() >= 75 && d.free_vram_bytes >= (600ULL << 20)) {
            candidates.push_back(d);
        }
    }
    if (candidates.empty()) {
        std::cout << "[SKIP] test_cuda_multi_stage (no CUDA GPU >= sm_75 with >= 600 MiB free)\n";
        return 0;
    }
    // Prefer devices with highest free VRAM so multi-GPU verification works safely on shared hosts.
    std::sort(candidates.begin(), candidates.end(),
              [](const udf::core::GpuDeviceInfo& a, const udf::core::GpuDeviceInfo& b) {
                  return a.free_vram_bytes > b.free_vram_bytes;
              });
    std::vector<int> eligible_devs;
    for (const auto& d : candidates) {
        eligible_devs.push_back(d.device_id);
    }

    test_support::ScopedTempDir temp_guard("weft_cuda_multi_stage");
    check(temp_guard.ok(), "ScopedTempDir create");
    const auto untied_path = temp_guard.path() / "dense_untied.gguf";
    const auto tied_path = temp_guard.path() / "dense_tied.gguf";
    const auto moe_path = temp_guard.path() / "moe.gguf";

    const auto dense_untied = write_and_map(untied_path, build_dense_gguf(false));
    const auto dense_tied = write_and_map(tied_path, build_dense_gguf(true));
    const auto moe_mapped = write_and_map(moe_path, build_moe_gguf());

    const int primary_dev = eligible_devs[0];

    // Warm up primary context (+ peer context if >= 2) before recording baseline VRAM.
    {
        CudaSessionOptions warm_opt;
        warm_opt.device_index = primary_dev;
        warm_opt.max_seq_len = 128;
        warm_opt.max_seqs = 4;
        auto warm = udf::backends::create_cuda_execution_session(warm_opt);
        check(warm != nullptr, "warmup session create");
        check(warm->load_from_gguf(dense_untied.loader.config(), dense_untied.loader, 128).ok(),
              "warmup load");
    }

    const auto vram_before_l2 = measure_free_vram({primary_dev});

    // Layer 2: Single-GPU Virtual Dual-Stage self-test (PinnedStaging)
    std::cout << "[Layer 2] Virtual Dual-Stage on gpu" << primary_dev << "\n";
    {
        CudaSessionOptions base_opt;
        base_opt.device_index = primary_dev;
        base_opt.max_seq_len = 128;
        base_opt.max_seqs = 4;

        CudaSessionOptions virt_opt = base_opt;
        virt_opt.allow_virtual_multi_stage = true;

        run_suite_for_mode("Virtual-2Stage", virt_opt, base_opt, dense_untied.loader,
                           dense_tied.loader, moe_mapped.loader, false);
    }
    assert_no_vram_leak({primary_dev}, vram_before_l2);

    // Layer 3: Real Physical Multi-GPU verification when >= 2 eligible GPUs are visible
    if (eligible_devs.size() >= 2U) {
        const std::vector<int> two_devs = {eligible_devs[0], eligible_devs[1]};
        {
            CudaSessionOptions warm2;
            warm2.device_indices = two_devs;
            warm2.max_seq_len = 128;
            warm2.max_seqs = 4;
            auto warm = udf::backends::create_cuda_execution_session(warm2);
            check(warm != nullptr &&
                      warm->load_from_gguf(dense_untied.loader.config(), dense_untied.loader, 128).ok(),
                  "physical 2-gpu warmup");
        }
        const auto vram_before_l3 = measure_free_vram(two_devs);

        CudaSessionOptions base_opt;
        base_opt.device_index = two_devs[0];
        base_opt.max_seq_len = 128;
        base_opt.max_seqs = 4;

        std::cout << "[Layer 3a] Physical 2-GPU (gpu" << two_devs[0] << ",gpu" << two_devs[1]
                  << ") default link (P2P when supported + CUDA Graph Decode)\n";
        {
            CudaSessionOptions p2p_opt = base_opt;
            p2p_opt.device_indices = two_devs;
            p2p_opt.disable_p2p = false;
            run_suite_for_mode("Phys-2GPU-P2P", p2p_opt, base_opt, dense_untied.loader,
                               dense_tied.loader, moe_mapped.loader, true);
        }

        std::cout << "[Layer 3b] Physical 2-GPU (gpu" << two_devs[0] << ",gpu" << two_devs[1]
                  << ") forced PinnedStaging (disable_p2p=true)\n";
        {
            CudaSessionOptions pin_opt = base_opt;
            pin_opt.device_indices = two_devs;
            pin_opt.disable_p2p = true;
            run_suite_for_mode("Phys-2GPU-Pinned", pin_opt, base_opt, dense_untied.loader,
                               dense_tied.loader, moe_mapped.loader, true);
        }

        assert_no_vram_leak(two_devs, vram_before_l3);
    } else {
        std::cout << "[Layer 3] SKIPPED (< 2 eligible physical CUDA GPUs visible)\n";
    }

    std::cout << "test_cuda_multi_stage PASSED\n";
    return 0;
}
