#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "udf/core/execution_spec.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/scheduler.hpp"

using namespace udf::core;

namespace {

constexpr std::int32_t kThinkOpen = 120;
constexpr std::int32_t kThinkClose = 121;
constexpr std::int32_t kVocab = 128;

/// Deterministic stateful hybrid executor for E2E State-Aware HiRadix verification.
/// Each sequence slot holds a real FP32 recurrent state vector updated on every token
/// (including during prefill & decode), so any mismatched/missing/polluted state
/// immediately diverges the generated token stream!
class StatefulHybridTestExecutor final : public IKernelExecutor {
public:
    static constexpr std::uint32_t kStateDim = 8U;
    static constexpr std::uint32_t kNumStateLayers = 3U;
    static constexpr std::uint32_t kSeqStateFloats = kNumStateLayers * kStateDim;
    static constexpr std::uint32_t kMaxSlots = 8U;

    StatefulHybridTestExecutor()
        : states_(static_cast<std::size_t>(kMaxSlots) * kSeqStateFloats, 0.0f) {}

    std::size_t activation_elem_bytes() const noexcept override { return sizeof(float); }
    std::size_t recurrent_state_bytes_per_seq() const noexcept override {
        return static_cast<std::size_t>(kSeqStateFloats) * sizeof(float);
    }
    void reset_recurrent_slot(std::int32_t slot_id) noexcept override {
        if (slot_id >= 0 && static_cast<std::uint32_t>(slot_id) < kMaxSlots) {
            std::fill_n(states_.data() + static_cast<std::size_t>(slot_id) * kSeqStateFloats,
                        kSeqStateFloats, 0.0f);
        }
    }
    Status export_recurrent_state(std::int32_t slot_id,
                                  void* dst_host,
                                  std::size_t size) const override {
        const std::size_t bytes = recurrent_state_bytes_per_seq();
        if (slot_id < 0 || static_cast<std::uint32_t>(slot_id) >= kMaxSlots ||
            !dst_host || size < bytes) {
            return Status::InvalidArgument("Invalid export_recurrent_state");
        }
        std::memcpy(dst_host, states_.data() + static_cast<std::size_t>(slot_id) * kSeqStateFloats,
                    bytes);
        return Status::Ok();
    }
    Status import_recurrent_state(std::int32_t slot_id,
                                  const void* src_host,
                                  std::size_t size) override {
        const std::size_t bytes = recurrent_state_bytes_per_seq();
        if (slot_id < 0 || static_cast<std::uint32_t>(slot_id) >= kMaxSlots ||
            !src_host || size < bytes) {
            return Status::InvalidArgument("Invalid import_recurrent_state");
        }
        std::memcpy(states_.data() + static_cast<std::size_t>(slot_id) * kSeqStateFloats,
                    src_host, bytes);
        return Status::Ok();
    }

    Status embedding_lookup(const DeviceSlice&, const std::int32_t* token_ids,
                            void* out, std::uint32_t n, std::uint32_t h) override {
        auto* dst = static_cast<float*>(out);
        for (std::uint32_t t = 0; t < n; ++t) {
            const float tv = static_cast<float>(token_ids[t] + 1);
            for (std::uint32_t d = 0; d < h; ++d) {
                dst[static_cast<std::size_t>(t) * h + d] =
                    std::sin(tv * 0.13f + static_cast<float>(d) * 0.07f);
            }
        }
        return Status::Ok();
    }
    Status rmsnorm_residual(const void* x, void* res, const DeviceSlice&,
                            void* out, float, std::uint32_t rows, std::uint32_t h) override {
        const std::size_t n = static_cast<std::size_t>(rows) * h;
        if (res != nullptr) {
            auto* r = static_cast<float*>(res);
            const auto* xp = static_cast<const float*>(x);
            for (std::size_t i = 0; i < n; ++i) r[i] += xp[i];
            std::memcpy(out, r, n * sizeof(float));
        } else {
            std::memcpy(out, x, n * sizeof(float));
        }
        return Status::Ok();
    }
    Status linear_quant(const void*, const QuantLinearHandle&, void* out, std::uint32_t r) override {
        std::memset(out, 0, static_cast<std::size_t>(r) * 32U * sizeof(float));
        return Status::Ok();
    }
    Status qk_norm_rope_and_append_kv(void*, void*, const void*, const DeviceSlice&,
                                      const DeviceSlice&, void*, void*, const std::int32_t*,
                                      const std::int32_t*, const std::int32_t*, std::uint32_t,
                                      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
                                      std::uint32_t, float, float, const float*) override {
        return Status::Ok();
    }
    Status paged_attention(const void*, const void*, const void*, const std::int32_t*,
                           const std::int32_t*, const std::int32_t*, const std::int32_t*,
                           void* out, std::uint32_t n, std::uint32_t qh, std::uint32_t,
                           std::uint32_t hd, std::uint32_t, std::uint32_t) override {
        std::memset(out, 0, static_cast<std::size_t>(n) * qh * hd * sizeof(float));
        return Status::Ok();
    }
    Status gated_deltanet_layer(const void* norm_out, void* out_proj,
                                const LayerWeightHandles&, const LayerSpec& ls,
                                const std::int32_t* token_seq_slots,
                                std::uint32_t num_tokens, std::uint32_t h,
                                float) override {
        const auto* x = static_cast<const float*>(norm_out);
        auto* y = static_cast<float*>(out_proj);
        const std::uint32_t lslot = ls.state_slot_idx >= 0
                                        ? static_cast<std::uint32_t>(ls.state_slot_idx)
                                        : 0U;
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
            float* s = states_.data() + static_cast<std::size_t>(slot) * kSeqStateFloats +
                       static_cast<std::size_t>(lslot % kNumStateLayers) * kStateDim;
            for (std::uint32_t k = 0; k < kStateDim; ++k) {
                s[k] = 0.85f * s[k] + 0.15f * x[static_cast<std::size_t>(t) * h + k];
            }
            for (std::uint32_t d = 0; d < h; ++d) {
                y[static_cast<std::size_t>(t) * h + d] = s[d % kStateDim];
            }
        }
        return Status::Ok();
    }
    Status swiglu(const void*, const void*, void* out, std::uint32_t r, std::uint32_t d) override {
        std::memset(out, 0, static_cast<std::size_t>(r) * d * sizeof(float));
        return Status::Ok();
    }
    Status add_residual(const void*, void*, std::uint32_t) override { return Status::Ok(); }
    Status moe_router_topk(const void*, const DeviceSlice&, std::int32_t*, float*,
                           std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
                           bool) override { return Status::Ok(); }
    Status moe_grouped_forward_and_combine(const void*, const std::vector<ExpertWeightsHandles>&,
                                           const std::int32_t*, const float*, void*, void*, void*,
                                           void*, std::uint32_t, std::uint32_t, std::uint32_t,
                                           std::uint32_t) override { return Status::Ok(); }
    Status moe_shared_expert_add(const void*, const ExpertWeightsHandles&, const DeviceSlice&,
                                 void*, void*, void*, void*, std::uint32_t, std::uint32_t,
                                 std::uint32_t) override { return Status::Ok(); }
    Status gather_rows(const void* src, const std::int32_t* idx, void* dst,
                       std::uint32_t rows, std::uint32_t h) override {
        const auto* s = static_cast<const float*>(src);
        auto* d = static_cast<float*>(dst);
        for (std::uint32_t r = 0; r < rows; ++r) {
            std::memcpy(d + static_cast<std::size_t>(r) * h,
                        s + static_cast<std::size_t>(idx[r]) * h, h * sizeof(float));
        }
        return Status::Ok();
    }
    Status lm_head_logits(const void* hidden, const DeviceSlice&, float* logits,
                          std::uint32_t rows, std::uint32_t h, std::uint32_t v) override {
        const auto* hp = static_cast<const float*>(hidden);
        for (std::uint32_t r = 0; r < rows; ++r) {
            float hash = 0.0f;
            for (std::uint32_t d = 0; d < h; ++d) {
                hash += hp[static_cast<std::size_t>(r) * h + d] * static_cast<float>(d + 1U);
            }
            const std::uint32_t target =
                static_cast<std::uint32_t>(std::fabs(hash * 100.0f)) % (v - 16U);
            for (std::uint32_t i = 0; i < v; ++i) {
                logits[static_cast<std::size_t>(r) * v + i] = (i == target) ? 10.0f : -1.0f;
            }
        }
        return Status::Ok();
    }
    Status sample_batch(const float* logits, std::uint32_t n, std::uint32_t v,
                        const std::int32_t* const*, const std::uint32_t*,
                        const SamplingParams&, std::uint64_t*, std::int32_t* out) override {
        for (std::uint32_t r = 0; r < n; ++r) {
            const float* row = logits + static_cast<std::size_t>(r) * v;
            std::int32_t best = 0;
            for (std::uint32_t i = 1; i < v; ++i) {
                if (row[i] > row[best]) best = static_cast<std::int32_t>(i);
            }
            out[r] = best;
        }
        return Status::Ok();
    }

private:
    std::vector<float> states_;
};

struct RunOutput {
    std::vector<std::int32_t> tokens;
    std::uint32_t cached_tokens = 0;
};

std::vector<RunOutput> run_requests(const std::vector<ScheduledRequestSpec>& reqs,
                                    bool enable_snapshots,
                                    SchedulerStats& out_stats,
                                    bool enable_shadow_prefill = false) {
    ModelConfig cfg;
    cfg.arch = ModelArchKind::Dense;
    cfg.vocab_size = kVocab;
    cfg.hidden_size = 32U;
    cfg.intermediate_size = 64U;
    cfg.num_hidden_layers = 4U;
    cfg.num_attention_heads = 4U;
    cfg.num_key_value_heads = 2U;
    cfg.head_dim = 8U;
    cfg.group_size = 32U;
    cfg.full_attention_interval = 4U;
    cfg.ssm_conv_kernel = 4U;
    cfg.ssm_state_size = 8U;
    cfg.ssm_group_count = 2U;
    cfg.ssm_time_step_rank = 4U;
    cfg.ssm_inner_size = 32U;

    ModelWeightHandles weights;
    weights.layers.resize(cfg.num_hidden_layers);
    StatefulHybridTestExecutor exec;
    MvpEngine engine;
    assert(engine.initialize(cfg, weights, &exec, 256U, 4U, 256U).ok());

    SchedulerConfig scfg;
    scfg.max_active_seqs = 4U;
    scfg.engine_max_seqs = 4U;
    scfg.max_seq_len = 256U;
    scfg.prefill_chunk_size = 64U;
    scfg.enable_radix_cache = true;
    scfg.enable_state_snapshots = enable_snapshots;
    scfg.state_snapshot_stride = 32U;
    scfg.enable_thinking_kv = true;
    scfg.enable_shadow_prefill = enable_shadow_prefill;
    scfg.shadow_reserve_blocks = 0U;
    scfg.think_open_token_id = kThinkOpen;
    scfg.think_close_token_id = kThinkClose;

    ContinuousScheduler sched;
    assert(sched.initialize(scfg, &engine).ok());

    std::vector<RunOutput> outputs(reqs.size());
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        assert(sched.enqueue_request(reqs[i]).ok());
        StepEvent evs[16];
        std::uint32_t count = 0;
        while (sched.has_pending_work()) {
            assert(sched.step_once(evs, 16U, count).ok());
            for (std::uint32_t e = 0; e < count; ++e) {
                if (evs[e].kind == StepEventKind::Token) {
                    outputs[i].tokens.push_back(evs[e].token_id);
                    outputs[i].cached_tokens = evs[e].prefix_cached_tokens;
                } else if (evs[e].kind == StepEventKind::Finished) {
                    outputs[i].cached_tokens = evs[e].prefix_cached_tokens;
                }
            }
        }
    }
    out_stats = sched.stats();
    return outputs;
}

std::vector<std::int32_t> make_seq(std::uint32_t len, std::int32_t seed) {
    std::vector<std::int32_t> v(len);
    for (std::uint32_t i = 0; i < len; ++i) v[i] = (seed + static_cast<std::int32_t>(i)) % 90 + 1;
    return v;
}

void test_tail_split_snapshot_exact_parity() {
    auto p1 = make_seq(37U, 10); // Non-16-aligned -> Tail Split snaps at 32
    auto p2 = p1;
    p2.resize(32U);
    auto suf = make_seq(12U, 70);
    p2.insert(p2.end(), suf.begin(), suf.end());

    ScheduledRequestSpec r1; r1.request_id = 1; r1.prompt_tokens = p1; r1.max_new_tokens = 8;
    ScheduledRequestSpec r2; r2.request_id = 2; r2.prompt_tokens = p2; r2.max_new_tokens = 8;

    SchedulerStats st_on{}, st_off{};
    const auto on = run_requests({r1, r2}, true, st_on);
    const auto off = run_requests({r1, r2}, false, st_off);

    assert(on[1].cached_tokens == 32U);
    assert(off[1].cached_tokens == 0U);
    assert(st_on.state_snapshot_stores >= 1U);
    assert(st_on.state_snapshot_hits >= 1U);
    assert(on[0].tokens == off[0].tokens);
    assert(on[1].tokens == off[1].tokens);
    std::cout << "[PASS] test_tail_split_snapshot_exact_parity (cached=" << on[1].cached_tokens << ")\n";
}

void test_think_strip_rollback_exact_parity() {
    auto prefix = make_seq(64U, 20);
    auto turn1 = prefix;
    auto turn2 = prefix;
    auto answer = make_seq(10U, 50);
    auto follow_up = make_seq(8U, 60);
    turn2.insert(turn2.end(), answer.begin(), answer.end());
    turn2.insert(turn2.end(), follow_up.begin(), follow_up.end());

    ScheduledRequestSpec r1; r1.request_id = 1; r1.prompt_tokens = turn1; r1.max_new_tokens = 6;
    ScheduledRequestSpec r2; r2.request_id = 2; r2.prompt_tokens = turn2; r2.max_new_tokens = 8;

    SchedulerStats st_on{}, st_off{};
    const auto on = run_requests({r1, r2}, true, st_on);
    const auto off = run_requests({r1, r2}, false, st_off);

    assert(on[1].cached_tokens == 64U);
    assert(on[1].tokens == off[1].tokens);
    std::cout << "[PASS] test_think_strip_rollback_exact_parity (cached=" << on[1].cached_tokens << ")\n";
}

void test_four_concurrent_branch_exact_parity() {
    auto shared = make_seq(64U, 30);
    std::vector<ScheduledRequestSpec> reqs;
    for (int i = 0; i < 4; ++i) {
        ScheduledRequestSpec r;
        r.request_id = static_cast<std::uint64_t>(i + 1);
        r.prompt_tokens = shared;
        auto suf = make_seq(10U, 40 + i * 11);
        r.prompt_tokens.insert(r.prompt_tokens.end(), suf.begin(), suf.end());
        r.max_new_tokens = 6U;
        reqs.push_back(r);
    }
    SchedulerStats st_on{}, st_off{};
    const auto on = run_requests(reqs, true, st_on);
    const auto off = run_requests(reqs, false, st_off);

    assert(on[0].cached_tokens == 0U);
    for (int i = 1; i < 4; ++i) {
        assert(on[i].cached_tokens == 64U);
        assert(on[i].tokens == off[i].tokens);
    }
    assert(st_on.state_snapshot_hits == 3U);
    std::cout << "[PASS] test_four_concurrent_branch_exact_parity\n";
}

void test_shadow_prefill_no_kv_corruption() {
    // Regression test for shadow prefill calling radix_.match_prefix() without restoring
    // recurrent state on hybrid models, which poisoned promoted KV blocks via dedup_dup.
    auto p1 = make_seq(37U, 15);
    ScheduledRequestSpec r1; r1.request_id = 1; r1.prompt_tokens = p1; r1.max_new_tokens = 24;
    SchedulerStats st_on{}, st_off{};
    // Run turn 1 alone with shadow prefill enabled to capture exact generated visible tokens.
    const auto t1_only = run_requests({r1}, true, st_on, /*enable_shadow_prefill=*/true);
    std::vector<std::int32_t> vis;
    bool in_think = false;
    for (std::int32_t t : t1_only[0].tokens) {
        if (t == kThinkOpen) { in_think = true; continue; }
        if (t == kThinkClose) { in_think = false; continue; }
        if (!in_think) vis.push_back(t);
    }
    auto p2 = p1;
    p2.insert(p2.end(), vis.begin(), vis.end());
    auto follow_up = make_seq(10U, 73);
    p2.insert(p2.end(), follow_up.begin(), follow_up.end());
    ScheduledRequestSpec r2; r2.request_id = 2; r2.prompt_tokens = p2; r2.max_new_tokens = 12;

    const auto on = run_requests({r1, r2}, true, st_on, /*enable_shadow_prefill=*/true);
    const auto off = run_requests({r1, r2}, false, st_off, /*enable_shadow_prefill=*/false);
    assert(on[1].cached_tokens >= 32U);
    assert(on[0].tokens == off[0].tokens);
    assert(on[1].tokens == off[1].tokens);
    std::cout << "[PASS] test_shadow_prefill_no_kv_corruption (cached=" << on[1].cached_tokens << ")\n";
}

} // namespace

int main() {
    test_tail_split_snapshot_exact_parity();
    test_think_strip_rollback_exact_parity();
    test_four_concurrent_branch_exact_parity();
    test_shadow_prefill_no_kv_corruption();
    std::cout << "ALL test_state_hiradix_e2e PASSED\n";
    return 0;
}
