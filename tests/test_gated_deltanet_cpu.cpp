#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "udf/core/execution_spec.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/recurrent_state.hpp"
#include "udf/core/scheduler.hpp"

using namespace udf::core;

namespace {

ModelConfig make_hybrid_config(std::uint32_t layers = 32U) {
    ModelConfig cfg;
    cfg.arch = ModelArchKind::Dense;
    cfg.vocab_size = 248320U;
    cfg.hidden_size = 2560U;
    cfg.intermediate_size = 9216U;
    cfg.num_hidden_layers = layers;
    cfg.num_attention_heads = 16U;
    cfg.num_key_value_heads = 4U;
    cfg.head_dim = 256U;
    cfg.group_size = 32U;
    cfg.full_attention_interval = 4U;
    cfg.ssm_conv_kernel = 4U;
    cfg.ssm_state_size = 128U;
    cfg.ssm_group_count = 16U;
    cfg.ssm_time_step_rank = 32U;
    cfg.ssm_inner_size = 4096U;
    cfg.rotary_dim = 64U;
    cfg.rope_is_imrope = true;
    cfg.rope_sections = {11U, 11U, 10U, 0U};
    cfg.has_attn_output_gate = true;
    return cfg;
}

void test_execution_spec_auto_derivation() {
    const ModelConfig cfg = make_hybrid_config(32U);
    assert(validate_model_config(cfg).ok());

    const ModelExecutionSpec spec = make_default_execution_spec(cfg);
    assert(spec.validate().ok());
    assert(spec.num_linear_recurrent_layers() == 24U);
    assert(spec.num_kv_producer_layers() == 8U);

    // Expected per-layer state: conv (3 * 8192 * 4) + ssm (32 * 128 * 128 * 4).
    const std::uint64_t expected_conv = 3ULL * 8192ULL * sizeof(float);
    const std::uint64_t expected_ssm = 32ULL * 128ULL * 128ULL * sizeof(float);
    assert(spec.layers[0].attn_kind == LayerAttnKind::LinearRecurrent);
    assert(spec.layers[0].state_slot_idx == 0);
    assert(spec.layers[0].conv_channels == 8192U);
    assert(spec.layers[0].state_bytes_per_seq == expected_conv + expected_ssm);
    assert(spec.layers[3].attn_kind == LayerAttnKind::FullAttention);
    assert(spec.layers[3].kv_group_id == 0);
    assert(spec.layers[3].rotary_dim == 64U);
    assert(spec.layers[3].rope_is_imrope);
    assert(spec.layers[3].has_attn_output_gate);

    const auto lay_res = RecurrentStateLayout::from_execution_spec(spec);
    assert(lay_res.ok());
    const auto& lay = lay_res.value();
    assert(lay.num_state_layers() == 24U);
    const auto* s0 = lay.find_by_slot(0);
    assert(s0 != nullptr && s0->conv_bytes == expected_conv && s0->ssm_bytes == expected_ssm);
    assert(lay.total_bytes_per_seq >= 24ULL * (expected_conv + expected_ssm));
    std::cout << "[PASS] test_execution_spec_auto_derivation\n";
}

// Reference Gated DeltaNet step matching docs/RFC_V030_STATE_HIRADIX.md §5.3.
void gdn_step_ref(std::uint32_t conv_k,
                  std::uint32_t n_k,
                  std::uint32_t n_v,
                  std::uint32_t dim,
                  const float* x_qkv,
                  const float* z,
                  const float* alpha,
                  const float* beta_raw,
                  const float* conv_w,
                  const float* ssm_a,
                  const float* dt_bias,
                  const float* ssm_norm,
                  float* conv_state,
                  float* ssm_state,
                  float* out_o) {
    const std::uint32_t conv_c = 2U * n_k * dim + n_v * dim;
    const std::uint32_t hist_k = conv_k - 1U;
    std::vector<float> conv_out(conv_c);
    for (std::uint32_t c = 0; c < conv_c; ++c) {
        float* cs = conv_state + c * hist_k;
        const float* cw = conv_w + c * conv_k;
        float acc = x_qkv[c] * cw[hist_k];
        for (std::uint32_t k = 0; k < hist_k; ++k) acc += cs[k] * cw[k];
        for (std::uint32_t k = 0; k + 1U < hist_k; ++k) cs[k] = cs[k + 1U];
        cs[hist_k - 1U] = x_qkv[c];
        conv_out[c] = acc / (1.0f + std::exp(-acc));
    }
    auto l2_norm = [&](float* v) {
        double ss = 0.0;
        for (std::uint32_t i = 0; i < dim; ++i) ss += static_cast<double>(v[i]) * v[i];
        const float inv = static_cast<float>(1.0 / std::sqrt(ss + 1e-6));
        for (std::uint32_t i = 0; i < dim; ++i) v[i] *= inv;
    };
    float* q_all = conv_out.data();
    float* k_all = conv_out.data() + n_k * dim;
    const float* v_all = conv_out.data() + 2U * n_k * dim;
    for (std::uint32_t hk = 0; hk < n_k; ++hk) {
        l2_norm(q_all + hk * dim);
        l2_norm(k_all + hk * dim);
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    std::vector<float> delta(dim);
    for (std::uint32_t hv = 0; hv < n_v; ++hv) {
        const std::uint32_t hk = hv % n_k;
        const float* q_h = q_all + hk * dim;
        const float* k_h = k_all + hk * dim;
        const float* v_h = v_all + hv * dim;
        float* s_h = ssm_state + hv * dim * dim;
        float* o_h = out_o + hv * dim;
        const float b = 1.0f / (1.0f + std::exp(-beta_raw[hv]));
        const float ab = alpha[hv] + dt_bias[hv];
        const float sp = ab > 20.0f ? ab : std::log1p(std::exp(ab));
        const float decay = std::exp(sp * ssm_a[hv]);
        for (std::uint32_t i = 0; i < dim * dim; ++i) s_h[i] *= decay;
        for (std::uint32_t j = 0; j < dim; ++j) {
            float dot = 0.0f;
            for (std::uint32_t i = 0; i < dim; ++i) dot += s_h[j * dim + i] * k_h[i];
            delta[j] = (v_h[j] - dot) * b;
        }
        for (std::uint32_t j = 0; j < dim; ++j) {
            for (std::uint32_t i = 0; i < dim; ++i) s_h[j * dim + i] += delta[j] * k_h[i];
        }
        double ss = 0.0;
        for (std::uint32_t j = 0; j < dim; ++j) {
            float dot = 0.0f;
            for (std::uint32_t i = 0; i < dim; ++i) dot += s_h[j * dim + i] * q_h[i];
            o_h[j] = dot * scale;
            ss += static_cast<double>(o_h[j]) * o_h[j];
        }
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / dim + 1e-6));
        for (std::uint32_t j = 0; j < dim; ++j) {
            const float zj = z[hv * dim + j];
            o_h[j] = (o_h[j] * inv_rms * ssm_norm[j]) * (zj / (1.0f + std::exp(-zj)));
        }
    }
}

void test_gdn_snapshot_restore_exact_parity() {
    constexpr std::uint32_t kConvK = 4U, kNK = 2U, kNV = 4U, kDim = 8U, kT = 12U;
    constexpr std::uint32_t kConvC = 2U * kNK * kDim + kNV * kDim;
    constexpr std::uint32_t kZ = kNV * kDim;

    std::vector<float> conv_w(kConvC * kConvK, 0.2f);
    std::vector<float> ssm_a(kNV, -0.1f);
    std::vector<float> dt_bias(kNV, 0.05f);
    std::vector<float> ssm_norm(kDim, 1.0f);

    std::vector<float> x_qkv(kT * kConvC), z(kT * kZ), alpha(kT * kNV), beta(kT * kNV);
    for (std::size_t i = 0; i < x_qkv.size(); ++i) x_qkv[i] = 0.1f * std::sin(static_cast<float>(i));
    for (std::size_t i = 0; i < z.size(); ++i) z[i] = 0.2f * std::cos(static_cast<float>(i));
    for (std::size_t i = 0; i < alpha.size(); ++i) alpha[i] = 0.3f * std::sin(static_cast<float>(i + 1));
    for (std::size_t i = 0; i < beta.size(); ++i) beta[i] = 0.25f * std::cos(static_cast<float>(i + 2));

    // Full run 0..12
    std::vector<float> cs_full(kConvC * (kConvK - 1U), 0.0f);
    std::vector<float> ss_full(kNV * kDim * kDim, 0.0f);
    std::vector<float> out_full(kT * kZ, 0.0f);
    std::vector<float> cs_snap, ss_snap;

    for (std::uint32_t t = 0; t < kT; ++t) {
        gdn_step_ref(kConvK, kNK, kNV, kDim,
                     x_qkv.data() + t * kConvC, z.data() + t * kZ,
                     alpha.data() + t * kNV, beta.data() + t * kNV,
                     conv_w.data(), ssm_a.data(), dt_bias.data(), ssm_norm.data(),
                     cs_full.data(), ss_full.data(), out_full.data() + t * kZ);
        if (t == 5U) {
            cs_snap = cs_full;
            ss_snap = ss_full;
        }
    }

    // Restore snapshot after t==5 and continue t=6..11 -> bit-identical output & final state.
    std::vector<float> cs_res = cs_snap;
    std::vector<float> ss_res = ss_snap;
    std::vector<float> out_res(kT * kZ, 0.0f);
    for (std::uint32_t t = 6U; t < kT; ++t) {
        gdn_step_ref(kConvK, kNK, kNV, kDim,
                     x_qkv.data() + t * kConvC, z.data() + t * kZ,
                     alpha.data() + t * kNV, beta.data() + t * kNV,
                     conv_w.data(), ssm_a.data(), dt_bias.data(), ssm_norm.data(),
                     cs_res.data(), ss_res.data(), out_res.data() + t * kZ);
    }
    for (std::uint32_t t = 6U; t < kT; ++t) {
        for (std::uint32_t i = 0; i < kZ; ++i) {
            assert(std::memcmp(&out_full[t * kZ + i], &out_res[t * kZ + i], sizeof(float)) == 0);
        }
    }
    assert(cs_full == cs_res);
    assert(ss_full == ss_res);
    std::cout << "[PASS] test_gdn_snapshot_restore_exact_parity\n";
}

class StubExecutor final : public IKernelExecutor {
public:
    std::size_t activation_elem_bytes() const noexcept override { return sizeof(float); }
    Status embedding_lookup(const DeviceSlice&, const std::int32_t*, void* out,
                            std::uint32_t n, std::uint32_t h) override {
        std::memset(out, 0, static_cast<std::size_t>(n) * h * sizeof(float));
        return Status::Ok();
    }
    Status rmsnorm_residual(const void*, void*, const DeviceSlice&, void* out,
                            float, std::uint32_t r, std::uint32_t h) override {
        std::memset(out, 0, static_cast<std::size_t>(r) * h * sizeof(float));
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
                           void*, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
                           std::uint32_t, std::uint32_t) override {
        return Status::Ok();
    }
    Status swiglu(const void*, const void*, void*, std::uint32_t, std::uint32_t) override {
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
    Status gather_rows(const void*, const std::int32_t*, void*, std::uint32_t, std::uint32_t) override {
        return Status::Ok();
    }
    Status lm_head_logits(const void*, const DeviceSlice&, float* logits,
                          std::uint32_t n, std::uint32_t, std::uint32_t v) override {
        std::memset(logits, 0, static_cast<std::size_t>(n) * v * sizeof(float));
        return Status::Ok();
    }
    Status sample_batch(const float*, std::uint32_t n, std::uint32_t,
                        const std::int32_t* const*, const std::uint32_t*,
                        const SamplingParams&, std::uint64_t*, std::int32_t* out) override {
        for (std::uint32_t i = 0; i < n; ++i) out[i] = 1;
        return Status::Ok();
    }
    Status gated_deltanet_layer(const void*, void*, const LayerWeightHandles&, const LayerSpec&,
                                const std::int32_t*, std::uint32_t, std::uint32_t,
                                float) override {
        return Status::Ok();
    }
};

void test_scheduler_prefill_tail_split() {
    auto run_case = [](bool hybrid, std::uint32_t expected_after_step1) {
        ModelConfig cfg;
        cfg.arch = ModelArchKind::Dense;
        cfg.vocab_size = 128U;
        cfg.hidden_size = 32U;
        cfg.intermediate_size = 64U;
        cfg.num_hidden_layers = 4U;
        cfg.num_attention_heads = 4U;
        cfg.num_key_value_heads = 2U;
        cfg.head_dim = 8U;
        cfg.group_size = 32U;
        if (hybrid) {
            cfg.full_attention_interval = 4U;
            cfg.ssm_conv_kernel = 4U;
            cfg.ssm_state_size = 8U;
            cfg.ssm_group_count = 2U;
            cfg.ssm_time_step_rank = 4U;
            cfg.ssm_inner_size = 32U;
        }
        ModelWeightHandles weights;
        weights.layers.resize(cfg.num_hidden_layers);
        StubExecutor exec;
        MvpEngine engine;
        assert(engine.initialize(cfg, weights, &exec, 128U, 2U, 128U).ok());

        SchedulerConfig scfg;
        scfg.max_active_seqs = 2U;
        scfg.engine_max_seqs = 2U;
        scfg.max_seq_len = 128U;
        scfg.prefill_chunk_size = 64U;
        scfg.enable_radix_cache = true;
        ContinuousScheduler sched;
        assert(sched.initialize(scfg, &engine).ok());

        ScheduledRequestSpec req;
        req.request_id = 1U;
        req.prompt_tokens.assign(37U, 5); // Non-16-aligned: floor(37/16)*16 = 32
        req.max_new_tokens = 2U;
        assert(sched.enqueue_request(req).ok());

        StepEvent evs[8];
        std::uint32_t count = 0;
        assert(sched.step_once(evs, 8U, count).ok());
        assert(engine.seq_len(0U) == expected_after_step1);

        if (hybrid) {
            assert(sched.step_once(evs, 8U, count).ok());
            assert(engine.seq_len(0U) == 37U);
        }
    };

    run_case(/*hybrid=*/true, 32U);
    run_case(/*hybrid=*/false, 37U);
    std::cout << "[PASS] test_scheduler_prefill_tail_split\n";
}

} // namespace

int main() {
    test_execution_spec_auto_derivation();
    test_gdn_snapshot_restore_exact_parity();
    test_scheduler_prefill_tail_split();
    std::cout << "ALL test_gated_deltanet_cpu PASSED\n";
    return 0;
}
