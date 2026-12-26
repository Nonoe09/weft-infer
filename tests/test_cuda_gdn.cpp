#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "cuda_gdn_kernels.cuh"
#include "cuda_kernels.cuh"

using namespace udf::backends::cuda_kernels;

namespace {

float f32_to_f16_rt(float v) {
    return __half2float(__float2half_rn(v));
}

void gdn_cpu_ref(std::uint32_t num_seqs,
                 std::uint32_t seq_len,
                 std::uint32_t conv_k,
                 std::uint32_t n_k,
                 std::uint32_t n_v,
                 std::uint32_t dim,
                 const std::vector<float>& qkv_in,
                 const std::vector<float>& z_in,
                 const std::vector<float>& alpha_in,
                 const std::vector<float>& beta_in,
                 const std::vector<float>& conv_w,
                 const std::vector<float>& ssm_a,
                 const std::vector<float>& dt_bias,
                 const std::vector<float>& ssm_norm,
                 const std::vector<std::int32_t>& slot_ids,
                 std::vector<float>& conv_states,
                 std::vector<float>& ssm_states,
                 std::vector<float>& out_f32) {
    const std::uint32_t conv_c = 2U * n_k * dim + n_v * dim;
    const std::uint32_t hist_k = conv_k - 1U;
    const std::uint32_t z_dim = n_v * dim;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dim));
    const float eps = 1e-6f;
    out_f32.assign(static_cast<std::size_t>(num_seqs) * seq_len * z_dim, 0.0f);

    std::vector<float> conv_out(conv_c);
    std::vector<float> delta(dim);
    std::vector<float> o_head(dim);

    for (std::uint32_t b = 0; b < num_seqs; ++b) {
        const std::uint32_t slot = static_cast<std::uint32_t>(slot_ids[b]);
        float* cs_base = conv_states.data() + static_cast<std::size_t>(slot) * conv_c * hist_k;
        float* ss_base = ssm_states.data() + static_cast<std::size_t>(slot) * n_v * dim * dim;
        for (std::uint32_t t = 0; t < seq_len; ++t) {
            const std::size_t tok = static_cast<std::size_t>(b) * seq_len + t;
            const float* x_t = qkv_in.data() + tok * conv_c;
            for (std::uint32_t c = 0; c < conv_c; ++c) {
                float* cs = cs_base + static_cast<std::size_t>(c) * hist_k;
                const float* cw = conv_w.data() + static_cast<std::size_t>(c) * conv_k;
                float acc = f32_to_f16_rt(x_t[c]) * cw[hist_k];
                for (std::uint32_t k = 0; k < hist_k; ++k) acc += cs[k] * cw[k];
                for (std::uint32_t k = 0; k + 1U < hist_k; ++k) cs[k] = cs[k + 1U];
                cs[hist_k - 1U] = f32_to_f16_rt(x_t[c]);
                conv_out[c] = acc / (1.0f + std::exp(-acc));
            }
            auto l2 = [&](float* v) {
                double ss = 0.0;
                for (std::uint32_t i = 0; i < dim; ++i) ss += static_cast<double>(v[i]) * v[i];
                const float inv = static_cast<float>(1.0 / std::sqrt(ss + eps));
                for (std::uint32_t i = 0; i < dim; ++i) v[i] *= inv;
            };
            float* q_all = conv_out.data();
            float* k_all = conv_out.data() + n_k * dim;
            const float* v_all = conv_out.data() + 2U * n_k * dim;
            for (std::uint32_t hk = 0; hk < n_k; ++hk) {
                l2(q_all + hk * dim);
                l2(k_all + hk * dim);
            }
            for (std::uint32_t hv = 0; hv < n_v; ++hv) {
                const std::uint32_t hk = hv % n_k;
                const float* q_h = q_all + hk * dim;
                const float* k_h = k_all + hk * dim;
                const float* v_h = v_all + hv * dim;
                float* s_h = ss_base + static_cast<std::size_t>(hv) * dim * dim;
                const float bv = 1.0f / (1.0f + std::exp(-f32_to_f16_rt(beta_in[tok * n_v + hv])));
                const float ab = f32_to_f16_rt(alpha_in[tok * n_v + hv]) + dt_bias[hv];
                const float sp = ab > 20.0f ? ab : std::log1p(std::exp(ab));
                const float decay = std::exp(sp * ssm_a[hv]);
                for (std::uint32_t idx = 0; idx < dim * dim; ++idx) s_h[idx] *= decay;
                for (std::uint32_t j = 0; j < dim; ++j) {
                    float dot = 0.0f;
                    for (std::uint32_t i = 0; i < dim; ++i) dot += s_h[j * dim + i] * k_h[i];
                    delta[j] = (v_h[j] - dot) * bv;
                }
                for (std::uint32_t j = 0; j < dim; ++j) {
                    for (std::uint32_t i = 0; i < dim; ++i) s_h[j * dim + i] += delta[j] * k_h[i];
                }
                double ss_o = 0.0;
                for (std::uint32_t j = 0; j < dim; ++j) {
                    float dot = 0.0f;
                    for (std::uint32_t i = 0; i < dim; ++i) dot += s_h[j * dim + i] * q_h[i];
                    o_head[j] = dot * q_scale;
                    ss_o += static_cast<double>(o_head[j]) * o_head[j];
                }
                const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss_o / dim + eps));
                for (std::uint32_t j = 0; j < dim; ++j) {
                    const float zj = f32_to_f16_rt(z_in[tok * z_dim + hv * dim + j]);
                    const float normed = o_head[j] * inv_rms * ssm_norm[j];
                    out_f32[tok * z_dim + hv * dim + j] = normed * (zj / (1.0f + std::exp(-zj)));
                }
            }
        }
    }
}

void run_gdn_case(const char* name, std::uint32_t num_seqs, std::uint32_t seq_len,
                  bool check_snapshot_restore = false) {
    constexpr std::uint32_t kConvK = 4U, kNK = 2U, kNV = 4U, kDim = 128U;
    constexpr std::uint32_t kConvC = 2U * kNK * kDim + kNV * kDim;
    constexpr std::uint32_t kZ = kNV * kDim;
    constexpr std::uint32_t kMaxSlots = 4U;
    const std::uint32_t total_tok = num_seqs * seq_len;

    std::vector<float> qkv_h(total_tok * kConvC), z_h(total_tok * kZ);
    std::vector<float> alpha_h(total_tok * kNV), beta_h(total_tok * kNV);
    std::vector<float> conv_w(kConvC * kConvK), ssm_a(kNV), dt_bias(kNV), ssm_norm(kDim);
    for (std::size_t i = 0; i < qkv_h.size(); ++i) qkv_h[i] = 0.2f * std::sin(static_cast<float>(i) * 0.17f);
    for (std::size_t i = 0; i < z_h.size(); ++i) z_h[i] = 0.3f * std::cos(static_cast<float>(i) * 0.11f);
    for (std::size_t i = 0; i < alpha_h.size(); ++i) alpha_h[i] = 0.2f * std::sin(static_cast<float>(i) + 1.0f);
    for (std::size_t i = 0; i < beta_h.size(); ++i) beta_h[i] = 0.25f * std::cos(static_cast<float>(i) + 2.0f);
    for (std::size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = 0.15f * std::sin(static_cast<float>(i) * 0.05f);
    for (std::uint32_t hv = 0; hv < kNV; ++hv) {
        ssm_a[hv] = -0.05f - 0.03f * hv;
        dt_bias[hv] = 0.1f * hv;
    }
    for (std::uint32_t d = 0; d < kDim; ++d) ssm_norm[d] = 0.9f + 0.002f * d;

    std::vector<std::int32_t> slot_ids(num_seqs);
    for (std::uint32_t b = 0; b < num_seqs; ++b) slot_ids[b] = static_cast<std::int32_t>(b);

    const std::size_t conv_slot_f = kConvC * (kConvK - 1U);
    const std::size_t ssm_slot_f = static_cast<std::size_t>(kNV) * kDim * kDim;
    const std::size_t seq_stride_f = conv_slot_f + ssm_slot_f;

    std::vector<float> ref_conv(kMaxSlots * conv_slot_f, 0.0f);
    std::vector<float> ref_ssm(kMaxSlots * ssm_slot_f, 0.0f);
    std::vector<float> ref_out;
    gdn_cpu_ref(num_seqs, seq_len, kConvK, kNK, kNV, kDim,
                qkv_h, z_h, alpha_h, beta_h, conv_w, ssm_a, dt_bias, ssm_norm,
                slot_ids, ref_conv, ref_ssm, ref_out);

    auto to_half = [](const std::vector<float>& src) {
        std::vector<half> dst(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) dst[i] = __float2half_rn(src[i]);
        return dst;
    };
    const auto qkv_fp16 = to_half(qkv_h);
    const auto z_fp16 = to_half(z_h);
    const auto alpha_fp16 = to_half(alpha_h);
    const auto beta_fp16 = to_half(beta_h);

    half *d_qkv = nullptr, *d_z = nullptr, *d_alpha = nullptr, *d_beta = nullptr, *d_out = nullptr;
    float *d_conv_w = nullptr, *d_a = nullptr, *d_dt = nullptr, *d_norm = nullptr;
    float *d_pool = nullptr, *d_qkv_conv = nullptr, *d_attn_out = nullptr;
    std::int32_t* d_slots = nullptr;
    assert(cudaMalloc(&d_qkv, qkv_fp16.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_z, z_fp16.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_alpha, alpha_fp16.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_beta, beta_fp16.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_out, total_tok * kZ * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_conv_w, conv_w.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_a, ssm_a.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_dt, dt_bias.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_norm, ssm_norm.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_pool, kMaxSlots * seq_stride_f * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_qkv_conv, total_tok * kConvC * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_attn_out, total_tok * kZ * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_slots, slot_ids.size() * sizeof(std::int32_t)) == cudaSuccess);

    cudaMemset(d_pool, 0, kMaxSlots * seq_stride_f * sizeof(float));
    cudaMemcpy(d_qkv, qkv_fp16.data(), qkv_fp16.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_z, z_fp16.data(), z_fp16.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_alpha, alpha_fp16.data(), alpha_fp16.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_beta, beta_fp16.data(), beta_fp16.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_conv_w, conv_w.data(), conv_w.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, ssm_a.data(), ssm_a.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dt, dt_bias.data(), dt_bias.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_norm, ssm_norm.data(), ssm_norm.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slots, slot_ids.data(), slot_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice);

    launch_gdn_conv1d_silu_f16(d_qkv, d_conv_w, d_pool, seq_stride_f, 0U, d_slots,
                               d_qkv_conv, num_seqs, seq_len, kConvC, kConvK, nullptr);
    launch_gdn_recurrence_f16(d_qkv_conv, d_alpha, d_beta, d_a, d_dt, d_pool, seq_stride_f,
                              conv_slot_f, d_slots, d_attn_out, num_seqs, seq_len,
                              kNK, kNV, kDim, kDim, 1e-6f, nullptr);
    launch_gdn_gated_rmsnorm_f16(d_attn_out, d_norm, d_z, d_out, total_tok, kNV, kDim, 1e-6f, nullptr);
    assert(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<half> out_h(total_tok * kZ);
    cudaMemcpy(out_h.data(), d_out, out_h.size() * sizeof(half), cudaMemcpyDeviceToHost);
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < out_h.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(__half2float(out_h[i]) - ref_out[i]));
    }
    std::cout << "[INFO] " << name << " max_abs_diff=" << max_diff << "\n";
    assert(max_diff < 1e-3f);

    if (check_snapshot_restore) {
        // Save snapshot, zero slot 0, restore snapshot, run one more step -> bit-exact.
        std::vector<float> snap(seq_stride_f);
        cudaMemcpy(snap.data(), d_pool, snap.size() * sizeof(float), cudaMemcpyDeviceToHost);

        auto run_one_step = [&](std::vector<half>& step_out) {
            launch_gdn_conv1d_silu_f16(d_qkv, d_conv_w, d_pool, seq_stride_f, 0U, d_slots,
                                       d_qkv_conv, 1U, 1U, kConvC, kConvK, nullptr);
            launch_gdn_recurrence_f16(d_qkv_conv, d_alpha, d_beta, d_a, d_dt, d_pool, seq_stride_f,
                                      conv_slot_f, d_slots, d_attn_out, 1U, 1U,
                                      kNK, kNV, kDim, kDim, 1e-6f, nullptr);
            launch_gdn_gated_rmsnorm_f16(d_attn_out, d_norm, d_z, d_out, 1U, kNV, kDim, 1e-6f, nullptr);
            assert(cudaDeviceSynchronize() == cudaSuccess);
            step_out.resize(kZ);
            cudaMemcpy(step_out.data(), d_out, kZ * sizeof(half), cudaMemcpyDeviceToHost);
        };
        std::vector<half> out_a, out_b;
        run_one_step(out_a);
        cudaMemset(d_pool, 0, snap.size() * sizeof(float));
        cudaMemcpy(d_pool, snap.data(), snap.size() * sizeof(float), cudaMemcpyHostToDevice);
        run_one_step(out_b);
        assert(std::memcmp(out_a.data(), out_b.data(), kZ * sizeof(half)) == 0);
        std::cout << "[PASS] " << name << " snapshot_restore_bit_exact\n";
    }

    cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_alpha); cudaFree(d_beta); cudaFree(d_out);
    cudaFree(d_conv_w); cudaFree(d_a); cudaFree(d_dt); cudaFree(d_norm);
    cudaFree(d_pool); cudaFree(d_qkv_conv); cudaFree(d_attn_out); cudaFree(d_slots);
    std::cout << "[PASS] " << name << "\n";
}

void test_partial_imrope_and_q_gate_hd256() {
    constexpr std::uint32_t kT = 4U, kQH = 4U, kKH = 2U, kHD = 256U, kRD = 64U;
    std::vector<float> q_full_f(kT * kQH * 2U * kHD), k_f(kT * kKH * kHD);
    std::vector<float> qn(kHD, 1.1f), kn(kHD, 0.9f);
    std::vector<std::int32_t> pos = {0, 3, 17, 511};
    for (std::size_t i = 0; i < q_full_f.size(); ++i) q_full_f[i] = 0.2f * std::sin(static_cast<float>(i) * 0.07f);
    for (std::size_t i = 0; i < k_f.size(); ++i) k_f[i] = 0.2f * std::cos(static_cast<float>(i) * 0.09f);

    std::vector<half> q_full_h(q_full_f.size()), k_h(k_f.size());
    for (std::size_t i = 0; i < q_full_f.size(); ++i) q_full_h[i] = __float2half_rn(q_full_f[i]);
    for (std::size_t i = 0; i < k_f.size(); ++i) k_h[i] = __float2half_rn(k_f[i]);

    half *d_qf = nullptr, *d_q = nullptr, *d_g = nullptr, *d_k = nullptr;
    float *d_qn = nullptr, *d_kn = nullptr;
    std::int32_t* d_pos = nullptr;
    assert(cudaMalloc(&d_qf, q_full_h.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_q, kT * kQH * kHD * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_g, kT * kQH * kHD * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_k, k_h.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_qn, kHD * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_kn, kHD * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_pos, kT * sizeof(std::int32_t)) == cudaSuccess);

    cudaMemcpy(d_qf, q_full_h.data(), q_full_h.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k_h.data(), k_h.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qn, qn.data(), kHD * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kn, kn.data(), kHD * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, pos.data(), kT * sizeof(std::int32_t), cudaMemcpyHostToDevice);

    launch_gdn_deinterleave_q_gate_f16(d_qf, d_q, d_g, kT, kQH, kHD, nullptr);
    launch_qk_norm_partial_imrope_f16(d_q, d_k, d_qn, d_kn, d_pos, kT, kQH, kKH, kHD, kRD,
                                      true, true, 10000000.0f, 1e-6f, nullptr);
    launch_apply_attn_output_gate_f16(d_q, d_g, kT * kQH * kHD, nullptr);
    assert(cudaDeviceSynchronize() == cudaSuccess);

    // CPU reference check
    std::vector<half> q_out(kT * kQH * kHD);
    cudaMemcpy(q_out.data(), d_q, q_out.size() * sizeof(half), cudaMemcpyDeviceToHost);
    float max_diff = 0.0f;
    for (std::uint32_t t = 0; t < kT; ++t) {
        for (std::uint32_t h = 0; h < kQH; ++h) {
            std::vector<float> qv(kHD), gv(kHD);
            const std::size_t sb = (static_cast<std::size_t>(t) * kQH + h) * 2U * kHD;
            double ss = 0.0;
            for (std::uint32_t d = 0; d < kHD; ++d) {
                qv[d] = __half2float(q_full_h[sb + d]);
                gv[d] = __half2float(q_full_h[sb + kHD + d]);
                ss += static_cast<double>(qv[d]) * qv[d];
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / kHD + 1e-6));
            for (std::uint32_t d = 0; d < kHD; ++d) qv[d] = qv[d] * inv * qn[d];
            const std::uint32_t hr = kRD / 2U;
            for (std::uint32_t d = 0; d < hr; ++d) {
                const float freq = 1.0f / std::pow(10000000.0f, static_cast<float>(2U * d) / kRD);
                const float ang = static_cast<float>(pos[t]) * freq;
                const float c = std::cos(ang), s = std::sin(ang);
                const float x0 = qv[d], x1 = qv[d + hr];
                qv[d] = x0 * c - x1 * s;
                qv[d + hr] = x1 * c + x0 * s;
            }
            for (std::uint32_t d = 0; d < kHD; ++d) {
                const float sig = 1.0f / (1.0f + std::exp(-gv[d]));
                const float ref = qv[d] * sig;
                const float got = __half2float(q_out[(static_cast<std::size_t>(t) * kQH + h) * kHD + d]);
                max_diff = std::max(max_diff, std::fabs(got - ref));
            }
        }
    }
    std::cout << "[INFO] partial_imrope_q_gate_hd256 max_abs_diff=" << max_diff << "\n";
    assert(max_diff < 1e-3f);

    cudaFree(d_qf); cudaFree(d_q); cudaFree(d_g); cudaFree(d_k);
    cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_pos);
    std::cout << "[PASS] test_partial_imrope_and_q_gate_hd256\n";
}

void test_paged_attention_hd256_splitk() {
    constexpr std::uint32_t kQH = 16U, kKH = 4U, kHD = 256U, kBlockSize = 16U;
    constexpr std::uint32_t kSeqLen = 2048U;
    constexpr std::uint32_t kNumBlocks = kSeqLen / kBlockSize;
    constexpr std::uint32_t kSplits = 8U;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHD));

    std::vector<half> q_h(kQH * kHD);
    std::vector<half> k_h(static_cast<std::size_t>(kSeqLen) * kKH * kHD);
    std::vector<half> v_h(static_cast<std::size_t>(kSeqLen) * kKH * kHD);
    for (std::size_t i = 0; i < q_h.size(); ++i) q_h[i] = __float2half_rn(0.15f * std::sin(static_cast<float>(i) * 0.13f));
    for (std::size_t i = 0; i < k_h.size(); ++i) k_h[i] = __float2half_rn(0.12f * std::cos(static_cast<float>(i) * 0.03f));
    for (std::size_t i = 0; i < v_h.size(); ++i) v_h[i] = __float2half_rn(0.12f * std::sin(static_cast<float>(i) * 0.05f));

    // Layout: [block][kv_head][slot_in_block][head_dim]
    std::vector<half> kv_k_h(k_h.size()), kv_v_h(v_h.size());
    for (std::uint32_t t = 0; t < kSeqLen; ++t) {
        const std::uint32_t blk = t / kBlockSize;
        const std::uint32_t sib = t % kBlockSize;
        for (std::uint32_t kh = 0; kh < kKH; ++kh) {
            const std::size_t dst = ((static_cast<std::size_t>(blk) * kKH + kh) * kBlockSize + sib) * kHD;
            const std::size_t src = (static_cast<std::size_t>(t) * kKH + kh) * kHD;
            std::memcpy(kv_k_h.data() + dst, k_h.data() + src, kHD * sizeof(half));
            std::memcpy(kv_v_h.data() + dst, v_h.data() + src, kHD * sizeof(half));
        }
    }

    std::vector<std::int32_t> bt(kNumBlocks);
    for (std::uint32_t b = 0; b < kNumBlocks; ++b) bt[b] = static_cast<std::int32_t>(b);
    const std::int32_t seq_len = static_cast<std::int32_t>(kSeqLen);
    const std::int32_t pos = static_cast<std::int32_t>(kSeqLen - 1U);
    const std::int32_t slot = 0;

    half *d_q = nullptr, *d_kk = nullptr, *d_kv = nullptr, *d_out_ref = nullptr, *d_out_sk = nullptr;
    std::int32_t *d_bt = nullptr, *d_sl = nullptr, *d_pos = nullptr, *d_slot = nullptr;
    float* d_partial = nullptr;
    assert(cudaMalloc(&d_q, q_h.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_kk, kv_k_h.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_kv, kv_v_h.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_out_ref, q_h.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_out_sk, q_h.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_bt, bt.size() * sizeof(std::int32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_sl, sizeof(std::int32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_pos, sizeof(std::int32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_slot, sizeof(std::int32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_partial, static_cast<std::size_t>(kQH) * kSplits * (kHD + 2U) * sizeof(float)) == cudaSuccess);

    cudaMemcpy(d_q, q_h.data(), q_h.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kk, kv_k_h.data(), kv_k_h.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kv, kv_v_h.data(), kv_v_h.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bt, bt.data(), bt.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sl, &seq_len, sizeof(std::int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, &pos, sizeof(std::int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot, &slot, sizeof(std::int32_t), cudaMemcpyHostToDevice);

    // Independent CPU causal attention reference for HeadDim=256 (catches kernel self-agreement bugs).
    std::vector<float> ref_cpu(q_h.size(), 0.0f);
    for (std::uint32_t qh = 0; qh < kQH; ++qh) {
        const std::uint32_t kh = qh / (kQH / kKH);
        float max_s = -1e38f;
        std::vector<float> scores(kSeqLen, 0.0f);
        for (std::uint32_t t = 0; t < kSeqLen; ++t) {
            float dot = 0.0f;
            for (std::uint32_t d = 0; d < kHD; ++d) {
                dot += __half2float(q_h[qh * kHD + d]) *
                       __half2float(k_h[(static_cast<std::size_t>(t) * kKH + kh) * kHD + d]);
            }
            scores[t] = dot * inv_sqrt_d;
            max_s = std::max(max_s, scores[t]);
        }
        double denom = 0.0;
        for (std::uint32_t t = 0; t < kSeqLen; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            denom += scores[t];
        }
        const float inv_d = static_cast<float>(1.0 / denom);
        for (std::uint32_t d = 0; d < kHD; ++d) {
            double acc = 0.0;
            for (std::uint32_t t = 0; t < kSeqLen; ++t) {
                acc += scores[t] *
                       __half2float(v_h[(static_cast<std::size_t>(t) * kKH + kh) * kHD + d]);
            }
            ref_cpu[qh * kHD + d] = static_cast<float>(acc) * inv_d;
        }
    }

    // FP16: split_count=0 (non-split reference) vs split_count=8 vs CPU reference
    launch_paged_attention_f16(d_q, d_kk, d_kv, d_bt, d_sl, d_pos, d_slot, d_out_ref,
                               1U, kQH, kKH, kHD, kBlockSize, kNumBlocks, inv_sqrt_d,
                               nullptr, nullptr, 0U, nullptr, nullptr, 0U, false);
    launch_paged_attention_f16(d_q, d_kk, d_kv, d_bt, d_sl, d_pos, d_slot, d_out_sk,
                               1U, kQH, kKH, kHD, kBlockSize, kNumBlocks, inv_sqrt_d,
                               nullptr, nullptr, 0U, nullptr, d_partial, kSplits, true);
    assert(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<half> out_ref(q_h.size()), out_sk(q_h.size());
    cudaMemcpy(out_ref.data(), d_out_ref, out_ref.size() * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_sk.data(), d_out_sk, out_sk.size() * sizeof(half), cudaMemcpyDeviceToHost);
    float max_diff_f16 = 0.0f;
    float max_diff_cpu_f16 = 0.0f;
    for (std::size_t i = 0; i < out_ref.size(); ++i) {
        max_diff_f16 = std::max(max_diff_f16, std::fabs(__half2float(out_ref[i]) - __half2float(out_sk[i])));
        max_diff_cpu_f16 = std::max(max_diff_cpu_f16, std::fabs(__half2float(out_sk[i]) - ref_cpu[i]));
    }
    std::cout << "[INFO] paged_attention_hd256_splitk_f16 max_abs_diff=" << max_diff_f16
              << " vs_cpu=" << max_diff_cpu_f16 << "\n";
    assert(max_diff_f16 < 1e-3f);
    assert(max_diff_cpu_f16 < 1e-3f);

    // Q8_0: append raw k/v into contiguous q8 pool via launch_qk_norm_rope_and_append_kv_q8 (no norm/rope)
    // Per-block layout: [K scales | K int8][V scales | V int8]
    const std::uint32_t scale_region_bytes = kKH * kBlockSize * static_cast<std::uint32_t>(sizeof(half));
    const std::uint32_t kv_half_bytes = scale_region_bytes + kKH * kBlockSize * kHD;
    const std::uint32_t total_q8_bytes = kNumBlocks * 2U * kv_half_bytes;
    void* d_q8_base = nullptr;
    half *d_q_dummy = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr;
    std::vector<std::int32_t> pos_all(kSeqLen), slot_all(kSeqLen, 0);
    for (std::uint32_t t = 0; t < kSeqLen; ++t) pos_all[t] = static_cast<std::int32_t>(t);
    std::int32_t *d_pos_all = nullptr, *d_slot_all = nullptr;
    assert(cudaMalloc(&d_q8_base, total_q8_bytes) == cudaSuccess);
    assert(cudaMalloc(&d_q_dummy, static_cast<std::size_t>(kSeqLen) * kQH * kHD * sizeof(half)) == cudaSuccess);
    cudaMemset(d_q_dummy, 0, static_cast<std::size_t>(kSeqLen) * kQH * kHD * sizeof(half));
    assert(cudaMalloc(&d_k_raw, k_h.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_v_raw, v_h.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_pos_all, pos_all.size() * sizeof(std::int32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_slot_all, slot_all.size() * sizeof(std::int32_t)) == cudaSuccess);
    cudaMemcpy(d_k_raw, k_h.data(), k_h.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_raw, v_h.data(), v_h.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos_all, pos_all.data(), pos_all.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot_all, slot_all.data(), slot_all.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice);
    launch_qk_norm_rope_and_append_kv_q8(
        d_q_dummy, d_k_raw, d_v_raw, nullptr, nullptr, d_q8_base,
        d_pos_all, d_slot_all, d_bt, kSeqLen, kQH, kKH, kHD, kBlockSize, kNumBlocks,
        false, false, 10000.0f, 1e-6f, nullptr, nullptr, kv_half_bytes, scale_region_bytes);
    const cudaError_t q8_app_err = cudaDeviceSynchronize();
    if (q8_app_err != cudaSuccess) {
        std::cerr << "q8 append err: " << cudaGetErrorString(q8_app_err) << std::endl;
    }
    assert(q8_app_err == cudaSuccess);

    launch_paged_attention_q8(d_q, d_q8_base, d_bt, d_sl, d_pos, d_slot, d_out_ref,
                              1U, kQH, kKH, kHD, kBlockSize, kNumBlocks, inv_sqrt_d,
                              nullptr, nullptr, kv_half_bytes, scale_region_bytes, nullptr, 0U, false);
    launch_paged_attention_q8(d_q, d_q8_base, d_bt, d_sl, d_pos, d_slot, d_out_sk,
                              1U, kQH, kKH, kHD, kBlockSize, kNumBlocks, inv_sqrt_d,
                              nullptr, nullptr, kv_half_bytes, scale_region_bytes, d_partial, kSplits, true);
    assert(cudaDeviceSynchronize() == cudaSuccess);

    cudaMemcpy(out_ref.data(), d_out_ref, out_ref.size() * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_sk.data(), d_out_sk, out_sk.size() * sizeof(half), cudaMemcpyDeviceToHost);
    float max_diff_q8 = 0.0f;
    for (std::size_t i = 0; i < out_ref.size(); ++i) {
        max_diff_q8 = std::max(max_diff_q8, std::fabs(__half2float(out_ref[i]) - __half2float(out_sk[i])));
    }
    std::cout << "[INFO] paged_attention_hd256_splitk_q8 max_abs_diff=" << max_diff_q8 << "\n";
    assert(max_diff_q8 < 1e-3f);
    float max_diff_cpu_q8 = 0.0f;
    for (std::size_t i = 0; i < out_sk.size(); ++i) {
        max_diff_cpu_q8 = std::max(max_diff_cpu_q8, std::fabs(__half2float(out_sk[i]) - ref_cpu[i]));
    }
    std::cout << "[INFO] paged_attention_hd256_splitk_q8 vs_cpu=" << max_diff_cpu_q8 << "\n";
    assert(max_diff_cpu_q8 < 5e-3f);

    cudaFree(d_q8_base); cudaFree(d_q_dummy); cudaFree(d_k_raw); cudaFree(d_v_raw);
    cudaFree(d_pos_all); cudaFree(d_slot_all);
    cudaFree(d_q); cudaFree(d_kk); cudaFree(d_kv); cudaFree(d_out_ref); cudaFree(d_out_sk);
    cudaFree(d_bt); cudaFree(d_sl); cudaFree(d_pos); cudaFree(d_slot); cudaFree(d_partial);
    std::cout << "[PASS] test_paged_attention_hd256_splitk\n";
}

void test_gdn_prefill_chunked_parity() {
    constexpr std::uint32_t kConvK = 4U, kNK = 2U, kNV = 4U, kDim = 128U, kT = 48U;
    constexpr std::uint32_t kConvC = 2U * kNK * kDim + kNV * kDim;
    constexpr std::uint32_t kZ = kNV * kDim;
    const std::size_t conv_slot_f = kConvC * (kConvK - 1U);
    const std::size_t ssm_slot_f = static_cast<std::size_t>(kNV) * kDim * kDim;
    const std::size_t seq_stride_f = conv_slot_f + ssm_slot_f;

    std::vector<float> qkv_h(kT * kConvC), z_h(kT * kZ), alpha_h(kT * kNV), beta_h(kT * kNV);
    std::vector<float> conv_w(kConvC * kConvK), ssm_a(kNV), dt_bias(kNV), ssm_norm(kDim);
    for (std::size_t i = 0; i < qkv_h.size(); ++i) qkv_h[i] = 0.2f * std::sin(static_cast<float>(i) * 0.17f);
    for (std::size_t i = 0; i < z_h.size(); ++i) z_h[i] = 0.3f * std::cos(static_cast<float>(i) * 0.11f);
    for (std::size_t i = 0; i < alpha_h.size(); ++i) alpha_h[i] = 0.2f * std::sin(static_cast<float>(i) + 1.0f);
    for (std::size_t i = 0; i < beta_h.size(); ++i) beta_h[i] = 0.25f * std::cos(static_cast<float>(i) + 2.0f);
    for (std::size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = 0.15f * std::sin(static_cast<float>(i) * 0.05f);
    for (std::uint32_t hv = 0; hv < kNV; ++hv) { ssm_a[hv] = -0.05f - 0.03f * hv; dt_bias[hv] = 0.1f * hv; }
    for (std::uint32_t d = 0; d < kDim; ++d) ssm_norm[d] = 0.9f + 0.002f * d;

    std::vector<std::int32_t> slot_ids = {0};
    std::vector<float> ref_conv(conv_slot_f, 0.0f), ref_ssm(ssm_slot_f, 0.0f), ref_out;
    gdn_cpu_ref(1U, kT, kConvK, kNK, kNV, kDim,
                qkv_h, z_h, alpha_h, beta_h, conv_w, ssm_a, dt_bias, ssm_norm,
                slot_ids, ref_conv, ref_ssm, ref_out);

    auto to_half = [](const std::vector<float>& src) {
        std::vector<half> dst(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) dst[i] = __float2half_rn(src[i]);
        return dst;
    };
    const auto qkv_f16 = to_half(qkv_h), z_f16 = to_half(z_h);
    const auto alpha_f16 = to_half(alpha_h), beta_f16 = to_half(beta_h);

    half *d_qkv = nullptr, *d_z = nullptr, *d_alpha = nullptr, *d_beta = nullptr, *d_out = nullptr;
    float *d_conv_w = nullptr, *d_a = nullptr, *d_dt = nullptr, *d_norm = nullptr;
    float *d_pool = nullptr, *d_qkv_conv = nullptr, *d_attn_out = nullptr;
    std::int32_t* d_slots = nullptr;
    assert(cudaMalloc(&d_qkv, qkv_f16.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_z, z_f16.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_alpha, alpha_f16.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_beta, beta_f16.size() * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_out, kT * kZ * sizeof(half)) == cudaSuccess);
    assert(cudaMalloc(&d_conv_w, conv_w.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_a, ssm_a.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_dt, dt_bias.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_norm, ssm_norm.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_pool, seq_stride_f * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_qkv_conv, kT * kConvC * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_attn_out, kT * kZ * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_slots, sizeof(std::int32_t)) == cudaSuccess);

    cudaMemcpy(d_qkv, qkv_f16.data(), qkv_f16.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_z, z_f16.data(), z_f16.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_alpha, alpha_f16.data(), alpha_f16.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_beta, beta_f16.data(), beta_f16.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_conv_w, conv_w.data(), conv_w.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, ssm_a.data(), ssm_a.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dt, dt_bias.data(), dt_bias.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_norm, ssm_norm.data(), ssm_norm.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slots, slot_ids.data(), sizeof(std::int32_t), cudaMemcpyHostToDevice);

    // Run chunked: 16 + 16 + 10 + 4 + 2 = 48 (covers short T=2 tail chunk).
    cudaMemset(d_pool, 0, seq_stride_f * sizeof(float));
    const std::uint32_t chunks[] = {16U, 16U, 10U, 4U, 2U};
    std::uint32_t off = 0U;
    for (std::uint32_t c : chunks) {
        launch_gdn_conv1d_silu_f16(d_qkv + static_cast<std::size_t>(off) * kConvC,
                                   d_conv_w, d_pool, seq_stride_f, 0U, d_slots,
                                   d_qkv_conv + static_cast<std::size_t>(off) * kConvC,
                                   1U, c, kConvC, kConvK, nullptr);
        launch_gdn_recurrence_f16(d_qkv_conv + static_cast<std::size_t>(off) * kConvC,
                                  d_alpha + static_cast<std::size_t>(off) * kNV,
                                  d_beta + static_cast<std::size_t>(off) * kNV,
                                  d_a, d_dt, d_pool, seq_stride_f, conv_slot_f, d_slots,
                                  d_attn_out + static_cast<std::size_t>(off) * kZ,
                                  1U, c, kNK, kNV, kDim, kDim, 1e-6f, nullptr);
        launch_gdn_gated_rmsnorm_f16(d_attn_out + static_cast<std::size_t>(off) * kZ,
                                     d_norm, d_z + static_cast<std::size_t>(off) * kZ,
                                     d_out + static_cast<std::size_t>(off) * kZ,
                                     c, kNV, kDim, 1e-6f, nullptr);
        off += c;
    }
    assert(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<half> out_chunked(kT * kZ);
    std::vector<float> pool_chunked(seq_stride_f);
    cudaMemcpy(out_chunked.data(), d_out, out_chunked.size() * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(pool_chunked.data(), d_pool, pool_chunked.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_out = 0.0f, max_conv = 0.0f, max_ssm = 0.0f;
    for (std::size_t i = 0; i < out_chunked.size(); ++i)
        max_out = std::max(max_out, std::fabs(__half2float(out_chunked[i]) - ref_out[i]));
    for (std::size_t i = 0; i < conv_slot_f; ++i)
        max_conv = std::max(max_conv, std::fabs(pool_chunked[i] - ref_conv[i]));
    for (std::size_t i = 0; i < ssm_slot_f; ++i)
        max_ssm = std::max(max_ssm, std::fabs(pool_chunked[conv_slot_f + i] - ref_ssm[i]));
    std::cout << "[INFO] gdn_prefill_chunked_parity max_out=" << max_out
              << " max_conv=" << max_conv << " max_ssm=" << max_ssm << "\n";
    assert(max_out < 1e-4f && max_conv < 1e-5f && max_ssm < 1e-5f);

    cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_alpha); cudaFree(d_beta); cudaFree(d_out);
    cudaFree(d_conv_w); cudaFree(d_a); cudaFree(d_dt); cudaFree(d_norm);
    cudaFree(d_pool); cudaFree(d_qkv_conv); cudaFree(d_attn_out); cudaFree(d_slots);
    std::cout << "[PASS] test_gdn_prefill_chunked_parity\n";
}

} // namespace

int main() {
    run_gdn_case("gdn_decode_B1", 1U, 1U, /*check_snapshot_restore=*/false);
    run_gdn_case("gdn_decode_B4", 4U, 1U, /*check_snapshot_restore=*/false);
    run_gdn_case("gdn_prefill_T32", 1U, 32U, /*check_snapshot_restore=*/true);
    test_gdn_prefill_chunked_parity();
    test_partial_imrope_and_q_gate_hd256();
    test_paged_attention_hd256_splitk();
    std::cout << "ALL test_cuda_gdn PASSED\n";
    return 0;
}
