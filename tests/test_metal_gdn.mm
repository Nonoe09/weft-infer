#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "../backends/src/metal/metal_kernels_embedded.hpp"

namespace {

// Match constant structs in metal_kernels.metal
struct GdnConv1dParams {
    std::uint64_t seq_state_stride;
    std::uint64_t layer_conv_off;
    std::uint32_t num_seqs;
    std::uint32_t seq_len;
    std::uint32_t conv_channels;
    std::uint32_t conv_k;
};

struct GdnRecurrenceParams {
    std::uint64_t seq_state_stride;
    std::uint64_t layer_ssm_off;
    std::uint32_t num_seqs;
    std::uint32_t seq_len;
    std::uint32_t num_k_heads;
    std::uint32_t num_v_heads;
    std::uint32_t v_dim;
    float rms_eps;
};

struct GdnGatedNormParams {
    std::uint32_t num_tokens;
    std::uint32_t num_v_heads;
    std::uint32_t v_dim;
    float rms_eps;
};

struct GdnQGateParams {
    std::uint32_t num_tokens;
    std::uint32_t num_q_heads;
    std::uint32_t head_dim;
    std::uint32_t count;
};

struct QkNormPartialRopeParams {
    std::uint32_t num_tokens;
    std::uint32_t num_q_heads;
    std::uint32_t num_kv_heads;
    std::uint32_t head_dim;
    std::uint32_t rotary_dim;
    std::uint32_t block_size;
    std::uint32_t max_blocks_per_seq;
    std::uint32_t has_q_norm;
    std::uint32_t has_k_norm;
    std::uint32_t use_arena_kv;
    std::uint32_t arena_v_half_elems;
    std::uint32_t has_inv_freq;
    float rope_theta;
    float rms_eps;
};

struct PagedAttnParams {
    std::uint32_t num_tokens;
    std::uint32_t num_q_heads;
    std::uint32_t num_kv_heads;
    std::uint32_t head_dim;
    std::uint32_t block_size;
    std::uint32_t max_blocks_per_seq;
    float inv_sqrt_d;
    std::uint32_t use_arena_kv;
    std::uint32_t arena_v_half_elems;
    std::uint32_t pad0;
};

float fp16_bits_to_f32(std::uint16_t h) {
    _Float16 f = 0;
    std::memcpy(&f, &h, sizeof(f));
    return static_cast<float>(f);
}

std::uint16_t f32_to_fp16_bits(float v) {
    _Float16 f = static_cast<_Float16>(v);
    std::uint16_t h = 0;
    std::memcpy(&h, &f, sizeof(h));
    return h;
}

float f32_rt16(float v) { return fp16_bits_to_f32(f32_to_fp16_bits(v)); }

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
                const float xr = f32_rt16(x_t[c]);
                float acc = xr * cw[hist_k];
                for (std::uint32_t k = 0; k < hist_k; ++k) acc += cs[k] * cw[k];
                for (std::uint32_t k = 0; k + 1U < hist_k; ++k) cs[k] = cs[k + 1U];
                cs[hist_k - 1U] = xr;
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
                const float bv = 1.0f / (1.0f + std::exp(-f32_rt16(beta_in[tok * n_v + hv])));
                const float ab = f32_rt16(alpha_in[tok * n_v + hv]) + dt_bias[hv];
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
                    const float zj = f32_rt16(z_in[tok * z_dim + hv * dim + j]);
                    const float normed = o_head[j] * inv_rms * ssm_norm[j];
                    out_f32[tok * z_dim + hv * dim + j] = normed * (zj / (1.0f + std::exp(-zj)));
                }
            }
        }
    }
}

struct MetalCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLComputePipelineState> pso_conv = nil;
    id<MTLComputePipelineState> pso_rec128 = nil;
    id<MTLComputePipelineState> pso_rec64 = nil;
    id<MTLComputePipelineState> pso_norm = nil;
    id<MTLComputePipelineState> pso_deint = nil;
    id<MTLComputePipelineState> pso_gate = nil;
    id<MTLComputePipelineState> pso_partial_rope = nil;
    id<MTLComputePipelineState> pso_attn = nil;

    bool init() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        queue = [dev newCommandQueue];
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:udf::backends::detail::kMetalKernelsSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::cerr << "Metal shader compile failed: "
                      << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
            return false;
        }
        auto mk = [&](NSString* name, __strong id<MTLComputePipelineState>& out) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) return false;
            NSError* pe = nil;
            out = [dev newComputePipelineStateWithFunction:fn error:&pe];
            return out != nil;
        };
        return mk(@"udf_gdn_conv1d_silu_f16", pso_conv) &&
               mk(@"udf_gdn_recurrence_vtile32_k128", pso_rec128) &&
               mk(@"udf_gdn_recurrence_vtile32_k64", pso_rec64) &&
               mk(@"udf_gdn_gated_rmsnorm_f16", pso_norm) &&
               mk(@"udf_gdn_deinterleave_q_gate_f16", pso_deint) &&
               mk(@"udf_apply_attn_output_gate_f16", pso_gate) &&
               mk(@"udf_qk_norm_partial_imrope_append_kv_f16", pso_partial_rope) &&
               mk(@"udf_paged_attention_f16", pso_attn);
    }

    id<MTLBuffer> make_buf(const void* data, std::size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(bytes, 16)
                                           options:MTLResourceStorageModeShared];
        if (data && bytes > 0) std::memcpy(b.contents, data, bytes);
        return b;
    }
};

std::vector<std::uint16_t> to_f16_vec(const std::vector<float>& src) {
    std::vector<std::uint16_t> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_fp16_bits(src[i]);
    return dst;
}

void run_gdn_case(MetalCtx& ctx, const char* name,
                  std::uint32_t num_seqs, std::uint32_t seq_len,
                  const std::vector<std::uint32_t>& chunks,
                  std::uint32_t dim, bool check_snapshot_restore) {
    constexpr std::uint32_t kConvK = 4U, kNK = 2U, kNV = 4U;
    const std::uint32_t conv_c = 2U * kNK * dim + kNV * dim;
    const std::uint32_t z_dim = kNV * dim;
    const std::uint32_t total_tok = num_seqs * seq_len;
    const std::uint32_t max_slots = std::max<std::uint32_t>(4U, num_seqs);

    std::vector<float> qkv_h(total_tok * conv_c), z_h(total_tok * z_dim);
    std::vector<float> alpha_h(total_tok * kNV), beta_h(total_tok * kNV);
    std::vector<float> conv_w(conv_c * kConvK), ssm_a(kNV), dt_bias(kNV), ssm_norm(dim);
    for (std::size_t i = 0; i < qkv_h.size(); ++i) qkv_h[i] = 0.2f * std::sin(static_cast<float>(i) * 0.17f);
    for (std::size_t i = 0; i < z_h.size(); ++i) z_h[i] = 0.3f * std::cos(static_cast<float>(i) * 0.11f);
    for (std::size_t i = 0; i < alpha_h.size(); ++i) alpha_h[i] = 0.2f * std::sin(static_cast<float>(i) + 1.0f);
    for (std::size_t i = 0; i < beta_h.size(); ++i) beta_h[i] = 0.25f * std::cos(static_cast<float>(i) + 2.0f);
    for (std::size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = 0.15f * std::sin(static_cast<float>(i) * 0.05f);
    for (std::uint32_t hv = 0; hv < kNV; ++hv) { ssm_a[hv] = -0.05f - 0.03f * hv; dt_bias[hv] = 0.1f * hv; }
    for (std::uint32_t d = 0; d < dim; ++d) ssm_norm[d] = 0.9f + 0.002f * d;

    std::vector<std::int32_t> slot_ids(num_seqs);
    for (std::uint32_t b = 0; b < num_seqs; ++b) slot_ids[b] = static_cast<std::int32_t>(b);

    const std::size_t conv_slot_f = conv_c * (kConvK - 1U);
    const std::size_t ssm_slot_f = static_cast<std::size_t>(kNV) * dim * dim;
    const std::size_t seq_stride_f = conv_slot_f + ssm_slot_f;

    std::vector<float> ref_conv(max_slots * conv_slot_f, 0.0f);
    std::vector<float> ref_ssm(max_slots * ssm_slot_f, 0.0f);
    std::vector<float> ref_out;
    gdn_cpu_ref(num_seqs, seq_len, kConvK, kNK, kNV, dim,
                qkv_h, z_h, alpha_h, beta_h, conv_w, ssm_a, dt_bias, ssm_norm,
                slot_ids, ref_conv, ref_ssm, ref_out);

    const auto qkv_f16 = to_f16_vec(qkv_h), z_f16 = to_f16_vec(z_h);
    const auto alpha_f16 = to_f16_vec(alpha_h), beta_f16 = to_f16_vec(beta_h);

    auto b_qkv = ctx.make_buf(qkv_f16.data(), qkv_f16.size() * 2);
    auto b_z = ctx.make_buf(z_f16.data(), z_f16.size() * 2);
    auto b_alpha = ctx.make_buf(alpha_f16.data(), alpha_f16.size() * 2);
    auto b_beta = ctx.make_buf(beta_f16.data(), beta_f16.size() * 2);
    auto b_conv_w = ctx.make_buf(conv_w.data(), conv_w.size() * 4);
    auto b_a = ctx.make_buf(ssm_a.data(), ssm_a.size() * 4);
    auto b_dt = ctx.make_buf(dt_bias.data(), dt_bias.size() * 4);
    auto b_norm = ctx.make_buf(ssm_norm.data(), ssm_norm.size() * 4);
    auto b_slots = ctx.make_buf(slot_ids.data(), slot_ids.size() * 4);
    auto b_pool = ctx.make_buf(nullptr, max_slots * seq_stride_f * 4);
    std::memset(b_pool.contents, 0, max_slots * seq_stride_f * 4);
    auto b_qkv_conv = ctx.make_buf(nullptr, total_tok * conv_c * 4);
    auto b_attn_out = ctx.make_buf(nullptr, total_tok * z_dim * 4);
    auto b_out = ctx.make_buf(nullptr, total_tok * z_dim * 2);

    auto dispatch_chunk = [&](std::uint32_t tok_off, std::uint32_t c_len) {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        GdnConv1dParams cp{seq_stride_f, 0, num_seqs, c_len, conv_c, kConvK};
        [enc setComputePipelineState:ctx.pso_conv];
        [enc setBuffer:b_qkv offset:static_cast<NSUInteger>(tok_off) * conv_c * 2 atIndex:0];
        [enc setBuffer:b_conv_w offset:0 atIndex:1];
        [enc setBuffer:b_pool offset:0 atIndex:2];
        [enc setBuffer:b_slots offset:0 atIndex:3];
        [enc setBuffer:b_qkv_conv offset:static_cast<NSUInteger>(tok_off) * conv_c * 4 atIndex:4];
        [enc setBytes:&cp length:sizeof(cp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(conv_c, num_seqs, 1)
               threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256, conv_c), 1, 1)];

        id<MTLComputePipelineState> rec_pso = (dim == 64U) ? ctx.pso_rec64 : ctx.pso_rec128;
        GdnRecurrenceParams rp{seq_stride_f, conv_slot_f, num_seqs, c_len, kNK, kNV, dim, 1e-6f};
        const std::uint32_t tiles = kNV * (dim / 32U);
        [enc setComputePipelineState:rec_pso];
        [enc setBuffer:b_qkv_conv offset:static_cast<NSUInteger>(tok_off) * conv_c * 4 atIndex:0];
        [enc setBuffer:b_alpha offset:static_cast<NSUInteger>(tok_off) * kNV * 2 atIndex:1];
        [enc setBuffer:b_beta offset:static_cast<NSUInteger>(tok_off) * kNV * 2 atIndex:2];
        [enc setBuffer:b_a offset:0 atIndex:3];
        [enc setBuffer:b_dt offset:0 atIndex:4];
        [enc setBuffer:b_pool offset:0 atIndex:5];
        [enc setBuffer:b_slots offset:0 atIndex:6];
        [enc setBuffer:b_attn_out offset:static_cast<NSUInteger>(tok_off) * z_dim * 4 atIndex:7];
        [enc setBytes:&rp length:sizeof(rp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(tiles, num_seqs, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        GdnGatedNormParams np{num_seqs * c_len, kNV, dim, 1e-6f};
        [enc setComputePipelineState:ctx.pso_norm];
        [enc setBuffer:b_attn_out offset:static_cast<NSUInteger>(tok_off) * z_dim * 4 atIndex:0];
        [enc setBuffer:b_norm offset:0 atIndex:1];
        [enc setBuffer:b_z offset:static_cast<NSUInteger>(tok_off) * z_dim * 2 atIndex:2];
        [enc setBuffer:b_out offset:static_cast<NSUInteger>(tok_off) * z_dim * 2 atIndex:3];
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kNV, num_seqs * c_len, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    };

    std::uint32_t off = 0;
    for (std::uint32_t c : chunks) {
        dispatch_chunk(off, c);
        off += c;
    }

    const auto* got_out = static_cast<const std::uint16_t*>(b_out.contents);
    const auto* got_pool = static_cast<const float*>(b_pool.contents);
    float max_out = 0.0f, max_conv = 0.0f, max_ssm = 0.0f;
    for (std::size_t i = 0; i < ref_out.size(); ++i) {
        max_out = std::max(max_out, std::fabs(fp16_bits_to_f32(got_out[i]) - ref_out[i]));
    }
    for (std::uint32_t b = 0; b < num_seqs; ++b) {
        const float* p = got_pool + static_cast<std::size_t>(b) * seq_stride_f;
        for (std::size_t i = 0; i < conv_slot_f; ++i)
            max_conv = std::max(max_conv, std::fabs(p[i] - ref_conv[b * conv_slot_f + i]));
        for (std::size_t i = 0; i < ssm_slot_f; ++i)
            max_ssm = std::max(max_ssm, std::fabs(p[conv_slot_f + i] - ref_ssm[b * ssm_slot_f + i]));
    }
    std::cout << "[INFO] " << name << " max_out=" << max_out
              << " max_conv=" << max_conv << " max_ssm=" << max_ssm << "\n";
    assert(max_out < 1e-3f && max_conv < 1e-4f && max_ssm < 1e-4f);

    if (check_snapshot_restore) {
        std::vector<float> snap(seq_stride_f);
        std::memcpy(snap.data(), b_pool.contents, seq_stride_f * sizeof(float));
        dispatch_chunk(0U, 1U);
        std::vector<std::uint16_t> out_a(z_dim);
        std::memcpy(out_a.data(), b_out.contents, z_dim * 2);
        std::memset(b_pool.contents, 0, seq_stride_f * sizeof(float));
        std::memcpy(b_pool.contents, snap.data(), seq_stride_f * sizeof(float));
        dispatch_chunk(0U, 1U);
        std::vector<std::uint16_t> out_b(z_dim);
        std::memcpy(out_b.data(), b_out.contents, z_dim * 2);
        assert(std::memcmp(out_a.data(), out_b.data(), z_dim * 2) == 0);
        std::cout << "[PASS] " << name << " snapshot_restore_bit_exact\n";
    }
    std::cout << "[PASS] " << name << "\n";
}

void test_partial_imrope_q_gate_hd256(MetalCtx& ctx) {
    constexpr std::uint32_t kT = 4U, kQH = 4U, kKH = 2U, kHD = 256U, kRD = 64U;
    std::vector<float> q_full_f(kT * kQH * 2U * kHD), k_f(kT * kKH * kHD);
    std::vector<float> qn(kHD, 1.1f), kn(kHD, 0.9f);
    std::vector<std::int32_t> pos = {0, 3, 17, 511}, slots(kT, 0), bt(64, 0);
    for (std::size_t i = 0; i < q_full_f.size(); ++i) q_full_f[i] = 0.2f * std::sin(static_cast<float>(i) * 0.07f);
    for (std::size_t i = 0; i < k_f.size(); ++i) k_f[i] = 0.2f * std::cos(static_cast<float>(i) * 0.09f);
    const auto q_full_h = to_f16_vec(q_full_f), k_h = to_f16_vec(k_f);

    auto b_qf = ctx.make_buf(q_full_h.data(), q_full_h.size() * 2);
    auto b_q = ctx.make_buf(nullptr, kT * kQH * kHD * 2);
    auto b_g = ctx.make_buf(nullptr, kT * kQH * kHD * 2);
    auto b_k = ctx.make_buf(k_h.data(), k_h.size() * 2);
    auto b_qn = ctx.make_buf(qn.data(), qn.size() * 4);
    auto b_kn = ctx.make_buf(kn.data(), kn.size() * 4);
    auto b_pos = ctx.make_buf(pos.data(), pos.size() * 4);
    auto b_slots = ctx.make_buf(slots.data(), slots.size() * 4);
    auto b_bt = ctx.make_buf(bt.data(), bt.size() * 4);
    auto b_dummy = ctx.make_buf(nullptr, 64);

    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    GdnQGateParams qp{kT, kQH, kHD, kT * kQH * kHD};
    [enc setComputePipelineState:ctx.pso_deint];
    [enc setBuffer:b_qf offset:0 atIndex:0];
    [enc setBuffer:b_q offset:0 atIndex:1];
    [enc setBuffer:b_g offset:0 atIndex:2];
    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(kT * kQH, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    QkNormPartialRopeParams rp{kT, kQH, kKH, kHD, kRD, 16U, 64U, 1U, 1U, 0U, 0U, 0U, 10000000.0f, 1e-6f};
    [enc setComputePipelineState:ctx.pso_partial_rope];
    [enc setBuffer:b_q offset:0 atIndex:0];
    [enc setBuffer:b_k offset:0 atIndex:1];
    [enc setBuffer:b_dummy offset:0 atIndex:2];
    [enc setBuffer:b_qn offset:0 atIndex:3];
    [enc setBuffer:b_kn offset:0 atIndex:4];
    [enc setBuffer:b_dummy offset:0 atIndex:5];
    [enc setBuffer:b_dummy offset:0 atIndex:6];
    [enc setBuffer:b_pos offset:0 atIndex:7];
    [enc setBuffer:b_slots offset:0 atIndex:8];
    [enc setBuffer:b_bt offset:0 atIndex:9];
    [enc setBytes:&rp length:sizeof(rp) atIndex:10];
    [enc setBuffer:b_dummy offset:0 atIndex:11];
    [enc setBuffer:b_dummy offset:0 atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(kQH + kKH, kT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:ctx.pso_gate];
    [enc setBuffer:b_q offset:0 atIndex:0];
    [enc setBuffer:b_g offset:0 atIndex:1];
    [enc setBytes:&qp length:sizeof(qp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(qp.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    const auto* got = static_cast<const std::uint16_t*>(b_q.contents);
    float max_diff = 0.0f;
    for (std::uint32_t t = 0; t < kT; ++t) {
        for (std::uint32_t h = 0; h < kQH; ++h) {
            std::vector<float> qv(kHD), gv(kHD);
            const std::size_t sb = (static_cast<std::size_t>(t) * kQH + h) * 2U * kHD;
            double ss = 0.0;
            for (std::uint32_t d = 0; d < kHD; ++d) {
                qv[d] = fp16_bits_to_f32(q_full_h[sb + d]);
                gv[d] = fp16_bits_to_f32(q_full_h[sb + kHD + d]);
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
                const float ref = qv[d] * (1.0f / (1.0f + std::exp(-gv[d])));
                max_diff = std::max(max_diff, std::fabs(fp16_bits_to_f32(got[(t * kQH + h) * kHD + d]) - ref));
            }
        }
    }
    std::cout << "[INFO] metal_partial_imrope_q_gate_hd256 max_abs_diff=" << max_diff << "\n";
    assert(max_diff < 1e-3f);
    std::cout << "[PASS] metal_partial_imrope_q_gate_hd256\n";
}

void test_paged_attention_hd256(MetalCtx& ctx) {
    constexpr std::uint32_t kQH = 16U, kKH = 4U, kHD = 256U, kBS = 16U, kSeqLen = 512U;
    constexpr std::uint32_t kNumBlks = kSeqLen / kBS;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHD));
    std::vector<float> q_f(kQH * kHD), k_f(kSeqLen * kKH * kHD), v_f(kSeqLen * kKH * kHD);
    for (std::size_t i = 0; i < q_f.size(); ++i) q_f[i] = 0.15f * std::sin(static_cast<float>(i) * 0.13f);
    for (std::size_t i = 0; i < k_f.size(); ++i) k_f[i] = 0.12f * std::cos(static_cast<float>(i) * 0.03f);
    for (std::size_t i = 0; i < v_f.size(); ++i) v_f[i] = 0.12f * std::sin(static_cast<float>(i) * 0.05f);
    const auto q_h = to_f16_vec(q_f), k_h = to_f16_vec(k_f), v_h = to_f16_vec(v_f);

    std::vector<std::int32_t> bt(kNumBlks), seq_lens = {static_cast<std::int32_t>(kSeqLen)};
    std::vector<std::int32_t> pos = {static_cast<std::int32_t>(kSeqLen - 1U)}, slots = {0};
    for (std::uint32_t b = 0; b < kNumBlks; ++b) bt[b] = static_cast<std::int32_t>(b);

    auto b_q = ctx.make_buf(q_h.data(), q_h.size() * 2);
    auto b_k = ctx.make_buf(k_h.data(), k_h.size() * 2);
    auto b_v = ctx.make_buf(v_h.data(), v_h.size() * 2);
    auto b_bt = ctx.make_buf(bt.data(), bt.size() * 4);
    auto b_sl = ctx.make_buf(seq_lens.data(), 4);
    auto b_pos = ctx.make_buf(pos.data(), 4);
    auto b_slots = ctx.make_buf(slots.data(), 4);
    auto b_out = ctx.make_buf(nullptr, q_h.size() * 2);
    auto b_dummy = ctx.make_buf(nullptr, 64);

    PagedAttnParams p{1U, kQH, kKH, kHD, kBS, kNumBlks, inv_sqrt_d, 0U, 0U, 0U};
    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:ctx.pso_attn];
    [enc setBuffer:b_q offset:0 atIndex:0];
    [enc setBuffer:b_k offset:0 atIndex:1];
    [enc setBuffer:b_v offset:0 atIndex:2];
    [enc setBuffer:b_bt offset:0 atIndex:3];
    [enc setBuffer:b_sl offset:0 atIndex:4];
    [enc setBuffer:b_pos offset:0 atIndex:5];
    [enc setBuffer:b_slots offset:0 atIndex:6];
    [enc setBuffer:b_out offset:0 atIndex:7];
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    [enc setBuffer:b_dummy offset:0 atIndex:9];
    [enc setBuffer:b_sl offset:0 atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(kQH, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    const auto* got = static_cast<const std::uint16_t*>(b_out.contents);
    float max_diff = 0.0f;
    for (std::uint32_t qh = 0; qh < kQH; ++qh) {
        const std::uint32_t kh = qh / (kQH / kKH);
        std::vector<float> scores(kSeqLen);
        float ms = -1e38f;
        for (std::uint32_t t = 0; t < kSeqLen; ++t) {
            float dot = 0.0f;
            for (std::uint32_t d = 0; d < kHD; ++d) {
                dot += fp16_bits_to_f32(q_h[qh * kHD + d]) *
                       fp16_bits_to_f32(k_h[(t * kKH + kh) * kHD + d]);
            }
            scores[t] = dot * inv_sqrt_d;
            ms = std::max(ms, scores[t]);
        }
        double denom = 0.0;
        for (std::uint32_t t = 0; t < kSeqLen; ++t) { scores[t] = std::exp(scores[t] - ms); denom += scores[t]; }
        const float inv_d = static_cast<float>(1.0 / denom);
        for (std::uint32_t d = 0; d < kHD; ++d) {
            double acc = 0.0;
            for (std::uint32_t t = 0; t < kSeqLen; ++t) acc += scores[t] * fp16_bits_to_f32(v_h[(t * kKH + kh) * kHD + d]);
            max_diff = std::max(max_diff, std::fabs(fp16_bits_to_f32(got[qh * kHD + d]) - static_cast<float>(acc) * inv_d));
        }
    }
    std::cout << "[INFO] metal_paged_attention_hd256 vs_cpu=" << max_diff << "\n";
    assert(max_diff < 1e-3f);
    std::cout << "[PASS] metal_paged_attention_hd256\n";
}

} // namespace

int main() {
    @autoreleasepool {
        MetalCtx ctx;
        if (!ctx.init()) {
            std::cerr << "[FAIL] MetalCtx init failed\n";
            return 1;
        }
        run_gdn_case(ctx, "metal_gdn_decode_B1", 1U, 1U, {1U}, 128U, false);
        run_gdn_case(ctx, "metal_gdn_decode_B4", 4U, 1U, {1U}, 128U, false);
        run_gdn_case(ctx, "metal_gdn_prefill_chunked_parity", 1U, 48U, {16U, 16U, 10U, 4U, 2U}, 128U, true);
        run_gdn_case(ctx, "metal_gdn_k64_chunked", 1U, 16U, {10U, 6U}, 64U, false);
        test_partial_imrope_q_gate_hd256(ctx);
        test_paged_attention_hd256(ctx);
        std::cout << "ALL test_metal_gdn PASSED\n";
    }
    return 0;
}
