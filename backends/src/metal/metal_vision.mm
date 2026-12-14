#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "metal_kernels_embedded.hpp"
#include "udf/backends/vision_runtime.hpp"

namespace udf::backends {

namespace {

struct VisionGemmParams {
    std::uint32_t m;
    std::uint32_t n;
    std::uint32_t k;
    std::uint32_t has_bias;
};

struct VisionNormParams {
    std::uint32_t rows;
    std::uint32_t hidden;
    float eps;
    std::uint32_t pad0;
};

struct VisionRopeParams {
    std::uint32_t n_tokens;
    std::uint32_t heads;
    std::uint32_t head_dim;
    std::uint32_t pad0;
};

struct VisionReorderParams {
    std::uint32_t rows;
    std::uint32_t elems;
    std::uint32_t unit;
    std::uint32_t pad0;
};

struct VisionAttnParams {
    std::uint32_t n_tokens;
    std::uint32_t heads;
    std::uint32_t head_dim;
    std::uint32_t cu_len;
};

struct MetalVisionLayer {
    __strong id<MTLBuffer> q = nil;
    __strong id<MTLBuffer> k = nil;
    __strong id<MTLBuffer> v = nil;
    __strong id<MTLBuffer> o = nil;
    __strong id<MTLBuffer> bq = nil;
    __strong id<MTLBuffer> bk = nil;
    __strong id<MTLBuffer> bv = nil;
    __strong id<MTLBuffer> bo = nil;
    __strong id<MTLBuffer> gate = nil;
    __strong id<MTLBuffer> up = nil;
    __strong id<MTLBuffer> down = nil;
    __strong id<MTLBuffer> bg = nil;
    __strong id<MTLBuffer> bu = nil;
    __strong id<MTLBuffer> bd = nil;
    __strong id<MTLBuffer> ln1 = nil;
    __strong id<MTLBuffer> ln2 = nil;
};

class MetalVisionRuntime final : public core::IVisionRuntime {
public:
    ~MetalVisionRuntime() override { release(); }

    const char* name() const noexcept override { return "metal"; }

    core::Status load(const core::VisionModel& model) override {
        @autoreleasepool {
            release();
            if (!model.is_valid()) return core::Status::InvalidArgument("Invalid vision model");
            dev_ = MTLCreateSystemDefaultDevice();
            if (!dev_) return core::Status::NotSupported("Metal device unavailable");
            queue_ = [dev_ newCommandQueue];
            if (!queue_) return fail_release("Failed to create Metal command queue");
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:detail::kMetalKernelsSource];
            lib_ = [dev_ newLibraryWithSource:src options:nil error:&err];
            if (!lib_) {
                std::string msg = "Failed to compile Metal vision kernels";
                if (err) msg += std::string(": ") + err.localizedDescription.UTF8String;
                return fail_release(msg.c_str());
            }
            pso_gemm_ = make_pso("udf_vision_gemm_f32_f16", err);
            pso_norm_ = make_pso("udf_vision_rmsnorm", err);
            pso_swiglu_ = make_pso("udf_vision_swiglu", err);
            pso_gelu_ = make_pso("udf_vision_gelu", err);
            pso_add_ = make_pso("udf_vision_add", err);
            pso_rope_ = make_pso("udf_vision_rope2d", err);
            pso_reorder_fwd_ = make_pso("udf_vision_reorder_fwd", err);
            pso_reorder_rev_ = make_pso("udf_vision_reorder_rev", err);
            pso_attn_ = make_pso("udf_vision_attention", err);
            if (!pso_gemm_ || !pso_norm_ || !pso_swiglu_ || !pso_gelu_ || !pso_add_ ||
                !pso_rope_ || !pso_reorder_fwd_ || !pso_reorder_rev_ || !pso_attn_) {
                return fail_release("Failed to create Metal vision pipelines");
            }
            dummy_ = [dev_ newBufferWithLength:64 options:MTLResourceStorageModeShared];
            patch_w_ = upload_matrix(model.patch_w);
            post_ln_ = upload_vec(model.post_ln_w);
            mm0_w_ = upload_matrix(model.mm0_w);
            mm0_b_ = upload_vec(model.mm0_b);
            mm2_w_ = upload_matrix(model.mm2_w);
            mm2_b_ = upload_vec(model.mm2_b);
            if (!patch_w_ || !post_ln_ || !mm0_w_ || !mm0_b_ || !mm2_w_ || !mm2_b_) {
                return fail_release("Failed to upload Metal vision merger weights");
            }
            layers_.resize(model.layers.size());
            for (std::size_t i = 0; i < model.layers.size(); ++i) {
                const auto& s = model.layers[i];
                auto& d = layers_[i];
                d.q = upload_matrix(s.attn_q_w);
                d.k = upload_matrix(s.attn_k_w);
                d.v = upload_matrix(s.attn_v_w);
                d.o = upload_matrix(s.attn_out_w);
                d.bq = upload_vec(s.attn_q_b);
                d.bk = upload_vec(s.attn_k_b);
                d.bv = upload_vec(s.attn_v_b);
                d.bo = upload_vec(s.attn_out_b);
                d.gate = upload_matrix(s.ffn_gate_w);
                d.up = upload_matrix(s.ffn_up_w);
                d.down = upload_matrix(s.ffn_down_w);
                d.bg = upload_vec(s.ffn_gate_b);
                d.bu = upload_vec(s.ffn_up_b);
                d.bd = upload_vec(s.ffn_down_b);
                d.ln1 = upload_vec(s.ln1_w);
                d.ln2 = upload_vec(s.ln2_w);
                if (!d.q || !d.k || !d.v || !d.o || !d.gate || !d.up || !d.down || !d.bq ||
                    !d.bk || !d.bv || !d.bo || !d.bg || !d.bu || !d.bd || !d.ln1 || !d.ln2) {
                    return fail_release("Failed to upload Metal vision layer weights");
                }
            }
            return core::Status::Ok();
        }
    }

    void release() override {
        @autoreleasepool {
            layers_.clear();
            patch_w_ = nil;
            post_ln_ = nil;
            mm0_w_ = nil;
            mm0_b_ = nil;
            mm2_w_ = nil;
            mm2_b_ = nil;
            dummy_ = nil;
            pso_gemm_ = nil;
            pso_norm_ = nil;
            pso_swiglu_ = nil;
            pso_gelu_ = nil;
            pso_add_ = nil;
            pso_rope_ = nil;
            pso_reorder_fwd_ = nil;
            pso_reorder_rev_ = nil;
            pso_attn_ = nil;
            lib_ = nil;
            queue_ = nil;
            dev_ = nil;
        }
        weight_bytes_ = 0;
        peak_bytes_ = 0;
    }

    std::uint64_t device_bytes() const noexcept override { return weight_bytes_; }
    std::uint64_t peak_device_bytes() const noexcept override { return peak_bytes_; }

    core::Status encode(const core::VisionModel& model, const core::VisionImageInput& input,
                        std::vector<float>& out_features) override {
        @autoreleasepool {
            const core::VisionConfig& cfg = model.cfg;
            const std::uint32_t H = cfg.hidden_size;
            const std::uint32_t heads = cfg.num_heads;
            const std::uint32_t hd = H / heads;
            if (hd == 0 || hd > 128U || (H % heads) != 0U) {
                return core::Status::NotSupported("Metal vision runtime requires head_dim <= 128");
            }
            if (!dev_ || !queue_) return core::Status::NotSupported("Metal vision runtime not loaded");
            const std::uint32_t n = input.grid.t * input.grid.h * input.grid.w;
            const std::uint32_t unit = cfg.merge_unit();
            if (n == 0 || (n % unit) != 0U) {
                return core::Status::InvalidArgument("Invalid image patch grid");
            }
            const std::uint32_t units = n / unit;
            const core::VisionLayout lay = core::build_vision_layout(cfg, input.grid);
            if (lay.window_index.size() != units) {
                return core::Status::InternalError("Vision layout mismatch");
            }
            NSMutableArray<id<MTLBuffer>>* tmps = [NSMutableArray array];
            std::uint64_t tmp_bytes = 0;
            auto alloc = [&](std::size_t bytes) -> id<MTLBuffer> {
                if (bytes == 0) bytes = 16;
                id<MTLBuffer> b = [dev_ newBufferWithLength:bytes
                                                    options:MTLResourceStorageModeShared];
                if (b) {
                    [tmps addObject:b];
                    tmp_bytes += bytes;
                    if (weight_bytes_ + tmp_bytes > peak_bytes_) peak_bytes_ = weight_bytes_ + tmp_bytes;
                }
                return b;
            };
            auto make_input = [&](const void* src, std::size_t bytes) -> id<MTLBuffer> {
                id<MTLBuffer> b = alloc(bytes);
                if (b && src && bytes > 0) std::memcpy(b.contents, src, bytes);
                return b;
            };
            const std::uint32_t inter = cfg.intermediate_size;
            const std::uint32_t merged_in = unit * H;
            const std::uint32_t out_hidden = cfg.out_hidden_size;
            const std::uint32_t kpatch = 3U * cfg.patch_size * cfg.patch_size;
            id<MTLBuffer> d_patch_in =
                make_input(input.patches.data(), input.patches.size() * sizeof(float));
            id<MTLBuffer> d_win = make_input(lay.window_index.data(),
                                             lay.window_index.size() * sizeof(std::uint32_t));
            id<MTLBuffer> d_rev = make_input(lay.reverse_index.data(),
                                             lay.reverse_index.size() * sizeof(std::uint32_t));
            id<MTLBuffer> d_cu = make_input(lay.cu_seqlens.data(),
                                            lay.cu_seqlens.size() * sizeof(std::uint32_t));
            id<MTLBuffer> d_cuwin = make_input(lay.cu_window_seqlens.data(),
                                               lay.cu_window_seqlens.size() * sizeof(std::uint32_t));
            id<MTLBuffer> d_freq = make_input(lay.rope_freqs.data(),
                                              lay.rope_freqs.size() * sizeof(float));
            const std::size_t nh_bytes = static_cast<std::size_t>(n) * H * sizeof(float);
            const std::size_t ni_bytes = static_cast<std::size_t>(n) * inter * sizeof(float);
            id<MTLBuffer> d_x = alloc(nh_bytes);
            id<MTLBuffer> d_emb = alloc(nh_bytes);
            id<MTLBuffer> d_xin = alloc(nh_bytes);
            id<MTLBuffer> d_norm = alloc(nh_bytes);
            id<MTLBuffer> d_q = alloc(nh_bytes);
            id<MTLBuffer> d_k = alloc(nh_bytes);
            id<MTLBuffer> d_v = alloc(nh_bytes);
            id<MTLBuffer> d_attn = alloc(nh_bytes);
            id<MTLBuffer> d_proj = alloc(nh_bytes);
            id<MTLBuffer> d_gate = alloc(ni_bytes);
            id<MTLBuffer> d_up = alloc(ni_bytes);
            id<MTLBuffer> d_act = alloc(ni_bytes);
            id<MTLBuffer> d_down = alloc(nh_bytes);
            id<MTLBuffer> d_a = alloc(static_cast<std::size_t>(units) * merged_in * sizeof(float));
            id<MTLBuffer> d_wout =
                alloc(static_cast<std::size_t>(units) * out_hidden * sizeof(float));
            id<MTLBuffer> d_out =
                alloc(static_cast<std::size_t>(units) * out_hidden * sizeof(float));
            if (!d_patch_in || !d_win || !d_rev || !d_cu || !d_cuwin || !d_freq || !d_x ||
                !d_emb || !d_xin || !d_norm || !d_q || !d_k || !d_v || !d_attn || !d_proj ||
                !d_gate || !d_up || !d_act || !d_down || !d_a || !d_wout || !d_out) {
                return core::Status::InternalError("Metal vision workspace allocation failed");
            }
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            if (!cb) return core::Status::InternalError("Metal command buffer failed");
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return core::Status::InternalError("Metal encoder failed");
            auto gemm = [&](id<MTLBuffer> a, id<MTLBuffer> w, id<MTLBuffer> bias, id<MTLBuffer> c,
                            std::uint32_t m, std::uint32_t nn, std::uint32_t kk) {
                VisionGemmParams p{m, nn, kk, bias ? 1U : 0U};
                [enc setComputePipelineState:pso_gemm_];
                [enc setBuffer:a offset:0 atIndex:0];
                [enc setBuffer:w offset:0 atIndex:1];
                [enc setBuffer:(bias ? bias : dummy_) offset:0 atIndex:2];
                [enc setBuffer:c offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((nn + 63U) / 64U, (m + 63U) / 64U, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            };
            auto rmsnorm = [&](id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> out, std::uint32_t rows) {
                VisionNormParams p{rows, H, cfg.eps, 0U};
                [enc setComputePipelineState:pso_norm_];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:w offset:0 atIndex:1];
                [enc setBuffer:out offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };
            auto add_inplace = [&](id<MTLBuffer> a, id<MTLBuffer> b, std::uint32_t count) {
                [enc setComputePipelineState:pso_add_];
                [enc setBuffer:a offset:0 atIndex:0];
                [enc setBuffer:b offset:0 atIndex:1];
                [enc setBytes:&count length:sizeof(count) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            gemm(d_patch_in, patch_w_, nil, d_xin, n, H, kpatch);
            {
                VisionReorderParams p{n, H, unit, 0U};
                const std::size_t total = static_cast<std::size_t>(n) * H;
                [enc setComputePipelineState:pso_reorder_fwd_];
                [enc setBuffer:d_xin offset:0 atIndex:0];
                [enc setBuffer:d_win offset:0 atIndex:1];
                [enc setBuffer:d_x offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(total, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            const std::uint32_t nh_count = n * H;
            const std::uint32_t ni_count = n * inter;
            for (std::uint32_t li = 0; li < layers_.size(); ++li) {
                const auto& lw = layers_[li];
                rmsnorm(d_x, lw.ln1, d_norm, n);
                gemm(d_norm, lw.q, lw.bq, d_q, n, H, H);
                gemm(d_norm, lw.k, lw.bk, d_k, n, H, H);
                gemm(d_norm, lw.v, lw.bv, d_v, n, H, H);
                {
                    VisionRopeParams p{n, heads, hd, 0U};
                    [enc setComputePipelineState:pso_rope_];
                    [enc setBuffer:d_q offset:0 atIndex:0];
                    [enc setBuffer:d_k offset:0 atIndex:1];
                    [enc setBuffer:d_freq offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(heads, n, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                const bool fullatt =
                    std::find(cfg.fullatt_block_indexes.begin(), cfg.fullatt_block_indexes.end(),
                              li) != cfg.fullatt_block_indexes.end();
                {
                    VisionAttnParams p{
                        n, heads, hd,
                        static_cast<std::uint32_t>(fullatt ? lay.cu_seqlens.size()
                                                           : lay.cu_window_seqlens.size())};
                    [enc setComputePipelineState:pso_attn_];
                    [enc setBuffer:d_q offset:0 atIndex:0];
                    [enc setBuffer:d_k offset:0 atIndex:1];
                    [enc setBuffer:d_v offset:0 atIndex:2];
                    [enc setBuffer:(fullatt ? d_cu : d_cuwin) offset:0 atIndex:3];
                    [enc setBuffer:d_attn offset:0 atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(heads, n, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                gemm(d_attn, lw.o, lw.bo, d_proj, n, H, H);
                add_inplace(d_x, d_proj, nh_count);
                rmsnorm(d_x, lw.ln2, d_norm, n);
                gemm(d_norm, lw.gate, lw.bg, d_gate, n, inter, H);
                gemm(d_norm, lw.up, lw.bu, d_up, n, inter, H);
                {
                    [enc setComputePipelineState:pso_swiglu_];
                    [enc setBuffer:d_gate offset:0 atIndex:0];
                    [enc setBuffer:d_up offset:0 atIndex:1];
                    [enc setBuffer:d_act offset:0 atIndex:2];
                    [enc setBytes:&ni_count length:sizeof(ni_count) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(ni_count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                gemm(d_act, lw.down, lw.bd, d_down, n, H, inter);
                add_inplace(d_x, d_down, nh_count);
            }
            rmsnorm(d_x, post_ln_, d_norm, n);
            gemm(d_norm, mm0_w_, mm0_b_, d_a, units, merged_in, merged_in);
            {
                const std::uint32_t a_count = units * merged_in;
                [enc setComputePipelineState:pso_gelu_];
                [enc setBuffer:d_a offset:0 atIndex:0];
                [enc setBytes:&a_count length:sizeof(a_count) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(a_count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            gemm(d_a, mm2_w_, mm2_b_, d_wout, units, out_hidden, merged_in);
            {
                const std::uint32_t out_count = units * out_hidden;
                VisionReorderParams p{units, out_hidden, 1U, 0U};
                [enc setComputePipelineState:pso_reorder_rev_];
                [enc setBuffer:d_wout offset:0 atIndex:0];
                [enc setBuffer:d_rev offset:0 atIndex:1];
                [enc setBuffer:d_out offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(out_count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                return core::Status::InternalError("Metal vision command buffer failed");
            }
            const std::size_t out_elems = static_cast<std::size_t>(units) * out_hidden;
            out_features.resize(out_elems);
            std::memcpy(out_features.data(), d_out.contents, out_elems * sizeof(float));
            return core::Status::Ok();
        }
    }

private:
    id<MTLComputePipelineState> make_pso(const char* name, NSError* err) {
        id<MTLFunction> fn = [lib_ newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) return nil;
        return [dev_ newComputePipelineStateWithFunction:fn error:&err];
    }
    id<MTLBuffer> upload_buf(const void* src, std::size_t bytes) {
        if (!src || bytes == 0) return nil;
        id<MTLBuffer> b = [dev_ newBufferWithBytes:src
                                            length:bytes
                                           options:MTLResourceStorageModeShared];
        if (b) {
            weight_bytes_ += bytes;
            if (weight_bytes_ > peak_bytes_) peak_bytes_ = weight_bytes_;
        }
        return b;
    }
    id<MTLBuffer> upload_matrix(const core::VisionTensorF16& w) {
        if (w.data.empty()) return nil;
        return upload_buf(w.data.data(), w.data.size() * sizeof(std::uint16_t));
    }
    id<MTLBuffer> upload_vec(const std::vector<float>& v) {
        if (v.empty()) return nil;
        return upload_buf(v.data(), v.size() * sizeof(float));
    }
    core::Status fail_release(const char* msg) {
        release();
        return core::Status::InternalError(msg);
    }

    __strong id<MTLDevice> dev_ = nil;
    __strong id<MTLCommandQueue> queue_ = nil;
    __strong id<MTLLibrary> lib_ = nil;
    __strong id<MTLBuffer> dummy_ = nil;
    __strong id<MTLComputePipelineState> pso_gemm_ = nil;
    __strong id<MTLComputePipelineState> pso_norm_ = nil;
    __strong id<MTLComputePipelineState> pso_swiglu_ = nil;
    __strong id<MTLComputePipelineState> pso_gelu_ = nil;
    __strong id<MTLComputePipelineState> pso_add_ = nil;
    __strong id<MTLComputePipelineState> pso_rope_ = nil;
    __strong id<MTLComputePipelineState> pso_reorder_fwd_ = nil;
    __strong id<MTLComputePipelineState> pso_reorder_rev_ = nil;
    __strong id<MTLComputePipelineState> pso_attn_ = nil;
    std::vector<MetalVisionLayer> layers_;
    __strong id<MTLBuffer> patch_w_ = nil;
    __strong id<MTLBuffer> post_ln_ = nil;
    __strong id<MTLBuffer> mm0_w_ = nil;
    __strong id<MTLBuffer> mm0_b_ = nil;
    __strong id<MTLBuffer> mm2_w_ = nil;
    __strong id<MTLBuffer> mm2_b_ = nil;
    std::uint64_t weight_bytes_ = 0;
    std::uint64_t peak_bytes_ = 0;
};

} // namespace

std::unique_ptr<core::IVisionRuntime> create_metal_vision_runtime() {
    return std::make_unique<MetalVisionRuntime>();
}

bool is_metal_vision_available() noexcept {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return d != nil;
    }
}

} // namespace udf::backends
