#include "udf/backends/vision_runtime.hpp"
#include "cuda_device_pool.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "udf/core/gguf_quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace udf::backends {

namespace {

__device__ float vreduce_sum(float* sh, float v, std::uint32_t tid) {
    sh[tid] = v;
    __syncthreads();
    for (std::uint32_t s = 64U; s > 0U; s >>= 1U) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    return sh[0];
}

__device__ float vreduce_max(float* sh, float v, std::uint32_t tid) {
    sh[tid] = v;
    __syncthreads();
    for (std::uint32_t s = 64U; s > 0U; s >>= 1U) {
        if (tid < s) sh[tid] = fmaxf(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    return sh[0];
}

__global__ void vision_bias_add_kernel(float* __restrict__ c, const float* __restrict__ bias,
                                       std::uint32_t rows, std::uint32_t cols) {
    const std::size_t total = static_cast<std::size_t>(rows) * cols;
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        c[idx] += bias[idx % cols];
    }
}

__global__ void vision_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                      float* __restrict__ out, std::uint32_t rows,
                                      std::uint32_t hidden, float eps) {
    __shared__ float red[128];
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    if (row >= rows) return;
    const float* src = x + static_cast<std::size_t>(row) * hidden;
    float ss = 0.0f;
    for (std::uint32_t d = tid; d < hidden; d += 128U) ss += src[d] * src[d];
    const float total = vreduce_sum(red, ss, tid);
    const float inv = rsqrtf(total / static_cast<float>(hidden) + eps);
    float* dst = out + static_cast<std::size_t>(row) * hidden;
    for (std::uint32_t d = tid; d < hidden; d += 128U) dst[d] = src[d] * inv * w[d];
}

__global__ void vision_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                     float* __restrict__ out, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void vision_gelu_kernel(float* __restrict__ x, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

__global__ void vision_add_kernel(float* __restrict__ a, const float* __restrict__ b,
                                  std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] += b[i];
}

__global__ void vision_rope_kernel(float* __restrict__ q, float* __restrict__ k,
                                   const float* __restrict__ freqs, std::uint32_t n_tokens,
                                   std::uint32_t heads, std::uint32_t head_dim) {
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t h = blockIdx.x;
    if (t >= n_tokens || h >= heads) return;
    const std::uint32_t half = head_dim / 2U;
    float* qh = q + static_cast<std::size_t>(t) * heads * head_dim +
                static_cast<std::size_t>(h) * head_dim;
    float* kh = k + static_cast<std::size_t>(t) * heads * head_dim +
                static_cast<std::size_t>(h) * head_dim;
    for (std::uint32_t d = threadIdx.x; d < half; d += blockDim.x) {
        const float angle = freqs[static_cast<std::size_t>(t) * half + d];
        float s = 0.0f, c = 0.0f;
        sincosf(angle, &s, &c);
        const float q0 = qh[d], q1 = qh[d + half];
        qh[d] = q0 * c - q1 * s;
        qh[d + half] = q1 * c + q0 * s;
        const float k0 = kh[d], k1 = kh[d + half];
        kh[d] = k0 * c - k1 * s;
        kh[d + half] = k1 * c + k0 * s;
    }
}

__global__ void vision_reorder_fwd_kernel(const float* __restrict__ src,
                                          const std::uint32_t* __restrict__ window_index,
                                          float* __restrict__ dst, std::uint32_t rows,
                                          std::uint32_t elems, std::uint32_t unit) {
    const std::size_t total = static_cast<std::size_t>(rows) * elems;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const std::uint32_t row = static_cast<std::uint32_t>(i / elems);
        const std::uint32_t c = static_cast<std::uint32_t>(i % elems);
        const std::uint32_t wp = row / unit;
        const std::uint32_t sub = row % unit;
        const std::uint32_t src_row = window_index[wp] * unit + sub;
        dst[i] = src[static_cast<std::size_t>(src_row) * elems + c];
    }
}

__global__ void vision_reorder_rev_kernel(const float* __restrict__ src,
                                          const std::uint32_t* __restrict__ reverse_index,
                                          float* __restrict__ dst, std::uint32_t rows,
                                          std::uint32_t elems) {
    const std::size_t total = static_cast<std::size_t>(rows) * elems;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const std::uint32_t row = static_cast<std::uint32_t>(i / elems);
        const std::uint32_t c = static_cast<std::uint32_t>(i % elems);
        const std::uint32_t src_row = reverse_index[row];
        dst[i] = src[static_cast<std::size_t>(src_row) * elems + c];
    }
}

__global__ void vision_attention_kernel(const float* __restrict__ q,
                                        const float* __restrict__ k,
                                        const float* __restrict__ v,
                                        const std::uint32_t* __restrict__ cu_seqlens,
                                        std::uint32_t cu_len, float* __restrict__ out,
                                        std::uint32_t n_tokens, std::uint32_t heads,
                                        std::uint32_t head_dim) {
    __shared__ float qsh[128];
    __shared__ float sc[128];
    __shared__ float red[128];
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t t = blockIdx.y;
    if (h >= heads || t >= n_tokens) return;
    if (tid < head_dim) qsh[tid] = q[(static_cast<std::size_t>(t) * heads + h) * head_dim + tid];
    __syncthreads();
    std::uint32_t begin = 0, end = n_tokens;
    for (std::uint32_t i = 0; i + 1U < cu_len; ++i) {
        const std::uint32_t a = cu_seqlens[i];
        const std::uint32_t b = cu_seqlens[i + 1U];
        if (t >= a && t < b) {
            begin = a;
            end = b;
            break;
        }
    }
    const float scale = rsqrtf(static_cast<float>(head_dim));
    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc = 0.0f;
    for (std::uint32_t c0 = begin; c0 < end; c0 += 128U) {
        const std::uint32_t chunk = (end - c0 < 128U) ? (end - c0) : 128U;
        float dot = 0.0f;
        if (tid < chunk) {
            const float* kh =
                k + (static_cast<std::size_t>(c0 + tid) * heads + h) * head_dim;
            for (std::uint32_t d = 0; d < head_dim; ++d) dot += qsh[d] * kh[d];
            dot *= scale;
        }
        sc[tid] = (tid < chunk) ? dot : -1e30f;
        const float cmax = vreduce_max(red, sc[tid], tid);
        const float new_m = fmaxf(m_run, cmax);
        const float alpha = expf(m_run - new_m);
        const float w = (tid < chunk) ? expf(sc[tid] - new_m) : 0.0f;
        sc[tid] = w;
        const float csum = vreduce_sum(red, w, tid);
        l_run = l_run * alpha + csum;
        if (tid < head_dim) acc *= alpha;
        __syncthreads();
        if (tid < head_dim) {
            for (std::uint32_t i = 0; i < chunk; ++i) {
                const float pv =
                    v[(static_cast<std::size_t>(c0 + i) * heads + h) * head_dim + tid];
                acc += sc[i] * pv;
            }
        }
        m_run = new_m;
        __syncthreads();
    }
    if (tid < head_dim) {
        out[(static_cast<std::size_t>(t) * heads + h) * head_dim + tid] =
            l_run > 0.0f ? acc / l_run : 0.0f;
    }
}

struct VisionDevLayer {
    const float* q = nullptr;
    const float* k = nullptr;
    const float* v = nullptr;
    const float* o = nullptr;
    const float* bq = nullptr;
    const float* bk = nullptr;
    const float* bv = nullptr;
    const float* bo = nullptr;
    const float* gate = nullptr;
    const float* up = nullptr;
    const float* down = nullptr;
    const float* bg = nullptr;
    const float* bu = nullptr;
    const float* bd = nullptr;
    const float* ln1 = nullptr;
    const float* ln2 = nullptr;
};

class CudaVisionRuntime final : public core::IVisionRuntime {
public:
    explicit CudaVisionRuntime(int device_id = 0) noexcept : device_id_(device_id) {}
    ~CudaVisionRuntime() override { release(); }

    const char* name() const noexcept override { return "cuda"; }

    core::Status load(const core::VisionModel& model) override {
        release();
        if (!model.is_valid()) return core::Status::InvalidArgument("Invalid vision model");
        cuda::ScopedCudaDevice guard(device_id_);
        if (!guard.ok()) return core::Status::NotSupported("CUDA unavailable");
        if (!cublas_) {
            if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
                cublas_ = nullptr;
                return fail_release("Failed to initialize cuBLAS for vision tower");
            }
        }
        patch_w_ = upload_matrix(model.patch_w);
        if (!patch_w_) return fail_release("Failed to upload patch embed weights");
        post_ln_ = upload_vec(model.post_ln_w);
        mm0_w_ = upload_matrix(model.mm0_w);
        mm0_b_ = upload_vec(model.mm0_b);
        mm2_w_ = upload_matrix(model.mm2_w);
        mm2_b_ = upload_vec(model.mm2_b);
        if (!post_ln_ || !mm0_w_ || !mm0_b_ || !mm2_w_ || !mm2_b_) {
            return fail_release("Failed to upload vision merger weights");
        }
        layers_.resize(model.layers.size());
        for (std::size_t i = 0; i < model.layers.size(); ++i) {
            const auto& src = model.layers[i];
            auto& dst = layers_[i];
            dst.q = upload_matrix(src.attn_q_w);
            dst.k = upload_matrix(src.attn_k_w);
            dst.v = upload_matrix(src.attn_v_w);
            dst.o = upload_matrix(src.attn_out_w);
            dst.bq = upload_vec(src.attn_q_b);
            dst.bk = upload_vec(src.attn_k_b);
            dst.bv = upload_vec(src.attn_v_b);
            dst.bo = upload_vec(src.attn_out_b);
            dst.gate = upload_matrix(src.ffn_gate_w);
            dst.up = upload_matrix(src.ffn_up_w);
            dst.down = upload_matrix(src.ffn_down_w);
            dst.bg = upload_vec(src.ffn_gate_b);
            dst.bu = upload_vec(src.ffn_up_b);
            dst.bd = upload_vec(src.ffn_down_b);
            dst.ln1 = upload_vec(src.ln1_w);
            dst.ln2 = upload_vec(src.ln2_w);
            if (!dst.q || !dst.k || !dst.v || !dst.o || !dst.gate || !dst.up || !dst.down ||
                !dst.bq || !dst.bk || !dst.bv || !dst.bo || !dst.bg || !dst.bu || !dst.bd ||
                !dst.ln1 || !dst.ln2) {
                return fail_release("Failed to upload vision layer weights");
            }
        }
        return core::Status::Ok();
    }

    void release() override {
        cuda::ScopedCudaDevice guard(device_id_);
        for (void* p : bufs_) {
            if (p) cudaFree(p);
        }
        bufs_.clear();
        weight_bytes_ = 0;
        peak_bytes_ = 0;
        if (cublas_) {
            cublasDestroy(cublas_);
            cublas_ = nullptr;
        }
        layers_.clear();
        patch_w_ = nullptr;
        post_ln_ = nullptr;
        mm0_w_ = nullptr;
        mm0_b_ = nullptr;
        mm2_w_ = nullptr;
        mm2_b_ = nullptr;
    }

    std::uint64_t device_bytes() const noexcept override { return weight_bytes_; }
    std::uint64_t peak_device_bytes() const noexcept override { return peak_bytes_; }

    core::Status encode(const core::VisionModel& model, const core::VisionImageInput& input,
                        std::vector<float>& out_features) override {
        cuda::ScopedCudaDevice guard(device_id_);
        if (!guard.ok()) return core::Status::NotSupported("CUDA unavailable");
        const core::VisionConfig& cfg = model.cfg;
        const std::uint32_t H = cfg.hidden_size;
        const std::uint32_t heads = cfg.num_heads;
        const std::uint32_t hd = H / heads;
        if (hd == 0 || hd > 128U || (H % heads) != 0U) {
            return core::Status::NotSupported("CUDA vision runtime requires head_dim <= 128");
        }
        const std::uint32_t gh = input.grid.h, gw = input.grid.w, gt = input.grid.t;
        const std::uint32_t n = gt * gh * gw;
        const std::uint32_t unit = cfg.merge_unit();
        if (n == 0 || (n % unit) != 0U) {
            return core::Status::InvalidArgument("Invalid image patch grid");
        }
        const std::uint32_t units = n / unit;
        const core::VisionLayout lay = core::build_vision_layout(cfg, input.grid);
        if (lay.window_index.size() != units) {
            return core::Status::InternalError("Vision layout mismatch");
        }
        std::vector<void*> tmp;
        std::uint64_t tmp_bytes = 0;
        auto alloc = [&](std::size_t bytes) -> void* {
            if (bytes == 0) bytes = 1;
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
            tmp.push_back(p);
            tmp_bytes += bytes;
            if (weight_bytes_ + tmp_bytes > peak_bytes_) peak_bytes_ = weight_bytes_ + tmp_bytes;
            return p;
        };
        auto free_tmp = [&]() {
            for (void* p : tmp) {
                if (p) cudaFree(p);
            }
            tmp.clear();
        };
        auto upload_tmp = [&](const void* src, std::size_t bytes) -> void* {
            void* d = alloc(bytes);
            if (!d) return nullptr;
            if (cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
            return d;
        };
        const std::uint32_t Kpatch = 3U * cfg.patch_size * cfg.patch_size;
        const std::uint32_t inter = cfg.intermediate_size;
        const std::uint32_t merged_in = unit * H;
        const std::uint32_t out_hidden = cfg.out_hidden_size;
        void* d_patch_in = upload_tmp(input.patches.data(),
                                      input.patches.size() * sizeof(float));
        void* d_win = upload_tmp(lay.window_index.data(),
                                 lay.window_index.size() * sizeof(std::uint32_t));
        void* d_rev = upload_tmp(lay.reverse_index.data(),
                                 lay.reverse_index.size() * sizeof(std::uint32_t));
        void* d_cu = upload_tmp(lay.cu_seqlens.data(), lay.cu_seqlens.size() * sizeof(std::uint32_t));
        void* d_cuwin = upload_tmp(lay.cu_window_seqlens.data(),
                                   lay.cu_window_seqlens.size() * sizeof(std::uint32_t));
        void* d_freq = upload_tmp(lay.rope_freqs.data(), lay.rope_freqs.size() * sizeof(float));
        float* d_x = static_cast<float*>(alloc(static_cast<std::size_t>(n) * H * sizeof(float)));
        float* d_emb = static_cast<float*>(alloc(static_cast<std::size_t>(n) * H * sizeof(float)));
        float* d_xin = static_cast<float*>(alloc(static_cast<std::size_t>(n) * H * sizeof(float)));
        float* d_norm = static_cast<float*>(alloc(static_cast<std::size_t>(n) * H * sizeof(float)));
        float* d_q = static_cast<float*>(alloc(static_cast<std::size_t>(n) * H * sizeof(float)));
        float* d_k = static_cast<float*>(alloc(static_cast<std::size_t>(n) * H * sizeof(float)));
        float* d_v = static_cast<float*>(alloc(static_cast<std::size_t>(n) * H * sizeof(float)));
        float* d_attn = static_cast<float*>(alloc(static_cast<std::size_t>(n) * H * sizeof(float)));
        float* d_proj = static_cast<float*>(alloc(static_cast<std::size_t>(n) * H * sizeof(float)));
        float* d_gate = static_cast<float*>(alloc(static_cast<std::size_t>(n) * inter * sizeof(float)));
        float* d_up = static_cast<float*>(alloc(static_cast<std::size_t>(n) * inter * sizeof(float)));
        float* d_act = static_cast<float*>(alloc(static_cast<std::size_t>(n) * inter * sizeof(float)));
        float* d_down = static_cast<float*>(alloc(static_cast<std::size_t>(n) * H * sizeof(float)));
        float* d_a = static_cast<float*>(alloc(static_cast<std::size_t>(units) * merged_in * sizeof(float)));
        float* d_wout = static_cast<float*>(alloc(static_cast<std::size_t>(units) * out_hidden * sizeof(float)));
        float* d_out = static_cast<float*>(alloc(static_cast<std::size_t>(units) * out_hidden * sizeof(float)));
        if (!d_patch_in || !d_win || !d_rev || !d_cu || !d_cuwin || !d_freq || !d_x || !d_emb ||
            !d_xin || !d_norm || !d_q || !d_k || !d_v || !d_attn || !d_proj || !d_gate ||
            !d_up || !d_act || !d_down || !d_a || !d_wout || !d_out) {
            free_tmp();
            return core::Status::InternalError("CUDA vision workspace allocation failed");
        }
        bool gemm_ok = true;
        auto gemm = [&](const float* a, const float* w, const float* bias, float* c,
                        std::uint32_t m, std::uint32_t nn, std::uint32_t kk) {
            if (!gemm_ok) return;
            if (!cublas_ || !a || !w || !c || m == 0 || nn == 0 || kk == 0) {
                gemm_ok = false;
                return;
            }
            const float alpha = 1.0f;
            const float beta = 0.0f;
            const cublasStatus_t st = cublasSgemm(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(nn),
                static_cast<int>(m), static_cast<int>(kk), &alpha, w,
                static_cast<int>(kk), a, static_cast<int>(kk), &beta, c,
                static_cast<int>(nn));
            if (st != CUBLAS_STATUS_SUCCESS) {
                gemm_ok = false;
                return;
            }
            if (bias) {
                const std::size_t total = static_cast<std::size_t>(m) * nn;
                const std::uint32_t threads = 256;
                const std::uint32_t blocks = static_cast<std::uint32_t>(
                    (total + threads - 1U) / threads);
                vision_bias_add_kernel<<<blocks, threads>>>(c, bias, m, nn);
            }
        };
        gemm(static_cast<const float*>(d_patch_in), patch_w_, nullptr, d_xin, n, H, Kpatch);
        const std::size_t elems_nh = static_cast<std::size_t>(n) * H;
        vision_reorder_fwd_kernel<<<std::min<std::uint32_t>(
                                        static_cast<std::uint32_t>((elems_nh + 255U) / 256U), 4096U),
                                    256U>>>(
            d_xin, static_cast<const std::uint32_t*>(d_win), d_x, n, H, unit);
        for (std::uint32_t li = 0; li < layers_.size(); ++li) {
            const auto& lw = layers_[li];
            vision_rmsnorm_kernel<<<n, 128U>>>(d_x, lw.ln1, d_norm, n, H, cfg.eps);
            gemm(d_norm, lw.q, lw.bq, d_q, n, H, H);
            gemm(d_norm, lw.k, lw.bk, d_k, n, H, H);
            gemm(d_norm, lw.v, lw.bv, d_v, n, H, H);
            const dim3 rgrid(heads, n);
            vision_rope_kernel<<<rgrid, 64U>>>(d_q, d_k, static_cast<const float*>(d_freq), n,
                                               heads, hd);
            const bool fullatt =
                std::find(cfg.fullatt_block_indexes.begin(), cfg.fullatt_block_indexes.end(),
                          li) != cfg.fullatt_block_indexes.end();
            const std::uint32_t* cu_ptr = static_cast<const std::uint32_t*>(fullatt ? d_cu : d_cuwin);
            const std::uint32_t cu_len = static_cast<std::uint32_t>(
                fullatt ? lay.cu_seqlens.size() : lay.cu_window_seqlens.size());
            const dim3 agrid(heads, n);
            vision_attention_kernel<<<agrid, 128U>>>(d_q, d_k, d_v, cu_ptr, cu_len, d_attn, n,
                                                     heads, hd);
            gemm(d_attn, lw.o, lw.bo, d_proj, n, H, H);
            vision_add_kernel<<<static_cast<std::uint32_t>((elems_nh + 255U) / 256U), 256U>>>(
                d_x, d_proj, elems_nh);
            vision_rmsnorm_kernel<<<n, 128U>>>(d_x, lw.ln2, d_norm, n, H, cfg.eps);
            gemm(d_norm, lw.gate, lw.bg, d_gate, n, inter, H);
            gemm(d_norm, lw.up, lw.bu, d_up, n, inter, H);
            const std::size_t elems_ni = static_cast<std::size_t>(n) * inter;
            vision_swiglu_kernel<<<static_cast<std::uint32_t>((elems_ni + 255U) / 256U), 256U>>>(
                d_gate, d_up, d_act, elems_ni);
            gemm(d_act, lw.down, lw.bd, d_down, n, H, inter);
            vision_add_kernel<<<static_cast<std::uint32_t>((elems_nh + 255U) / 256U), 256U>>>(
                d_x, d_down, elems_nh);
        }
        vision_rmsnorm_kernel<<<n, 128U>>>(d_x, post_ln_, d_norm, n, H, cfg.eps);
        gemm(d_norm, mm0_w_, mm0_b_, d_a, units, merged_in, merged_in);
        const std::size_t elems_a = static_cast<std::size_t>(units) * merged_in;
        vision_gelu_kernel<<<static_cast<std::uint32_t>((elems_a + 255U) / 256U), 256U>>>(
            d_a, elems_a);
        gemm(d_a, mm2_w_, mm2_b_, d_wout, units, out_hidden, merged_in);
        const std::size_t elems_out = static_cast<std::size_t>(units) * out_hidden;
        vision_reorder_rev_kernel<<<std::min<std::uint32_t>(
                                        static_cast<std::uint32_t>((elems_out + 255U) / 256U),
                                        4096U),
                                    256U>>>(d_wout, static_cast<const std::uint32_t*>(d_rev),
                                            d_out, units, out_hidden);
        if (!gemm_ok) {
            free_tmp();
            return core::Status::InternalError("CUDA vision cuBLAS GEMM failed");
        }
        out_features.resize(elems_out);
        const cudaError_t err = cudaMemcpy(out_features.data(), d_out,
                                           elems_out * sizeof(float), cudaMemcpyDeviceToHost);
        free_tmp();
        if (err != cudaSuccess) {
            return core::Status::InternalError(std::string("CUDA vision copy failed: ") +
                                               cudaGetErrorString(err));
        }
        return core::Status::Ok();
    }

private:
    void* upload_buf(const void* src, std::size_t bytes) {
        if (!src || bytes == 0) return nullptr;
        void* d = nullptr;
        if (cudaMalloc(&d, bytes) != cudaSuccess) return nullptr;
        if (cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(d);
            return nullptr;
        }
        bufs_.push_back(d);
        weight_bytes_ += bytes;
        if (weight_bytes_ > peak_bytes_) peak_bytes_ = weight_bytes_;
        return d;
    }
    const float* upload_matrix(const core::VisionTensorF16& w) {
        if (w.data.empty()) return nullptr;
        tmp_f32_.resize(w.data.size());
        for (std::size_t i = 0; i < w.data.size(); ++i) {
            tmp_f32_[i] = core::gguf_fp16_to_f32(w.data[i]);
        }
        const float* p = static_cast<const float*>(
            upload_buf(tmp_f32_.data(), tmp_f32_.size() * sizeof(float)));
        tmp_f32_.clear();
        tmp_f32_.shrink_to_fit();
        return p;
    }
    const float* upload_vec(const std::vector<float>& v) {
        if (v.empty()) return nullptr;
        return static_cast<const float*>(upload_buf(v.data(), v.size() * sizeof(float)));
    }
    core::Status fail_release(const char* msg) {
        release();
        return core::Status::InternalError(msg);
    }

    std::vector<void*> bufs_;
    std::uint64_t weight_bytes_ = 0;
    std::uint64_t peak_bytes_ = 0;
    std::vector<VisionDevLayer> layers_;
    const float* patch_w_ = nullptr;
    const float* post_ln_ = nullptr;
    const float* mm0_w_ = nullptr;
    const float* mm0_b_ = nullptr;
    const float* mm2_w_ = nullptr;
    const float* mm2_b_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    int device_id_ = 0;
    std::vector<float> tmp_f32_;
};

} // namespace

std::unique_ptr<core::IVisionRuntime> create_cuda_vision_runtime() {
    return std::make_unique<CudaVisionRuntime>(0);
}

std::unique_ptr<core::IVisionRuntime> create_cuda_vision_runtime_on_device(int device_id) {
    return std::make_unique<CudaVisionRuntime>(device_id);
}

bool is_cuda_vision_available() noexcept {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

} // namespace udf::backends
