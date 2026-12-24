// Sprint 6F: direct CUDA kernel parity tests against CPU references.
// Covers GGUF Q8x2 MMVQ for every supported quant type, split-KV and
// tiled prefill attention across context/batch sizes, fused elementwise
// kernels and the unified GPU sampler.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "cuda_gguf_kernels.cuh"
#include "cuda_kernels.cuh"
#include "gguf_test_support.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/gguf_quant.hpp"
#include "udf/core/kv_q8.hpp"

namespace {

using udf::backends::cuda_kernels::CudaGgufLinearParams;
using udf::backends::cuda_kernels::CudaGgufLmHeadParams;
using udf::backends::cuda_kernels::CudaQ8Block;
using udf::backends::cuda_kernels::CudaSampleCandidate;
using udf::backends::cuda_kernels::CudaSampleDynamicMeta;
using udf::core::GgmlType;
using udf::core::gguf_f32_to_fp16;
using udf::core::gguf_fp16_to_f32;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::abort();
    }
}

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::cerr << "FAIL: CUDA " << what << ": " << cudaGetErrorString(status) << "\n";
        std::abort();
    }
}

float deterministic_float(std::uint64_t& seed, float scale) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::int32_t centered = static_cast<std::int32_t>((seed >> 33) % 2001ULL) - 1000;
    return static_cast<float>(centered) * (scale / 1000.0f);
}

template <typename T>
T* dev_alloc(std::size_t count) {
    T* ptr = nullptr;
    const std::size_t bytes = std::max<std::size_t>(1U, count) * sizeof(T);
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&ptr), bytes), "malloc");
    return ptr;
}

template <typename T>
void upload(T* dst, const std::vector<T>& src) {
    if (src.empty()) return;
    check_cuda(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice),
               "upload");
}

template <typename T>
void download(std::vector<T>& dst, const T* src) {
    if (dst.empty()) return;
    check_cuda(cudaMemcpy(dst.data(), src, dst.size() * sizeof(T), cudaMemcpyDeviceToHost),
               "download");
}

// ---------------------------------------------------------------------------
// GGUF MMVQ (Q8x2 activation) + scalar fallback vs CPU dequant reference.
// ---------------------------------------------------------------------------
void test_gguf_mmvq() {
    const std::uint32_t in = 768;   // 3 K-blocks / 24 Q-blocks
    const std::uint32_t out = 67;   // deliberately not a multiple of 4/8/256
    std::uint64_t seed = 0x51F15EEDULL;
    std::vector<float> mat(static_cast<std::size_t>(out) * in);
    for (auto& v : mat) v = deterministic_float(seed, 0.18f);
    std::vector<float> bias(out);
    for (auto& v : bias) v = deterministic_float(seed, 0.08f);

    const GgmlType types[] = {GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0,
                              GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K,
                              GgmlType::F16};
    const char* names[] = {"Q4_0", "Q5_0", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "F16"};

    for (std::size_t ti = 0; ti < sizeof(types) / sizeof(types[0]); ++ti) {
        const GgmlType type = types[ti];
        const std::uint32_t type_id = static_cast<std::uint32_t>(type);
        const std::uint32_t block_elems = udf::core::ggml_type_block_elems(type);
        const std::uint32_t block_bytes = udf::core::ggml_type_block_bytes(type);
        const std::size_t row_bytes = udf::core::gguf_row_bytes(type, in);
        const auto packed = gguf_test::pack_rows(type, mat, out, in);
        expect(packed.size() == row_bytes * out, "packed size");
        std::vector<float> wref(static_cast<std::size_t>(out) * in);
        expect(udf::core::dequantize_row(type, packed.data(), wref.data(), wref.size()),
               "cpu dequant reference");

        std::uint8_t* d_w = dev_alloc<std::uint8_t>(packed.size());
        upload(d_w, packed);
        float* d_bias = dev_alloc<float>(out);
        upload(d_bias, bias);

        for (std::uint32_t batch : {1U, 2U, 4U, 8U, 16U, 17U, 64U, 256U}) {
            std::vector<std::uint16_t> x(static_cast<std::size_t>(batch) * in);
            for (std::uint32_t b = 0; b < batch; ++b) {
                for (std::uint32_t j = 0; j < in; ++j) {
                    const float v =
                        0.2f * std::sin(0.013f * static_cast<float>(j + 1U + b * 7U));
                    x[static_cast<std::size_t>(b) * in + j] = gguf_f32_to_fp16(v);
                }
            }
            std::uint16_t* d_x = dev_alloc<std::uint16_t>(x.size());
            std::uint16_t* d_y = dev_alloc<std::uint16_t>(static_cast<std::size_t>(batch) * out);
            upload(d_x, x);
            CudaGgufLinearParams p{in, out, batch, type_id, 1U,
                                   static_cast<std::uint32_t>(row_bytes), block_elems,
                                   block_bytes};
            auto verify_linear = [&](const std::uint16_t* y, const char* label) {
                float max_err = 0.0f;
                for (std::uint32_t b = 0; b < batch; ++b) {
                    for (std::uint32_t r = 0; r < out; ++r) {
                        double ref = static_cast<double>(bias[r]);
                        const float* wr = wref.data() + static_cast<std::size_t>(r) * in;
                        for (std::uint32_t j = 0; j < in; ++j) {
                            ref += static_cast<double>(wr[j]) *
                                   static_cast<double>(gguf_fp16_to_f32(
                                       x[static_cast<std::size_t>(b) * in + j]));
                        }
                        const float got =
                            gguf_fp16_to_f32(y[static_cast<std::size_t>(b) * out + r]);
                        max_err = std::max(max_err,
                                           std::fabs(static_cast<float>(ref) - got));
                    }
                }
                if (max_err >= 1e-3f) {
                    std::cerr << names[ti] << " " << label << " batch=" << batch
                              << " max_err=" << max_err << "\n";
                }
                expect(max_err < 1e-3f, "linear kernel within 1e-3");
            };

            udf::backends::cuda_kernels::launch_linear_gguf(d_w, d_bias, d_x, d_y, p, 0);
            check_cuda(cudaDeviceSynchronize(), "sync scalar linear");
            std::vector<std::uint16_t> y(x.size() / in * out);
            download(y, d_y);
            verify_linear(y.data(), "scalar");

            if (udf::backends::cuda_kernels::gguf_mmvq_supported(type_id)) {
                const std::size_t xq_blocks =
                    static_cast<std::size_t>(batch) * (in / 32U);
                CudaQ8Block* d_xq = dev_alloc<CudaQ8Block>(xq_blocks);
                udf::backends::cuda_kernels::launch_quantize_x_q8(d_x, d_xq, batch, in, 0);
                udf::backends::cuda_kernels::launch_linear_gguf_q8(d_w, d_bias, d_xq, d_y,
                                                                   p, 0);
                check_cuda(cudaDeviceSynchronize(), "sync q8 linear");
                download(y, d_y);
                verify_linear(y.data(), "q8");

                if (batch == 1U || batch == 4U) {
                    CudaGgufLmHeadParams lp{out, in, batch, type_id,
                                            static_cast<std::uint32_t>(row_bytes),
                                            block_elems, block_bytes, 0};
                    float* d_logits = dev_alloc<float>(static_cast<std::size_t>(batch) * out);
                    udf::backends::cuda_kernels::launch_lm_head_gguf_q8(static_cast<const void*>(d_w),
                                                                        d_xq, d_logits, lp, 0);
                    check_cuda(cudaDeviceSynchronize(), "sync lm_head q8");
                    std::vector<float> logits(static_cast<std::size_t>(batch) * out);
                    download(logits, d_logits);
                    float max_err = 0.0f;
                    for (std::uint32_t b = 0; b < batch; ++b) {
                        for (std::uint32_t r = 0; r < out; ++r) {
                            double ref = 0.0;
                            const float* wr = wref.data() + static_cast<std::size_t>(r) * in;
                            for (std::uint32_t j = 0; j < in; ++j) {
                                ref += static_cast<double>(wr[j]) *
                                       static_cast<double>(gguf_fp16_to_f32(
                                           x[static_cast<std::size_t>(b) * in + j]));
                            }
                            max_err = std::max(
                                max_err,
                                std::fabs(static_cast<float>(ref) -
                                          logits[static_cast<std::size_t>(b) * out + r]));
                        }
                    }
                    expect(max_err < 1e-3f, "lm_head q8 within 1e-3");
                    cudaFree(d_logits);
                }
                cudaFree(d_xq);
            }
            cudaFree(d_x);
            cudaFree(d_y);
        }
        cudaFree(d_w);
        cudaFree(d_bias);
    }
}

// ---------------------------------------------------------------------------
// Paged attention: split-KV decode and tiled prefill vs CPU reference.
// ---------------------------------------------------------------------------
void run_attention_case(std::uint32_t head_dim, std::uint32_t gqa, std::uint32_t kv_heads,
                        std::uint32_t block_size, std::uint32_t ctx, std::uint32_t num_tokens,
                        bool use_split, bool single_seq_batch) {
    const std::uint32_t q_heads = gqa * kv_heads;
    const std::uint32_t phys_blocks = (ctx + block_size - 1U) / block_size;
    const std::uint32_t max_blocks = phys_blocks;
    const std::uint64_t kv_elems =
        static_cast<std::uint64_t>(phys_blocks) * kv_heads * block_size * head_dim;

    std::uint64_t seed = 0xA77E1710ULL + head_dim * 131U + ctx * 17U + num_tokens * 7U;
    std::vector<std::uint16_t> kv_k(kv_elems), kv_v(kv_elems);
    for (std::uint64_t i = 0; i < kv_elems; ++i) {
        kv_k[i] = gguf_f32_to_fp16(deterministic_float(seed, 0.2f));
        kv_v[i] = gguf_f32_to_fp16(deterministic_float(seed, 0.2f));
    }
    const std::uint64_t q_elems = static_cast<std::uint64_t>(num_tokens) * q_heads * head_dim;
    std::vector<std::uint16_t> q(q_elems);
    for (std::uint64_t i = 0; i < q_elems; ++i) {
        q[i] = gguf_f32_to_fp16(deterministic_float(seed, 0.22f));
    }
    std::vector<std::int32_t> block_table(max_blocks);
    for (std::uint32_t lb = 0; lb < max_blocks; ++lb) {
        block_table[lb] = static_cast<std::int32_t>(max_blocks - 1U - lb);
    }
    std::vector<std::int32_t> seq_len = {static_cast<std::int32_t>(ctx)};
    std::vector<std::int32_t> positions(num_tokens);
    std::vector<std::int32_t> slots(num_tokens, 0);
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
        positions[t] = static_cast<std::int32_t>(ctx - num_tokens + t);
    }

    std::uint16_t* d_q = dev_alloc<std::uint16_t>(q_elems);
    std::uint16_t* d_k = dev_alloc<std::uint16_t>(kv_elems);
    std::uint16_t* d_v = dev_alloc<std::uint16_t>(kv_elems);
    std::uint16_t* d_out = dev_alloc<std::uint16_t>(q_elems);
    std::int32_t* d_bt = dev_alloc<std::int32_t>(max_blocks);
    std::int32_t* d_sl = dev_alloc<std::int32_t>(1);
    std::int32_t* d_pos = dev_alloc<std::int32_t>(num_tokens);
    std::int32_t* d_slots = dev_alloc<std::int32_t>(num_tokens);
    upload(d_q, q);
    upload(d_k, kv_k);
    upload(d_v, kv_v);
    upload(d_bt, block_table);
    upload(d_sl, seq_len);
    upload(d_pos, positions);
    upload(d_slots, slots);

    const std::uint32_t split_count = use_split ? 8U : 0U;
    float* d_partial = nullptr;
    if (use_split) {
        d_partial = dev_alloc<float>(static_cast<std::size_t>(num_tokens) * q_heads *
                                     split_count * (head_dim + 2U));
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    udf::backends::cuda_kernels::launch_paged_attention_f16(
        d_q, d_k, d_v, d_bt, d_sl, d_pos, d_slots, d_out, num_tokens, q_heads, kv_heads,
        head_dim, block_size, max_blocks, inv_sqrt_d, 0, nullptr, 0U, nullptr, d_partial,
        split_count, single_seq_batch);
    check_cuda(cudaDeviceSynchronize(), "sync attention");
    std::vector<std::uint16_t> out(q_elems);
    download(out, d_out);

    float max_err = 0.0f;
    std::vector<float> scores(ctx);
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
        const std::int32_t pos = positions[t];
        for (std::uint32_t qh = 0; qh < q_heads; ++qh) {
            const std::uint32_t kvh = qh / gqa;
            const std::uint16_t* qrow =
                q.data() + (static_cast<std::size_t>(t) * q_heads + qh) * head_dim;
            float mx = -1e30f;
            for (std::int32_t p = 0; p <= pos; ++p) {
                const std::uint32_t phys = static_cast<std::uint32_t>(
                    block_table[static_cast<std::size_t>(p) / block_size]);
                const std::uint32_t off = static_cast<std::uint32_t>(p) % block_size;
                const std::uint64_t base =
                    (static_cast<std::uint64_t>(phys) * kv_heads + kvh) * block_size *
                        head_dim +
                    static_cast<std::uint64_t>(off) * head_dim;
                float dot = 0.0f;
                for (std::uint32_t d = 0; d < head_dim; ++d) {
                    dot += gguf_fp16_to_f32(qrow[d]) *
                           gguf_fp16_to_f32(kv_k[base + d]);
                }
                const float s = dot * inv_sqrt_d;
                scores[static_cast<std::size_t>(p)] = s;
                mx = std::max(mx, s);
            }
            float sum = 0.0f;
            for (std::int32_t p = 0; p <= pos; ++p) {
                const float e = std::exp(scores[static_cast<std::size_t>(p)] - mx);
                scores[static_cast<std::size_t>(p)] = e;
                sum += e;
            }
            const float inv_sum = 1.0f / sum;
            for (std::uint32_t d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (std::int32_t p = 0; p <= pos; ++p) {
                    const std::uint32_t phys = static_cast<std::uint32_t>(
                        block_table[static_cast<std::size_t>(p) / block_size]);
                    const std::uint32_t off = static_cast<std::uint32_t>(p) % block_size;
                    const std::uint64_t base =
                        (static_cast<std::uint64_t>(phys) * kv_heads + kvh) * block_size *
                            head_dim +
                        static_cast<std::uint64_t>(off) * head_dim;
                    acc += scores[static_cast<std::size_t>(p)] * inv_sum *
                           gguf_fp16_to_f32(kv_v[base + d]);
                }
                const float got = gguf_fp16_to_f32(
                    out[(static_cast<std::size_t>(t) * q_heads + qh) * head_dim + d]);
                max_err = std::max(max_err, std::fabs(acc - got));
            }
        }
    }
    if (max_err >= 1e-3f) {
        std::cerr << "attention dim=" << head_dim << " gqa=" << gqa << " ctx=" << ctx
                  << " M=" << num_tokens << " split=" << use_split
                  << " max_err=" << max_err << "\n";
    }
    expect(max_err < 1e-3f, "attention kernel within 1e-3");
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_out);
    cudaFree(d_bt);
    cudaFree(d_sl);
    cudaFree(d_pos);
    cudaFree(d_slots);
    if (d_partial) cudaFree(d_partial);
}

void run_q8_kv_attention_case(std::uint32_t head_dim, std::uint32_t gqa, std::uint32_t kv_heads,
                              std::uint32_t block_size, std::uint32_t ctx,
                              std::uint32_t num_tokens, bool single_seq_batch) {
    const std::uint32_t q_heads = gqa * kv_heads;
    const std::uint32_t phys_blocks = (ctx + block_size - 1U) / block_size;
    const std::uint32_t max_blocks = phys_blocks;
    const std::uint64_t kv_elems =
        static_cast<std::uint64_t>(phys_blocks) * kv_heads * block_size * head_dim;
    std::uint64_t seed = 0x9817A110ULL + head_dim * 37U + ctx * 11U + num_tokens * 5U;
    std::vector<std::uint16_t> kv_k(kv_elems), kv_v(kv_elems);
    for (std::uint64_t i = 0; i < kv_elems; ++i) {
        kv_k[i] = gguf_f32_to_fp16(deterministic_float(seed, 0.2f));
        kv_v[i] = gguf_f32_to_fp16(deterministic_float(seed, 0.2f));
    }
    const udf::core::KvQ8Layout layout =
        udf::core::KvQ8Layout::build(block_size, kv_heads, head_dim);
    const std::uint64_t pair_bytes = 2ULL * layout.half_bytes;
    // Exercise the arena offset path (256-byte offset table) with non-identity mapping.
    const std::uint32_t arena_extra = 3U;
    std::vector<std::uint32_t> arena_off256(phys_blocks, 0);
    for (std::uint32_t phys = 0; phys < phys_blocks; ++phys) {
        const std::uint32_t lane = (phys * 7U + 1U) % phys_blocks;
        arena_off256[phys] = static_cast<std::uint32_t>((lane + arena_extra) * pair_bytes >> 8);
    }
    std::vector<std::uint8_t> kv_q8(static_cast<std::size_t>(phys_blocks + arena_extra) * pair_bytes, 0);
    for (std::uint32_t lb = 0; lb < max_blocks; ++lb) {
        const std::uint32_t phys =
            static_cast<std::uint32_t>(max_blocks - 1U - lb);
        std::vector<float> tmp(static_cast<std::size_t>(block_size) * kv_heads * head_dim);
        for (std::uint32_t kh = 0; kh < kv_heads; ++kh) {
            for (std::uint32_t off = 0; off < block_size; ++off) {
                const std::uint64_t base =
                    ((static_cast<std::uint64_t>(phys) * kv_heads + kh) * block_size + off) *
                    head_dim;
                for (std::uint32_t d = 0; d < head_dim; ++d) {
                    tmp[(static_cast<std::size_t>(kh) * block_size + off) * head_dim + d] =
                        gguf_fp16_to_f32(kv_k[base + d]);
                }
            }
        }
        const std::size_t blob_off =
            static_cast<std::size_t>(arena_off256[phys]) << 8;
        udf::core::kv_q8_quantize_half_block(
            tmp.data(), block_size, kv_heads, head_dim,
            kv_q8.data() + blob_off);
        for (std::uint32_t kh = 0; kh < kv_heads; ++kh) {
            for (std::uint32_t off = 0; off < block_size; ++off) {
                const std::uint64_t base =
                    ((static_cast<std::uint64_t>(phys) * kv_heads + kh) * block_size + off) *
                    head_dim;
                for (std::uint32_t d = 0; d < head_dim; ++d) {
                    tmp[(static_cast<std::size_t>(kh) * block_size + off) * head_dim + d] =
                        gguf_fp16_to_f32(kv_v[base + d]);
                }
            }
        }
        udf::core::kv_q8_quantize_half_block(
            tmp.data(), block_size, kv_heads, head_dim,
            kv_q8.data() + blob_off + layout.half_bytes);
    }
    const std::uint64_t q_elems =
        static_cast<std::uint64_t>(num_tokens) * q_heads * head_dim;
    std::vector<std::uint16_t> q(q_elems);
    for (std::uint64_t i = 0; i < q_elems; ++i) {
        q[i] = gguf_f32_to_fp16(deterministic_float(seed, 0.22f));
    }
    std::vector<std::int32_t> block_table(max_blocks);
    for (std::uint32_t lb = 0; lb < max_blocks; ++lb) {
        block_table[lb] = static_cast<std::int32_t>(max_blocks - 1U - lb);
    }
    std::vector<std::int32_t> seq_len = {static_cast<std::int32_t>(ctx)};
    std::vector<std::int32_t> positions(num_tokens);
    std::vector<std::int32_t> slots(num_tokens, 0);
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
        positions[t] = static_cast<std::int32_t>(ctx - num_tokens + t);
    }
    auto* d_q = dev_alloc<std::uint16_t>(q_elems);
    auto* d_kv = dev_alloc<std::uint8_t>(kv_q8.size());
    auto* d_out = dev_alloc<std::uint16_t>(q_elems);
    auto* d_bt = dev_alloc<std::int32_t>(max_blocks);
    auto* d_sl = dev_alloc<std::int32_t>(1);
    auto* d_pos = dev_alloc<std::int32_t>(num_tokens);
    auto* d_slots = dev_alloc<std::int32_t>(num_tokens);
    auto* d_off = dev_alloc<std::uint32_t>(phys_blocks);
    upload(d_q, q);
    upload(d_kv, kv_q8);
    upload(d_bt, block_table);
    upload(d_sl, seq_len);
    upload(d_pos, positions);
    upload(d_slots, slots);
    upload(d_off, arena_off256);
    const std::uint32_t split_count = num_tokens <= 16U ? 8U : 0U;
    float* d_partial = nullptr;
    if (split_count > 0U) {
        d_partial = dev_alloc<float>(
            static_cast<std::size_t>(num_tokens) * q_heads * split_count * (head_dim + 2U));
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    udf::backends::cuda_kernels::launch_paged_attention_q8(
        d_q, d_kv, d_bt, d_sl, d_pos, d_slots, d_out, num_tokens, q_heads, kv_heads, head_dim,
        block_size, max_blocks, inv_sqrt_d, 0, d_off,
        static_cast<std::uint32_t>(layout.half_bytes),
        static_cast<std::uint32_t>(layout.scale_region_bytes), d_partial, split_count,
        single_seq_batch);
    check_cuda(cudaDeviceSynchronize(), "sync q8 attention");
    std::vector<std::uint16_t> out(q_elems);
    download(out, d_out);
    // CPU reference over dequantized Q8 KV (exact kernel math check, tight bound).
    std::vector<float> kdq(kv_elems), vdq(kv_elems);
    for (std::uint32_t lb = 0; lb < max_blocks; ++lb) {
        const std::uint32_t phys = static_cast<std::uint32_t>(block_table[lb]);
        std::vector<float> hk(static_cast<std::size_t>(block_size) * kv_heads * head_dim);
        std::vector<float> hv(static_cast<std::size_t>(block_size) * kv_heads * head_dim);
        const std::size_t blob_off =
            static_cast<std::size_t>(arena_off256[phys]) << 8;
        udf::core::kv_q8_dequantize_half_block(
            kv_q8.data() + blob_off, block_size, kv_heads,
            head_dim, hk.data());
        udf::core::kv_q8_dequantize_half_block(
            kv_q8.data() + blob_off + layout.half_bytes,
            block_size, kv_heads, head_dim, hv.data());
        for (std::uint32_t off = 0; off < block_size; ++off) {
            const std::uint32_t gpos = lb * block_size + off;
            if (gpos >= ctx) break;
            for (std::uint32_t kh = 0; kh < kv_heads; ++kh) {
                for (std::uint32_t d = 0; d < head_dim; ++d) {
                    const std::size_t dst = (static_cast<std::size_t>(gpos) * kv_heads + kh) *
                                                head_dim + d;
                    const std::size_t src =
                        (static_cast<std::size_t>(kh) * block_size + off) * head_dim + d;
                    kdq[dst] = hk[src];
                    vdq[dst] = hv[src];
                }
            }
        }
    }
    float max_err = 0.0f;
    std::vector<float> scores(ctx);
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
        const std::int32_t pos = positions[t];
        for (std::uint32_t qh = 0; qh < q_heads; ++qh) {
            const std::uint32_t kvh = qh / gqa;
            const std::uint16_t* qrow =
                q.data() + (static_cast<std::size_t>(t) * q_heads + qh) * head_dim;
            float mx = -1e30f;
            for (std::int32_t p = 0; p <= pos; ++p) {
                const std::uint64_t base =
                    (static_cast<std::uint64_t>(p) * kv_heads + kvh) * head_dim;
                float dot = 0.0f;
                for (std::uint32_t d = 0; d < head_dim; ++d) {
                    dot += gguf_fp16_to_f32(qrow[d]) * kdq[base + d];
                }
                scores[static_cast<std::size_t>(p)] = dot * inv_sqrt_d;
                mx = std::max(mx, scores[static_cast<std::size_t>(p)]);
            }
            float sum = 0.0f;
            for (std::int32_t p = 0; p <= pos; ++p) {
                const float e = std::exp(scores[static_cast<std::size_t>(p)] - mx);
                scores[static_cast<std::size_t>(p)] = e;
                sum += e;
            }
            for (std::uint32_t d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (std::int32_t p = 0; p <= pos; ++p) {
                    const std::uint64_t base =
                        (static_cast<std::uint64_t>(p) * kv_heads + kvh) * head_dim;
                    acc += scores[static_cast<std::size_t>(p)] / sum * vdq[base + d];
                }
                const float got = gguf_fp16_to_f32(
                    out[(static_cast<std::size_t>(t) * q_heads + qh) * head_dim + d]);
                max_err = std::max(max_err, std::fabs(acc - got));
            }
        }
    }
    if (max_err >= 2e-3f) {
        std::cerr << "q8 attention dim=" << head_dim << " gqa=" << gqa << " ctx=" << ctx
                  << " M=" << num_tokens << " max_err=" << max_err << "\n";
    }
    expect(max_err < 2e-3f, "q8 paged attention matches dequantized reference < 2e-3");
    cudaFree(d_q);
    cudaFree(d_kv);
    cudaFree(d_out);
    cudaFree(d_bt);
    cudaFree(d_sl);
    cudaFree(d_pos);
    cudaFree(d_slots);
    cudaFree(d_off);
    if (d_partial) cudaFree(d_partial);
}

void test_q8_kv_attention() {
    // Covers ctx 1 / 64 / 1024 / 4096 and GQA 1 / 4 / 7 / 8.
    run_q8_kv_attention_case(64U, 4U, 2U, 16U, 1U, 1U, false);
    run_q8_kv_attention_case(64U, 4U, 2U, 16U, 64U, 4U, false);
    run_q8_kv_attention_case(64U, 4U, 2U, 16U, 1024U, 8U, false);
    run_q8_kv_attention_case(64U, 4U, 2U, 16U, 4096U, 1U, false);
    run_q8_kv_attention_case(64U, 1U, 4U, 16U, 65U, 4U, false);
    run_q8_kv_attention_case(64U, 8U, 1U, 16U, 64U, 16U, false);
    run_q8_kv_attention_case(64U, 4U, 1U, 16U, 64U, 17U, true);
    run_q8_kv_attention_case(64U, 4U, 1U, 16U, 4096U, 17U, true);
    run_q8_kv_attention_case(128U, 7U, 4U, 16U, 1024U, 4U, false);
    run_q8_kv_attention_case(128U, 7U, 4U, 16U, 64U, 17U, true);
    run_q8_kv_attention_case(128U, 8U, 2U, 16U, 1024U, 8U, false);

    // Quantized append kernel: rope K + store quantized K/V vs CPU reference.
    const std::uint32_t head_dim = 64U;
    const std::uint32_t q_heads = 4U;
    const std::uint32_t kv_heads = 2U;
    const std::uint32_t block_size = 16U;
    const udf::core::KvQ8Layout layout =
        udf::core::KvQ8Layout::build(block_size, kv_heads, head_dim);
    std::vector<std::uint16_t> q(q_heads * head_dim), k(kv_heads * head_dim),
        v(kv_heads * head_dim);
    std::uint64_t seed = 0xABC123ULL;
    for (auto& x : q) x = gguf_f32_to_fp16(deterministic_float(seed, 0.25f));
    for (auto& x : k) x = gguf_f32_to_fp16(deterministic_float(seed, 0.25f));
    for (auto& x : v) x = gguf_f32_to_fp16(deterministic_float(seed, 0.25f));
    const std::uint32_t phys_blocks = 2U;
    const std::uint64_t pair_bytes = 2ULL * layout.half_bytes;
    const std::uint32_t append_extra = 2U;
    std::vector<std::uint32_t> append_off256(phys_blocks, 0);
    for (std::uint32_t p = 0; p < phys_blocks; ++p) {
        append_off256[p] = static_cast<std::uint32_t>((p + append_extra) * pair_bytes >> 8);
    }
    std::vector<std::uint8_t> kv_buf(
        static_cast<std::size_t>(phys_blocks + append_extra) * pair_bytes, 0);
    std::vector<std::int32_t> bt = {1, 0};
    std::vector<std::int32_t> pos = {3};
    std::vector<std::int32_t> slots = {0};
    auto* d_q = dev_alloc<std::uint16_t>(q.size());
    auto* d_k = dev_alloc<std::uint16_t>(k.size());
    auto* d_v = dev_alloc<std::uint16_t>(v.size());
    auto* d_kv = dev_alloc<std::uint8_t>(kv_buf.size());
    auto* d_bt = dev_alloc<std::int32_t>(bt.size());
    auto* d_pos = dev_alloc<std::int32_t>(1);
    auto* d_slots = dev_alloc<std::int32_t>(1);
    auto* d_off = dev_alloc<std::uint32_t>(phys_blocks);
    upload(d_q, q);
    upload(d_k, k);
    upload(d_v, v);
    upload(d_kv, kv_buf);
    upload(d_bt, bt);
    upload(d_pos, pos);
    upload(d_slots, slots);
    upload(d_off, append_off256);
    udf::backends::cuda_kernels::launch_qk_norm_rope_and_append_kv_q8(
        d_q, d_k, d_v, nullptr, nullptr, d_kv, d_pos, d_slots, d_bt, 1U, q_heads, kv_heads,
        head_dim, block_size, 2U, false, false, 1000000.0f, 1e-6f, 0, d_off,
        static_cast<std::uint32_t>(layout.half_bytes),
        static_cast<std::uint32_t>(layout.scale_region_bytes));
    check_cuda(cudaDeviceSynchronize(), "sync q8 append");
    download(kv_buf, d_kv);
    // Compare stored K/V against CPU rope + quantize reference.
    const std::uint32_t phys = 1U; // block_table[logical 0]=1 for pos 3
    const std::uint32_t off = 3U;
    const std::size_t half_dim = head_dim / 2;
    std::vector<float> ref_k(kv_heads * head_dim), ref_v(kv_heads * head_dim);
    for (std::uint32_t kh = 0; kh < kv_heads; ++kh) {
        for (std::uint32_t d = 0; d < head_dim; ++d) {
            const float x = gguf_fp16_to_f32(k[kh * head_dim + d]);
            ref_v[kh * head_dim + d] = gguf_fp16_to_f32(v[kh * head_dim + d]);
            (void)x;
        }
    }
    for (std::uint32_t kh = 0; kh < kv_heads; ++kh) {
        for (std::uint32_t d = 0; d < half_dim; ++d) {
            const float freq = 1.0f / std::pow(1000000.0f, static_cast<float>(2U * d) / head_dim);
            const float s = std::sin(3.0f * freq);
            const float c = std::cos(3.0f * freq);
            const float x0 = gguf_fp16_to_f32(k[kh * head_dim + d]);
            const float x1 = gguf_fp16_to_f32(k[kh * head_dim + d + half_dim]);
            ref_k[kh * head_dim + d] = x0 * c - x1 * s;
            ref_k[kh * head_dim + d + half_dim] = x1 * c + x0 * s;
        }
    }
    std::vector<float> got_k(kv_heads * head_dim), got_v(kv_heads * head_dim);
    const std::uint8_t* kbase =
        kv_buf.data() + (static_cast<std::size_t>(append_off256[phys]) << 8);
    const std::uint8_t* vbase = kbase + layout.half_bytes;
    for (std::uint32_t kh = 0; kh < kv_heads; ++kh) {
        const std::size_t scale_off = layout.scale_byte_offset(kh, off);
        const std::uint16_t ks = static_cast<std::uint16_t>(kbase[scale_off] |
                                                            (kbase[scale_off + 1] << 8));
        const std::uint16_t vs = static_cast<std::uint16_t>(vbase[scale_off] |
                                                            (vbase[scale_off + 1] << 8));
        std::vector<std::int8_t> kq(head_dim), vq(head_dim);
        for (std::uint32_t d = 0; d < head_dim; ++d) {
            kq[d] = static_cast<std::int8_t>(kbase[layout.data_byte_offset(kh, off) + d]);
            vq[d] = static_cast<std::int8_t>(vbase[layout.data_byte_offset(kh, off) + d]);
        }
        std::vector<float> dk(head_dim), dv(head_dim);
        udf::core::kv_q8_dequantize_vector(kq.data(), ks, head_dim, dk.data());
        udf::core::kv_q8_dequantize_vector(vq.data(), vs, head_dim, dv.data());
        for (std::uint32_t d = 0; d < head_dim; ++d) {
            got_k[kh * head_dim + d] = dk[d];
            got_v[kh * head_dim + d] = dv[d];
        }
    }
    float err_k = 0.0f, err_v = 0.0f;
    for (std::uint32_t i = 0; i < kv_heads * head_dim; ++i) {
        err_k = std::max(err_k, std::fabs(got_k[i] - ref_k[i]));
        err_v = std::max(err_v, std::fabs(got_v[i] - ref_v[i]));
    }
    // Quantization step is ~amax/127 <= 0.01 plus FP16/RoPE rounding tolerance.
    expect(err_k < 0.03f, "q8 append K matches rope + quantize reference");
    expect(err_v < 0.03f, "q8 append V matches quantize reference");
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_kv);
    cudaFree(d_bt);
    cudaFree(d_pos);
    cudaFree(d_slots);
    cudaFree(d_off);
    std::cout << "[PASS] test_q8_kv_attention\n";
}

void test_attention() {
    // Split-KV decode: ctx 1 / 64 / 1024 / 4096 and M 1 / 4 / 8.
    run_attention_case(64U, 4U, 2U, 16U, 1U, 1U, true, false);
    run_attention_case(64U, 4U, 2U, 16U, 64U, 4U, true, false);
    run_attention_case(64U, 4U, 2U, 16U, 1024U, 8U, true, false);
    run_attention_case(64U, 4U, 2U, 16U, 4096U, 1U, true, false);
    run_attention_case(64U, 1U, 4U, 16U, 65U, 4U, true, false);
    // Legacy vec decode must agree too.
    run_attention_case(64U, 4U, 2U, 16U, 64U, 4U, false, false);
    // Tiled subwarp prefill: M 17 / 64 / 256 and long context.
    run_attention_case(64U, 4U, 1U, 16U, 64U, 17U, false, true);
    run_attention_case(64U, 4U, 1U, 16U, 4096U, 17U, false, true);
    run_attention_case(64U, 4U, 1U, 16U, 64U, 64U, false, true);
    run_attention_case(64U, 4U, 1U, 16U, 1024U, 256U, false, true);
    // Qwen2.5-VL-style head_dim=128, GQA=7.
    run_attention_case(128U, 7U, 4U, 16U, 1024U, 4U, true, false);
    run_attention_case(128U, 7U, 4U, 16U, 64U, 17U, false, true);
    run_attention_case(128U, 7U, 4U, 16U, 4096U, 1U, true, false);
}

// ---------------------------------------------------------------------------
// Fused elementwise kernels.
// ---------------------------------------------------------------------------
void test_fused_elementwise() {
    std::uint64_t seed = 0xF05ED123ULL;
    for (std::uint32_t count : {1024U, 1023U}) {
        std::vector<std::uint16_t> gate(count), up(count), add(count), acc(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            gate[i] = gguf_f32_to_fp16(deterministic_float(seed, 2.0f));
            up[i] = gguf_f32_to_fp16(deterministic_float(seed, 1.5f));
            add[i] = gguf_f32_to_fp16(deterministic_float(seed, 1.0f));
            acc[i] = gguf_f32_to_fp16(deterministic_float(seed, 1.0f));
        }
        std::uint16_t* d_g = dev_alloc<std::uint16_t>(count);
        std::uint16_t* d_u = dev_alloc<std::uint16_t>(count);
        std::uint16_t* d_o = dev_alloc<std::uint16_t>(count);
        std::uint16_t* d_a = dev_alloc<std::uint16_t>(count);
        std::uint16_t* d_r = dev_alloc<std::uint16_t>(count);
        upload(d_g, gate);
        upload(d_u, up);
        upload(d_a, add);
        upload(d_r, acc);

        udf::backends::cuda_kernels::launch_swiglu_f16(d_g, d_u, d_o, count, 0);
        udf::backends::cuda_kernels::launch_add_residual_f16(d_a, d_r, count, 0);
        check_cuda(cudaDeviceSynchronize(), "sync elementwise");
        std::vector<std::uint16_t> out(count), res(count);
        download(out, d_o);
        download(res, d_r);
        float max_err = 0.0f;
        for (std::uint32_t i = 0; i < count; ++i) {
            const float g = gguf_fp16_to_f32(gate[i]);
            const float u = gguf_fp16_to_f32(up[i]);
            const float ref = (g / (1.0f + std::exp(-g))) * u;
            max_err = std::max(max_err,
                               std::fabs(ref - gguf_fp16_to_f32(out[i])));
            const float ref_add = gguf_fp16_to_f32(add[i]) + gguf_fp16_to_f32(acc[i]);
            max_err = std::max(max_err,
                               std::fabs(ref_add - gguf_fp16_to_f32(res[i])));
        }
        expect(max_err < 1e-3f, "swiglu/add_residual within 1e-3");
        cudaFree(d_g);
        cudaFree(d_u);
        cudaFree(d_o);
        cudaFree(d_a);
        cudaFree(d_r);
    }

    for (std::uint32_t hidden : {256U, 195U}) {
        const std::uint32_t rows = 3U;
        const std::size_t elems = static_cast<std::size_t>(rows) * hidden;
        std::vector<std::uint16_t> x(elems), res_in(elems);
        std::vector<float> w(hidden);
        for (std::size_t i = 0; i < elems; ++i) {
            x[i] = gguf_f32_to_fp16(deterministic_float(seed, 0.8f));
            res_in[i] = gguf_f32_to_fp16(deterministic_float(seed, 0.6f));
        }
        for (std::uint32_t c = 0; c < hidden; ++c) {
            w[c] = 1.0f + deterministic_float(seed, 0.05f);
        }
        std::uint16_t* d_x = dev_alloc<std::uint16_t>(elems);
        std::uint16_t* d_res = dev_alloc<std::uint16_t>(elems);
        float* d_w = dev_alloc<float>(hidden);
        std::uint16_t* d_out = dev_alloc<std::uint16_t>(elems);
        upload(d_x, x);
        upload(d_w, w);
        const float eps = 1e-5f;
        for (std::uint32_t mode = 0; mode < 3U; ++mode) {
            if (mode != 0U) upload(d_res, res_in);
            udf::backends::cuda_kernels::launch_rmsnorm_residual_f16(
                d_x, mode == 0U ? nullptr : d_res, d_w, d_out, rows, hidden, eps, mode, 0);
            check_cuda(cudaDeviceSynchronize(), "sync rmsnorm_residual");
            std::vector<std::uint16_t> out(elems), res_out(elems);
            download(out, d_out);
            if (mode != 0U) download(res_out, d_res);
            float max_err = 0.0f;
            for (std::uint32_t r = 0; r < rows; ++r) {
                const std::size_t base = static_cast<std::size_t>(r) * hidden;
                std::vector<float> tmp(hidden);
                double ss = 0.0;
                for (std::uint32_t c = 0; c < hidden; ++c) {
                    float v = gguf_fp16_to_f32(x[base + c]);
                    if (mode == 1U) v += gguf_fp16_to_f32(res_in[base + c]);
                    tmp[c] = v;
                    ss += static_cast<double>(v) * v;
                }
                const float inv_rms =
                    static_cast<float>(1.0 / std::sqrt(ss / hidden + eps));
                for (std::uint32_t c = 0; c < hidden; ++c) {
                    // Scalar (non-vectorised) path re-reads the rounded residual.
                    float src = tmp[c];
                    if (mode != 0U && ((hidden & 7U) != 0U)) {
                        src = gguf_fp16_to_f32(res_out[base + c]);
                    }
                    const float ref = src * inv_rms * w[c];
                    max_err = std::max(
                        max_err, std::fabs(ref - gguf_fp16_to_f32(out[base + c])));
                    if (mode != 0U) {
                        max_err = std::max(
                            max_err,
                            std::fabs(tmp[c] - gguf_fp16_to_f32(res_out[base + c])));
                    }
                }
            }
            expect(max_err < 1e-3f, "rmsnorm_residual fused within 1e-3");
        }
        cudaFree(d_x);
        cudaFree(d_res);
        cudaFree(d_w);
        cudaFree(d_out);
    }
}

// ---------------------------------------------------------------------------
// Unified GPU sampler (greedy + repetition penalty + seeded stochastic).
// ---------------------------------------------------------------------------
void test_sampling() {
    const std::uint32_t vocab = 128;
    const std::uint32_t rows = 2;
    const std::uint32_t max_stages = 1;
    std::vector<float> logits(static_cast<std::size_t>(rows) * vocab, -1.0f);
    std::uint64_t base_seed = 99ULL;
    for (std::uint32_t i = 0; i < vocab; ++i) {
        logits[i] = deterministic_float(base_seed, 1.0f);
    }
    logits[17] = 5.0f;
    logits[23] = 2.0f;
    logits[vocab + 99] = 3.0f;

    float* d_logits = dev_alloc<float>(logits.size());
    CudaSampleCandidate* d_partials =
        dev_alloc<CudaSampleCandidate>(rows * max_stages * 128U);
    std::int32_t* d_out = dev_alloc<std::int32_t>(rows);
    std::uint64_t* d_rng = dev_alloc<std::uint64_t>(rows);
    const std::uint32_t hist_stride = 8U;
    std::int32_t* d_hist = dev_alloc<std::int32_t>(rows * hist_stride);
    std::uint32_t* d_hist_len = dev_alloc<std::uint32_t>(rows);
    CudaSampleDynamicMeta* d_meta = dev_alloc<CudaSampleDynamicMeta>(rows);

    std::vector<std::int32_t> hist(rows * hist_stride, 0);
    hist[0] = 17;
    std::vector<std::uint32_t> hist_len = {1U, 0U};
    upload(d_hist, hist);
    upload(d_hist_len, hist_len);

    std::vector<CudaSampleDynamicMeta> meta(rows);
    for (auto& m : meta) {
        m.is_greedy = 1U;
        m.top_k = 0U;
        m.num_stages = max_stages;
        m.vocab_size = vocab;
        m.inv_temp = 1.0f;
        m.top_p = 1.0f;
        m.rep_penalty = 10.0f;
        m.pad0 = 0U;
    }
    upload(d_meta, meta);
    upload(d_logits, logits);
    std::vector<std::uint64_t> rng = {1234ULL, 5678ULL};
    upload(d_rng, rng);
    udf::backends::cuda_kernels::launch_sample_unified_f32(
        d_logits, d_meta, d_hist, d_hist_len, hist_stride, d_partials, d_out, d_rng, rows,
        vocab, max_stages, 0);
    check_cuda(cudaDeviceSynchronize(), "sync sample greedy");
    std::vector<std::int32_t> out(rows);
    download(out, d_out);
    expect(out[0] == 23, "greedy repetition penalty picks runner-up");
    expect(out[1] == 99, "greedy picks max without history");

    // Seeded stochastic sampling is repeatable with identical seed.
    for (auto& m : meta) {
        m.is_greedy = 0U;
        m.top_k = 8U;
        m.top_p = 0.95f;
        m.rep_penalty = 1.0f;
    }
    std::vector<std::uint64_t> rng_a = {0xCAFEBABEULL, 7ULL};
    std::vector<std::uint64_t> rng_b = rng_a;
    std::vector<std::int32_t> tok_a(rows), tok_b(rows);
    upload(d_logits, logits);
    upload(d_meta, meta);
    upload(d_rng, rng_a);
    udf::backends::cuda_kernels::launch_sample_unified_f32(
        d_logits, d_meta, d_hist, d_hist_len, hist_stride, d_partials, d_out, d_rng, rows,
        vocab, max_stages, 0);
    check_cuda(cudaDeviceSynchronize(), "sync sample stochastic a");
    download(tok_a, d_out);
    upload(d_logits, logits);
    upload(d_rng, rng_b);
    udf::backends::cuda_kernels::launch_sample_unified_f32(
        d_logits, d_meta, d_hist, d_hist_len, hist_stride, d_partials, d_out, d_rng, rows,
        vocab, max_stages, 0);
    check_cuda(cudaDeviceSynchronize(), "sync sample stochastic b");
    download(tok_b, d_out);
    expect(tok_a == tok_b, "stochastic sampling deterministic for same seed");
    for (auto t : tok_a) expect(t >= 0 && t < static_cast<std::int32_t>(vocab), "token in vocab");

    cudaFree(d_logits);
    cudaFree(d_partials);
    cudaFree(d_out);
    cudaFree(d_rng);
    cudaFree(d_hist);
    cudaFree(d_hist_len);
    cudaFree(d_meta);
}

// Step 4A: k8v4 Split-K (split_count=8) Decode and GQA Prefill parity at seq_len=2048.
void test_k8v4_split_and_prefill_parity() {
    constexpr std::uint32_t q_heads = 32U;
    constexpr std::uint32_t kv_heads = 4U;
    constexpr std::uint32_t head_dim = 128U;
    constexpr std::uint32_t block_size = 16U;
    constexpr std::uint32_t ctx = 2048U;
    constexpr std::uint32_t max_blocks = ctx / block_size;
    constexpr std::uint32_t split_count = 8U;

    const auto k_layout = udf::core::KvQ8Layout::build(block_size, kv_heads, head_dim);
    const std::uint32_t k_bytes = static_cast<std::uint32_t>(k_layout.half_bytes);
    const std::uint32_t v_bytes =
        block_size * kv_heads * (head_dim / 32U) * 18U;
    const std::size_t pair_bytes = static_cast<std::size_t>(k_bytes) + v_bytes;

    std::uint64_t seed = 0x1A2B3C4D5E6F7788ULL;
    std::vector<std::uint8_t> h_kv(static_cast<std::size_t>(max_blocks) * pair_bytes, 0U);
    for (std::uint32_t b = 0; b < max_blocks; ++b) {
        std::uint8_t* blk = h_kv.data() + static_cast<std::size_t>(b) * pair_bytes;
        // K (Q8_0)
        std::vector<float> kf(static_cast<std::size_t>(block_size) * kv_heads * head_dim);
        for (float& x : kf) x = deterministic_float(seed, 0.25f);
        udf::core::kv_q8_quantize_half_block(kf.data(), block_size, kv_heads, head_dim, blk);
        // V (Block-32 Q4_0, 18 bytes / 32 elems)
        std::uint8_t* v_base = blk + k_bytes;
        for (std::uint32_t off = 0; off < block_size; ++off) {
            for (std::uint32_t kvh = 0; kvh < kv_heads; ++kvh) {
                for (std::uint32_t blk32 = 0; blk32 < head_dim / 32U; ++blk32) {
                    std::uint8_t* dst = v_base +
                        ((static_cast<std::size_t>(off) * kv_heads + kvh) * (head_dim / 32U) + blk32) * 18U;
                    const std::uint16_t sc = gguf_f32_to_fp16(0.05f + 0.01f * ((off + kvh + blk32) & 3U));
                    dst[0] = static_cast<std::uint8_t>(sc & 0xFFU);
                    dst[1] = static_cast<std::uint8_t>((sc >> 8U) & 0xFFU);
                    for (std::uint32_t j = 0; j < 16U; ++j) {
                        const std::uint8_t lo = static_cast<std::uint8_t>((seed = seed * 6364136223846793005ULL + 1ULL, (seed >> 56U) & 0x0FU));
                        const std::uint8_t hi = static_cast<std::uint8_t>((seed = seed * 6364136223846793005ULL + 1ULL, (seed >> 56U) & 0x0FU));
                        dst[2U + j] = static_cast<std::uint8_t>(lo | (hi << 4U));
                    }
                }
            }
        }
    }

    std::vector<std::int32_t> bt(max_blocks);
    for (std::uint32_t i = 0; i < max_blocks; ++i) bt[i] = static_cast<std::int32_t>(i);
    std::vector<std::int32_t> sl = {static_cast<std::int32_t>(ctx)};
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

    auto* d_kv = dev_alloc<std::uint8_t>(h_kv.size());
    auto* d_bt = dev_alloc<std::int32_t>(max_blocks);
    auto* d_sl = dev_alloc<std::int32_t>(1);
    auto* d_partial = dev_alloc<float>(32ULL * q_heads * split_count * (head_dim + 2U));
    upload(d_kv, h_kv);
    upload(d_bt, bt);
    upload(d_sl, sl);

    // 1. Decode (num_tokens=1): split_count=8 vs split_count=0 reference
    {
        const std::size_t q_elems = static_cast<std::size_t>(q_heads) * head_dim;
        std::vector<std::uint16_t> h_q(q_elems);
        for (auto& x : h_q) x = gguf_f32_to_fp16(deterministic_float(seed, 0.3f));
        std::vector<std::int32_t> pos = {static_cast<std::int32_t>(ctx - 1U)};
        std::vector<std::int32_t> slots = {0};
        auto* d_q = dev_alloc<std::uint16_t>(q_elems);
        auto* d_pos = dev_alloc<std::int32_t>(1);
        auto* d_slots = dev_alloc<std::int32_t>(1);
        auto* d_ref = dev_alloc<std::uint16_t>(q_elems);
        auto* d_spl = dev_alloc<std::uint16_t>(q_elems);
        upload(d_q, h_q);
        upload(d_pos, pos);
        upload(d_slots, slots);

        udf::backends::cuda_kernels::launch_paged_attention_k8v4(
            d_q, d_kv, d_bt, d_sl, d_pos, d_slots, d_ref, 1U, q_heads, kv_heads, head_dim,
            block_size, max_blocks, inv_sqrt_d, 0, nullptr, k_bytes, v_bytes,
            static_cast<std::uint32_t>(k_layout.scale_region_bytes), nullptr, 0U, false);
        udf::backends::cuda_kernels::launch_paged_attention_k8v4(
            d_q, d_kv, d_bt, d_sl, d_pos, d_slots, d_spl, 1U, q_heads, kv_heads, head_dim,
            block_size, max_blocks, inv_sqrt_d, 0, nullptr, k_bytes, v_bytes,
            static_cast<std::uint32_t>(k_layout.scale_region_bytes), d_partial, split_count, false);
        check_cuda(cudaDeviceSynchronize(), "sync k8v4 split decode");

        std::vector<std::uint16_t> h_ref(q_elems), h_spl(q_elems);
        download(h_ref, d_ref);
        download(h_spl, d_spl);
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < q_elems; ++i) {
            max_diff = std::max(max_diff, std::fabs(gguf_fp16_to_f32(h_ref[i]) - gguf_fp16_to_f32(h_spl[i])));
        }
        expect(max_diff < 1e-3f, "k8v4 split-K decode parity < 1e-3");
        cudaFree(d_q); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_ref); cudaFree(d_spl);
    }

    // 2. GQA Prefill (num_tokens=32): single_seq_batch=true vs false reference
    {
        constexpr std::uint32_t nt = 32U;
        const std::size_t q_elems = static_cast<std::size_t>(nt) * q_heads * head_dim;
        std::vector<std::uint16_t> h_q(q_elems);
        for (auto& x : h_q) x = gguf_f32_to_fp16(deterministic_float(seed, 0.3f));
        std::vector<std::int32_t> pos(nt), slots(nt, 0);
        for (std::uint32_t t = 0; t < nt; ++t) pos[t] = static_cast<std::int32_t>(ctx - nt + t);
        auto* d_q = dev_alloc<std::uint16_t>(q_elems);
        auto* d_pos = dev_alloc<std::int32_t>(nt);
        auto* d_slots = dev_alloc<std::int32_t>(nt);
        auto* d_ref = dev_alloc<std::uint16_t>(q_elems);
        auto* d_pre = dev_alloc<std::uint16_t>(q_elems);
        upload(d_q, h_q);
        upload(d_pos, pos);
        upload(d_slots, slots);

        udf::backends::cuda_kernels::launch_paged_attention_k8v4(
            d_q, d_kv, d_bt, d_sl, d_pos, d_slots, d_ref, nt, q_heads, kv_heads, head_dim,
            block_size, max_blocks, inv_sqrt_d, 0, nullptr, k_bytes, v_bytes,
            static_cast<std::uint32_t>(k_layout.scale_region_bytes), nullptr, 0U, false);
        udf::backends::cuda_kernels::launch_paged_attention_k8v4(
            d_q, d_kv, d_bt, d_sl, d_pos, d_slots, d_pre, nt, q_heads, kv_heads, head_dim,
            block_size, max_blocks, inv_sqrt_d, 0, nullptr, k_bytes, v_bytes,
            static_cast<std::uint32_t>(k_layout.scale_region_bytes), nullptr, 0U, true);
        check_cuda(cudaDeviceSynchronize(), "sync k8v4 gqa prefill");

        std::vector<std::uint16_t> h_ref(q_elems), h_pre(q_elems);
        download(h_ref, d_ref);
        download(h_pre, d_pre);
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < q_elems; ++i) {
            max_diff = std::max(max_diff, std::fabs(gguf_fp16_to_f32(h_ref[i]) - gguf_fp16_to_f32(h_pre[i])));
        }
        expect(max_diff < 1e-3f, "k8v4 GQA prefill parity < 1e-3");
        cudaFree(d_q); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_ref); cudaFree(d_pre);
    }

    cudaFree(d_kv); cudaFree(d_bt); cudaFree(d_sl); cudaFree(d_partial);
}

// Step 4A: q4_0 rotated-domain Split-K Decode and GQA Prefill parity at seq_len=2048.
void test_q4_split_and_prefill_parity() {
    constexpr std::uint32_t q_heads = 32U;
    constexpr std::uint32_t kv_heads = 4U;
    constexpr std::uint32_t head_dim = 128U;
    constexpr std::uint32_t block_size = 16U;
    constexpr std::uint32_t ctx = 2048U;
    constexpr std::uint32_t max_blocks = ctx / block_size;
    constexpr std::uint32_t split_count = 8U;

    const std::uint32_t k_bytes = block_size * kv_heads * (head_dim / 32U) * 18U;
    const std::uint32_t v_bytes = k_bytes;
    const std::size_t pair_bytes = static_cast<std::size_t>(k_bytes) + v_bytes;

    std::uint64_t seed = 0x9988776655443322ULL;
    std::vector<std::uint8_t> h_kv(static_cast<std::size_t>(max_blocks) * pair_bytes, 0U);
    for (std::uint32_t b = 0; b < max_blocks; ++b) {
        std::uint8_t* blk = h_kv.data() + static_cast<std::size_t>(b) * pair_bytes;
        for (int half = 0; half < 2; ++half) {
            std::uint8_t* base = blk + (half ? k_bytes : 0U);
            for (std::uint32_t off = 0; off < block_size; ++off) {
                for (std::uint32_t kvh = 0; kvh < kv_heads; ++kvh) {
                    for (std::uint32_t blk32 = 0; blk32 < head_dim / 32U; ++blk32) {
                        std::uint8_t* dst = base +
                            ((static_cast<std::size_t>(off) * kv_heads + kvh) * (head_dim / 32U) + blk32) * 18U;
                        const std::uint16_t sc = gguf_f32_to_fp16(0.05f + 0.01f * ((off + kvh + blk32) & 3U));
                        dst[0] = static_cast<std::uint8_t>(sc & 0xFFU);
                        dst[1] = static_cast<std::uint8_t>((sc >> 8U) & 0xFFU);
                        for (std::uint32_t j = 0; j < 16U; ++j) {
                            const std::uint8_t lo = static_cast<std::uint8_t>((seed = seed * 6364136223846793005ULL + 1ULL, (seed >> 56U) & 0x0FU));
                            const std::uint8_t hi = static_cast<std::uint8_t>((seed = seed * 6364136223846793005ULL + 1ULL, (seed >> 56U) & 0x0FU));
                            dst[2U + j] = static_cast<std::uint8_t>(lo | (hi << 4U));
                        }
                    }
                }
            }
        }
    }

    std::vector<std::int32_t> bt(max_blocks);
    for (std::uint32_t i = 0; i < max_blocks; ++i) bt[i] = static_cast<std::int32_t>(i);
    std::vector<std::int32_t> sl = {static_cast<std::int32_t>(ctx)};
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

    auto* d_kv = dev_alloc<std::uint8_t>(h_kv.size());
    auto* d_bt = dev_alloc<std::int32_t>(max_blocks);
    auto* d_sl = dev_alloc<std::int32_t>(1);
    auto* d_partial = dev_alloc<float>(32ULL * q_heads * split_count * (head_dim + 2U));
    upload(d_kv, h_kv);
    upload(d_bt, bt);
    upload(d_sl, sl);

    // 1. Decode (num_tokens=1): split_count=8 rotated-domain + single inverse vs split_count=0
    {
        const std::size_t q_elems = static_cast<std::size_t>(q_heads) * head_dim;
        std::vector<std::uint16_t> h_q(q_elems);
        for (auto& x : h_q) x = gguf_f32_to_fp16(deterministic_float(seed, 0.3f));
        std::vector<std::int32_t> pos = {static_cast<std::int32_t>(ctx - 1U)};
        std::vector<std::int32_t> slots = {0};
        auto* d_q = dev_alloc<std::uint16_t>(q_elems);
        auto* d_pos = dev_alloc<std::int32_t>(1);
        auto* d_slots = dev_alloc<std::int32_t>(1);
        auto* d_ref = dev_alloc<std::uint16_t>(q_elems);
        auto* d_spl = dev_alloc<std::uint16_t>(q_elems);
        upload(d_q, h_q);
        upload(d_pos, pos);
        upload(d_slots, slots);

        udf::backends::cuda_kernels::launch_paged_attention_q4(
            d_q, d_kv, d_bt, d_sl, d_pos, d_slots, d_ref, 1U, q_heads, kv_heads, head_dim,
            block_size, max_blocks, inv_sqrt_d, 0, nullptr, k_bytes, v_bytes, nullptr, 0U, false);
        udf::backends::cuda_kernels::launch_paged_attention_q4(
            d_q, d_kv, d_bt, d_sl, d_pos, d_slots, d_spl, 1U, q_heads, kv_heads, head_dim,
            block_size, max_blocks, inv_sqrt_d, 0, nullptr, k_bytes, v_bytes, d_partial, split_count, false);
        check_cuda(cudaDeviceSynchronize(), "sync q4 split decode");

        std::vector<std::uint16_t> h_ref(q_elems), h_spl(q_elems);
        download(h_ref, d_ref);
        download(h_spl, d_spl);
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < q_elems; ++i) {
            max_diff = std::max(max_diff, std::fabs(gguf_fp16_to_f32(h_ref[i]) - gguf_fp16_to_f32(h_spl[i])));
        }
        expect(max_diff < 1e-3f, "q4_0 split-K decode parity < 1e-3");
        cudaFree(d_q); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_ref); cudaFree(d_spl);
    }

    // 2. GQA Prefill (num_tokens=32): single_seq_batch=true vs false reference
    {
        constexpr std::uint32_t nt = 32U;
        const std::size_t q_elems = static_cast<std::size_t>(nt) * q_heads * head_dim;
        std::vector<std::uint16_t> h_q(q_elems);
        for (auto& x : h_q) x = gguf_f32_to_fp16(deterministic_float(seed, 0.3f));
        std::vector<std::int32_t> pos(nt), slots(nt, 0);
        for (std::uint32_t t = 0; t < nt; ++t) pos[t] = static_cast<std::int32_t>(ctx - nt + t);
        auto* d_q = dev_alloc<std::uint16_t>(q_elems);
        auto* d_pos = dev_alloc<std::int32_t>(nt);
        auto* d_slots = dev_alloc<std::int32_t>(nt);
        auto* d_ref = dev_alloc<std::uint16_t>(q_elems);
        auto* d_pre = dev_alloc<std::uint16_t>(q_elems);
        upload(d_q, h_q);
        upload(d_pos, pos);
        upload(d_slots, slots);

        udf::backends::cuda_kernels::launch_paged_attention_q4(
            d_q, d_kv, d_bt, d_sl, d_pos, d_slots, d_ref, nt, q_heads, kv_heads, head_dim,
            block_size, max_blocks, inv_sqrt_d, 0, nullptr, k_bytes, v_bytes, nullptr, 0U, false);
        udf::backends::cuda_kernels::launch_paged_attention_q4(
            d_q, d_kv, d_bt, d_sl, d_pos, d_slots, d_pre, nt, q_heads, kv_heads, head_dim,
            block_size, max_blocks, inv_sqrt_d, 0, nullptr, k_bytes, v_bytes, nullptr, 0U, true);
        check_cuda(cudaDeviceSynchronize(), "sync q4 gqa prefill");

        std::vector<std::uint16_t> h_ref(q_elems), h_pre(q_elems);
        download(h_ref, d_ref);
        download(h_pre, d_pre);
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < q_elems; ++i) {
            max_diff = std::max(max_diff, std::fabs(gguf_fp16_to_f32(h_ref[i]) - gguf_fp16_to_f32(h_pre[i])));
        }
        expect(max_diff < 1e-3f, "q4_0 GQA prefill parity < 1e-3");
        cudaFree(d_q); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_ref); cudaFree(d_pre);
    }

    cudaFree(d_kv); cudaFree(d_bt); cudaFree(d_sl); cudaFree(d_partial);
}

// Step 4A: Fused Grouped MoE batch=4 vs 4x batch=1 bit-exact determinism parity.
void test_fused_moe_batch4_parity_and_determinism() {
    constexpr std::uint32_t num_experts = 8U;
    constexpr std::uint32_t top_k = 2U;
    constexpr std::uint32_t batch = 4U;
    constexpr std::uint32_t hidden = 256U;
    constexpr std::uint32_t inter = 256U;
    constexpr std::uint32_t type = static_cast<std::uint32_t>(udf::core::GgmlType::Q8_0);
    constexpr std::uint32_t block_elems = 32U;
    constexpr std::uint32_t block_bytes = 34U;
    constexpr std::uint32_t row_stride = (hidden / block_elems) * block_bytes;
    const std::size_t mat_bytes = static_cast<std::size_t>(inter) * row_stride;

    std::uint64_t seed = 0x55AA1234DEADBEEFULL;
    std::vector<std::uint8_t*> d_gate(num_experts), d_up(num_experts), d_down(num_experts);
    std::vector<const void*> h_gp(num_experts), h_up(num_experts), h_dp(num_experts);
    for (std::uint32_t e = 0; e < num_experts; ++e) {
        std::vector<std::uint8_t> buf(mat_bytes);
        auto fill_q8 = [&]() {
            for (std::size_t blk = 0; blk < mat_bytes / block_bytes; ++blk) {
                const std::uint16_t sc = gguf_f32_to_fp16(0.01f + 0.005f * (blk & 3U));
                buf[blk * block_bytes] = static_cast<std::uint8_t>(sc & 0xFFU);
                buf[blk * block_bytes + 1U] = static_cast<std::uint8_t>((sc >> 8U) & 0xFFU);
                for (std::size_t j = 2; j < block_bytes; ++j) {
                    buf[blk * block_bytes + j] = static_cast<std::uint8_t>(
                        (seed = seed * 6364136223846793005ULL + 1ULL, static_cast<std::int8_t>((seed >> 56U) % 15U) - 7));
                }
            }
        };
        d_gate[e] = dev_alloc<std::uint8_t>(mat_bytes); fill_q8(); upload(d_gate[e], buf);
        d_up[e]   = dev_alloc<std::uint8_t>(mat_bytes); fill_q8(); upload(d_up[e], buf);
        d_down[e] = dev_alloc<std::uint8_t>(mat_bytes); fill_q8(); upload(d_down[e], buf);
        h_gp[e] = d_gate[e]; h_up[e] = d_up[e]; h_dp[e] = d_down[e];
    }

    auto* d_gp = dev_alloc<const void*>(num_experts);
    auto* d_up_p = dev_alloc<const void*>(num_experts);
    auto* d_dp = dev_alloc<const void*>(num_experts);
    upload(d_gp, h_gp); upload(d_up_p, h_up); upload(d_dp, h_dp);

    std::vector<std::uint16_t> h_x(batch * hidden);
    for (auto& v : h_x) v = gguf_f32_to_fp16(deterministic_float(seed, 0.5f));
    std::vector<std::int32_t> h_ids = {0, 3, 2, 7, 1, 5, 4, 6};
    std::vector<float> h_w = {0.6f, 0.4f, 0.7f, 0.3f, 0.55f, 0.45f, 0.65f, 0.35f};

    auto* d_x = dev_alloc<std::uint16_t>(batch * hidden);
    auto* d_ids = dev_alloc<std::int32_t>(batch * top_k);
    auto* d_w = dev_alloc<float>(batch * top_k);
    auto* d_xq = dev_alloc<udf::backends::cuda_kernels::CudaQ8Block>(batch * top_k * (hidden / 32U));
    auto* d_gate_out = dev_alloc<std::uint16_t>(batch * top_k * inter);
    auto* d_down_out = dev_alloc<std::uint16_t>(batch * top_k * hidden);
    auto* d_out_b4_a = dev_alloc<std::uint16_t>(batch * hidden);
    auto* d_out_b4_b = dev_alloc<std::uint16_t>(batch * hidden);
    auto* d_out_ref  = dev_alloc<std::uint16_t>(batch * hidden);
    upload(d_x, h_x); upload(d_ids, h_ids); upload(d_w, h_w);

    udf::backends::cuda_kernels::CudaGgufMoeParams p_gu{};
    p_gu.in_features = hidden; p_gu.out_features = inter; p_gu.active_k = top_k;
    p_gu.num_experts = num_experts; p_gu.type = type; p_gu.row_stride_bytes = row_stride;
    p_gu.block_elems = block_elems; p_gu.block_bytes = block_bytes;

    auto run_fused = [&](std::uint32_t tok_off, std::uint32_t nt, std::uint16_t* dst) {
        udf::backends::cuda_kernels::launch_quantize_x_q8(
            d_x + tok_off * hidden, d_xq, nt, hidden, 0);
        udf::backends::cuda_kernels::launch_moe_fused_gate_up_silu_q8(
            d_gp, d_up_p, d_ids + tok_off * top_k, d_xq, d_gate_out, p_gu, 0, nt);
        udf::backends::cuda_kernels::launch_quantize_x_q8(
            d_gate_out, d_xq, nt * top_k, inter, 0);
        udf::backends::cuda_kernels::launch_moe_grouped_down_q8(
            d_dp, d_ids + tok_off * top_k, d_xq, d_down_out, p_gu, 0, nt);
        udf::backends::cuda_kernels::launch_moe_weighted_reduce_deterministic_f16(
            d_down_out, d_w + tok_off * top_k, dst + tok_off * hidden, top_k, hidden, false, 0, nt);
    };

    run_fused(0U, batch, d_out_b4_a);
    run_fused(0U, batch, d_out_b4_b);
    for (std::uint32_t t = 0; t < batch; ++t) {
        run_fused(t, 1U, d_out_ref);
    }
    check_cuda(cudaDeviceSynchronize(), "sync fused moe batch4");

    std::vector<std::uint16_t> h_a(batch * hidden), h_b(batch * hidden), h_ref(batch * hidden);
    download(h_a, d_out_b4_a);
    download(h_b, d_out_b4_b);
    download(h_ref, d_out_ref);
    expect(h_a == h_b, "fused MoE batch=4 bit-exact across runs");
    expect(h_a == h_ref, "fused MoE batch=4 bit-exact vs 4x batch=1");

    for (std::uint32_t e = 0; e < num_experts; ++e) {
        cudaFree(d_gate[e]); cudaFree(d_up[e]); cudaFree(d_down[e]);
    }
    cudaFree(d_gp); cudaFree(d_up_p); cudaFree(d_dp);
    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_xq);
    cudaFree(d_gate_out); cudaFree(d_down_out);
    cudaFree(d_out_b4_a); cudaFree(d_out_b4_b); cudaFree(d_out_ref);
}

} // namespace

int main() {
    if (!udf::backends::is_cuda_device_available()) {
        std::cout << "[SKIP] test_cuda_ops (no CUDA device)\n";
        return 0;
    }
    test_gguf_mmvq();
    test_attention();
    test_q8_kv_attention();
    test_k8v4_split_and_prefill_parity();
    test_q4_split_and_prefill_parity();
    test_fused_moe_batch4_parity_and_determinism();
    test_fused_elementwise();
    test_sampling();
    std::cout << "[PASS] test_cuda_ops\n";
    return 0;
}
