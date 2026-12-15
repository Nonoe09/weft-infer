#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/gguf_quant.hpp"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace udf::backends {

using core::GgmlType;
using core::GgufTensorInfo;
using core::SourceQuantFormat;

namespace {

core::Status convert_dense_to_f16(SourceQuantFormat format, const std::uint8_t* src,
                                  std::size_t elems, std::vector<std::uint8_t>& owned,
                                  const std::uint8_t*& out) {
    if (format == SourceQuantFormat::SafetensorsFp16) {
        out = src;
        return core::Status::Ok();
    }
    if (format != SourceQuantFormat::SafetensorsFp32 &&
        format != SourceQuantFormat::SafetensorsBf16) {
        return core::Status::InvalidArgument("Dense linear weight must be F16/F32/BF16");
    }
    owned.resize(elems * sizeof(std::uint16_t));
    auto* dst = reinterpret_cast<std::uint16_t*>(owned.data());
    if (format == SourceQuantFormat::SafetensorsFp32) {
        const auto* f32 = reinterpret_cast<const float*>(src);
        for (std::size_t i = 0; i < elems; ++i) {
            dst[i] = core::gguf_f32_to_fp16(f32[i]);
        }
    } else {
        const auto* bf16 = reinterpret_cast<const std::uint16_t*>(src);
        for (std::size_t i = 0; i < elems; ++i) {
            const std::uint32_t bits = static_cast<std::uint32_t>(bf16[i]) << 16;
            float value = 0.0f;
            std::memcpy(&value, &bits, sizeof(value));
            dst[i] = core::gguf_f32_to_fp16(value);
        }
    }
    out = owned.data();
    return core::Status::Ok();
}

core::Status load_safetensors_float(const core::SafetensorsWeightLoader& loader,
                                    const std::string& name,
                                    std::vector<float>& out) {
    core::LogicalTensorDescriptor desc;
    auto res = loader.tensor_view(name, &desc);
    if (!res.ok()) {
        return res.status();
    }
    std::size_t count = 1;
    for (auto d : desc.shape) {
        count *= static_cast<std::size_t>(d);
    }
    out.resize(count);
    const std::uint8_t* raw = res.value();
    if (desc.source_format == SourceQuantFormat::SafetensorsFp32) {
        std::memcpy(out.data(), raw, count * sizeof(float));
        return core::Status::Ok();
    }
    if (desc.source_format == SourceQuantFormat::SafetensorsFp16) {
        const auto* src = reinterpret_cast<const std::uint16_t*>(raw);
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = core::gguf_fp16_to_f32(src[i]);
        }
        return core::Status::Ok();
    }
    if (desc.source_format == SourceQuantFormat::SafetensorsBf16) {
        const auto* src = reinterpret_cast<const std::uint16_t*>(raw);
        for (std::size_t i = 0; i < count; ++i) {
            const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
            std::memcpy(&out[i], &bits, sizeof(float));
        }
        return core::Status::Ok();
    }
    return core::Status::InvalidArgument("Unsupported float dtype for " + name);
}

core::Status load_gguf_float(const core::GgufModelLoader& loader, const std::string& name,
                             std::vector<float>& out) {
    GgufTensorInfo info;
    auto res = loader.tensor_view(name, &info);
    if (!res.ok()) {
        return res.status();
    }
    const std::size_t count = static_cast<std::size_t>(info.element_count);
    out.resize(count);
    if (!core::dequantize_row(info.type, res.value(), out.data(), count)) {
        return core::Status::InvalidArgument("Unsupported GGUF float tensor type for " + name);
    }
    return core::Status::Ok();
}

} // namespace

core::Status load_dense_f16_linear_for_cpu(const core::SafetensorsWeightLoader& loader,
                                          const std::string& prefix,
                                          std::uint32_t in_features,
                                          std::uint32_t out_features,
                                          bool load_optional_bias,
                                          CpuGgufLinearWeight& out_weight) {
    out_weight = CpuGgufLinearWeight{};
    core::LogicalTensorDescriptor desc;
    auto res = loader.tensor_view(prefix + ".weight", &desc);
    if (!res.ok()) {
        return res.status();
    }
    if (desc.shape.size() != 2 || desc.shape[0] != out_features ||
        desc.shape[1] != in_features) {
        return core::Status::InvalidArgument("Dense linear shape mismatch for " + prefix);
    }
    out_weight.layout = core::QuantLinearLayout::DenseF16;
    out_weight.type = GgmlType::F16;
    out_weight.in_features = in_features;
    out_weight.out_features = out_features;
    out_weight.row_stride_bytes = static_cast<std::size_t>(in_features) * sizeof(std::uint16_t);
    const std::size_t elems = static_cast<std::size_t>(in_features) * out_features;
    if (auto st = convert_dense_to_f16(desc.source_format, res.value(), elems,
                                       out_weight.owned, out_weight.data);
        !st.ok()) {
        return st;
    }
    if (load_optional_bias && loader.find_tensor(prefix + ".bias") != nullptr) {
        if (auto st = load_safetensors_float(loader, prefix + ".bias", out_weight.bias);
            !st.ok()) {
            return st;
        }
        if (out_weight.bias.size() != out_features) {
            return core::Status::InvalidArgument("Dense linear bias size mismatch for " + prefix);
        }
    }
    return core::Status::Ok();
}

core::Status prepare_gguf_linear_for_cpu(const core::GgufModelLoader& loader,
                                         const std::string& prefix,
                                         std::uint32_t in_features,
                                         std::uint32_t out_features,
                                         bool load_optional_bias,
                                         CpuGgufLinearWeight& out_weight) {
    out_weight = CpuGgufLinearWeight{};
    GgufTensorInfo info;
    auto res = loader.tensor_view(prefix + ".weight", &info);
    if (!res.ok()) {
        return res.status();
    }
    if (info.n_dims != 2 || info.dims[0] != in_features || info.dims[1] != out_features) {
        return core::Status::InvalidArgument("GGUF linear shape mismatch for " + prefix +
                                             " (ne0 must be in_features)");
    }
    const std::size_t row_bytes = core::gguf_row_bytes(info.type, in_features);
    if (row_bytes == 0) {
        return core::Status::NotSupported(std::string("GGUF linear type ") +
                                          core::ggml_type_name(info.type) +
                                          " is not supported for " + prefix);
    }
    out_weight.in_features = in_features;
    out_weight.out_features = out_features;
    out_weight.row_stride_bytes = row_bytes;
    out_weight.type = info.type;
    if (core::ggml_type_is_quantized(info.type)) {
        out_weight.layout = core::QuantLinearLayout::GgufBlocks;
        out_weight.data = res.value();
    } else {
        out_weight.layout = core::QuantLinearLayout::DenseF16;
        if (info.type == GgmlType::F16) {
            out_weight.data = res.value();
            out_weight.type = GgmlType::F16;
        } else {
            // F32 / BF16: convert once at load, keep the hot path FP16.
            const std::size_t elems = static_cast<std::size_t>(in_features) * out_features;
            out_weight.owned.resize(elems * sizeof(std::uint16_t));
            auto* dst = reinterpret_cast<std::uint16_t*>(out_weight.owned.data());
            for (std::size_t i = 0; i < elems; ++i) {
                float value = 0.0f;
                if (info.type == GgmlType::F32) {
                    value = reinterpret_cast<const float*>(res.value())[i];
                } else {
                    const std::uint32_t bits =
                        static_cast<std::uint32_t>(
                            reinterpret_cast<const std::uint16_t*>(res.value())[i])
                        << 16;
                    std::memcpy(&value, &bits, sizeof(value));
                }
                dst[i] = core::gguf_f32_to_fp16(value);
            }
            out_weight.data = out_weight.owned.data();
            out_weight.type = GgmlType::F16;
            out_weight.row_stride_bytes =
                static_cast<std::size_t>(in_features) * sizeof(std::uint16_t);
        }
    }
    if (load_optional_bias) {
        bool found = false;
        (void)loader.tensor_info_or(prefix + ".bias", &found);
        if (found) {
            if (auto st = load_gguf_float(loader, prefix + ".bias", out_weight.bias); !st.ok()) {
                return st;
            }
            if (out_weight.bias.size() != out_features) {
                return core::Status::InvalidArgument("GGUF linear bias size mismatch for " +
                                                     prefix);
            }
        }
    }
    return core::Status::Ok();
}

core::Status prepare_gguf_embedding(const core::GgufModelLoader& loader,
                                    const std::string& name,
                                    std::uint32_t hidden,
                                    CpuGgufEmbedding& out_embedding) {
    out_embedding = CpuGgufEmbedding{};
    GgufTensorInfo info;
    auto res = loader.tensor_view(name, &info);
    if (!res.ok()) {
        return res.status();
    }
    if (info.n_dims != 2 || info.dims[0] != hidden) {
        return core::Status::InvalidArgument("GGUF embedding shape mismatch for " + name);
    }
    const std::size_t row_bytes = core::gguf_row_bytes(info.type, hidden);
    if (row_bytes == 0) {
        return core::Status::NotSupported(std::string("GGUF embedding type ") +
                                          core::ggml_type_name(info.type) + " is not supported");
    }
    out_embedding.type = info.type;
    out_embedding.data = res.value();
    out_embedding.vocab = static_cast<std::uint32_t>(info.dims[1]);
    out_embedding.hidden = hidden;
    out_embedding.row_stride_bytes = row_bytes;
    return core::Status::Ok();
}


#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define UDF_AVX2_TARGET __attribute__((target("avx2,fma,f16c")))
namespace {

UDF_AVX2_TARGET inline float hsum256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

UDF_AVX2_TARGET inline float fp16_to_f32_f16c(std::uint16_t h) noexcept {
    const __m128i v = _mm_cvtsi32_si128(static_cast<int>(h));
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

UDF_AVX2_TARGET inline __m128i load8_bytes(const std::uint8_t* p) noexcept {
    std::int64_t tmp = 0;
    std::memcpy(&tmp, p, sizeof(tmp));
    return _mm_cvtsi64_si128(tmp);
}

inline void q4k_scale_min(const std::uint8_t* q, int j, std::uint8_t& d,
                          std::uint8_t& m) noexcept {
    if (j < 4) {
        d = static_cast<std::uint8_t>(q[j] & 63U);
        m = static_cast<std::uint8_t>(q[j + 4] & 63U);
    } else {
        d = static_cast<std::uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

UDF_AVX2_TARGET float dot_q4_k_avx2(const void* blocks_v, const float* x,
                                    std::uint32_t nsuper) noexcept {
    const auto* blocks = static_cast<const core::BlockQ4_K*>(blocks_v);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (std::uint32_t s = 0; s < nsuper; ++s) {
        const auto& blk = blocks[s];
        const float d = fp16_to_f32_f16c(blk.d);
        const float dmin = fp16_to_f32_f16c(blk.dmin);
        const float* xs = x + static_cast<std::size_t>(s) * core::kGgufQ4_KBlockElems;
        const std::uint8_t* q = blk.qs;
        int is = 0;
        for (std::uint32_t j = 0; j < core::kGgufQ4_KBlockElems; j += 64U) {
            std::uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            q4k_scale_min(blk.scales, is, sc0, m0);
            q4k_scale_min(blk.scales, is + 1, sc1, m1);
            const __m256 d1v = _mm256_set1_ps(d * static_cast<float>(sc0));
            const __m256 m1v = _mm256_set1_ps(dmin * static_cast<float>(m0));
            const __m256 d2v = _mm256_set1_ps(d * static_cast<float>(sc1));
            const __m256 m2v = _mm256_set1_ps(dmin * static_cast<float>(m1));
            __m256 dot_lo = _mm256_setzero_ps();
            __m256 sum_lo = _mm256_setzero_ps();
            __m256 dot_hi = _mm256_setzero_ps();
            __m256 sum_hi = _mm256_setzero_ps();
            for (std::uint32_t l = 0; l < 32U; l += 8U) {
                const __m128i b = load8_bytes(q + l);
                const __m128i lo = _mm_and_si128(b, mask0f);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), mask0f);
                const __m256 qlo =
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo));
                const __m256 qhi =
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi));
                const __m256 xlo = _mm256_loadu_ps(xs + j + l);
                const __m256 xhi = _mm256_loadu_ps(xs + j + 32U + l);
                dot_lo = _mm256_fmadd_ps(qlo, xlo, dot_lo);
                sum_lo = _mm256_add_ps(sum_lo, xlo);
                dot_hi = _mm256_fmadd_ps(qhi, xhi, dot_hi);
                sum_hi = _mm256_add_ps(sum_hi, xhi);
            }
            acc = _mm256_fmadd_ps(d1v, dot_lo, acc);
            acc = _mm256_fnmadd_ps(m1v, sum_lo, acc);
            acc = _mm256_fmadd_ps(d2v, dot_hi, acc);
            acc = _mm256_fnmadd_ps(m2v, sum_hi, acc);
            q += 32U;
            is += 2;
        }
    }
    return hsum256_ps(acc);
}

UDF_AVX2_TARGET float dot_q6_k_avx2(const void* blocks_v, const float* x,
                                    std::uint32_t nsuper) noexcept {
    const auto* blocks = static_cast<const core::BlockQ6_K*>(blocks_v);
    const __m128i m03 = _mm_set1_epi8(0x03);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i mf0 = _mm_set1_epi8(static_cast<char>(0xF0));
    const __m256 c32 = _mm256_set1_ps(32.0f);
    __m256 acc = _mm256_setzero_ps();
    for (std::uint32_t s = 0; s < nsuper; ++s) {
        const auto& blk = blocks[s];
        const float d = fp16_to_f32_f16c(blk.d);
        const float* xs = x + static_cast<std::size_t>(s) * core::kGgufQ6_KBlockElems;
        const std::uint8_t* ql = blk.ql;
        const std::uint8_t* qh = blk.qh;
        const std::int8_t* sc = blk.scales;
        __m256 blk_acc = _mm256_setzero_ps();
        for (std::uint32_t half = 0; half < 2U; ++half) {
            for (std::uint32_t g = 0; g < 2U; ++g) {
                const std::uint32_t l0 = g * 16U;
                const float f1 = static_cast<float>(sc[g + 0U]);
                const float f2 = static_cast<float>(sc[g + 2U]);
                const float f3 = static_cast<float>(sc[g + 4U]);
                const float f4 = static_cast<float>(sc[g + 6U]);
                __m256 t1 = _mm256_setzero_ps();
                __m256 t2 = _mm256_setzero_ps();
                __m256 t3 = _mm256_setzero_ps();
                __m256 t4 = _mm256_setzero_ps();
                for (std::uint32_t off = 0; off < 16U; off += 8U) {
                    const std::uint32_t l = l0 + off;
                    const __m128i qlA = load8_bytes(ql + l);
                    const __m128i qlB = load8_bytes(ql + l + 32U);
                    const __m128i qhv = load8_bytes(qh + l);
                    const __m128i loA = _mm_and_si128(qlA, m0f);
                    const __m128i hiA =
                        _mm_and_si128(_mm_srli_epi16(qlA, 4), m0f);
                    const __m128i loB = _mm_and_si128(qlB, m0f);
                    const __m128i hiB =
                        _mm_and_si128(_mm_srli_epi16(qlB, 4), m0f);
                    const __m128i q1h = _mm_and_si128(
                        _mm_slli_epi16(_mm_and_si128(qhv, m03), 4), mf0);
                    const __m128i q2h = _mm_and_si128(
                        _mm_slli_epi16(
                            _mm_and_si128(_mm_srli_epi16(qhv, 2), m03), 4),
                        mf0);
                    const __m128i q3h = _mm_and_si128(
                        _mm_slli_epi16(
                            _mm_and_si128(_mm_srli_epi16(qhv, 4), m03), 4),
                        mf0);
                    const __m128i q4h = _mm_and_si128(
                        _mm_slli_epi16(
                            _mm_and_si128(_mm_srli_epi16(qhv, 6), m03), 4),
                        mf0);
                    const __m256 q1 =
                        _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                                          _mm_or_si128(loA, q1h))),
                                      c32);
                    const __m256 q2 =
                        _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                                          _mm_or_si128(loB, q2h))),
                                      c32);
                    const __m256 q3 =
                        _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                                          _mm_or_si128(hiA, q3h))),
                                      c32);
                    const __m256 q4 =
                        _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                                          _mm_or_si128(hiB, q4h))),
                                      c32);
                    const std::size_t xo =
                        static_cast<std::size_t>(half) * 128U + l;
                    t1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xs + xo), t1);
                    t2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xs + xo + 32U), t2);
                    t3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xs + xo + 64U), t3);
                    t4 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(xs + xo + 96U), t4);
                }
                blk_acc = _mm256_fmadd_ps(t1, _mm256_set1_ps(f1), blk_acc);
                blk_acc = _mm256_fmadd_ps(t2, _mm256_set1_ps(f2), blk_acc);
                blk_acc = _mm256_fmadd_ps(t3, _mm256_set1_ps(f3), blk_acc);
                blk_acc = _mm256_fmadd_ps(t4, _mm256_set1_ps(f4), blk_acc);
            }
            ql += 64U;
            qh += 32U;
            sc += 8;
        }
        acc = _mm256_fmadd_ps(blk_acc, _mm256_set1_ps(d), acc);
    }
    return hsum256_ps(acc);
}

UDF_AVX2_TARGET float dot_q8_0_avx2(const void* blocks_v, const float* x,
                                    std::uint32_t nblocks) noexcept {
    const auto* blocks = static_cast<const core::BlockQ8_0*>(blocks_v);
    __m256 acc = _mm256_setzero_ps();
    for (std::uint32_t b = 0; b < nblocks; ++b) {
        const auto& blk = blocks[b];
        const float d = fp16_to_f32_f16c(blk.d);
        const float* xb = x + static_cast<std::size_t>(b) * core::kGgufQ8_0BlockElems;
        __m256 bs = _mm256_setzero_ps();
        for (std::uint32_t i = 0; i < core::kGgufQ8_0BlockElems; i += 8U) {
            const __m128i bytes = load8_bytes(
                reinterpret_cast<const std::uint8_t*>(blk.qs) + i);
            const __m256 q =
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            bs = _mm256_fmadd_ps(q, _mm256_loadu_ps(xb + i), bs);
        }
        acc = _mm256_fmadd_ps(bs, _mm256_set1_ps(d), acc);
    }
    return hsum256_ps(acc);
}

UDF_AVX2_TARGET float dot_f16_avx2(const void* row_v, const float* x,
                                   std::uint32_t cols) noexcept {
    const auto* row = static_cast<const std::uint16_t*>(row_v);
    __m256 acc = _mm256_setzero_ps();
    std::uint32_t i = 0;
    for (; i + 8U <= cols; i += 8U) {
        const __m128i h = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(row + i));
        const __m256 w = _mm256_cvtph_ps(h);
        acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + i), acc);
    }
    float sum = hsum256_ps(acc);
    for (; i < cols; ++i) {
        sum += core::gguf_fp16_to_f32(row[i]) * x[i];
    }
    return sum;
}

UDF_AVX2_TARGET float dot_f32_avx2(const void* row_v, const float* x,
                                   std::uint32_t cols) noexcept {
    const auto* row = static_cast<const float*>(row_v);
    __m256 acc = _mm256_setzero_ps();
    std::uint32_t i = 0;
    for (; i + 8U <= cols; i += 8U) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + i), _mm256_loadu_ps(x + i), acc);
    }
    float sum = hsum256_ps(acc);
    for (; i < cols; ++i) sum += row[i] * x[i];
    return sum;
}

UDF_AVX2_TARGET float dot_bf16_avx2(const void* row_v, const float* x,
                                    std::uint32_t cols) noexcept {
    const auto* row = static_cast<const std::uint16_t*>(row_v);
    __m256 acc = _mm256_setzero_ps();
    std::uint32_t i = 0;
    for (; i + 8U <= cols; i += 8U) {
        const __m128i h = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(row + i));
        const __m256 w = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
        acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + i), acc);
    }
    float sum = hsum256_ps(acc);
    for (; i < cols; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(row[i]) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        sum += v * x[i];
    }
    return sum;
}

UDF_AVX2_TARGET inline std::int32_t hsum256_epi32(__m256i v) noexcept {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

UDF_AVX2_TARGET inline std::int32_t hsum128_epi32(__m128i v) noexcept {
    v = _mm_hadd_epi32(v, v);
    v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(v);
}

// Unsigned-byte weight x signed-byte activation, exact sum of 32 products.
UDF_AVX2_TARGET inline std::int32_t dot_u8_i8_vec(__m256i w_u8, __m256i x_i8) noexcept {
    const __m256i prod = _mm256_maddubs_epi16(w_u8, x_i8);
    const __m256i sumi = _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
    return hsum256_epi32(sumi);
}

// Signed-byte weight x signed-byte activation (activation clamped to [-127,127]).
// |w| is unsigned 0..128 (0x80 stays 128); sign(x,w) is signed [-127,127].
UDF_AVX2_TARGET inline std::int32_t dot_i8_i8_vec(__m256i w_i8, __m256i x_i8) noexcept {
    const __m256i w_abs = _mm256_sign_epi8(w_i8, w_i8);
    const __m256i x_sgn = _mm256_sign_epi8(x_i8, w_i8);
    const __m256i prod = _mm256_maddubs_epi16(w_abs, x_sgn);
    const __m256i sumi = _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
    return hsum256_epi32(sumi);
}

// Same as above but returns the low/high 16-element dot products separately.
UDF_AVX2_TARGET inline void dot_i8_i8_vec_split(__m256i w_i8, __m256i x_i8,
                                               std::int32_t& lo, std::int32_t& hi) noexcept {
    const __m256i w_abs = _mm256_sign_epi8(w_i8, w_i8);
    const __m256i x_sgn = _mm256_sign_epi8(x_i8, w_i8);
    const __m256i prod = _mm256_maddubs_epi16(w_abs, x_sgn);
    const __m256i sumi = _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
    lo = hsum128_epi32(_mm256_castsi256_si128(sumi));
    hi = hsum128_epi32(_mm256_extracti128_si256(sumi, 1));
}

template <std::uint32_t RowsAttr>
UDF_AVX2_TARGET bool avx2_gemv_q8_impl(const CpuGgufLinearWeight& weight,
                                       const CpuQ8ActivationBuffer& act,
                                       float* y,
                                       std::uint32_t row_begin,
                                       std::uint32_t row_end,
                                       std::uint32_t act_row_begin) noexcept {
    constexpr std::uint32_t rows = RowsAttr;
    if (rows == 0U || act_row_begin + rows > act.rows ||
        act.cols != weight.in_features || (weight.in_features % 32U) != 0U) {
        return false;
    }
    const std::uint32_t cols = weight.in_features;
    const std::uint32_t nblk = cols / 32U;
    const std::uint32_t out_features = weight.out_features;
    const float* bias = weight.bias.empty() ? nullptr : weight.bias.data();
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i one = _mm256_set1_epi8(1);
    const __m256i three = _mm256_set1_epi8(3);
    const __m256i c32 = _mm256_set1_epi8(32);
    auto xptr = [&](std::uint32_t b, std::uint32_t blk) noexcept -> const std::int8_t* {
        return act.qs.data() + static_cast<std::size_t>(act_row_begin + b) * cols +
               static_cast<std::size_t>(blk) * 32U;
    };
    auto sc = [&](std::uint32_t b, std::uint32_t blk) noexcept -> float {
        return act.scales[static_cast<std::size_t>(act_row_begin + b) * nblk + blk];
    };
    auto sx = [&](std::uint32_t b, std::uint32_t blk) noexcept -> float {
        return static_cast<float>(
            act.sums[static_cast<std::size_t>(act_row_begin + b) * nblk + blk]);
    };

    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        if (r + 1U < row_end) {
            const auto* next_row = weight.data +
                                   static_cast<std::size_t>(r + 1U) * weight.row_stride_bytes;
            _mm_prefetch(reinterpret_cast<const char*>(next_row), _MM_HINT_T0);
            if (weight.row_stride_bytes > 64U) {
                _mm_prefetch(reinterpret_cast<const char*>(next_row + 64U), _MM_HINT_T0);
            }
        }
        const std::uint8_t* row =
            weight.data + static_cast<std::size_t>(r) * weight.row_stride_bytes;
        float acc[RowsAttr] = {};
        switch (weight.type) {
            case core::GgmlType::Q8_0: {
                const auto* blocks = reinterpret_cast<const core::BlockQ8_0*>(row);
                for (std::uint32_t blk = 0; blk < nblk; ++blk) {
                    const auto& wb = blocks[blk];
                    const __m256i wv =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb.qs));
                    const float wd = fp16_to_f32_f16c(wb.d);
                    for (std::uint32_t b = 0; b < rows; ++b) {
                        const __m256i xv = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(xptr(b, blk)));
                        const std::int32_t d = dot_i8_i8_vec(wv, xv);
                        acc[b] += wd * sc(b, blk) * static_cast<float>(d);
                    }
                }
                break;
            }
            case core::GgmlType::Q4_0: {
                const auto* blocks = reinterpret_cast<const core::BlockQ4_0*>(row);
                for (std::uint32_t blk = 0; blk < nblk; ++blk) {
                    const auto& wb = blocks[blk];
                    const __m128i packed = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(wb.qs));
                    const __m128i lo = _mm_and_si128(packed, _mm_set1_epi8(0x0F));
                    const __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4),
                                                     _mm_set1_epi8(0x0F));
                    const __m256i qv = _mm256_set_m128i(hi, lo);
                    const float wd = fp16_to_f32_f16c(wb.d);
                    for (std::uint32_t b = 0; b < rows; ++b) {
                        const __m256i xv = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(xptr(b, blk)));
                        const std::int32_t d = dot_u8_i8_vec(qv, xv);
                        acc[b] += wd * sc(b, blk) *
                                  (static_cast<float>(d) - 8.0f * sx(b, blk));
                    }
                }
                break;
            }
            case core::GgmlType::Q5_0: {
                const auto* blocks = reinterpret_cast<const core::BlockQ5_0*>(row);
                for (std::uint32_t blk = 0; blk < nblk; ++blk) {
                    const auto& wb = blocks[blk];
                    std::uint32_t qh = 0;
                    std::memcpy(&qh, wb.qh, sizeof(qh));
                    alignas(32) std::uint8_t qb[32];
                    for (std::uint32_t j = 0; j < 16U; ++j) {
                        qb[j] = static_cast<std::uint8_t>(
                            (wb.qs[j] & 0x0FU) | (((qh >> j) & 1U) << 4));
                        qb[j + 16U] = static_cast<std::uint8_t>(
                            (wb.qs[j] >> 4U) | (((qh >> (j + 16U)) & 1U) << 4));
                    }
                    const __m256i qv =
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(qb));
                    const float wd = fp16_to_f32_f16c(wb.d);
                    for (std::uint32_t b = 0; b < rows; ++b) {
                        const __m256i xv = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(xptr(b, blk)));
                        const std::int32_t d = dot_u8_i8_vec(qv, xv);
                        acc[b] += wd * sc(b, blk) *
                                  (static_cast<float>(d) - 16.0f * sx(b, blk));
                    }
                }
                break;
            }
            case core::GgmlType::Q4_K: {
                const auto* blocks = reinterpret_cast<const core::BlockQ4_K*>(row);
                const std::uint32_t nsuper = cols / 256U;
                for (std::uint32_t s = 0; s < nsuper; ++s) {
                    const auto& blk = blocks[s];
                    const float wd = fp16_to_f32_f16c(blk.d);
                    const float wdmin = fp16_to_f32_f16c(blk.dmin);
                    const std::uint8_t* q = blk.qs;
                    int is = 0;
                    for (std::uint32_t g = 0; g < 4U; ++g) {
                        std::uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                        q4k_scale_min(blk.scales, is, sc0, m0);
                        q4k_scale_min(blk.scales, is + 1, sc1, m1);
                        const __m256i packed = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(q));
                        const __m256i lo = _mm256_and_si256(packed, mask0f);
                        const __m256i hi =
                            _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
                        const std::uint32_t blk_lo = s * 8U + 2U * g;
                        const std::uint32_t blk_hi = blk_lo + 1U;
                        const float dw_lo = wd * static_cast<float>(sc0);
                        const float dm_lo = wdmin * static_cast<float>(m0);
                        const float dw_hi = wd * static_cast<float>(sc1);
                        const float dm_hi = wdmin * static_cast<float>(m1);
                        for (std::uint32_t b = 0; b < rows; ++b) {
                            const __m256i xlo = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(xptr(b, blk_lo)));
                            const __m256i xhi = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(xptr(b, blk_hi)));
                            const float d0 = static_cast<float>(dot_u8_i8_vec(lo, xlo));
                            const float d1 = static_cast<float>(dot_u8_i8_vec(hi, xhi));
                            acc[b] += sc(b, blk_lo) * (dw_lo * d0 - dm_lo * sx(b, blk_lo)) +
                                      sc(b, blk_hi) * (dw_hi * d1 - dm_hi * sx(b, blk_hi));
                        }
                        q += 32U;
                        is += 2;
                    }
                }
                break;
            }
            case core::GgmlType::Q5_K: {
                const auto* blocks = reinterpret_cast<const core::BlockQ5_K*>(row);
                const std::uint32_t nsuper = cols / 256U;
                for (std::uint32_t s = 0; s < nsuper; ++s) {
                    const auto& blk = blocks[s];
                    const float wd = fp16_to_f32_f16c(blk.d);
                    const float wdmin = fp16_to_f32_f16c(blk.dmin);
                    const __m256i qhv = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(blk.qh));
                    for (std::uint32_t g = 0; g < 4U; ++g) {
                        std::uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                        q4k_scale_min(blk.scales, static_cast<int>(g * 2U), sc0, m0);
                        q4k_scale_min(blk.scales, static_cast<int>(g * 2U + 1U), sc1, m1);
                        const __m256i packed = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(blk.qs + g * 32U));
                        const __m256i lo_n = _mm256_and_si256(packed, mask0f);
                        const __m256i hi_n =
                            _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
                        const __m256i bit_lo = _mm256_and_si256(
                            _mm256_srli_epi16(qhv, static_cast<int>(2U * g)), one);
                        const __m256i bit_hi = _mm256_and_si256(
                            _mm256_srli_epi16(qhv, static_cast<int>(2U * g + 1U)), one);
                        const __m256i qlo = _mm256_or_si256(
                            lo_n, _mm256_slli_epi16(bit_lo, 4));
                        const __m256i qhi = _mm256_or_si256(
                            hi_n, _mm256_slli_epi16(bit_hi, 4));
                        const std::uint32_t blk_lo = s * 8U + 2U * g;
                        const std::uint32_t blk_hi = blk_lo + 1U;
                        const float dw_lo = wd * static_cast<float>(sc0);
                        const float dm_lo = wdmin * static_cast<float>(m0);
                        const float dw_hi = wd * static_cast<float>(sc1);
                        const float dm_hi = wdmin * static_cast<float>(m1);
                        for (std::uint32_t b = 0; b < rows; ++b) {
                            const __m256i xlo = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(xptr(b, blk_lo)));
                            const __m256i xhi = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(xptr(b, blk_hi)));
                            const float d0 = static_cast<float>(dot_u8_i8_vec(qlo, xlo));
                            const float d1 = static_cast<float>(dot_u8_i8_vec(qhi, xhi));
                            acc[b] += sc(b, blk_lo) * (dw_lo * d0 - dm_lo * sx(b, blk_lo)) +
                                      sc(b, blk_hi) * (dw_hi * d1 - dm_hi * sx(b, blk_hi));
                        }
                    }
                }
                break;
            }
            case core::GgmlType::Q6_K: {
                const auto* blocks = reinterpret_cast<const core::BlockQ6_K*>(row);
                const std::uint32_t nsuper = cols / 256U;
                for (std::uint32_t s = 0; s < nsuper; ++s) {
                    const auto& blk = blocks[s];
                    const float wd = fp16_to_f32_f16c(blk.d);
                    for (std::uint32_t half = 0; half < 2U; ++half) {
                        const std::uint8_t* ql = blk.ql + half * 64U;
                        const std::uint8_t* qh = blk.qh + half * 32U;
                        const std::int8_t* scb = blk.scales + half * 8U;
                        const __m256i ql0 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(ql));
                        const __m256i ql32 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(ql + 32U));
                        const __m256i qhv = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(qh));
                        const __m256i qlo0 = _mm256_and_si256(ql0, mask0f);
                        const __m256i qhi0 =
                            _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f);
                        const __m256i qlo32 = _mm256_and_si256(ql32, mask0f);
                        const __m256i qhi32 =
                            _mm256_and_si256(_mm256_srli_epi16(ql32, 4), mask0f);
                        const __m256i q1u = _mm256_or_si256(
                            qlo0, _mm256_slli_epi16(
                                      _mm256_and_si256(qhv, three), 4));
                        const __m256i q2u = _mm256_or_si256(
                            qlo32, _mm256_slli_epi16(
                                       _mm256_and_si256(_mm256_srli_epi16(qhv, 2), three), 4));
                        const __m256i q3u = _mm256_or_si256(
                            qhi0, _mm256_slli_epi16(
                                      _mm256_and_si256(_mm256_srli_epi16(qhv, 4), three), 4));
                        const __m256i q4u = _mm256_or_si256(
                            qhi32, _mm256_slli_epi16(
                                       _mm256_and_si256(_mm256_srli_epi16(qhv, 6), three), 4));
                        const __m256i qv[4] = {
                            _mm256_sub_epi8(q1u, c32), _mm256_sub_epi8(q2u, c32),
                            _mm256_sub_epi8(q3u, c32), _mm256_sub_epi8(q4u, c32)};
                        const std::uint32_t blk0 = s * 8U + half * 4U;
                        for (std::uint32_t b = 0; b < rows; ++b) {
                            float sum = 0.0f;
                            for (std::uint32_t proj = 0; proj < 4U; ++proj) {
                                const std::uint32_t blk_idx = blk0 + proj;
                                const __m256i xv = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(xptr(b, blk_idx)));
                                std::int32_t dlo = 0, dhi = 0;
                                dot_i8_i8_vec_split(qv[proj], xv, dlo, dhi);
                                const float s0 =
                                    static_cast<float>(scb[2U * proj]);
                                const float s1 =
                                    static_cast<float>(scb[2U * proj + 1U]);
                                sum += sc(b, blk_idx) *
                                       (s0 * static_cast<float>(dlo) +
                                        s1 * static_cast<float>(dhi));
                            }
                            acc[b] += wd * sum;
                        }
                    }
                }
                break;
            }
            default:
                return false;
        }
        for (std::uint32_t b = 0; b < rows; ++b) {
            const float bv = bias ? bias[r] : 0.0f;
            y[static_cast<std::size_t>(act_row_begin + b) * out_features + r] = acc[b] + bv;
        }
    }
    return true;
}

UDF_AVX2_TARGET bool avx2_gemv_q8(const CpuGgufLinearWeight& weight,
                                  const CpuQ8ActivationBuffer& act,
                                  float* y,
                                  std::uint32_t row_begin,
                                  std::uint32_t row_end,
                                  std::uint32_t act_row_begin,
                                  std::uint32_t act_row_count) noexcept {
    switch (act_row_count) {
        case 1U: return avx2_gemv_q8_impl<1>(weight, act, y, row_begin, row_end, act_row_begin);
        case 2U: return avx2_gemv_q8_impl<2>(weight, act, y, row_begin, row_end, act_row_begin);
        case 3U: return avx2_gemv_q8_impl<3>(weight, act, y, row_begin, row_end, act_row_begin);
        case 4U: return avx2_gemv_q8_impl<4>(weight, act, y, row_begin, row_end, act_row_begin);
        case 5U: return avx2_gemv_q8_impl<5>(weight, act, y, row_begin, row_end, act_row_begin);
        case 6U: return avx2_gemv_q8_impl<6>(weight, act, y, row_begin, row_end, act_row_begin);
        case 7U: return avx2_gemv_q8_impl<7>(weight, act, y, row_begin, row_end, act_row_begin);
        case 8U: return avx2_gemv_q8_impl<8>(weight, act, y, row_begin, row_end, act_row_begin);
        default: return false;
    }
}

bool avx2_gemv_supported(core::GgmlType type) noexcept {
    switch (type) {
        case core::GgmlType::Q4_K:
        case core::GgmlType::Q6_K:
        case core::GgmlType::Q8_0:
        case core::GgmlType::F16:
        case core::GgmlType::F32:
        case core::GgmlType::BF16:
            return true;
        default:
            return false;
    }
}

UDF_AVX2_TARGET bool avx2_gemv(const CpuGgufLinearWeight& weight, const float* x, float* y,
                               std::uint32_t batch_rows, std::uint32_t row_begin,
                               std::uint32_t row_end) noexcept {
    const float* bias = weight.bias.empty() ? nullptr : weight.bias.data();
    const std::size_t cols = weight.in_features;
    switch (weight.type) {
        case core::GgmlType::Q4_K:
        case core::GgmlType::Q6_K:
            if ((cols % core::kGgufQ4_KBlockElems) != 0U) return false;
            break;
        case core::GgmlType::Q8_0:
            if ((cols % core::kGgufQ8_0BlockElems) != 0U) return false;
            break;
        default:
            break;
    }
    for (std::uint32_t b = 0; b < batch_rows; ++b) {
        const float* xb = x + static_cast<std::size_t>(b) * weight.in_features;
        float* yb = y + static_cast<std::size_t>(b) * weight.out_features;
        for (std::uint32_t r = row_begin; r < row_end; ++r) {
            const std::uint8_t* row =
                weight.data + static_cast<std::size_t>(r) * weight.row_stride_bytes;
            float v = 0.0f;
            switch (weight.type) {
                case core::GgmlType::Q4_K:
                    v = dot_q4_k_avx2(row, xb,
                                      static_cast<std::uint32_t>(
                                          cols / core::kGgufQ4_KBlockElems));
                    break;
                case core::GgmlType::Q6_K:
                    v = dot_q6_k_avx2(row, xb,
                                      static_cast<std::uint32_t>(
                                          cols / core::kGgufQ6_KBlockElems));
                    break;
                case core::GgmlType::Q8_0:
                    v = dot_q8_0_avx2(row, xb,
                                      static_cast<std::uint32_t>(
                                          cols / core::kGgufQ8_0BlockElems));
                    break;
                case core::GgmlType::F16:
                    v = dot_f16_avx2(row, xb, static_cast<std::uint32_t>(cols));
                    break;
                case core::GgmlType::F32:
                    v = dot_f32_avx2(row, xb, static_cast<std::uint32_t>(cols));
                    break;
                case core::GgmlType::BF16:
                    v = dot_bf16_avx2(row, xb, static_cast<std::uint32_t>(cols));
                    break;
                default:
                    return false;
            }
            if (bias) v += bias[r];
            yb[r] = v;
        }
    }
    return true;
}

}  // namespace
#else
bool avx2_gemv_supported(core::GgmlType) noexcept { return false; }
#endif

void prepare_cpu_q8_activation(const float* x,
                               std::uint32_t rows,
                               std::uint32_t cols,
                               CpuQ8ActivationBuffer& out) {
    if (!x || rows == 0U || cols == 0U || (cols % 32U) != 0U) {
        out.rows = 0;
        out.cols = 0;
        return;
    }
    const std::size_t blocks_per_row = cols / 32U;
    out.rows = rows;
    out.cols = cols;
    out.qs.resize(static_cast<std::size_t>(rows) * cols);
    out.scales.resize(static_cast<std::size_t>(rows) * blocks_per_row);
    out.sums.resize(static_cast<std::size_t>(rows) * blocks_per_row);
    for (std::uint32_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * cols;
        std::int8_t* qr = out.qs.data() + static_cast<std::size_t>(r) * cols;
        for (std::size_t blk = 0; blk < blocks_per_row; ++blk) {
            const float* xb = xr + blk * 32U;
            float amax = 0.0f;
            for (std::uint32_t i = 0; i < 32U; ++i) {
                amax = std::max(amax, std::fabs(xb[i]));
            }
            const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            std::int32_t sum = 0;
            for (std::uint32_t i = 0; i < 32U; ++i) {
                int v = static_cast<int>(std::nearbyintf(xb[i] * inv));
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qr[blk * 32U + i] = static_cast<std::int8_t>(v);
                sum += v;
            }
            const std::size_t bi = static_cast<std::size_t>(r) * blocks_per_row + blk;
            out.scales[bi] = d;
            out.sums[bi] = sum;
        }
    }
}

bool cpu_gguf_linear_gemv_q8(const CpuGgufLinearWeight& weight,
                             const CpuQ8ActivationBuffer& act,
                             float* y,
                             std::uint32_t row_begin,
                             std::uint32_t row_end) noexcept {
    if (!weight.data || !y || weight.in_features == 0 || weight.out_features == 0 ||
        act.rows == 0 || act.cols != weight.in_features || row_begin > row_end ||
        row_end > weight.out_features) {
        return false;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool use_avx2 = __builtin_cpu_supports("avx2") &&
                                 __builtin_cpu_supports("fma") &&
                                 __builtin_cpu_supports("f16c");
    if (use_avx2 && (weight.in_features % 32U) == 0U) {
        const bool supported =
            weight.type == core::GgmlType::Q4_K || weight.type == core::GgmlType::Q5_K ||
            weight.type == core::GgmlType::Q6_K || weight.type == core::GgmlType::Q8_0 ||
            weight.type == core::GgmlType::Q4_0 || weight.type == core::GgmlType::Q5_0;
        if (supported) {
            // Tile larger prefill batches into 8-row panels so each quantised weight
            // row is still read once per panel and shared across 8 activations.
            for (std::uint32_t b0 = 0U; b0 < act.rows; b0 += 8U) {
                const std::uint32_t cnt = std::min<std::uint32_t>(8U, act.rows - b0);
                if (!avx2_gemv_q8(weight, act, y, row_begin, row_end, b0, cnt)) return false;
            }
            return true;
        }
    }
#endif
    // Portable fallback: reconstruct the Q8 activation rows and use the scalar/dequant
    // GEMV path. This also covers F16/F32/BF16 weights and large prefill batches.
    const std::uint32_t cols = weight.in_features;
    const std::uint32_t blocks_per_row = cols / 32U;
    std::vector<float> xr(static_cast<std::size_t>(act.rows) * cols);
    for (std::uint32_t b = 0; b < act.rows; ++b) {
        for (std::uint32_t blk = 0; blk < blocks_per_row; ++blk) {
            const float d = act.scales[static_cast<std::size_t>(b) * blocks_per_row + blk];
            const std::int8_t* qb =
                act.qs.data() + static_cast<std::size_t>(b) * cols + blk * 32U;
            float* dst = xr.data() + static_cast<std::size_t>(b) * cols + blk * 32U;
            for (std::uint32_t i = 0; i < 32U; ++i) {
                dst[i] = d * static_cast<float>(qb[i]);
            }
        }
    }
    return cpu_gguf_linear_gemv(weight, xr.data(), y, act.rows, row_begin, row_end);
}

core::Status repack_gguf_linear_for_cpu(CpuGgufLinearWeight& weight,
                                        std::uint32_t row_align) {
    if (!weight.data || weight.in_features == 0 || weight.out_features == 0 ||
        (weight.in_features % 32U) != 0U) {
        return core::Status::Ok();
    }
    const bool supported =
        weight.type == core::GgmlType::Q4_K || weight.type == core::GgmlType::Q5_K ||
        weight.type == core::GgmlType::Q6_K || weight.type == core::GgmlType::Q8_0 ||
        weight.type == core::GgmlType::Q4_0 || weight.type == core::GgmlType::Q5_0;
    if (!supported || row_align == 0U) return core::Status::Ok();
    if (!weight.owned.empty() && weight.data == weight.owned.data()) {
        return core::Status::Ok();
    }
    const std::size_t stride =
        ((weight.row_stride_bytes + row_align - 1U) / row_align) * row_align;
    try {
        std::vector<std::uint8_t> owned(static_cast<std::size_t>(weight.out_features) * stride, 0U);
        for (std::uint32_t r = 0; r < weight.out_features; ++r) {
            std::memcpy(owned.data() + static_cast<std::size_t>(r) * stride,
                        weight.data + static_cast<std::size_t>(r) * weight.row_stride_bytes,
                        weight.row_stride_bytes);
        }
        weight.owned = std::move(owned);
        weight.data = weight.owned.data();
        weight.row_stride_bytes = stride;
    } catch (const std::bad_alloc&) {
        return core::Status::NotSupported("Host RAM exhausted while repacking CPU GGUF weight");
    }
    return core::Status::Ok();
}

bool cpu_gguf_linear_gemv(const CpuGgufLinearWeight& weight, const float* x, float* y,
                          std::uint32_t batch_rows, std::uint32_t row_begin,
                          std::uint32_t row_end) noexcept {
    if (!weight.data || !x || !y || weight.in_features == 0 || weight.out_features == 0 ||
        batch_rows == 0 || row_begin > row_end || row_end > weight.out_features) {
        return false;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool use_avx2 = __builtin_cpu_supports("avx2") &&
                                 __builtin_cpu_supports("fma") &&
                                 __builtin_cpu_supports("f16c");
    if (use_avx2 && avx2_gemv_supported(weight.type)) {
        if (avx2_gemv(weight, x, y, batch_rows, row_begin, row_end)) return true;
    }
#endif
    const float* bias = weight.bias.empty() ? nullptr : weight.bias.data();
    const std::size_t packed_row_bytes =
        core::gguf_row_bytes(weight.type, weight.in_features);
    const bool padded_rows =
        packed_row_bytes != 0 && weight.row_stride_bytes != packed_row_bytes;
    for (std::uint32_t b = 0; b < batch_rows; ++b) {
        const float* xb = x + static_cast<std::size_t>(b) * weight.in_features;
        float* yb = y + static_cast<std::size_t>(b) * weight.out_features;
        if (!padded_rows) {
            if (!core::gguf_gemv(weight.type, weight.data, xb, yb, weight.out_features,
                                 weight.in_features, row_begin, row_end, bias)) {
                return false;
            }
            continue;
        }
        for (std::uint32_t r = row_begin; r < row_end; ++r) {
            const std::uint8_t* row =
                weight.data + static_cast<std::size_t>(r) * weight.row_stride_bytes;
            const float* rb = bias ? (bias + r) : nullptr;
            if (!core::gguf_gemv(weight.type, row, xb, yb + r, 1U, weight.in_features, 0U,
                                 1U, rb)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace udf::backends
