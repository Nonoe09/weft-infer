#include <cstdint>
#include <cstring>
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
    for (std::uint32_t b = 0; b < batch_rows; ++b) {
        const float* xb = x + static_cast<std::size_t>(b) * weight.in_features;
        float* yb = y + static_cast<std::size_t>(b) * weight.out_features;
        if (!core::gguf_gemv(weight.type, weight.data, xb, yb, weight.out_features,
                             weight.in_features, row_begin, row_end, bias)) {
            return false;
        }
    }
    return true;
}

} // namespace udf::backends
