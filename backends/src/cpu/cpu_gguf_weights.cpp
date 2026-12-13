#include <cstring>
#include <string>
#include <vector>

#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/gguf_quant.hpp"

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

bool cpu_gguf_linear_gemv(const CpuGgufLinearWeight& weight, const float* x, float* y,
                          std::uint32_t batch_rows, std::uint32_t row_begin,
                          std::uint32_t row_end) noexcept {
    if (!weight.data || !x || !y || weight.in_features == 0 || weight.out_features == 0 ||
        batch_rows == 0 || row_begin > row_end || row_end > weight.out_features) {
        return false;
    }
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
