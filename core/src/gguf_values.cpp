#include "udf/core/gguf.hpp"

namespace udf::core {

const char* ggml_type_name(GgmlType type) noexcept {
    switch (type) {
        case GgmlType::F32: return "F32";
        case GgmlType::F16: return "F16";
        case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q4_1: return "Q4_1";
        case GgmlType::Q5_0: return "Q5_0";
        case GgmlType::Q5_1: return "Q5_1";
        case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q8_1: return "Q8_1";
        case GgmlType::Q2_K: return "Q2_K";
        case GgmlType::Q3_K: return "Q3_K";
        case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q5_K: return "Q5_K";
        case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::Q8_K: return "Q8_K";
        case GgmlType::IQ4_XS: return "IQ4_XS";
        case GgmlType::BF16: return "BF16";
    }
    return "UNKNOWN";
}

std::uint32_t ggml_type_block_elems(GgmlType type) noexcept {
    switch (type) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16: return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q8_1: return 32;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_K:
        case GgmlType::IQ4_XS: return 256;
    }
    return 0;
}

std::uint32_t ggml_type_block_bytes(GgmlType type) noexcept {
    switch (type) {
        case GgmlType::F32: return 4;
        case GgmlType::F16:
        case GgmlType::BF16: return 2;
        case GgmlType::Q4_0: return 18;
        case GgmlType::Q4_1: return 20;
        case GgmlType::Q5_0: return 22;
        case GgmlType::Q5_1: return 24;
        case GgmlType::Q8_0: return 34;
        case GgmlType::Q8_1: return 36;
        case GgmlType::Q2_K: return 84;
        case GgmlType::Q3_K: return 110;
        case GgmlType::Q4_K: return 144;
        case GgmlType::Q5_K: return 176;
        case GgmlType::Q6_K: return 210;
        case GgmlType::Q8_K: return 292;
        case GgmlType::IQ4_XS: return 136;
    }
    return 0;
}

bool ggml_type_supported(GgmlType type) noexcept {
    switch (type) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::Q4_0:
        case GgmlType::Q5_0:
        case GgmlType::Q8_0:
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::IQ4_XS:
        case GgmlType::BF16: return true;
        default: return false;
    }
}

bool ggml_type_is_quantized(GgmlType type) noexcept {
    return ggml_type_block_elems(type) > 1;
}

bool GgufValue::is_numeric() const noexcept {
    switch (type) {
        case GgufValueType::U8:
        case GgufValueType::I8:
        case GgufValueType::U16:
        case GgufValueType::I16:
        case GgufValueType::U32:
        case GgufValueType::I32:
        case GgufValueType::F32:
        case GgufValueType::Bool:
        case GgufValueType::U64:
        case GgufValueType::I64:
        case GgufValueType::F64: return true;
        default: return false;
    }
}

std::uint64_t GgufValue::as_u64() const noexcept {
    if (type == GgufValueType::F32 || type == GgufValueType::F64) {
        return f < 0.0 ? 0U : static_cast<std::uint64_t>(f);
    }
    if (type == GgufValueType::Bool) {
        return b ? 1U : 0U;
    }
    if (type == GgufValueType::I8 || type == GgufValueType::I16 ||
        type == GgufValueType::I32 || type == GgufValueType::I64) {
        return i < 0 ? 0U : static_cast<std::uint64_t>(i);
    }
    return u;
}

double GgufValue::as_f64() const noexcept {
    if (type == GgufValueType::F32 || type == GgufValueType::F64) {
        return f;
    }
    if (type == GgufValueType::Bool) {
        return b ? 1.0 : 0.0;
    }
    if (type == GgufValueType::I8 || type == GgufValueType::I16 ||
        type == GgufValueType::I32 || type == GgufValueType::I64) {
        return static_cast<double>(i);
    }
    return static_cast<double>(u);
}

std::string_view GgufValue::as_string() const noexcept {
    return type == GgufValueType::String ? std::string_view(str) : std::string_view{};
}

const GgufValue* GgufReader::find_meta(std::string_view key) const noexcept {
    for (const auto& kv : metadata_) {
        if (kv.key == key) {
            return &kv.value;
        }
    }
    return nullptr;
}

const GgufTensorInfo* GgufReader::find_tensor(std::string_view name) const noexcept {
    for (const auto& info : tensors_) {
        if (info.name == name) {
            return &info;
        }
    }
    return nullptr;
}

std::uint64_t GgufReader::total_file_bytes() const noexcept {
    std::uint64_t total = 0;
    for (const auto& sh : shards_) {
        total += static_cast<std::uint64_t>(sh.size);
    }
    return total;
}

const std::uint8_t* GgufReader::tensor_data(const GgufTensorInfo& info) const noexcept {
    if (info.shard_index < shards_.size()) {
        const auto& sh = shards_[info.shard_index];
        if (!sh.data) {
            return nullptr;
        }
        const std::uint64_t off = sh.data_start + info.data_offset;
        if (off > sh.size || info.byte_size > sh.size - off) {
            return nullptr;
        }
        return sh.data + off;
    }
    if (!data_) {
        return nullptr;
    }
    const std::uint64_t off = data_start_ + info.data_offset;
    if (off > size_ || info.byte_size > size_ - off) {
        return nullptr;
    }
    return data_ + off;
}

Result<std::string_view> GgufReader::tensor_bytes(const GgufTensorInfo& info) const {
    const std::uint8_t* ptr = tensor_data(info);
    if (!ptr) {
        return Status::InvalidArgument("Tensor byte range is outside the mapped GGUF region");
    }
    return std::string_view(reinterpret_cast<const char*>(ptr),
                            static_cast<std::size_t>(info.byte_size));
}

bool GgufReader::meta_string(std::string_view key, std::string& out) const {
    const auto* v = find_meta(key);
    if (!v || v->type != GgufValueType::String) {
        return false;
    }
    out = v->str;
    return true;
}

bool GgufReader::meta_u64(std::string_view key, std::uint64_t& out) const {
    const auto* v = find_meta(key);
    if (!v || !v->is_numeric()) {
        return false;
    }
    out = v->as_u64();
    return true;
}

bool GgufReader::meta_f64(std::string_view key, double& out) const {
    const auto* v = find_meta(key);
    if (!v || !v->is_numeric()) {
        return false;
    }
    out = v->as_f64();
    return true;
}

} // namespace udf::core
