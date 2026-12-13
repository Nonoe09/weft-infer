#pragma once

// Zero-copy GGUF v2/v3 reader.
//
// `core/` never opens a file: the caller maps a region (PAL on desktop) and hands
// over `(const uint8_t*, size)`. Every length, count and offset is checked against
// that view before use, so a truncated or hostile file returns a Status instead of
// reading out of bounds.
//
// Tensor names are returned raw here; `gguf_names.cpp` normalises them into the
// engine vocabulary and `gguf_model.cpp` layers `ModelConfig` + tokenizer on top.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "udf/core/status.hpp"

namespace udf::core {

/// GGUF metadata value tags (spec-fixed on-disk ids).
enum class GgufValueType : std::uint32_t {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
};

/// ggml tensor types accepted by this reader. Unknown ids are rejected, never guessed.
enum class GgmlType : std::uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    BF16 = 30,
};

[[nodiscard]] const char* ggml_type_name(GgmlType type) noexcept;
/// Elements per block (0 when the type is not block-quantised/known).
[[nodiscard]] std::uint32_t ggml_type_block_elems(GgmlType type) noexcept;
/// Bytes per block, or bytes per element for dense types (0 when unknown).
[[nodiscard]] std::uint32_t ggml_type_block_bytes(GgmlType type) noexcept;
[[nodiscard]] bool ggml_type_supported(GgmlType type) noexcept;
[[nodiscard]] bool ggml_type_is_quantized(GgmlType type) noexcept;

/// One decoded metadata value. Arrays are one level deep, matching the spec.
struct GgufValue {
    GgufValueType type = GgufValueType::U32;
    std::uint64_t u = 0;
    std::int64_t i = 0;
    double f = 0.0;
    bool b = false;
    std::string str;
    GgufValueType array_type = GgufValueType::U32;
    std::vector<GgufValue> array;

    [[nodiscard]] bool is_numeric() const noexcept;
    [[nodiscard]] std::uint64_t as_u64() const noexcept;
    [[nodiscard]] double as_f64() const noexcept;
    [[nodiscard]] std::string_view as_string() const noexcept;
};

struct GgufKv {
    std::string key;
    GgufValue value;
};

struct GgufTensorInfo {
    std::string name;
    std::array<std::uint64_t, 4> dims{};
    std::uint32_t n_dims = 0;
    GgmlType type = GgmlType::F16;
    /// Offset relative to the aligned tensor-data section.
    std::uint64_t data_offset = 0;
    std::uint64_t element_count = 0;
    std::uint64_t byte_size = 0;

    [[nodiscard]] bool quantized() const noexcept { return ggml_type_is_quantized(type); }
};

class GgufReader {
public:
    GgufReader() = default;

    /// Validates magic, version, every KV, every tensor descriptor and every byte
    /// range. On failure the reader is left empty.
    [[nodiscard]] Status open(const std::uint8_t* data, std::size_t size);

    [[nodiscard]] std::uint32_t version() const noexcept { return version_; }
    [[nodiscard]] std::uint64_t alignment() const noexcept { return alignment_; }
    /// Absolute file offset where the tensor-data section starts.
    [[nodiscard]] std::uint64_t data_start() const noexcept { return data_start_; }
    [[nodiscard]] const std::vector<GgufKv>& metadata() const noexcept { return metadata_; }
    [[nodiscard]] const std::vector<GgufTensorInfo>& tensors() const noexcept { return tensors_; }
    [[nodiscard]] const std::uint8_t* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    [[nodiscard]] const GgufValue* find_meta(std::string_view key) const noexcept;
    [[nodiscard]] const GgufTensorInfo* find_tensor(std::string_view name) const noexcept;

    /// Validated pointer into the mapped region for `info`.
    [[nodiscard]] const std::uint8_t* tensor_data(const GgufTensorInfo& info) const noexcept;
    [[nodiscard]] Result<std::string_view> tensor_bytes(const GgufTensorInfo& info) const;

    /// Metadata helpers. Return false when the key is absent or the type is wrong.
    [[nodiscard]] bool meta_string(std::string_view key, std::string& out) const;
    [[nodiscard]] bool meta_u64(std::string_view key, std::uint64_t& out) const;
    [[nodiscard]] bool meta_f64(std::string_view key, double& out) const;

private:
    void clear() noexcept;

    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
    std::uint32_t version_ = 0;
    std::uint64_t alignment_ = 32;
    std::uint64_t data_start_ = 0;
    std::vector<GgufKv> metadata_;
    std::vector<GgufTensorInfo> tensors_;
};

/// Maps one llama.cpp GGUF tensor name to the engine's canonical vocabulary.
/// Unknown names return `Status::NotSupported` — callers must not guess.
[[nodiscard]] Status normalize_gguf_tensor_name(std::string_view raw, std::string& out);

/// GGUF file offset of a tensor's first byte (validated at open).
[[nodiscard]] inline std::uint64_t gguf_tensor_file_offset(const GgufReader& reader,
                                                           const GgufTensorInfo& info) noexcept {
    return reader.data_start() + info.data_offset;
}

} // namespace udf::core
