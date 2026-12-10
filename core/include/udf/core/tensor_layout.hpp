#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "udf/core/status.hpp"

namespace udf::core {

/// Disk quantization format parsed by WeightLoader (decoupled from runtime memory layout).
enum class SourceQuantFormat {
    Unknown,
    SafetensorsFp16,
    SafetensorsBf16,
    SafetensorsFp32,
    SafetensorsInt32,
    SafetensorsAwqInt4G128,
    SafetensorsGptqInt4G128,
    GgufQ4_0,
    GgufQ8_0,
    GgufQ4_K_M,
};

/// Zero-point semantics for group-quantized weights (GPTQ symmetric vs AWQ asymmetric).
enum class QuantZeroMode : std::uint8_t {
    Symmetric8 = 0,
    AsymmetricPerGroup = 1,
};

/// Backend-specific runtime tensor tile layout produced at load-time repack.
enum class RuntimeLayoutKind {
    RowMajorFp16,
    RowMajorFp32,
    CudaMarlinInt4G128,      // GPTQ symmetric Marlin layout
    CudaMarlinAwqInt4G128,   // AWQ asymmetric per-group Marlin layout
    CpuAvx2Int4G128Packed,
    CpuAvx512Int4G128Packed,
    CpuNeonInt4G128Packed,
    MetalMpsInt4Packed,
};

/// Pure C++20 read-only byte region abstraction implemented by PAL mmap / MapViewOfFile.
class IByteRegion {
public:
    virtual ~IByteRegion() = default;
    [[nodiscard]] virtual const std::uint8_t* data() const noexcept = 0;
    [[nodiscard]] virtual std::size_t size() const noexcept = 0;
    virtual void advise_sequential(std::size_t offset, std::size_t length) const noexcept = 0;
    virtual void release_pages(std::size_t offset, std::size_t length) const noexcept = 0;
};

/// Format-neutral logical description of a model weight tensor.
struct LogicalTensorDescriptor {
    std::string name;
    std::string dtype_name;
    std::vector<std::uint64_t> shape;
    SourceQuantFormat source_format = SourceQuantFormat::Unknown;
    QuantZeroMode zero_mode = QuantZeroMode::Symmetric8;
    std::uint32_t group_size = 128;
    std::uint64_t shard_index = 0;
    std::uint64_t byte_offset = 0;
    std::uint64_t byte_size = 0;
};

/// Pure virtual interface for model weight ingestion (Safetensors MVP, GGUF later).
class IWeightLoader {
public:
    virtual ~IWeightLoader() = default;
    virtual Status open(const std::string& model_path) = 0;
    virtual std::vector<LogicalTensorDescriptor> list_tensors() const = 0;
    virtual Status read_raw_tensor(const LogicalTensorDescriptor& desc,
                                   void* dst_host_buffer,
                                   std::size_t dst_bytes) = 0;
};

/// Pure virtual interface for load-time weight repacking into cache/tensor-core layouts.
class IRuntimeLayoutRepacker {
public:
    virtual ~IRuntimeLayoutRepacker() = default;
    virtual RuntimeLayoutKind target_layout() const = 0;
    virtual std::size_t packed_byte_size(const LogicalTensorDescriptor& desc) const = 0;
    virtual Status repack(const LogicalTensorDescriptor& desc,
                          const void* src_raw,
                          void* dst_packed,
                          std::size_t dst_bytes) const = 0;
};

} // namespace udf::core
