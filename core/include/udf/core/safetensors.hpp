#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "udf/core/status.hpp"
#include "udf/core/tensor_layout.hpp"

namespace udf::core {

/// Callback provided by PAL/caller to open read-only zero-copy mapped byte regions.
using ByteRegionOpener =
    std::function<Result<std::unique_ptr<IByteRegion>>(const std::string& file_path)>;

/// Parses a single Safetensors header into logical descriptors and payload byte offset.
Status parse_safetensors_header(const IByteRegion& region,
                                std::uint64_t shard_index,
                                std::vector<LogicalTensorDescriptor>& out_tensors,
                                std::uint64_t& out_payload_offset);

/// Parses HuggingFace `model.safetensors.index.json` weight_map into unique shard paths.
Status parse_safetensors_index_json(std::string_view json_text,
                                    std::vector<std::string>& out_shard_files);

/// Pure C++20 Safetensors loader supporting single files, sharded index.json, and AWQ/GPTQ.
class SafetensorsWeightLoader final : public IWeightLoader {
public:
    explicit SafetensorsWeightLoader(ByteRegionOpener opener);

    Status open(const std::string& model_path) override;
    std::vector<LogicalTensorDescriptor> list_tensors() const override;
    Status read_raw_tensor(const LogicalTensorDescriptor& desc,
                           void* dst_host_buffer,
                           std::size_t dst_bytes) override;

    /// Returns direct read-only pointer into the mapped shard if tensor lives in memory.
    Result<const std::uint8_t*> tensor_view(const std::string& name,
                                            LogicalTensorDescriptor* out_desc = nullptr) const;

    const LogicalTensorDescriptor* find_tensor(const std::string& name) const;

    /// Present `model.layers.<i>.*` as local layer `i` for the slice
    /// `[global_begin, global_begin + count)`. Lets a stage load only its own
    /// layers while backends keep addressing them as 0..count-1.
    void set_layer_slice(std::uint32_t global_begin, std::uint32_t count) noexcept {
        layer_slice_begin_ = global_begin;
        layer_slice_count_ = count;
    }
    [[nodiscard]] std::uint32_t layer_slice_begin() const noexcept { return layer_slice_begin_; }
    [[nodiscard]] std::uint32_t layer_slice_count() const noexcept { return layer_slice_count_; }
    void release_shard_pages(std::uint64_t shard_index, std::size_t offset, std::size_t len) const;

private:
    Status load_single_shard(const std::string& file_path, std::uint64_t shard_index);

    ByteRegionOpener opener_;
    std::vector<std::unique_ptr<IByteRegion>> shards_;
    std::vector<std::uint64_t> shard_payload_offsets_;
    std::vector<LogicalTensorDescriptor> tensors_;
    std::unordered_map<std::string, std::size_t> name_to_idx_;
    std::uint32_t layer_slice_begin_ = 0;
    std::uint32_t layer_slice_count_ = 0;  // 0 = no slicing
};

/// Unpacks AWQ INT32 qweight [K, N/8] (order [0,2,4,6,1,3,5,7]) into row-major [N, K/2] nibbles.
Status unpack_awq_int32_to_rowmajor_int4(const std::int32_t* qweight,
                                         std::uint32_t in_features,
                                         std::uint32_t out_features,
                                         std::uint8_t* dst_packed_int4,
                                         std::size_t dst_row_stride_bytes);

/// Unpacks AWQ INT32 qzeros [K/G, N/8] into row-major uint8_t [N, K/G].
Status unpack_awq_qzeros_to_rowmajor(const std::int32_t* qzeros,
                                     std::uint32_t num_groups,
                                     std::uint32_t out_features,
                                     std::uint8_t* dst_qzeros,
                                     std::size_t dst_row_stride_elems);

/// Unpacks GPTQ INT32 qweight [K/8, N] (sequential along K) into row-major [N, K/2] nibbles.
Status unpack_gptq_int32_to_rowmajor_int4(const std::int32_t* qweight,
                                          std::uint32_t in_features,
                                          std::uint32_t out_features,
                                          std::uint8_t* dst_packed_int4,
                                          std::size_t dst_row_stride_bytes);

/// Transposes FP16 scales [K/G, N] -> row-major [N, K/G].
Status transpose_scales_f16_to_rowmajor(const std::uint16_t* src_scales,
                                        std::uint32_t num_groups,
                                        std::uint32_t out_features,
                                        std::uint16_t* dst_scales,
                                        std::size_t dst_row_stride_elems);

/// Streams a large tensor through a bounded staging buffer (<= 64 MiB) and calls sink_chunk.
Status stream_bounded_repack(std::size_t total_src_bytes,
                             std::size_t chunk_bytes,
                             std::size_t staging_cap_bytes,
                             const std::function<Status(std::size_t offset, std::size_t len)>& fn);

} // namespace udf::core
