#pragma once

// Wire encoding and identity digests for the heterogeneous stage contract.
//
// Two nodes may run different kernels on different devices, but they must agree
// on everything that changes the numbers: model/tokenizer identity, quantization
// parameters, the activation codec and the total depth. This file is the single
// place that serialises that agreement; it is pure C++20 and stays free of OS,
// socket and GPU headers, like the rest of core/.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "udf/core/model_config.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/core/stage_executor.hpp"

namespace udf::core {

class GgufModelLoader;

inline constexpr std::uint16_t kStageContractVersion = 1U;

/// Versioned, explicit little-endian encoding of a StageContract. Layout:
///   "WFC1" | u16 version | 16 model | 16 tokenizer | u8 quant_len | quant bytes
///   | u32 bits | u32 group | u32 codec | u32 hidden | u32 total | u32 begin
///   | u32 end
[[nodiscard]] std::vector<std::uint8_t> encode_stage_contract(const StageContract& contract);

/// Strict inverse of encode_stage_contract(). Returns false on short buffers,
/// bad magic/version, oversized quant strings or trailing bytes.
[[nodiscard]] bool decode_stage_contract(const std::uint8_t* data, std::size_t len,
                                         StageContract& out) noexcept;

/// Stable 16-byte identity of a checkpoint: architecture + quantization fields
/// and the exact tensor name/dtype/shape/byte-size list in file order. Two stages
/// of the same directory hash identically; any size/shape/quant change does not.
[[nodiscard]] std::array<std::uint8_t, 16> compute_model_digest(
    const ModelConfig& cfg, const SafetensorsWeightLoader& weights);

/// Stable identity of a GGUF single-file checkpoint (normalised raw tensor list).
[[nodiscard]] std::array<std::uint8_t, 16> compute_model_digest(
    const ModelConfig& cfg, const GgufModelLoader& loader);

/// 16-byte digest of the tokenizer JSON bytes (zero digest for an empty view).
[[nodiscard]] std::array<std::uint8_t, 16> compute_tokenizer_digest(std::string_view json);

}  // namespace udf::core
