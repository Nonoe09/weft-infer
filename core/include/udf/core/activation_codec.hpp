#pragma once

// Threshold-adaptive activation codec for the pipeline wire.
//
// Decode frames are tiny (hidden * 2 bytes per token below the 64 KiB gate) and
// latency bound, so they stay lossless FP16. Prefill / large microbatch frames
// are bandwidth and HMAC bound, so they may switch to symmetric per-token INT8:
//
//   row wire format: [u16 FP16 scale little-endian][int8 x hidden]
//   scale = fp16(max_abs(row) / 127)          (round-to-nearest-even)
//   q     = clamp(round_nearest_even(v/scale), -127, +127)
//   v'    = q * scale, then rounded to FP16 on the receiving side
//
// `max_abs == 0` maps to scale 0 and an all-zero row. The same reference is used
// by the CPU path directly and replicated exactly in the CUDA/Metal kernels.

#include <cstddef>
#include <cstdint>

namespace udf::core {

inline constexpr std::uint32_t kInt8RowScaleBytes = 2U;
inline constexpr std::size_t kInt8AutoThresholdBytes = 64U * 1024U;

enum class WireCodecPref : std::uint8_t {
    Auto = 0,  // FP16 below the gate, INT8 at/above it when both sides support it
    Fp16 = 1,  // force lossless FP16 (A/B baseline)
    Int8 = 2,  // force INT8 for every frame (A/B experiment)
};

/// Wire bytes of one INT8 row: FP16 scale + one signed byte per element.
[[nodiscard]] inline constexpr std::size_t int8_row_wire_bytes(std::uint32_t hidden) noexcept {
    return kInt8RowScaleBytes + hidden;
}

/// Full INT8 payload size for `rows` tokens.
[[nodiscard]] inline constexpr std::size_t int8_wire_bytes(std::uint64_t rows,
                                                           std::uint32_t hidden) noexcept {
    return static_cast<std::size_t>(rows) * int8_row_wire_bytes(hidden);
}

/// Resolves the codec for one frame. `peer_int8` is the negotiated intersection
/// (both sides run a backend with an INT8 path). Auto never compresses below the
/// 64 KiB gate; forcing INT8 without peer support is an error the caller reports.
[[nodiscard]] bool select_int8_codec(WireCodecPref pref, std::size_t fp16_payload_bytes,
                                     bool peer_int8) noexcept;

/// Encode FP16 rows into the INT8 wire format. `wire` must hold
/// int8_wire_bytes(rows, hidden). Returns false on null/zero arguments.
[[nodiscard]] bool encode_activation_int8(const std::uint16_t* f16, std::uint32_t rows,
                                          std::uint32_t hidden, std::uint8_t* wire) noexcept;

/// Decode the INT8 wire format back into FP16 rows. Symmetric with the encoder,
/// so `decode(encode(x))` differs from `x` only by the declared quantization.
[[nodiscard]] bool decode_activation_int8(const std::uint8_t* wire, std::uint32_t rows,
                                          std::uint32_t hidden, std::uint16_t* f16) noexcept;

/// IEEE-754 binary16 helpers shared by the reference codec and the tests.
[[nodiscard]] float half_bits_to_float(std::uint16_t bits) noexcept;
[[nodiscard]] std::uint16_t float_to_half_bits(float value) noexcept;

}  // namespace udf::core
