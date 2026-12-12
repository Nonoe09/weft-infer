#include "udf/core/activation_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace udf::core {

float half_bits_to_float(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            std::uint32_t m = mant;
            std::int32_t e = -14;
            while ((m & 0x0400U) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

std::uint16_t float_to_half_bits(float v) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 127;
    const std::uint32_t mant = bits & 0x007FFFFFU;
    if (exp == 128) return static_cast<std::uint16_t>(sign | 0x7C00U | (mant ? 1U : 0U));
    if (exp > 15) return static_cast<std::uint16_t>(sign | 0x7BFFU);
    if (exp < -24) return sign;
    if (exp < -14) {
        const std::uint32_t m = mant | 0x00800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp + 13);
        // Round-to-nearest-even for the subnormal path.
        const std::uint32_t half = 1U << (shift - 1);
        const std::uint32_t rem = m & ((1U << shift) - 1U);
        std::uint32_t q = m >> shift;
        if (rem > half || (rem == half && (q & 1U) != 0U)) ++q;
        return static_cast<std::uint16_t>(sign | q);
    }
    const std::uint16_t h_exp = static_cast<std::uint16_t>((exp + 15) << 10);
    std::uint32_t h_mant = (mant + 0x00000FFFU + ((mant >> 13) & 1U)) >> 13;
    if (h_mant >= 0x0400U) {
        return static_cast<std::uint16_t>(sign | (h_exp + 0x0400U));
    }
    return static_cast<std::uint16_t>(sign | h_exp | h_mant);
}

bool select_int8_codec(WireCodecPref pref, std::size_t fp16_payload_bytes,
                       bool peer_int8) noexcept {
    switch (pref) {
        case WireCodecPref::Int8:
            return peer_int8;
        case WireCodecPref::Fp16:
            return false;
        case WireCodecPref::Auto:
        default:
            return peer_int8 && fp16_payload_bytes >= kInt8AutoThresholdBytes;
    }
}

bool encode_activation_int8(const std::uint16_t* f16, std::uint32_t rows, std::uint32_t hidden,
                            std::uint8_t* wire) noexcept {
    if (!f16 || !wire || rows == 0U || hidden == 0U) return false;
    const std::size_t row_bytes = int8_row_wire_bytes(hidden);
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint16_t* row = f16 + static_cast<std::size_t>(r) * hidden;
        float max_abs = 0.0f;
        for (std::uint32_t c = 0; c < hidden; ++c) {
            const float v = half_bits_to_float(row[c]);
            if (std::fabs(v) > max_abs) max_abs = std::fabs(v);
        }
        const std::uint16_t scale_bits = float_to_half_bits(max_abs / 127.0f);
        const float scale = half_bits_to_float(scale_bits);
        std::uint8_t* out = wire + static_cast<std::size_t>(r) * row_bytes;
        out[0] = static_cast<std::uint8_t>(scale_bits & 0xFFU);
        out[1] = static_cast<std::uint8_t>((scale_bits >> 8) & 0xFFU);
        std::int8_t* q = reinterpret_cast<std::int8_t*>(out + kInt8RowScaleBytes);
        if (scale <= 0.0f) {
            std::memset(q, 0, hidden);
            continue;
        }
        const float inv = 1.0f / scale;
        for (std::uint32_t c = 0; c < hidden; ++c) {
            const float scaled = half_bits_to_float(row[c]) * inv;
            long rounded = std::lrint(static_cast<double>(scaled));
            if (rounded > 127L) rounded = 127L;
            if (rounded < -127L) rounded = -127L;
            q[c] = static_cast<std::int8_t>(rounded);
        }
    }
    return true;
}

bool decode_activation_int8(const std::uint8_t* wire, std::uint32_t rows, std::uint32_t hidden,
                            std::uint16_t* f16) noexcept {
    if (!wire || !f16 || rows == 0U || hidden == 0U) return false;
    const std::size_t row_bytes = int8_row_wire_bytes(hidden);
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint8_t* in = wire + static_cast<std::size_t>(r) * row_bytes;
        const std::uint16_t scale_bits =
            static_cast<std::uint16_t>(in[0] | (static_cast<std::uint16_t>(in[1]) << 8));
        const float scale = half_bits_to_float(scale_bits);
        const auto* q = reinterpret_cast<const std::int8_t*>(in + kInt8RowScaleBytes);
        std::uint16_t* row = f16 + static_cast<std::size_t>(r) * hidden;
        for (std::uint32_t c = 0; c < hidden; ++c) {
            row[c] = float_to_half_bits(static_cast<float>(q[c]) * scale);
        }
    }
    return true;
}

}  // namespace udf::core
