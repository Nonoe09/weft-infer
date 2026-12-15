#pragma once

// Test-only synthetic GGUF / Safetensors writers. Kept out of `core/` on purpose:
// the engine reads GGUF, it never writes it.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "udf/core/gguf.hpp"
#include "udf/core/gguf_quant.hpp"

namespace gguf_test {

inline void put_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFU));
}
inline void put_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFU));
}
inline void put_f32(std::vector<std::uint8_t>& out, float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u32(out, bits);
}
inline void put_f64(std::vector<std::uint8_t>& out, double v) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u64(out, bits);
}
inline void store_f16(std::vector<std::uint8_t>& out, std::size_t pos, float v) {
    const std::uint16_t bits = udf::core::gguf_f32_to_fp16(v);
    out[pos] = static_cast<std::uint8_t>(bits & 0xFFU);
    out[pos + 1] = static_cast<std::uint8_t>((bits >> 8) & 0xFFU);
}
inline std::uint64_t align_up(std::uint64_t v, std::uint64_t a) {
    return (v + a - 1) / a * a;
}

struct TestValue {
    std::uint32_t type = 4; // U32
    std::uint64_t u = 0;
    std::int64_t i = 0;
    double f = 0.0;
    bool b = false;
    std::string str;
    std::uint32_t array_type = 4;
    std::vector<TestValue> array;
    std::uint64_t forced_count = 0;
};

struct TestKv {
    std::string key;
    TestValue value;
};

struct TestTensor {
    std::string name;
    std::uint32_t type = 0;
    std::vector<std::uint64_t> dims;
    std::vector<std::uint8_t> bytes;
    std::uint64_t offset_override = ~0ULL;
};

class Builder {
public:
    explicit Builder(std::uint32_t version = 3) : version_(version) {}

    void set_alignment(std::uint64_t alignment) { alignment_ = alignment; }

    void add_kv(TestKv kv) { kvs_.push_back(std::move(kv)); }

    void kv_u8(const std::string& key, std::uint8_t v) {
        TestValue value; value.type = 0; value.u = v; value.i = v;
        kvs_.push_back({key, std::move(value)});
    }
    void kv_i8(const std::string& key, std::int8_t v) {
        TestValue value; value.type = 1; value.i = v; value.u = static_cast<std::uint64_t>(v);
        kvs_.push_back({key, std::move(value)});
    }
    void kv_u16(const std::string& key, std::uint16_t v) {
        TestValue value; value.type = 2; value.u = v; value.i = v;
        kvs_.push_back({key, std::move(value)});
    }
    void kv_i16(const std::string& key, std::int16_t v) {
        TestValue value; value.type = 3; value.i = v; value.u = static_cast<std::uint64_t>(v);
        kvs_.push_back({key, std::move(value)});
    }
    void kv_u32(const std::string& key, std::uint32_t v) {
        TestValue value; value.type = 4; value.u = v; value.i = v;
        kvs_.push_back({key, std::move(value)});
    }
    void kv_i32(const std::string& key, std::int32_t v) {
        TestValue value; value.type = 5; value.i = v; value.u = static_cast<std::uint64_t>(v);
        kvs_.push_back({key, std::move(value)});
    }
    void kv_u64(const std::string& key, std::uint64_t v) {
        TestValue value; value.type = 10; value.u = v; value.i = static_cast<std::int64_t>(v);
        kvs_.push_back({key, std::move(value)});
    }
    void kv_i64(const std::string& key, std::int64_t v) {
        TestValue value; value.type = 11; value.i = v; value.u = static_cast<std::uint64_t>(v);
        kvs_.push_back({key, std::move(value)});
    }
    void kv_f32(const std::string& key, float v) {
        TestValue value; value.type = 6; value.f = v;
        kvs_.push_back({key, std::move(value)});
    }
    void kv_f64(const std::string& key, double v) {
        TestValue value; value.type = 12; value.f = v;
        kvs_.push_back({key, std::move(value)});
    }
    void kv_bool(const std::string& key, bool v) {
        TestValue value; value.type = 7; value.b = v;
        kvs_.push_back({key, std::move(value)});
    }
    void kv_string(const std::string& key, const std::string& v) {
        TestValue value; value.type = 8; value.str = v;
        kvs_.push_back({key, std::move(value)});
    }
    void kv_array_string(const std::string& key, const std::vector<std::string>& values) {
        TestValue value; value.type = 9; value.array_type = 8;
        for (const auto& s : values) {
            TestValue e; e.type = 8; e.str = s; value.array.push_back(std::move(e));
        }
        kvs_.push_back({key, std::move(value)});
    }
    void kv_array_i32(const std::string& key, const std::vector<std::int32_t>& values) {
        TestValue value; value.type = 9; value.array_type = 5;
        for (auto v : values) {
            TestValue e; e.type = 5; e.i = v; e.u = static_cast<std::uint64_t>(v);
            value.array.push_back(std::move(e));
        }
        kvs_.push_back({key, std::move(value)});
    }
    void kv_array_u32(const std::string& key, const std::vector<std::uint32_t>& values) {
        TestValue value; value.type = 9; value.array_type = 4;
        for (auto v : values) {
            TestValue e; e.type = 4; e.u = v; e.i = v;
            value.array.push_back(std::move(e));
        }
        kvs_.push_back({key, std::move(value)});
    }
    void kv_array_overflow(const std::string& key) {
        TestValue value; value.type = 9; value.array_type = 4;
        value.forced_count = ~0ULL;
        kvs_.push_back({key, std::move(value)});
    }

    void tensor(const std::string& name, std::uint32_t type,
                const std::vector<std::uint64_t>& dims,
                const std::vector<std::uint8_t>& bytes) {
        tensors_.push_back({name, type, dims, bytes});
    }

    void tensor_at(const std::string& name, std::uint32_t type,
                   const std::vector<std::uint64_t>& dims,
                   const std::vector<std::uint8_t>& bytes,
                   std::uint64_t offset_override) {
        TestTensor t{name, type, dims, bytes};
        t.offset_override = offset_override;
        tensors_.push_back(std::move(t));
    }

    std::vector<std::uint8_t> build() const {
        std::vector<TestKv> kvs = kvs_;
        bool has_alignment = false;
        for (const auto& kv : kvs) {
            if (kv.key == "general.alignment") has_alignment = true;
        }
        if (!has_alignment && alignment_ != 32) {
            TestValue value; value.type = 4; value.u = alignment_; value.i = alignment_;
            kvs.insert(kvs.begin(), {"general.alignment", std::move(value)});
        }

        std::vector<std::uint8_t> out;
        put_u32(out, 0x46554747U);
        put_u32(out, version_);
        put_u64(out, tensors_.size());
        put_u64(out, kvs.size());
        for (const auto& kv : kvs) {
            put_u64(out, kv.key.size());
            out.insert(out.end(), kv.key.begin(), kv.key.end());
            put_u32(out, kv.value.type);
            write_value(out, kv.value);
        }

        std::vector<std::uint64_t> offsets(tensors_.size(), 0);
        std::uint64_t cursor = 0;
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            cursor = align_up(cursor, alignment_);
            offsets[i] = cursor;
            cursor += tensors_[i].bytes.size();
        }
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            const auto& t = tensors_[i];
            put_u64(out, t.name.size());
            out.insert(out.end(), t.name.begin(), t.name.end());
            put_u32(out, static_cast<std::uint32_t>(t.dims.size()));
            for (auto d : t.dims) put_u64(out, d);
            put_u32(out, t.type);
            put_u64(out, t.offset_override == ~0ULL ? offsets[i] : t.offset_override);
        }
        const std::size_t data_start =
            static_cast<std::size_t>(align_up(out.size(), alignment_));
        out.resize(data_start, 0);
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            const std::size_t target = data_start + static_cast<std::size_t>(offsets[i]);
            if (out.size() < target) out.resize(target, 0);
            out.insert(out.end(), tensors_[i].bytes.begin(), tensors_[i].bytes.end());
        }
        return out;
    }

    static void write_value(std::vector<std::uint8_t>& out, const TestValue& v) {
        switch (v.type) {
            case 0: out.push_back(static_cast<std::uint8_t>(v.u)); break;
            case 1: out.push_back(static_cast<std::uint8_t>(v.i)); break;
            case 2: out.push_back(static_cast<std::uint8_t>(v.u & 0xFFU));
                    out.push_back(static_cast<std::uint8_t>((v.u >> 8) & 0xFFU)); break;
            case 3: out.push_back(static_cast<std::uint8_t>(v.i & 0xFF));
                    out.push_back(static_cast<std::uint8_t>(
                        (static_cast<std::uint16_t>(v.i) >> 8) & 0xFFU)); break;
            case 4: put_u32(out, static_cast<std::uint32_t>(v.u)); break;
            case 5: put_u32(out, static_cast<std::uint32_t>(v.i)); break;
            case 6: put_f32(out, static_cast<float>(v.f)); break;
            case 7: out.push_back(v.b ? 1 : 0); break;
            case 8: put_u64(out, v.str.size());
                    out.insert(out.end(), v.str.begin(), v.str.end()); break;
            case 9: {
                put_u32(out, v.array_type);
                put_u64(out, v.forced_count ? v.forced_count : v.array.size());
                if (v.forced_count) break;
                for (const auto& e : v.array) write_value(out, e);
                break;
            }
            case 10: put_u64(out, v.u); break;
            case 11: put_u64(out, static_cast<std::uint64_t>(v.i)); break;
            case 12: put_f64(out, v.f); break;
            default: break;
        }
    }

private:
    std::uint32_t version_ = 3;
    std::uint64_t alignment_ = 32;
    std::vector<TestKv> kvs_;
    std::vector<TestTensor> tensors_;
};

inline std::vector<std::uint8_t> f16_bytes(const std::vector<float>& values) {
    std::vector<std::uint8_t> out(values.size() * 2);
    for (std::size_t i = 0; i < values.size(); ++i) store_f16(out, i * 2, values[i]);
    return out;
}
inline std::vector<std::uint8_t> f32_bytes(const std::vector<float>& values) {
    std::vector<std::uint8_t> out;
    out.reserve(values.size() * 4);
    for (float v : values) put_f32(out, v);
    return out;
}
inline std::vector<std::uint8_t> bf16_bytes(const std::vector<float>& values) {
    std::vector<std::uint8_t> out;
    out.reserve(values.size() * 2);
    for (float v : values) {
        std::uint32_t raw = 0;
        std::memcpy(&raw, &v, sizeof(raw));
        out.push_back(static_cast<std::uint8_t>((raw >> 16) & 0xFFU));
        out.push_back(static_cast<std::uint8_t>((raw >> 24) & 0xFFU));
    }
    return out;
}

inline std::uint8_t clamp_nibble(int v) {
    return static_cast<std::uint8_t>(std::clamp(v, 0, 15));
}

inline std::vector<std::uint8_t> pack_q4_0(const std::vector<float>& m,
                                           std::size_t rows, std::size_t cols) {
    std::vector<std::uint8_t> out(rows * (cols / 32) * 18, 0);
    std::size_t o = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < cols / 32; ++b) {
            const float* x = m.data() + r * cols + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
            const float d = amax == 0.0f ? 0.0f : amax / 7.0f;
            const float inv = d == 0.0f ? 0.0f : 1.0f / d;
            store_f16(out, o, d);
            for (int j = 0; j < 16; ++j) {
                const auto lo = clamp_nibble(static_cast<int>(std::lround(x[j] * inv)) + 8);
                const auto hi = clamp_nibble(static_cast<int>(std::lround(x[j + 16] * inv)) + 8);
                out[o + 2 + static_cast<std::size_t>(j)] =
                    static_cast<std::uint8_t>(lo | (hi << 4));
            }
            o += 18;
        }
    }
    return out;
}

inline std::vector<std::uint8_t> pack_q5_0(const std::vector<float>& m,
                                          std::size_t rows, std::size_t cols) {
    std::vector<std::uint8_t> out(rows * (cols / 32) * 22, 0);
    std::size_t o = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < cols / 32; ++b) {
            const float* x = m.data() + r * cols + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
            const float d = amax == 0.0f ? 0.0f : amax / 15.0f;
            const float inv = d == 0.0f ? 0.0f : 1.0f / d;
            store_f16(out, o, d);
            std::uint32_t qh = 0;
            for (int j = 0; j < 32; ++j) {
                const int q = std::clamp(static_cast<int>(std::lround(x[j] * inv)), -16, 15);
                const auto v = static_cast<std::uint32_t>(q + 16);
                qh |= ((v >> 4) & 1U) << j;
                if (j < 16) {
                    out[o + 6 + static_cast<std::size_t>(j)] =
                        static_cast<std::uint8_t>(v & 0x0FU);
                } else {
                    out[o + 6 + static_cast<std::size_t>(j - 16)] |=
                        static_cast<std::uint8_t>((v & 0x0FU) << 4);
                }
            }
            for (int j = 0; j < 4; ++j) {
                out[o + 2 + static_cast<std::size_t>(j)] =
                    static_cast<std::uint8_t>((qh >> (8 * j)) & 0xFFU);
            }
            o += 22;
        }
    }
    return out;
}

inline std::vector<std::uint8_t> pack_q8_0(const std::vector<float>& m,
                                           std::size_t rows, std::size_t cols) {
    std::vector<std::uint8_t> out(rows * (cols / 32) * 34, 0);
    std::size_t o = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < cols / 32; ++b) {
            const float* x = m.data() + r * cols + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
            const float d = amax == 0.0f ? 0.0f : amax / 127.0f;
            const float inv = d == 0.0f ? 0.0f : 1.0f / d;
            store_f16(out, o, d);
            for (int j = 0; j < 32; ++j) {
                const int q = static_cast<int>(std::lround(x[j] * inv));
                out[o + 2 + static_cast<std::size_t>(j)] = static_cast<std::uint8_t>(
                    static_cast<std::int8_t>(std::clamp(q, -127, 127)));
            }
            o += 34;
        }
    }
    return out;
}

inline std::vector<std::uint8_t> pack_q4_k(const std::vector<float>& m,
                                           std::size_t rows, std::size_t cols) {
    std::vector<std::uint8_t> out(rows * (cols / 256) * 144, 0);
    std::size_t o = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t s = 0; s < cols / 256; ++s) {
            const float* x = m.data() + r * cols + s * 256;
            float amin = x[0];
            float amax = x[0];
            for (int j = 1; j < 256; ++j) {
                amin = std::min(amin, x[j]);
                amax = std::max(amax, x[j]);
            }
            const float range = amax - amin;
            const float d = range == 0.0f ? 0.0f : range / (15.0f * 63.0f);
            const float dmin = amin == 0.0f ? 0.0f : -amin / 63.0f;
            store_f16(out, o, d);
            store_f16(out, o + 2, dmin);
            // Sub-blocks 0..7 all use scale 63 and min 63 (asymmetric over [min,max]).
            for (int j = 0; j < 12; ++j) out[o + 4 + static_cast<std::size_t>(j)] = 0xFF;
            const float inv = d == 0.0f ? 0.0f : 1.0f / (d * 63.0f);
            for (std::size_t g = 0; g < 4; ++g) {
                for (int l = 0; l < 32; ++l) {
                    const auto lo = clamp_nibble(static_cast<int>(std::lround(
                        (x[g * 64 + static_cast<std::size_t>(l)] - amin) * inv)));
                    const auto hi = clamp_nibble(static_cast<int>(std::lround(
                        (x[g * 64 + 32 + static_cast<std::size_t>(l)] - amin) * inv)));
                    out[o + 16 + g * 32 + static_cast<std::size_t>(l)] =
                        static_cast<std::uint8_t>(lo | (hi << 4));
                }
            }
            o += 144;
        }
    }
    return out;
}

inline std::vector<std::uint8_t> pack_q5_k(const std::vector<float>& m,
                                           std::size_t rows, std::size_t cols) {
    std::vector<std::uint8_t> out(rows * (cols / 256) * 176, 0);
    std::size_t o = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t s = 0; s < cols / 256; ++s) {
            const float* x = m.data() + r * cols + s * 256;
            float xmin = x[0];
            float xmax = x[0];
            for (int j = 1; j < 256; ++j) {
                xmin = std::min(xmin, x[j]);
                xmax = std::max(xmax, x[j]);
            }
            // Distinct per-32 sub-block scales/mins exercise the packed 6-bit
            // scale/min unpack and the 5th bit plane in qh.
            std::uint8_t sc[8], mn[8];
            for (int sub = 0; sub < 8; ++sub) {
                sc[sub] = static_cast<std::uint8_t>(16 + sub);
                mn[sub] = static_cast<std::uint8_t>(4 + sub);
            }
            for (int k = 0; k < 4; ++k) {
                out[o + 4 + static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(
                    (sc[k] & 63U) | ((sc[k + 4] >> 4) << 6));
                out[o + 8 + static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(
                    (mn[k] & 63U) | ((mn[k + 4] >> 4) << 6));
                out[o + 12 + static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(
                    (sc[k + 4] & 0x0FU) | ((mn[k + 4] & 0x0FU) << 4));
            }
            const float dmin = xmin < 0.0f ? -xmin : 0.0f;
            const float max_m = 4.0f + 7.0f;
            const float max_n = xmax + dmin * max_m;
            const float d = max_n <= 0.0f ? 0.0f : max_n / (31.0f * 16.0f);
            store_f16(out, o, d);
            store_f16(out, o + 2, dmin);
            const float inv_d = d == 0.0f ? 0.0f : 1.0f / d;
            std::uint8_t qh[32] = {};
            for (std::size_t g = 0; g < 4; ++g) {
                for (int l = 0; l < 32; ++l) {
                    for (int half = 0; half < 2; ++half) {
                        const int sub = static_cast<int>(g) * 2 + half;
                        const int idx = static_cast<int>(g) * 64 + half * 32 + l;
                        const float n = x[idx] + dmin * static_cast<float>(mn[sub]);
                        int q = d == 0.0f ? 0 : static_cast<int>(std::lround(
                            n * inv_d / static_cast<float>(sc[sub])));
                        q = std::clamp(q, 0, 31);
                        if (half == 0) {
                            out[o + 48 + g * 32 + static_cast<std::size_t>(l)] =
                                static_cast<std::uint8_t>(q & 0x0F);
                        } else {
                            out[o + 48 + g * 32 + static_cast<std::size_t>(l)] |=
                                static_cast<std::uint8_t>((q & 0x0F) << 4);
                        }
                        if ((q >> 4) != 0) {
                            qh[l] |= static_cast<std::uint8_t>(1U << sub);
                        }
                    }
                }
            }
            for (int l = 0; l < 32; ++l) {
                out[o + 16 + static_cast<std::size_t>(l)] = qh[l];
            }
            o += 176;
        }
    }
    return out;
}

inline std::vector<std::uint8_t> pack_q6_k(const std::vector<float>& m,
                                           std::size_t rows, std::size_t cols) {
    std::vector<std::uint8_t> out(rows * (cols / 256) * 210, 0);
    std::size_t o = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t s = 0; s < cols / 256; ++s) {
            const float* x = m.data() + r * cols + s * 256;
            float amax = 0.0f;
            for (int j = 0; j < 256; ++j) amax = std::max(amax, std::fabs(x[j]));
            // Distinct per-16 scales: a kernel that ignores the second half's scale
            // offset produces visibly wrong rows instead of matching by accident.
            constexpr int kScaleBase = 32;
            constexpr int kScaleMax = kScaleBase + 15; // 47
            const float d = amax == 0.0f ? 0.0f : amax / (31.0f * static_cast<float>(kScaleMax));
            const float inv = d == 0.0f ? 0.0f : 1.0f / d;
            std::uint8_t q6[256];
            for (int j = 0; j < 256; ++j) {
                const int sc = kScaleBase + j / 16;
                const int q = std::lround(x[j] * inv / static_cast<float>(sc)) + 32;
                q6[j] = static_cast<std::uint8_t>(std::clamp(q, 0, 63));
            }
            for (int n = 0; n < 256; n += 128) {
                const std::size_t ql_off = o + static_cast<std::size_t>(n) / 2;
                const std::size_t qh_off = o + 128 + static_cast<std::size_t>(n) / 4;
                for (int l = 0; l < 32; ++l) {
                    const int q1 = q6[n + l];
                    const int q2 = q6[n + 32 + l];
                    const int q3 = q6[n + 64 + l];
                    const int q4 = q6[n + 96 + l];
                    out[ql_off + static_cast<std::size_t>(l)] =
                        static_cast<std::uint8_t>((q1 & 0xF) | ((q3 & 0xF) << 4));
                    out[ql_off + 32 + static_cast<std::size_t>(l)] =
                        static_cast<std::uint8_t>((q2 & 0xF) | ((q4 & 0xF) << 4));
                    out[qh_off + static_cast<std::size_t>(l)] = static_cast<std::uint8_t>(
                        ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) |
                        (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6));
                }
            }
            for (int i = 0; i < 16; ++i) {
                out[o + 192 + static_cast<std::size_t>(i)] =
                    static_cast<std::uint8_t>(kScaleBase + i);
            }
            store_f16(out, o + 208, d);
            o += 210;
        }
    }
    return out;
}

inline std::vector<std::uint8_t> pack_rows(udf::core::GgmlType type,
                                           const std::vector<float>& m,
                                           std::size_t rows, std::size_t cols) {
    switch (type) {
        case udf::core::GgmlType::Q4_0: return pack_q4_0(m, rows, cols);
        case udf::core::GgmlType::Q5_0: return pack_q5_0(m, rows, cols);
        case udf::core::GgmlType::Q8_0: return pack_q8_0(m, rows, cols);
        case udf::core::GgmlType::Q4_K: return pack_q4_k(m, rows, cols);
        case udf::core::GgmlType::Q5_K: return pack_q5_k(m, rows, cols);
        case udf::core::GgmlType::Q6_K: return pack_q6_k(m, rows, cols);
        case udf::core::GgmlType::F16: return f16_bytes(m);
        default: return {};
    }
}

struct SfEntry {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> bytes;
};

inline bool write_safetensors(const std::string& path, const std::vector<SfEntry>& entries) {
    std::string hdr = "{";
    std::uint64_t off = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) hdr += ",";
        hdr += "\"" + entries[i].name + "\":{\"dtype\":\"" + entries[i].dtype + "\",\"shape\":[";
        for (std::size_t d = 0; d < entries[i].shape.size(); ++d) {
            if (d > 0) hdr += ",";
            hdr += std::to_string(entries[i].shape[d]);
        }
        const std::uint64_t end = off + entries[i].bytes.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    const std::uint64_t hlen = hdr.size();
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        ofs.write(reinterpret_cast<const char*>(e.bytes.data()),
                  static_cast<std::streamsize>(e.bytes.size()));
    }
    return static_cast<bool>(ofs);
}

inline bool write_text(const std::string& path, const std::string& text) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(ofs);
}

} // namespace gguf_test
