#include "udf/core/gguf.hpp"

#include <cstring>
#include <limits>
#include <unordered_set>

namespace udf::core {

namespace {

constexpr std::uint32_t kGgufMagic = 0x46554747U; // "GGUF" little-endian
constexpr std::uint64_t kDefaultAlignment = 32;

bool is_power_of_two(std::uint64_t v) noexcept {
    return v != 0 && (v & (v - 1)) == 0;
}

bool checked_add(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a > std::numeric_limits<std::uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool checked_mul(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) noexcept {
    const std::uint64_t rem = v % a;
    return rem == 0 ? v : v + (a - rem);
}

class Cursor {
public:
    Cursor(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {}

    [[nodiscard]] std::size_t pos() const noexcept { return pos_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return size_ - pos_; }
    [[nodiscard]] bool ok() const noexcept { return ok_; }
    [[nodiscard]] const Status& status() const noexcept { return status_; }

    void fail(Status status) noexcept {
        if (ok_) {
            ok_ = false;
            status_ = std::move(status);
        }
    }

    bool need(std::size_t bytes) noexcept {
        if (!ok_) {
            return false;
        }
        if (bytes > remaining()) {
            fail(Status::InvalidArgument("GGUF truncated at byte " + std::to_string(pos_) +
                                         ": need " + std::to_string(bytes) + " more bytes"));
            return false;
        }
        return true;
    }

    bool u8(std::uint8_t& out) noexcept {
        if (!need(1)) return false;
        out = data_[pos_++];
        return true;
    }
    bool u16(std::uint16_t& out) noexcept {
        if (!need(2)) return false;
        out = static_cast<std::uint16_t>(data_[pos_]) |
              static_cast<std::uint16_t>(static_cast<std::uint16_t>(data_[pos_ + 1]) << 8);
        pos_ += 2;
        return true;
    }
    bool u32(std::uint32_t& out) noexcept {
        if (!need(4)) return false;
        out = static_cast<std::uint32_t>(data_[pos_]) |
              (static_cast<std::uint32_t>(data_[pos_ + 1]) << 8) |
              (static_cast<std::uint32_t>(data_[pos_ + 2]) << 16) |
              (static_cast<std::uint32_t>(data_[pos_ + 3]) << 24);
        pos_ += 4;
        return true;
    }
    bool u64(std::uint64_t& out) noexcept {
        if (!need(8)) return false;
        out = 0;
        for (int i = 7; i >= 0; --i) {
            out = (out << 8) | static_cast<std::uint64_t>(data_[pos_ + static_cast<std::size_t>(i)]);
        }
        pos_ += 8;
        return true;
    }
    bool f32(float& out) noexcept {
        std::uint32_t bits = 0;
        if (!u32(bits)) return false;
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }
    bool f64(double& out) noexcept {
        std::uint64_t bits = 0;
        if (!u64(bits)) return false;
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }
    bool string(std::string& out) {
        std::uint64_t len = 0;
        if (!u64(len)) return false;
        if (len > remaining()) {
            fail(Status::InvalidArgument("GGUF string length " + std::to_string(len) +
                                         " exceeds remaining bytes " +
                                         std::to_string(remaining())));
            return false;
        }
        out.assign(reinterpret_cast<const char*>(data_ + pos_), static_cast<std::size_t>(len));
        pos_ += static_cast<std::size_t>(len);
        return true;
    }

private:
    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t pos_ = 0;
    bool ok_ = true;
    Status status_;
};

bool fixed_scalar_size(GgufValueType type, std::uint64_t& out) noexcept {
    switch (type) {
        case GgufValueType::U8:
        case GgufValueType::I8:
        case GgufValueType::Bool: out = 1; return true;
        case GgufValueType::U16:
        case GgufValueType::I16: out = 2; return true;
        case GgufValueType::U32:
        case GgufValueType::I32:
        case GgufValueType::F32: out = 4; return true;
        case GgufValueType::U64:
        case GgufValueType::I64:
        case GgufValueType::F64: out = 8; return true;
        case GgufValueType::String: out = 8; return true; // length prefix minimum
        case GgufValueType::Array: out = 0; return false; // nested arrays rejected
    }
    return false;
}

Status parse_value(Cursor& cur, GgufValueType type, GgufValue& out, int depth) {
    if (depth > 1) {
        return Status::NotSupported("Nested GGUF metadata arrays are not supported");
    }
    out = GgufValue{};
    out.type = type;
    switch (type) {
        case GgufValueType::U8: {
            std::uint8_t v = 0;
            if (!cur.u8(v)) return cur.status();
            out.u = v;
            out.i = v;
            return Status::Ok();
        }
        case GgufValueType::I8: {
            std::uint8_t raw = 0;
            if (!cur.u8(raw)) return cur.status();
            const auto v = static_cast<std::int8_t>(raw);
            out.i = v;
            out.u = static_cast<std::uint64_t>(out.i);
            return Status::Ok();
        }
        case GgufValueType::U16: {
            std::uint16_t v = 0;
            if (!cur.u16(v)) return cur.status();
            out.u = v;
            out.i = v;
            return Status::Ok();
        }
        case GgufValueType::I16: {
            std::uint16_t raw = 0;
            if (!cur.u16(raw)) return cur.status();
            const auto v = static_cast<std::int16_t>(raw);
            out.i = v;
            out.u = static_cast<std::uint64_t>(out.i);
            return Status::Ok();
        }
        case GgufValueType::U32: {
            std::uint32_t v = 0;
            if (!cur.u32(v)) return cur.status();
            out.u = v;
            out.i = v;
            return Status::Ok();
        }
        case GgufValueType::I32: {
            std::uint32_t raw = 0;
            if (!cur.u32(raw)) return cur.status();
            const auto v = static_cast<std::int32_t>(raw);
            out.i = v;
            out.u = static_cast<std::uint64_t>(out.i);
            return Status::Ok();
        }
        case GgufValueType::F32: {
            float v = 0.0f;
            if (!cur.f32(v)) return cur.status();
            out.f = v;
            return Status::Ok();
        }
        case GgufValueType::Bool: {
            std::uint8_t v = 0;
            if (!cur.u8(v)) return cur.status();
            if (v > 1) {
                return Status::InvalidArgument("GGUF boolean is neither 0 nor 1");
            }
            out.b = v != 0;
            return Status::Ok();
        }
        case GgufValueType::String:
            if (!cur.string(out.str)) return cur.status();
            return Status::Ok();
        case GgufValueType::Array: {
            std::uint32_t elem_type_raw = 0;
            std::uint64_t count = 0;
            if (!cur.u32(elem_type_raw) || !cur.u64(count)) return cur.status();
            if (elem_type_raw > static_cast<std::uint32_t>(GgufValueType::F64)) {
                return Status::InvalidArgument("GGUF array has an illegal element type " +
                                               std::to_string(elem_type_raw));
            }
            const auto elem_type = static_cast<GgufValueType>(elem_type_raw);
            std::uint64_t elem_min = 0;
            if (!fixed_scalar_size(elem_type, elem_min)) {
                return Status::NotSupported("Nested GGUF metadata arrays are not supported");
            }
            if (count > cur.remaining() / (elem_min == 0 ? 1 : elem_min)) {
                return Status::InvalidArgument("GGUF array count " + std::to_string(count) +
                                               " exceeds the remaining metadata bytes");
            }
            out.array_type = elem_type;
            out.array.clear();
            out.array.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t k = 0; k < count; ++k) {
                GgufValue elem;
                if (auto st = parse_value(cur, elem_type, elem, depth + 1); !st.ok()) {
                    return st;
                }
                out.array.push_back(std::move(elem));
            }
            return Status::Ok();
        }
        case GgufValueType::U64: {
            if (!cur.u64(out.u)) return cur.status();
            out.i = static_cast<std::int64_t>(out.u);
            return Status::Ok();
        }
        case GgufValueType::I64: {
            std::uint64_t raw = 0;
            if (!cur.u64(raw)) return cur.status();
            out.i = static_cast<std::int64_t>(raw);
            out.u = raw;
            return Status::Ok();
        }
        case GgufValueType::F64:
            if (!cur.f64(out.f)) return cur.status();
            return Status::Ok();
    }
    return Status::InvalidArgument("Unknown GGUF metadata type " +
                                   std::to_string(static_cast<std::uint32_t>(type)));
}

Status prefix_status(const std::string& prefix, const Status& status) {
    return Status(status.code(), prefix + status.message());
}

bool meta_alignment(const std::vector<GgufKv>& metadata, std::uint64_t& out, Status& err) {
    for (const auto& kv : metadata) {
        if (kv.key != "general.alignment") {
            continue;
        }
        if (!kv.value.is_numeric()) {
            err = Status::InvalidArgument("general.alignment must be numeric");
            return false;
        }
        out = kv.value.as_u64();
        if (!is_power_of_two(out) || out < 8 || out > (1ULL << 20)) {
            err = Status::InvalidArgument("general.alignment must be a power of two in [8, 1 MiB]");
            return false;
        }
        return true;
    }
    return false; // absent: caller keeps the 32-byte default
}

const GgufValue* find_kv_in(const std::vector<GgufKv>& metadata, std::string_view key) noexcept {
    for (const auto& kv : metadata) {
        if (kv.key == key) {
            return &kv.value;
        }
    }
    return nullptr;
}

bool meta_u64_in(const std::vector<GgufKv>& metadata, std::string_view key, std::uint64_t& out) {
    const auto* v = find_kv_in(metadata, key);
    if (!v || !v->is_numeric()) {
        return false;
    }
    out = v->as_u64();
    return true;
}

Status parse_single_shard(const std::uint8_t* data,
                          std::size_t size,
                          std::uint32_t shard_index,
                          GgufMappedShard& out_shard,
                          std::vector<GgufKv>& out_metadata,
                          std::vector<GgufTensorInfo>& out_tensors) {
    if (!data || size == 0) {
        return Status::InvalidArgument("GGUF region is empty");
    }
    Cursor cur(data, size);
    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    std::uint64_t tensor_count = 0;
    std::uint64_t kv_count = 0;
    if (!cur.u32(magic) || !cur.u32(version) || !cur.u64(tensor_count) || !cur.u64(kv_count)) {
        return cur.status();
    }
    if (magic != kGgufMagic) {
        return Status::InvalidArgument("Bad GGUF magic; expected \"GGUF\"");
    }
    if (version != 2 && version != 3) {
        return Status::NotSupported("Unsupported GGUF version " + std::to_string(version) +
                                    " (expected 2 or 3)");
    }
    if (tensor_count > size || kv_count > size) {
        return Status::InvalidArgument("GGUF header counts exceed the file size");
    }

    out_metadata.clear();
    out_metadata.reserve(static_cast<std::size_t>(kv_count));
    std::unordered_set<std::string> kv_keys;
    for (std::uint64_t k = 0; k < kv_count; ++k) {
        GgufKv kv;
        std::uint32_t type_raw = 0;
        if (!cur.string(kv.key) || !cur.u32(type_raw)) {
            return cur.status();
        }
        if (type_raw > static_cast<std::uint32_t>(GgufValueType::F64)) {
            return Status::InvalidArgument("GGUF metadata value has an illegal type " +
                                           std::to_string(type_raw));
        }
        if (auto st = parse_value(cur, static_cast<GgufValueType>(type_raw), kv.value, 0);
            !st.ok()) {
            return prefix_status("metadata key '" + kv.key + "': ", st);
        }
        if (!kv_keys.insert(kv.key).second) {
            return Status::InvalidArgument("Duplicate GGUF metadata key '" + kv.key + "'");
        }
        out_metadata.push_back(std::move(kv));
    }

    std::uint64_t alignment = kDefaultAlignment;
    std::uint64_t configured_alignment = 0;
    Status align_err;
    if (meta_alignment(out_metadata, configured_alignment, align_err)) {
        alignment = configured_alignment;
    } else if (!align_err.ok()) {
        return align_err;
    }

    out_tensors.clear();
    out_tensors.reserve(static_cast<std::size_t>(tensor_count));
    std::unordered_set<std::string> tensor_names;
    for (std::uint64_t t = 0; t < tensor_count; ++t) {
        GgufTensorInfo info;
        std::uint32_t n_dims = 0;
        std::uint32_t type_raw = 0;
        if (!cur.string(info.name) || !cur.u32(n_dims)) {
            return cur.status();
        }
        if (n_dims == 0 || n_dims > 4) {
            return Status::InvalidArgument("GGUF tensor '" + info.name +
                                           "' has an invalid rank " + std::to_string(n_dims));
        }
        info.n_dims = n_dims;
        info.shard_index = shard_index;
        std::uint64_t elements = 1;
        for (std::uint32_t d = 0; d < n_dims; ++d) {
            std::uint64_t dim = 0;
            if (!cur.u64(dim)) {
                return cur.status();
            }
            if (dim == 0) {
                return Status::InvalidArgument("GGUF tensor '" + info.name +
                                               "' has a zero dimension");
            }
            info.dims[d] = dim;
            if (!checked_mul(elements, dim, elements)) {
                return Status::InvalidArgument("GGUF tensor '" + info.name +
                                               "' element count overflows");
            }
        }
        if (!cur.u32(type_raw) || !cur.u64(info.data_offset)) {
            return cur.status();
        }
        if (type_raw > static_cast<std::uint32_t>(GgmlType::BF16)) {
            return Status::NotSupported("GGUF tensor '" + info.name +
                                        "' has unknown type id " + std::to_string(type_raw));
        }
        info.type = static_cast<GgmlType>(type_raw);
        if (!ggml_type_supported(info.type)) {
            return Status::NotSupported(
                "GGUF tensor '" + info.name + "' uses " + ggml_type_name(info.type) +
                " (ggml type " + std::to_string(type_raw) + "), which this build does not " +
                "support; supported types are F32/F16/BF16/Q4_0/Q5_0/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS");
        }
        const std::uint64_t block_elems = ggml_type_block_elems(info.type);
        const std::uint64_t block_bytes = ggml_type_block_bytes(info.type);
        if (block_elems == 0 || block_bytes == 0) {
            return Status::NotSupported(std::string("GGUF tensor '") + info.name +
                                        "' has an unsupported block layout");
        }
        if (info.quantized()) {
            if (info.dims[0] % block_elems != 0) {
                return Status::InvalidArgument(
                    std::string("GGUF tensor '") + info.name + "' inner dimension " +
                    std::to_string(info.dims[0]) + " is not a multiple of " +
                    ggml_type_name(info.type) + "'s " + std::to_string(block_elems) +
                    "-element block");
            }
            if (!checked_mul(elements / block_elems, block_bytes, info.byte_size)) {
                return Status::InvalidArgument("GGUF tensor '" + info.name +
                                               "' byte size overflows");
            }
        } else if (!checked_mul(elements, block_bytes, info.byte_size)) {
            return Status::InvalidArgument("GGUF tensor '" + info.name +
                                           "' byte size overflows");
        }
        info.element_count = elements;
        if (!tensor_names.insert(info.name).second) {
            return Status::InvalidArgument("Duplicate GGUF tensor name '" + info.name + "'");
        }
        out_tensors.push_back(std::move(info));
    }

    if (!cur.ok()) {
        return cur.status();
    }
    const std::uint64_t data_start = align_up(cur.pos(), alignment);
    if (data_start > size) {
        return Status::InvalidArgument("GGUF tensor-data offset " + std::to_string(data_start) +
                                       " exceeds the file size " + std::to_string(size));
    }
    for (const auto& info : out_tensors) {
        if (info.data_offset % alignment != 0) {
            return Status::InvalidArgument("GGUF tensor '" + info.name + "' offset " +
                                           std::to_string(info.data_offset) +
                                           " is not aligned to " + std::to_string(alignment));
        }
        std::uint64_t end = 0;
        if (!checked_add(info.data_offset, info.byte_size, end) ||
            end > size - data_start) {
            return Status::InvalidArgument("GGUF tensor '" + info.name +
                                           "' byte range exceeds the mapped file");
        }
    }

    out_shard.data = data;
    out_shard.size = size;
    out_shard.version = version;
    out_shard.alignment = alignment;
    out_shard.data_start = data_start;
    return Status::Ok();
}

} // namespace

void GgufReader::clear() noexcept {
    data_ = nullptr;
    size_ = 0;
    version_ = 0;
    alignment_ = kDefaultAlignment;
    data_start_ = 0;
    shards_.clear();
    metadata_.clear();
    tensors_.clear();
}

Status GgufReader::open(const std::uint8_t* data, std::size_t size) {
    clear();
    GgufMappedShard shard;
    std::vector<GgufKv> metadata;
    std::vector<GgufTensorInfo> tensors;
    if (auto st = parse_single_shard(data, size, 0, shard, metadata, tensors); !st.ok()) {
        return st;
    }
    data_ = shard.data;
    size_ = shard.size;
    version_ = shard.version;
    alignment_ = shard.alignment;
    data_start_ = shard.data_start;
    shards_.push_back(shard);
    metadata_ = std::move(metadata);
    tensors_ = std::move(tensors);
    return Status::Ok();
}

Status GgufReader::open_sharded(const std::vector<GgufShardView>& shards,
                                const std::vector<std::string>& shard_labels) {
    clear();
    if (shards.empty()) {
        return Status::InvalidArgument("GGUF shard list is empty");
    }
    if (shards.size() == 1) {
        return open(shards[0].data, shards[0].size);
    }

    auto label_for = [&](std::size_t i) -> std::string {
        if (i < shard_labels.size() && !shard_labels[i].empty()) {
            return shard_labels[i];
        }
        return "shard #" + std::to_string(i + 1);
    };

    const std::uint64_t expected_count = static_cast<std::uint64_t>(shards.size());
    std::uint64_t expected_total_tensors = 0;
    bool has_expected_total_tensors = false;

    std::vector<GgufMappedShard> parsed_shards;
    parsed_shards.reserve(shards.size());
    std::vector<GgufKv> primary_metadata;
    std::vector<GgufTensorInfo> all_tensors;
    std::unordered_set<std::string> seen_names;

    for (std::size_t i = 0; i < shards.size(); ++i) {
        GgufMappedShard sh;
        std::vector<GgufKv> meta;
        std::vector<GgufTensorInfo> tensors;
        if (auto st = parse_single_shard(shards[i].data, shards[i].size,
                                         static_cast<std::uint32_t>(i), sh, meta, tensors);
            !st.ok()) {
            return prefix_status("GGUF shard " + label_for(i) + ": ", st);
        }

        std::uint64_t split_no = 0;
        std::uint64_t split_count = 0;
        const bool has_split_no = meta_u64_in(meta, "split.no", split_no);
        const bool has_split_count = meta_u64_in(meta, "split.count", split_count);
        if (!has_split_count) {
            return Status::InvalidArgument("GGUF shard " + label_for(i) +
                                           " is missing split.count metadata");
        }
        if (split_count != expected_count) {
            return Status::InvalidArgument(
                "GGUF shard " + label_for(i) + " reports split.count=" +
                std::to_string(split_count) + " but " + std::to_string(expected_count) +
                " shard(s) were provided");
        }
        if (!has_split_no) {
            return Status::InvalidArgument("GGUF shard " + label_for(i) +
                                           " is missing split.no metadata");
        }
        if (split_no != static_cast<std::uint64_t>(i)) {
            return Status::InvalidArgument(
                "GGUF shard " + label_for(i) + " reports split.no=" +
                std::to_string(split_no) + " (expected " + std::to_string(i) + ")");
        }

        if (i == 0) {
            has_expected_total_tensors =
                meta_u64_in(meta, "split.tensors.count", expected_total_tensors);
            primary_metadata = std::move(meta);
        }

        for (auto& info : tensors) {
            if (!seen_names.insert(info.name).second) {
                return Status::InvalidArgument("Duplicate GGUF tensor name '" + info.name +
                                               "' across shards (conflict in " + label_for(i) +
                                               ")");
            }
            all_tensors.push_back(std::move(info));
        }
        parsed_shards.push_back(sh);
    }

    if (has_expected_total_tensors &&
        static_cast<std::uint64_t>(all_tensors.size()) != expected_total_tensors) {
        return Status::InvalidArgument(
            "GGUF split tensor count mismatch: loaded " +
            std::to_string(all_tensors.size()) + " tensors across " +
            std::to_string(shards.size()) + " shards, expected split.tensors.count=" +
            std::to_string(expected_total_tensors));
    }

    data_ = parsed_shards[0].data;
    size_ = parsed_shards[0].size;
    version_ = parsed_shards[0].version;
    alignment_ = parsed_shards[0].alignment;
    data_start_ = parsed_shards[0].data_start;
    shards_ = std::move(parsed_shards);
    metadata_ = std::move(primary_metadata);
    tensors_ = std::move(all_tensors);
    return Status::Ok();
}

} // namespace udf::core
