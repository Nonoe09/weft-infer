#include "udf/core/safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <memory>
#include <set>
#include <unordered_map>

namespace udf::core {

namespace {

struct JsonVal {
    enum class Kind { Null, Bool, Int, String, Array, Object };
    Kind kind = Kind::Null;
    std::int64_t int_val = 0;
    std::string str_val;
    std::vector<JsonVal> arr_val;
    std::unordered_map<std::string, std::unique_ptr<JsonVal>> obj_val;
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string_view src) : s_(src) {}

    bool parse(JsonVal& out) {
        skip_ws();
        if (!parse_value(out)) {
            return false;
        }
        skip_ws();
        return pos_ == s_.size();
    }

private:
    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool parse_value(JsonVal& out) {
        skip_ws();
        if (pos_ >= s_.size()) {
            return false;
        }
        const char ch = s_[pos_];
        if (ch == '{') {
            return parse_object(out);
        }
        if (ch == '[') {
            return parse_array(out);
        }
        if (ch == '"') {
            out.kind = JsonVal::Kind::String;
            return parse_string(out.str_val);
        }
        if (ch == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out.kind = JsonVal::Kind::Bool;
            out.int_val = 1;
            return true;
        }
        if (ch == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out.kind = JsonVal::Kind::Bool;
            out.int_val = 0;
            return true;
        }
        if (ch == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out.kind = JsonVal::Kind::Null;
            return true;
        }
        if (ch == '-' || std::isdigit(static_cast<unsigned char>(ch))) {
            return parse_int(out);
        }
        return false;
    }

    bool parse_object(JsonVal& out) {
        out.kind = JsonVal::Kind::Object;
        ++pos_; // '{'
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_ws();
            std::string k;
            if (pos_ >= s_.size() || s_[pos_] != '"' || !parse_string(k)) {
                return false;
            }
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                return false;
            }
            ++pos_;
            auto val = std::make_unique<JsonVal>();
            if (!parse_value(*val)) {
                return false;
            }
            out.obj_val.emplace(std::move(k), std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) {
                return false;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') {
                return false;
            }
            ++pos_;
        }
    }

    bool parse_array(JsonVal& out) {
        out.kind = JsonVal::Kind::Array;
        ++pos_; // '['
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            JsonVal elem;
            if (!parse_value(elem)) {
                return false;
            }
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) {
                return false;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') {
                return false;
            }
            ++pos_;
        }
    }

    bool parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    return false;
                }
                const char esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) {
                            return false;
                        }
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_int(JsonVal& out) {
        const std::size_t start = pos_;
        if (s_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            return false;
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
        // Consume optional fraction/exponent inside metadata numbers cleanly.
        if (pos_ < s_.size() && (s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
            while (pos_ < s_.size() &&
                   (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '.' ||
                    s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) {
                ++pos_;
            }
            out.kind = JsonVal::Kind::Int;
            out.int_val = 0;
            return true;
        }
        out.kind = JsonVal::Kind::Int;
        out.int_val = std::stoll(std::string(s_.substr(start, pos_ - start)));
        return true;
    }

    std::string_view s_;
    std::size_t pos_ = 0;
};

SourceQuantFormat dtype_to_source_format(const std::string& dtype) {
    if (dtype == "F16") return SourceQuantFormat::SafetensorsFp16;
    if (dtype == "BF16") return SourceQuantFormat::SafetensorsBf16;
    if (dtype == "F32") return SourceQuantFormat::SafetensorsFp32;
    if (dtype == "I32") return SourceQuantFormat::SafetensorsInt32;
    return SourceQuantFormat::Unknown;
}

std::string dirname_of(const std::string& path) {
    const auto slash = path.find_last_of("/\\");
    if (slash == std::string::npos) {
        return {};
    }
    return path.substr(0, slash + 1);
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() &&
           s.substr(s.size() - suffix.size()) == suffix;
}

constexpr std::uint32_t kAwqReverseOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};

inline void write_int4_nibble(std::uint8_t* row_ptr, std::uint32_t k, std::uint8_t nibble) noexcept {
    const std::size_t byte_idx = k / 2;
    if ((k & 1U) == 0U) {
        row_ptr[byte_idx] = static_cast<std::uint8_t>((row_ptr[byte_idx] & 0xF0U) | (nibble & 0x0FU));
    } else {
        row_ptr[byte_idx] =
            static_cast<std::uint8_t>((row_ptr[byte_idx] & 0x0FU) | ((nibble & 0x0FU) << 4));
    }
}

} // namespace

Status parse_safetensors_header(const IByteRegion& region,
                                std::uint64_t shard_index,
                                std::vector<LogicalTensorDescriptor>& out_tensors,
                                std::uint64_t& out_payload_offset) {
    if (!region.data() || region.size() < 8) {
        return Status::InvalidArgument("Safetensors region smaller than 8-byte header length");
    }

    std::uint64_t header_len = 0;
    std::memcpy(&header_len, region.data(), sizeof(header_len));
    constexpr std::uint64_t kMaxHeaderBytes = 64ULL * 1024ULL * 1024ULL;
    if (header_len == 0 || header_len > kMaxHeaderBytes || (8ULL + header_len) > region.size()) {
        return Status::InvalidArgument("Invalid Safetensors header length");
    }

    out_payload_offset = 8ULL + header_len;
    const std::string_view json_view(
        reinterpret_cast<const char*>(region.data() + 8), static_cast<std::size_t>(header_len));
    JsonVal root;
    MiniJsonParser parser(json_view);
    if (!parser.parse(root) || root.kind != JsonVal::Kind::Object) {
        return Status::InvalidArgument("Malformed Safetensors JSON header");
    }

    for (const auto& [name, entry] : root.obj_val) {
        if (name == "__metadata__") {
            continue;
        }
        if (!entry || entry->kind != JsonVal::Kind::Object) {
            return Status::InvalidArgument("Safetensors tensor entry must be an object");
        }
        const auto dtype_it = entry->obj_val.find("dtype");
        const auto shape_it = entry->obj_val.find("shape");
        const auto offsets_it = entry->obj_val.find("data_offsets");
        if (dtype_it == entry->obj_val.end() || shape_it == entry->obj_val.end() ||
            offsets_it == entry->obj_val.end()) {
            return Status::InvalidArgument("Safetensors tensor entry missing required fields");
        }
        if (dtype_it->second->kind != JsonVal::Kind::String ||
            shape_it->second->kind != JsonVal::Kind::Array ||
            offsets_it->second->kind != JsonVal::Kind::Array ||
            offsets_it->second->arr_val.size() != 2) {
            return Status::InvalidArgument("Invalid Safetensors tensor metadata types");
        }

        const std::uint64_t rel_begin =
            static_cast<std::uint64_t>(offsets_it->second->arr_val[0].int_val);
        const std::uint64_t rel_end =
            static_cast<std::uint64_t>(offsets_it->second->arr_val[1].int_val);
        if (rel_end < rel_begin || (out_payload_offset + rel_end) > region.size()) {
            return Status::InvalidArgument("Safetensors tensor data_offsets out of file bounds");
        }

        LogicalTensorDescriptor desc;
        desc.name = name;
        desc.dtype_name = dtype_it->second->str_val;
        desc.source_format = dtype_to_source_format(desc.dtype_name);
        desc.shard_index = shard_index;
        desc.byte_offset = out_payload_offset + rel_begin;
        desc.byte_size = rel_end - rel_begin;
        desc.shape.reserve(shape_it->second->arr_val.size());
        for (const auto& dim : shape_it->second->arr_val) {
            desc.shape.push_back(static_cast<std::uint64_t>(dim.int_val));
        }
        out_tensors.push_back(std::move(desc));
    }

    return Status::Ok();
}

Status parse_safetensors_index_json(std::string_view json_text,
                                    std::vector<std::string>& out_shard_files) {
    out_shard_files.clear();
    JsonVal root;
    MiniJsonParser parser(json_text);
    if (!parser.parse(root) || root.kind != JsonVal::Kind::Object) {
        return Status::InvalidArgument("Invalid safetensors index JSON");
    }
    const auto wm_it = root.obj_val.find("weight_map");
    if (wm_it == root.obj_val.end() || !wm_it->second ||
        wm_it->second->kind != JsonVal::Kind::Object) {
        return Status::InvalidArgument("Missing weight_map in safetensors index JSON");
    }
    std::set<std::string> seen;
    for (const auto& [tensor_name, shard_val] : wm_it->second->obj_val) {
        (void)tensor_name;
        if (shard_val && shard_val->kind == JsonVal::Kind::String &&
            seen.insert(shard_val->str_val).second) {
            out_shard_files.push_back(shard_val->str_val);
        }
    }
    if (out_shard_files.empty()) {
        return Status::NotFound("weight_map contained no shard entries");
    }
    return Status::Ok();
}

SafetensorsWeightLoader::SafetensorsWeightLoader(ByteRegionOpener opener)
    : opener_(std::move(opener)) {}

namespace {

// Mixtral spells the MoE block differently from Qwen-MoE. Canonicalising at index
// time keeps every backend (and the model digest) on one vocabulary.
std::string canonical_tensor_name(const std::string& name) {
    const std::string bsm = ".block_sparse_moe.";
    std::string out = name;
    const std::size_t pos = out.find(bsm);
    if (pos == std::string::npos) return out;
    out.replace(pos, bsm.size(), ".mlp.");

    const std::string experts = ".experts.";
    const std::size_t ep = out.find(experts);
    if (ep == std::string::npos) return out;
    const std::size_t dot = out.find('.', ep + experts.size());
    if (dot == std::string::npos) return out;
    const std::string rest = out.substr(dot + 1);
    const char* mapped = nullptr;
    if (rest.rfind("w1.", 0) == 0) mapped = "gate_proj.";
    else if (rest.rfind("w3.", 0) == 0) mapped = "up_proj.";
    else if (rest.rfind("w2.", 0) == 0) mapped = "down_proj.";
    if (!mapped) return out;
    out = out.substr(0, dot + 1) + mapped + rest.substr(3);
    return out;
}

}  // namespace

Status SafetensorsWeightLoader::load_single_shard(const std::string& file_path,
                                                  std::uint64_t shard_index) {
    auto reg_res = opener_(file_path);
    if (!reg_res.ok()) {
        return reg_res.status();
    }
    auto region = std::move(reg_res.value());
    region->advise_sequential(0, region->size());

    std::uint64_t payload_offset = 0;
    const std::size_t before = tensors_.size();
    if (auto st = parse_safetensors_header(*region, shard_index, tensors_, payload_offset);
        !st.ok()) {
        return st;
    }
    for (std::size_t i = before; i < tensors_.size(); ++i) {
        tensors_[i].name = canonical_tensor_name(tensors_[i].name);
        name_to_idx_[tensors_[i].name] = i;
    }
    shards_.push_back(std::move(region));
    shard_payload_offsets_.push_back(payload_offset);
    return Status::Ok();
}

Status SafetensorsWeightLoader::open(const std::string& model_path) {
    if (!opener_) {
        return Status::InvalidArgument("ByteRegionOpener callback must not be null");
    }
    shards_.clear();
    shard_payload_offsets_.clear();
    tensors_.clear();
    name_to_idx_.clear();

    if (ends_with(model_path, ".index.json")) {
        auto idx_res = opener_(model_path);
        if (!idx_res.ok()) {
            return idx_res.status();
        }
        const auto& idx_reg = idx_res.value();
        std::vector<std::string> shard_names;
        const std::string_view idx_view(
            reinterpret_cast<const char*>(idx_reg->data()), idx_reg->size());
        if (auto st = parse_safetensors_index_json(idx_view, shard_names); !st.ok()) {
            return st;
        }
        const std::string base_dir = dirname_of(model_path);
        for (std::size_t s = 0; s < shard_names.size(); ++s) {
            if (auto st = load_single_shard(base_dir + shard_names[s], s); !st.ok()) {
                return st;
            }
        }
    } else if (ends_with(model_path, ".safetensors")) {
        if (auto st = load_single_shard(model_path, 0); !st.ok()) {
            return st;
        }
    } else {
        const std::string sep =
            (!model_path.empty() && (model_path.back() == '/' || model_path.back() == '\\'))
                ? ""
                : "/";
        const std::string idx_path = model_path + sep + "model.safetensors.index.json";
        if (auto idx_res = opener_(idx_path); idx_res.ok()) {
            std::vector<std::string> shard_names;
            const std::string_view idx_view(
                reinterpret_cast<const char*>(idx_res.value()->data()), idx_res.value()->size());
            if (auto st = parse_safetensors_index_json(idx_view, shard_names); !st.ok()) {
                return st;
            }
            for (std::size_t s = 0; s < shard_names.size(); ++s) {
                if (auto st = load_single_shard(model_path + sep + shard_names[s], s); !st.ok()) {
                    return st;
                }
            }
        } else {
            if (auto st = load_single_shard(model_path + sep + "model.safetensors", 0); !st.ok()) {
                return st;
            }
        }
    }

    // Disambiguate AWQ vs GPTQ `.qweight` descriptors using matching `.scales` / `.qzeros`.
    for (auto& desc : tensors_) {
        if (!ends_with(desc.name, ".qweight") || desc.shape.size() != 2) {
            continue;
        }
        const std::string prefix = desc.name.substr(0, desc.name.size() - 8);
        const auto* scales = find_tensor(prefix + ".scales");
        const auto* qzeros = find_tensor(prefix + ".qzeros");
        if (scales && scales->shape.size() == 2 && scales->shape[0] > 0) {
            const std::uint64_t out_n = scales->shape[1];
            const std::uint64_t num_groups = scales->shape[0];
            if (desc.shape[1] * 8ULL == out_n) {
                desc.source_format = SourceQuantFormat::SafetensorsAwqInt4G128;
                desc.zero_mode = QuantZeroMode::AsymmetricPerGroup;
                desc.group_size = static_cast<std::uint32_t>(desc.shape[0] / num_groups);
            } else if (desc.shape[1] == out_n) {
                desc.source_format = SourceQuantFormat::SafetensorsGptqInt4G128;
                desc.zero_mode =
                    qzeros ? QuantZeroMode::AsymmetricPerGroup : QuantZeroMode::Symmetric8;
                desc.group_size = static_cast<std::uint32_t>((desc.shape[0] * 8ULL) / num_groups);
            }
        }
    }

    return Status::Ok();
}

std::vector<LogicalTensorDescriptor> SafetensorsWeightLoader::list_tensors() const {
    return tensors_;
}

Status SafetensorsWeightLoader::read_raw_tensor(const LogicalTensorDescriptor& desc,
                                                void* dst_host_buffer,
                                                std::size_t dst_bytes) {
    if (!dst_host_buffer || dst_bytes < desc.byte_size) {
        return Status::InvalidArgument("Destination buffer too small for raw tensor");
    }
    if (desc.shard_index >= shards_.size()) {
        return Status::NotFound("Invalid shard index");
    }
    const auto& region = *shards_[desc.shard_index];
    if ((desc.byte_offset + desc.byte_size) > region.size()) {
        return Status::IoError("Tensor byte range exceeds mapped shard size");
    }
    std::memcpy(dst_host_buffer, region.data() + desc.byte_offset, desc.byte_size);
    return Status::Ok();
}


namespace {
// Rewrites `model.layers.<i>...` to the global layer index of the active slice.
// Only tensor lookups go through here (load time), never a per-step hot path.
std::string remap_layer_name(const std::string& name, std::uint32_t begin,
                             std::uint32_t count) {
    static constexpr char kPrefix[] = "model.layers.";
    constexpr std::size_t kPrefixLen = sizeof(kPrefix) - 1;
    if (count == 0U || name.size() <= kPrefixLen ||
        name.compare(0, kPrefixLen, kPrefix) != 0) {
        return name;
    }
    std::size_t pos = kPrefixLen;
    std::uint64_t local = 0;
    bool digits = false;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        local = local * 10U + static_cast<std::uint64_t>(name[pos] - '0');
        ++pos;
        digits = true;
    }
    if (!digits || pos >= name.size() || name[pos] != '.' || local >= count) return name;
    return std::string(kPrefix) + std::to_string(begin + static_cast<std::uint32_t>(local)) +
           name.substr(pos);
}
}  // namespace

Result<const std::uint8_t*> SafetensorsWeightLoader::tensor_view(
    const std::string& name, LogicalTensorDescriptor* out_desc) const {
    const std::string resolved =
        remap_layer_name(name, layer_slice_begin_, layer_slice_count_);
    const auto it = name_to_idx_.find(resolved);
    if (it == name_to_idx_.end()) {
        return Status::NotFound("Tensor not found: " + resolved);
    }
    const auto& desc = tensors_[it->second];
    if (out_desc) {
        *out_desc = desc;
    }
    return shards_[desc.shard_index]->data() + desc.byte_offset;
}

const LogicalTensorDescriptor* SafetensorsWeightLoader::find_tensor(const std::string& name) const {
    const std::string resolved =
        remap_layer_name(name, layer_slice_begin_, layer_slice_count_);
    const auto it = name_to_idx_.find(resolved);
    if (it == name_to_idx_.end()) {
        return nullptr;
    }
    return &tensors_[it->second];
}

void SafetensorsWeightLoader::release_shard_pages(std::uint64_t shard_index,
                                                  std::size_t offset,
                                                  std::size_t len) const {
    if (shard_index < shards_.size()) {
        shards_[shard_index]->release_pages(offset, len);
    }
}

Status unpack_awq_int32_to_rowmajor_int4(const std::int32_t* qweight,
                                         std::uint32_t in_features,
                                         std::uint32_t out_features,
                                         std::uint8_t* dst_packed_int4,
                                         std::size_t dst_row_stride_bytes) {
    if (!qweight || !dst_packed_int4 || (in_features % 2) != 0 || (out_features % 8) != 0 ||
        dst_row_stride_bytes < (in_features / 2)) {
        return Status::InvalidArgument("Invalid AWQ qweight dimensions or stride");
    }
    const std::uint32_t n_packs = out_features / 8;
    for (std::uint32_t r = 0; r < out_features; ++r) {
        std::memset(dst_packed_int4 + static_cast<std::size_t>(r) * dst_row_stride_bytes, 0,
                    dst_row_stride_bytes);
    }
    for (std::uint32_t k = 0; k < in_features; ++k) {
        for (std::uint32_t nb = 0; nb < n_packs; ++nb) {
            const std::uint32_t word =
                static_cast<std::uint32_t>(qweight[static_cast<std::size_t>(k) * n_packs + nb]);
            for (std::uint32_t c = 0; c < 8; ++c) {
                const std::uint8_t nib =
                    static_cast<std::uint8_t>((word >> (kAwqReverseOrder[c] * 4U)) & 0x0FU);
                const std::uint32_t row = nb * 8 + c;
                write_int4_nibble(
                    dst_packed_int4 + static_cast<std::size_t>(row) * dst_row_stride_bytes, k, nib);
            }
        }
    }
    return Status::Ok();
}

Status unpack_awq_qzeros_to_rowmajor(const std::int32_t* qzeros,
                                     std::uint32_t num_groups,
                                     std::uint32_t out_features,
                                     std::uint8_t* dst_qzeros,
                                     std::size_t dst_row_stride_elems) {
    if (!qzeros || !dst_qzeros || (out_features % 8) != 0 ||
        dst_row_stride_elems < num_groups) {
        return Status::InvalidArgument("Invalid AWQ qzeros dimensions or stride");
    }
    const std::uint32_t n_packs = out_features / 8;
    for (std::uint32_t g = 0; g < num_groups; ++g) {
        for (std::uint32_t nb = 0; nb < n_packs; ++nb) {
            const std::uint32_t word =
                static_cast<std::uint32_t>(qzeros[static_cast<std::size_t>(g) * n_packs + nb]);
            for (std::uint32_t c = 0; c < 8; ++c) {
                const std::uint8_t zp =
                    static_cast<std::uint8_t>((word >> (kAwqReverseOrder[c] * 4U)) & 0x0FU);
                const std::uint32_t row = nb * 8 + c;
                dst_qzeros[static_cast<std::size_t>(row) * dst_row_stride_elems + g] = zp;
            }
        }
    }
    return Status::Ok();
}

Status unpack_gptq_int32_to_rowmajor_int4(const std::int32_t* qweight,
                                          std::uint32_t in_features,
                                          std::uint32_t out_features,
                                          std::uint8_t* dst_packed_int4,
                                          std::size_t dst_row_stride_bytes) {
    if (!qweight || !dst_packed_int4 || (in_features % 8) != 0 ||
        dst_row_stride_bytes < (in_features / 2)) {
        return Status::InvalidArgument("Invalid GPTQ qweight dimensions or stride");
    }
    const std::uint32_t k_packs = in_features / 8;
    for (std::uint32_t r = 0; r < out_features; ++r) {
        std::memset(dst_packed_int4 + static_cast<std::size_t>(r) * dst_row_stride_bytes, 0,
                    dst_row_stride_bytes);
    }
    for (std::uint32_t kb = 0; kb < k_packs; ++kb) {
        for (std::uint32_t n = 0; n < out_features; ++n) {
            const std::uint32_t word =
                static_cast<std::uint32_t>(qweight[static_cast<std::size_t>(kb) * out_features + n]);
            std::uint8_t* row_ptr =
                dst_packed_int4 + static_cast<std::size_t>(n) * dst_row_stride_bytes;
            for (std::uint32_t j = 0; j < 8; ++j) {
                const std::uint8_t nib = static_cast<std::uint8_t>((word >> (j * 4U)) & 0x0FU);
                write_int4_nibble(row_ptr, kb * 8 + j, nib);
            }
        }
    }
    return Status::Ok();
}

Status transpose_scales_f16_to_rowmajor(const std::uint16_t* src_scales,
                                        std::uint32_t num_groups,
                                        std::uint32_t out_features,
                                        std::uint16_t* dst_scales,
                                        std::size_t dst_row_stride_elems) {
    if (!src_scales || !dst_scales || dst_row_stride_elems < num_groups) {
        return Status::InvalidArgument("Invalid scale dimensions or stride");
    }
    for (std::uint32_t g = 0; g < num_groups; ++g) {
        for (std::uint32_t n = 0; n < out_features; ++n) {
            dst_scales[static_cast<std::size_t>(n) * dst_row_stride_elems + g] =
                src_scales[static_cast<std::size_t>(g) * out_features + n];
        }
    }
    return Status::Ok();
}

Status stream_bounded_repack(std::size_t total_src_bytes,
                             std::size_t chunk_bytes,
                             std::size_t staging_cap_bytes,
                             const std::function<Status(std::size_t offset, std::size_t len)>& fn) {
    if (chunk_bytes == 0 || staging_cap_bytes == 0 || !fn) {
        return Status::InvalidArgument("Invalid bounded streaming repack parameters");
    }
    const std::size_t bounded = std::min(chunk_bytes, staging_cap_bytes);
    for (std::size_t off = 0; off < total_src_bytes; off += bounded) {
        const std::size_t len = std::min(bounded, total_src_bytes - off);
        if (auto st = fn(off, len); !st.ok()) {
            return st;
        }
    }
    return Status::Ok();
}

} // namespace udf::core
