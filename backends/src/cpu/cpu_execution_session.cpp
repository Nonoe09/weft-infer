#include "cpu_thread_team.hpp"
#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/backends/kv_tier_helper.hpp"
#include "udf/backends/speculative_distribution.hpp"
#include "udf/core/activation_codec.hpp"
#include "udf/core/execution_spec.hpp"
#include "udf/core/gguf_quant.hpp"
#include "udf/core/kv_k8v4.hpp"
#include "udf/core/recurrent_state.hpp"
#include <array>
#include "udf/pal/sys_probe.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

namespace udf::backends {

namespace {

float bf16_bits_to_f32(std::uint16_t b) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

std::size_t align_up(std::size_t v, std::size_t a) noexcept {
    return ((v + a - 1) / a) * a;
}

core::Status read_float_tensor(const core::SafetensorsWeightLoader& loader,
                               const std::string& name,
                               std::vector<float>& dst) {
    core::LogicalTensorDescriptor desc;
    auto view_res = loader.tensor_view(name, &desc);
    if (!view_res.ok()) {
        return view_res.status();
    }
    std::size_t elem_count = 1;
    for (auto d : desc.shape) {
        elem_count *= static_cast<std::size_t>(d);
    }
    dst.resize(elem_count);
    const std::uint8_t* raw = view_res.value();

    if (desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
        std::memcpy(dst.data(), raw, elem_count * sizeof(float));
        return core::Status::Ok();
    }
    if (desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
        const auto* src16 = reinterpret_cast<const std::uint16_t*>(raw);
        for (std::size_t i = 0; i < elem_count; ++i) {
            dst[i] = fp16_bits_to_f32(src16[i]);
        }
        return core::Status::Ok();
    }
    if (desc.source_format == core::SourceQuantFormat::SafetensorsBf16) {
        const auto* src16 = reinterpret_cast<const std::uint16_t*>(raw);
        for (std::size_t i = 0; i < elem_count; ++i) {
            dst[i] = bf16_bits_to_f32(src16[i]);
        }
        return core::Status::Ok();
    }
    return core::Status::InvalidArgument("Unsupported float tensor dtype for " + name);
}

core::Status read_fp16_tensor(const core::SafetensorsWeightLoader& loader,
                              const std::string& name,
                              std::vector<std::uint16_t>& dst) {
    core::LogicalTensorDescriptor desc;
    auto view_res = loader.tensor_view(name, &desc);
    if (!view_res.ok()) {
        return view_res.status();
    }
    std::size_t elem_count = 1;
    for (auto d : desc.shape) {
        elem_count *= static_cast<std::size_t>(d);
    }
    dst.resize(elem_count);
    const std::uint8_t* raw = view_res.value();

    if (desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
        std::memcpy(dst.data(), raw, elem_count * sizeof(std::uint16_t));
    } else if (desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
        const auto* src32 = reinterpret_cast<const float*>(raw);
        for (std::size_t i = 0; i < elem_count; ++i) {
            dst[i] = f32_to_fp16_bits(src32[i]);
        }
    } else if (desc.source_format == core::SourceQuantFormat::SafetensorsBf16) {
        const auto* src16 = reinterpret_cast<const std::uint16_t*>(raw);
        for (std::size_t i = 0; i < elem_count; ++i) {
            dst[i] = f32_to_fp16_bits(bf16_bits_to_f32(src16[i]));
        }
    } else {
        return core::Status::InvalidArgument("Unsupported FP16 tensor dtype for " + name);
    }

    loader.release_shard_pages(desc.shard_index, desc.byte_offset, desc.byte_size);
    return core::Status::Ok();
}

struct CpuThreadPolicy {
    std::uint32_t threads = 1;
    bool prefer_p_core_only = false;
};

bool read_small_text_file(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    ifs.seekg(0, std::ios::end);
    const auto sz = ifs.tellg();
    if (sz <= 0 || sz > 16 * 1024 * 1024) {
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<std::size_t>(sz));
    ifs.read(out.data(), sz);
    return static_cast<bool>(ifs);
}

std::string_view extract_json_object_scope(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    const std::size_t kpos = json.find(needle);
    if (kpos == std::string_view::npos) {
        return {};
    }
    const std::size_t brace_open = json.find('{', kpos + needle.size());
    if (brace_open == std::string_view::npos) {
        return {};
    }
    int depth = 0;
    bool in_str = false;
    for (std::size_t i = brace_open; i < json.size(); ++i) {
        const char ch = json[i];
        if (ch == '"' && (i == 0 || json[i - 1] != '\\')) {
            in_str = !in_str;
            continue;
        }
        if (in_str) {
            continue;
        }
        if (ch == '{') {
            ++depth;
        } else if (ch == '}') {
            if (--depth == 0) {
                return json.substr(brace_open, i - brace_open + 1);
            }
        }
    }
    return {};
}

bool parse_json_uint_field(std::string_view obj, std::string_view key, std::uint32_t& out_val) {
    const std::string needle = "\"" + std::string(key) + "\"";
    const std::size_t pos = obj.find(needle);
    if (pos == std::string_view::npos) {
        return false;
    }
    std::size_t cur = obj.find(':', pos + needle.size());
    if (cur == std::string_view::npos) {
        return false;
    }
    ++cur;
    while (cur < obj.size() && std::isspace(static_cast<unsigned char>(obj[cur]))) {
        ++cur;
    }
    if (cur >= obj.size() || !std::isdigit(static_cast<unsigned char>(obj[cur]))) {
        return false;
    }
    out_val = static_cast<std::uint32_t>(
        std::strtoul(std::string(obj.substr(cur, 16)).c_str(), nullptr, 10));
    return true;
}

bool parse_json_bool_field(std::string_view obj, std::string_view key, bool& out_val) {
    const std::string needle = "\"" + std::string(key) + "\"";
    const std::size_t pos = obj.find(needle);
    if (pos == std::string_view::npos) {
        return false;
    }
    std::size_t cur = obj.find(':', pos + needle.size());
    if (cur == std::string_view::npos) {
        return false;
    }
    ++cur;
    while (cur < obj.size() && std::isspace(static_cast<unsigned char>(obj[cur]))) {
        ++cur;
    }
    if (obj.substr(cur).starts_with("true")) {
        out_val = true;
        return true;
    }
    if (obj.substr(cur).starts_with("false")) {
        out_val = false;
        return true;
    }
    return false;
}

CpuThreadPolicy resolve_cpu_thread_policy(const core::CpuTopology& topo,
                                          const CpuSessionOptions& opts) {
    CpuThreadPolicy policy;
    const std::uint32_t fallback_threads =
        (topo.performance_cores > 0) ? topo.performance_cores
                                     : std::max<std::uint32_t>(1, topo.logical_cores);
    policy.threads = std::max<std::uint32_t>(1, fallback_threads);
    policy.prefer_p_core_only = (topo.performance_cores > 0);

    std::string profile_text;
    bool loaded_profile = false;
    if (!opts.profile_path.empty()) {
        loaded_profile = read_small_text_file(opts.profile_path, profile_text);
    } else {
        if (const char* env_p = std::getenv("UDF_PROFILE_PATH"); env_p && env_p[0] != '\0') {
            loaded_profile = read_small_text_file(env_p, profile_text);
        }
        if (!loaded_profile) {
            loaded_profile = read_small_text_file("profile.json", profile_text);
        }
        if (!loaded_profile) {
            loaded_profile = read_small_text_file("build/profile.json", profile_text);
        }
    }

    if (loaded_profile) {
        std::string_view scope = extract_json_object_scope(profile_text, "cpu_compute");
        if (scope.empty()) {
            scope = profile_text;
        }
        std::uint32_t rec_threads = 0;
        bool rec_p_only = policy.prefer_p_core_only;
        if (parse_json_uint_field(scope, "recommended_threads", rec_threads) && rec_threads > 0) {
            policy.threads = rec_threads;
        }
        if (parse_json_bool_field(scope, "recommended_p_core_only", rec_p_only)) {
            policy.prefer_p_core_only = rec_p_only;
        }
    }

    if (opts.threads_override > 0) {
        policy.threads = opts.threads_override;
        if (opts.p_core_only_override < 0 && topo.performance_cores > 0) {
            policy.prefer_p_core_only = (policy.threads <= topo.performance_cores);
        }
    }
    if (opts.p_core_only_override >= 0) {
        policy.prefer_p_core_only = (opts.p_core_only_override != 0);
    }
    if (topo.logical_cores > 0 && opts.threads_override == 0) {
        policy.threads = std::min(policy.threads, topo.logical_cores);
    }
    policy.threads = std::max<std::uint32_t>(1, policy.threads);
    return policy;
}

core::Status unpack_gptq_qzeros_to_rowmajor(const std::int32_t* qzeros,
                                            std::uint32_t num_groups,
                                            std::uint32_t out_features,
                                            std::uint8_t* dst_qzeros,
                                            std::size_t dst_row_stride_elems) {
    if (!qzeros || !dst_qzeros || (out_features % 8) != 0 ||
        dst_row_stride_elems < num_groups) {
        return core::Status::InvalidArgument("Invalid GPTQ qzeros dimensions");
    }
    const std::uint32_t n_packs = out_features / 8;
    for (std::uint32_t g = 0; g < num_groups; ++g) {
        for (std::uint32_t nb = 0; nb < n_packs; ++nb) {
            const std::uint32_t word =
                static_cast<std::uint32_t>(qzeros[static_cast<std::size_t>(g) * n_packs + nb]);
            for (std::uint32_t c = 0; c < 8; ++c) {
                const std::uint8_t zp =
                    static_cast<std::uint8_t>(((word >> (c * 4U)) & 0x0FU) + 1U);
                const std::uint32_t row = nb * 8 + c;
                dst_qzeros[static_cast<std::size_t>(row) * dst_row_stride_elems + g] = zp;
            }
        }
    }
    return core::Status::Ok();
}

} // namespace

core::Status repack_linear_for_cpu(const core::SafetensorsWeightLoader& loader,
                                   const std::string& prefix,
                                   std::uint32_t in_features,
                                   std::uint32_t out_features,
                                   std::uint32_t group_size,
                                   std::uint32_t cache_line_bytes,
                                   bool load_optional_bias,
                                   CpuQuantLinearWeight& out_weight) {
    core::LogicalTensorDescriptor qw_desc;
    auto qw_res = loader.tensor_view(prefix + ".qweight", &qw_desc);
    if (!qw_res.ok()) {
        return qw_res.status();
    }
    core::LogicalTensorDescriptor sc_desc;
    auto sc_res = loader.tensor_view(prefix + ".scales", &sc_desc);
    if (!sc_res.ok()) {
        return sc_res.status();
    }

    const std::uint32_t num_groups = in_features / group_size;
    const std::size_t align = std::max<std::uint32_t>(64, cache_line_bytes);
    out_weight.in_features = in_features;
    out_weight.out_features = out_features;
    out_weight.group_size = group_size;
    out_weight.weight_row_stride_bytes = align_up(in_features / 2, align);
    out_weight.scale_row_stride_elems = num_groups;
    out_weight.zero_mode = qw_desc.zero_mode;

    out_weight.packed_w.assign(
        static_cast<std::size_t>(out_features) * out_weight.weight_row_stride_bytes, 0);
    out_weight.scales_f16.assign(
        static_cast<std::size_t>(out_features) * out_weight.scale_row_stride_elems, 0);

    // Bounded streaming notification (64 MiB staging ceiling) for large mapped tensors.
    const auto st_stream = core::stream_bounded_repack(
        qw_desc.byte_size, qw_desc.byte_size, 64ULL * 1024ULL * 1024ULL,
        [&](std::size_t /*off*/, std::size_t /*len*/) { return core::Status::Ok(); });
    if (!st_stream.ok()) {
        return st_stream;
    }

    const auto* qw_i32 = reinterpret_cast<const std::int32_t*>(qw_res.value());
    if (qw_desc.source_format == core::SourceQuantFormat::SafetensorsAwqInt4G128) {
        if (auto st = core::unpack_awq_int32_to_rowmajor_int4(
                qw_i32, in_features, out_features, out_weight.packed_w.data(),
                out_weight.weight_row_stride_bytes);
            !st.ok()) {
            return st;
        }
    } else if (qw_desc.source_format == core::SourceQuantFormat::SafetensorsGptqInt4G128) {
        if (auto st = core::unpack_gptq_int32_to_rowmajor_int4(
                qw_i32, in_features, out_features, out_weight.packed_w.data(),
                out_weight.weight_row_stride_bytes);
            !st.ok()) {
            return st;
        }
    } else {
        return core::Status::InvalidArgument("Unsupported qweight format for " + prefix);
    }

    // Transpose FP16 scales [num_groups, out_features] -> [out_features, num_groups].
    std::vector<std::uint16_t> tmp_scales;
    if (sc_desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
        const auto* sc_f16 = reinterpret_cast<const std::uint16_t*>(sc_res.value());
        if (auto st = core::transpose_scales_f16_to_rowmajor(
                sc_f16, num_groups, out_features, out_weight.scales_f16.data(),
                out_weight.scale_row_stride_elems);
            !st.ok()) {
            return st;
        }
    } else if (sc_desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
        const auto* sc_f32 = reinterpret_cast<const float*>(sc_res.value());
        tmp_scales.resize(static_cast<std::size_t>(num_groups) * out_features);
        for (std::size_t i = 0; i < tmp_scales.size(); ++i) {
            tmp_scales[i] = f32_to_fp16_bits(sc_f32[i]);
        }
        if (auto st = core::transpose_scales_f16_to_rowmajor(
                tmp_scales.data(), num_groups, out_features, out_weight.scales_f16.data(),
                out_weight.scale_row_stride_elems);
            !st.ok()) {
            return st;
        }
    } else {
        return core::Status::InvalidArgument("Unsupported scales format for " + prefix);
    }

    if (out_weight.zero_mode == core::QuantZeroMode::AsymmetricPerGroup) {
        core::LogicalTensorDescriptor qz_desc;
        auto qz_res = loader.tensor_view(prefix + ".qzeros", &qz_desc);
        if (!qz_res.ok()) {
            return qz_res.status();
        }
        out_weight.qzeros.assign(
            static_cast<std::size_t>(out_features) * out_weight.scale_row_stride_elems, 0);
        const auto* qz_i32 = reinterpret_cast<const std::int32_t*>(qz_res.value());
        if (qw_desc.source_format == core::SourceQuantFormat::SafetensorsAwqInt4G128) {
            if (auto st = core::unpack_awq_qzeros_to_rowmajor(
                    qz_i32, num_groups, out_features, out_weight.qzeros.data(),
                    out_weight.scale_row_stride_elems);
                !st.ok()) {
                return st;
            }
        } else {
            if (auto st = unpack_gptq_qzeros_to_rowmajor(
                    qz_i32, num_groups, out_features, out_weight.qzeros.data(),
                    out_weight.scale_row_stride_elems);
                !st.ok()) {
                return st;
            }
        }
    }

    if (load_optional_bias && loader.find_tensor(prefix + ".bias") != nullptr) {
        if (auto st = read_float_tensor(loader, prefix + ".bias", out_weight.bias); !st.ok()) {
            return st;
        }
    }

    if (const auto* gidx_desc = loader.find_tensor(prefix + ".g_idx"); gidx_desc != nullptr) {
        auto gidx_res = loader.tensor_view(prefix + ".g_idx");
        if (!gidx_res.ok()) {
            return gidx_res.status();
        }
        const auto* gidx = reinterpret_cast<const std::int32_t*>(gidx_res.value());
        for (std::uint32_t k = 0; k < in_features; ++k) {
            if (gidx[k] != static_cast<std::int32_t>(k / group_size)) {
                return core::Status::NotSupported(
                    "Non-identity GPTQ g_idx (desc_act=true) is not supported in MVP: " + prefix);
            }
        }
    }

    loader.release_shard_pages(qw_desc.shard_index, qw_desc.byte_offset, qw_desc.byte_size);
    return core::Status::Ok();
}

namespace {

class CpuExecutionSession final : public IExecutionSession {
public:
    explicit CpuExecutionSession(const CpuSessionOptions& opts) : opts_(opts) {
        auto sys = pal::create_sys_probe();
        if (sys) {
            auto topo = sys->probe_cpu_topology();
            if (topo.ok()) {
                topo_ = topo.value();
            }
        }
        const CpuThreadPolicy policy = resolve_cpu_thread_policy(topo_, opts);
        active_threads_ = policy.threads;
        prefer_p_core_only_ = policy.prefer_p_core_only;
        team_ = std::make_unique<detail::PersistentTeam>(
            active_threads_, sys.get(), prefer_p_core_only_);
    }

    std::uint32_t active_threads() const noexcept override { return active_threads_; }
    bool prefer_p_core_only() const noexcept override { return prefer_p_core_only_; }

    std::size_t activation_elem_bytes() const noexcept override { return sizeof(float); }
    bool manages_own_kv_pool() const noexcept override {
        return tiered_kv_.active || opts_.kv_quant == core::KvCacheQuant::K8V4 ||
               opts_.kv_quant == core::KvCacheQuant::Q4_0;
    }

    ArenaTelemetry arena_telemetry() const noexcept override {
        ArenaTelemetry t;
        tiered_kv_.fill_telemetry(t);
        return t;
    }

    core::Status copy_last_step_logits(float* dst, std::size_t num_floats) const override {
        if (!dst || !last_logits_ptr_ || num_floats == 0 || num_floats > last_logits_floats_) {
            return core::Status::InvalidArgument("No valid CPU logits snapshot available");
        }
        std::memcpy(dst, last_logits_ptr_, num_floats * sizeof(float));
        return core::Status::Ok();
    }

    core::Status swap_out_kv_blocks(std::uint32_t seq_slot,
                                    std::uint32_t start_block,
                                    std::uint32_t end_block) override {
        if (!tiered_kv_.active) {
            return core::Status::NotSupported("KV tiering is not active on this CPU session");
        }
        if (seq_slot >= tiered_kv_.cfg.max_seqs || end_block > tiered_kv_.cfg.max_blocks_per_seq) {
            return core::Status::InvalidArgument("Invalid swap_out_kv_blocks range");
        }
        const std::size_t row = static_cast<std::size_t>(seq_slot) * tiered_kv_.cfg.max_blocks_per_seq;
        const bool is_k8v4 = (opts_.kv_quant == core::KvCacheQuant::K8V4 ||
                              opts_.kv_quant == core::KvCacheQuant::Q4_0);
        const std::size_t half_floats = tiered_kv_.mgr.raw_k_or_v_block_bytes() / sizeof(float);
        for (std::uint32_t lb = start_block; lb < end_block; ++lb) {
            const std::int32_t phys = tiered_kv_.logical_to_phys[row + lb];
            if (phys < 0) {
                continue;
            }
            for (std::uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
                if (is_k8v4) {
                    const std::size_t slot_idx =
                        static_cast<std::size_t>(l) * tiered_kv_.total_phys_slots +
                        static_cast<std::size_t>(phys);
                    tiered_kv_.k_ptrs_tmp[l] =
                        cpu_kv_k_bytes_pool_.data() + slot_idx * cpu_kv_k_block_bytes_;
                    tiered_kv_.v_ptrs_tmp[l] =
                        cpu_kv_v_bytes_pool_.data() + slot_idx * cpu_kv_v_block_bytes_;
                } else {
                    const std::size_t off =
                        (static_cast<std::size_t>(l) * tiered_kv_.total_phys_slots +
                         static_cast<std::size_t>(phys)) *
                        half_floats;
                    tiered_kv_.k_ptrs_tmp[l] = cpu_kv_k_pool_.data() + off;
                    tiered_kv_.v_ptrs_tmp[l] = cpu_kv_v_pool_.data() + off;
                }
            }
            if (auto st = tiered_kv_.mgr.offload_block_from_tier0(
                    seq_slot, lb, tiered_kv_.k_ptrs_tmp.data(), tiered_kv_.v_ptrs_tmp.data(),
                    tiered_kv_.step_id);
                !st.ok()) {
                return st;
            }
            tiered_kv_.logical_to_phys[row + lb] = -1;
            tiered_kv_.append_block_table[row + lb] = -1;
            tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] = phys;
        }
        return core::Status::Ok();
    }

    core::Status load_from_safetensors(const core::ModelConfig& cfg,
                                       const core::SafetensorsWeightLoader& loader,
                                       std::uint32_t max_batch_tokens) override {
        if (auto st = core::validate_model_config(cfg); !st.ok()) {
            return st;
        }

        quant_weights_.clear();
        gguf_linear_weights_.clear();
        gguf_embed_.reset();
        gguf_lm_head_.reset();
        float_buffers_.clear();
        fp16_buffers_.clear();
        tiered_kv_.reset();
        cpu_kv_k_pool_.clear();
        cpu_kv_v_pool_.clear();
        handles_ = core::ModelWeightHandles{};
        handles_.layers.resize(cfg.num_hidden_layers);
        cfg_ = cfg;
        split_codec_scratch_.assign(
            static_cast<std::size_t>(max_batch_tokens) * cfg.hidden_size, 0);
        stats_ = WeightMemoryStats{};
        last_logits_ptr_ = nullptr;
        last_logits_floats_ = 0;

        auto quant_bytes = [](const CpuQuantLinearWeight& w) -> std::uint64_t {
            return w.packed_w.size() + w.scales_f16.size() * sizeof(std::uint16_t) +
                   w.qzeros.size() + w.bias.size() * sizeof(float);
        };

        auto add_float_slice = [&](const std::string& name,
                                   core::DeviceSlice& out_slice) -> core::Status {
            auto buf = std::make_unique<std::vector<float>>();
            if (auto st = read_float_tensor(loader, name, *buf); !st.ok()) {
                return st;
            }
            out_slice.ptr = buf->data();
            out_slice.byte_size = buf->size() * sizeof(float);
            stats_.total_resident_weight_bytes += out_slice.byte_size;
            float_buffers_.push_back(std::move(buf));
            return core::Status::Ok();
        };

        auto add_fp16_slice = [&](const std::string& name,
                                  core::DeviceSlice& out_slice) -> core::Status {
            auto buf = std::make_unique<std::vector<std::uint16_t>>();
            if (auto st = read_fp16_tensor(loader, name, *buf); !st.ok()) {
                return st;
            }
            out_slice.ptr = buf->data();
            out_slice.byte_size = buf->size() * sizeof(std::uint16_t);
            stats_.total_resident_weight_bytes += out_slice.byte_size;
            fp16_buffers_.push_back(std::move(buf));
            return core::Status::Ok();
        };

        auto add_quant_linear = [&](const std::string& prefix,
                                    std::uint32_t in_f,
                                    std::uint32_t out_f,
                                    bool opt_bias,
                                    core::QuantLinearHandle& out_handle,
                                    std::uint64_t& out_bytes) -> core::Status {
            auto w = std::make_unique<CpuQuantLinearWeight>();
            if (loader.find_tensor(prefix + ".qweight") == nullptr) {
                auto dense = std::make_unique<CpuGgufLinearWeight>();
                if (auto st = load_dense_f16_linear_for_cpu(
                        loader, prefix, in_f, out_f, opt_bias, *dense);
                    !st.ok()) {
                    return st;
                }
                out_bytes = dense->row_stride_bytes * dense->out_features;
                stats_.total_resident_weight_bytes += out_bytes;
                out_handle.impl = dense.get();
                out_handle.in_features = in_f;
                out_handle.out_features = out_f;
                out_handle.has_bias = !dense->bias.empty();
                out_handle.layout = dense->layout;
                gguf_linear_weights_.push_back(std::move(dense));
                return core::Status::Ok();
            }
            if (auto st = repack_linear_for_cpu(
                    loader, prefix, in_f, out_f, cfg.group_size, topo_.cache_line_bytes, opt_bias,
                    *w);
                !st.ok()) {
                return st;
            }
            out_bytes = quant_bytes(*w);
            stats_.total_resident_weight_bytes += out_bytes;
            out_handle.impl = w.get();
            out_handle.in_features = in_f;
            out_handle.out_features = out_f;
            out_handle.has_bias = !w->bias.empty();
            quant_weights_.push_back(std::move(w));
            return core::Status::Ok();
        };

        // Stage roles: a head stage never reaches final norm / lm_head, a tail
        // stage never embeds tokens. Skipping those tensors is what makes the
        // sliced footprint strictly smaller than the whole model.
        if (loader.wants_embed()) {
            if (auto st = add_fp16_slice("model.embed_tokens.weight", handles_.embed_tokens);
                !st.ok()) {
                return st;
            }
        }
        if (loader.wants_lm_head()) {
            if (auto st = add_float_slice("model.norm.weight", handles_.final_norm_w); !st.ok()) {
                return st;
            }
            if (loader.find_tensor("lm_head.weight") != nullptr) {
                // An explicit head always wins, even on a model flagged tied (some
                // AWQ exports ship a duplicate table).
                if (auto st = add_fp16_slice("lm_head.weight", handles_.lm_head_w); !st.ok()) {
                    return st;
                }
            } else if (cfg.tie_word_embeddings) {
                if (!handles_.embed_tokens.ptr) {
                    return core::Status::NotFound("Tied lm_head needs model.embed_tokens.weight");
                }
                handles_.lm_head_w = handles_.embed_tokens;
            } else {
                return core::Status::NotFound(
                    "Untied model is missing lm_head.weight; refusing to alias embeddings");
            }
        }

        // Single decode step reads 1 FP16 embedding row + final_norm + full FP16 lm_head.
        stats_.active_decode_weight_bytes =
            static_cast<std::uint64_t>(cfg.hidden_size) * sizeof(std::uint16_t) +
            handles_.final_norm_w.byte_size + handles_.lm_head_w.byte_size;

        const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
        const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        std::uint32_t max_in_features = std::max({cfg.hidden_size, q_dim});

        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string lp = "model.layers." + std::to_string(l);
            auto& lw = handles_.layers[l];
            std::uint64_t b_q = 0, b_k = 0, b_v = 0, b_o = 0;

            if (auto st = add_float_slice(lp + ".input_layernorm.weight", lw.input_layernorm_w);
                !st.ok()) {
                return st;
            }
            if (auto st = add_quant_linear(
                    lp + ".self_attn.q_proj", cfg.hidden_size, q_dim, cfg.use_qkv_bias,
                    lw.q_proj, b_q);
                !st.ok()) {
                return st;
            }
            if (auto st = add_quant_linear(
                    lp + ".self_attn.k_proj", cfg.hidden_size, kv_dim, cfg.use_qkv_bias,
                    lw.k_proj, b_k);
                !st.ok()) {
                return st;
            }
            if (auto st = add_quant_linear(
                    lp + ".self_attn.v_proj", cfg.hidden_size, kv_dim, cfg.use_qkv_bias,
                    lw.v_proj, b_v);
                !st.ok()) {
                return st;
            }
            if (cfg.use_qk_norm) {
                if (auto st = add_float_slice(lp + ".self_attn.q_norm.weight", lw.q_norm_w);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_float_slice(lp + ".self_attn.k_norm.weight", lw.k_norm_w);
                    !st.ok()) {
                    return st;
                }
            }
            if (auto st = add_quant_linear(
                    lp + ".self_attn.o_proj", q_dim, cfg.hidden_size, false, lw.o_proj, b_o);
                !st.ok()) {
                return st;
            }
            if (auto st = add_float_slice(
                    lp + ".post_attention_layernorm.weight", lw.post_attn_layernorm_w);
                !st.ok()) {
                return st;
            }

            stats_.active_decode_weight_bytes +=
                lw.input_layernorm_w.byte_size + lw.post_attn_layernorm_w.byte_size +
                lw.q_norm_w.byte_size + lw.k_norm_w.byte_size + b_q + b_k + b_v + b_o;

            if (cfg.arch == core::ModelArchKind::Dense) {
                max_in_features = std::max(max_in_features, cfg.intermediate_size);
                std::uint64_t b_g = 0, b_u = 0, b_d = 0;
                if (auto st = add_quant_linear(
                        lp + ".mlp.gate_proj", cfg.hidden_size, cfg.intermediate_size, false,
                        lw.gate_proj, b_g);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_quant_linear(
                        lp + ".mlp.up_proj", cfg.hidden_size, cfg.intermediate_size, false,
                        lw.up_proj, b_u);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_quant_linear(
                        lp + ".mlp.down_proj", cfg.intermediate_size, cfg.hidden_size, false,
                        lw.down_proj, b_d);
                    !st.ok()) {
                    return st;
                }
                stats_.active_decode_weight_bytes += b_g + b_u + b_d;
            } else {
                max_in_features = std::max(max_in_features, cfg.moe_intermediate_size);
                if (auto st = add_float_slice(lp + ".mlp.gate.weight", lw.moe_router_w);
                    !st.ok()) {
                    return st;
                }
                stats_.active_decode_weight_bytes += lw.moe_router_w.byte_size;
                lw.experts.resize(cfg.num_experts);
                std::uint64_t per_expert_bytes = 0;
                for (std::uint32_t e = 0; e < cfg.num_experts; ++e) {
                    const std::string ep = lp + ".mlp.experts." + std::to_string(e);
                    std::uint64_t bg = 0, bu = 0, bd = 0;
                    if (auto st = add_quant_linear(
                            ep + ".gate_proj", cfg.hidden_size, cfg.moe_intermediate_size, false,
                            lw.experts[e].gate_proj, bg);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = add_quant_linear(
                            ep + ".up_proj", cfg.hidden_size, cfg.moe_intermediate_size, false,
                            lw.experts[e].up_proj, bu);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = add_quant_linear(
                            ep + ".down_proj", cfg.moe_intermediate_size, cfg.hidden_size, false,
                            lw.experts[e].down_proj, bd);
                        !st.ok()) {
                        return st;
                    }
                    if (e == 0) {
                        per_expert_bytes = bg + bu + bd;
                    }
                }
                stats_.active_decode_weight_bytes +=
                    per_expert_bytes * cfg.num_experts_per_tok;

                if (cfg.shared_expert_intermediate_size > 0) {
                    max_in_features = std::max(max_in_features, cfg.shared_expert_intermediate_size);
                    const std::string sp = lp + ".mlp.shared_expert";
                    std::uint64_t sg = 0, su = 0, sd = 0;
                    if (auto st = add_quant_linear(
                            sp + ".gate_proj", cfg.hidden_size, cfg.shared_expert_intermediate_size,
                            false, lw.shared_expert.gate_proj, sg);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = add_quant_linear(
                            sp + ".up_proj", cfg.hidden_size, cfg.shared_expert_intermediate_size,
                            false, lw.shared_expert.up_proj, su);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = add_quant_linear(
                            sp + ".down_proj", cfg.shared_expert_intermediate_size, cfg.hidden_size,
                            false, lw.shared_expert.down_proj, sd);
                        !st.ok()) {
                        return st;
                    }
                    stats_.active_decode_weight_bytes += sg + su + sd;
                    if (loader.find_tensor(lp + ".mlp.shared_expert_gate.weight") != nullptr) {
                        if (auto st = add_float_slice(
                                lp + ".mlp.shared_expert_gate.weight", lw.shared_expert_gate_w);
                            !st.ok()) {
                            return st;
                        }
                        stats_.active_decode_weight_bytes += lw.shared_expert_gate_w.byte_size;
                    }
                }
            }
        }

        max_batch_tokens = std::max(8U, max_batch_tokens);
        prealloc_qx_.reserve_for(max_batch_tokens, max_in_features, cfg.group_size);
        prealloc_sampler_.reserve(cfg.vocab_size);
        speculative_probabilities_.resize(static_cast<std::size_t>(7U) * cfg.vocab_size);
        speculative_history_.resize(std::max(opts_.max_seq_len, max_batch_tokens + 64U) + 8U);
        for (std::uint32_t i = 0; i < speculative_snapshots_.size(); ++i) {
            speculative_snapshots_[i] = {SpeculativeDistribution::kMagic,
                SpeculativeDistribution::Cpu, cfg.vocab_size,
                speculative_probabilities_.data() + static_cast<std::size_t>(i) * cfg.vocab_size,
                nullptr};
        }
        prealloc_router_probs_.resize(
            static_cast<std::size_t>(max_batch_tokens) * std::max<std::uint32_t>(1, cfg.num_experts));

        const std::uint32_t half_dim = cfg.head_dim / 2;
        prealloc_inv_freq_.resize(half_dim);
        for (std::uint32_t d = 0; d < half_dim; ++d) {
            prealloc_inv_freq_[d] =
                1.0f / std::pow(cfg.rope_theta, static_cast<float>(2U * d) / cfg.head_dim);
        }
        cached_rope_theta_ = cfg.rope_theta;

        const std::uint32_t max_seqs = std::max<std::uint32_t>(1U, opts_.max_seqs);
        const std::uint32_t max_seq_len =
            std::max<std::uint32_t>(opts_.max_seq_len, max_batch_tokens + 64U);
        const std::uint32_t max_blocks_per_seq =
            (max_seq_len + core::kKvBlockTokens - 1U) / core::kKvBlockTokens;
        const std::uint32_t t0_cap =
            (opts_.kv_tier.tier0_kv_blocks_cap > 0U)
                ? opts_.kv_tier.tier0_kv_blocks_cap
                : (max_seqs * max_blocks_per_seq);

        if ((opts_.kv_quant == core::KvCacheQuant::K8V4 ||
             opts_.kv_quant == core::KvCacheQuant::Q4_0) &&
            (cfg.head_dim % core::kKvQ4BlockElems) != 0U) {
            return core::Status::InvalidArgument(
                "K8V4/Q4_0 KV cache requires head_dim to be a multiple of 32");
        }
        if (auto st = tiered_kv_.initialize(
                opts_.kv_tier, cfg.num_hidden_layers, cfg.num_key_value_heads,
                cfg.num_attention_heads, cfg.head_dim, core::kKvBlockTokens, max_seqs,
                max_blocks_per_seq, sizeof(float), t0_cap, opts_.kv_quant);
            !st.ok()) {
            return st;
        }
        cpu_kv_k_bytes_pool_.clear();
        cpu_kv_v_bytes_pool_.clear();
        cpu_kv_k_block_bytes_ = 0;
        cpu_kv_v_block_bytes_ = 0;
        cpu_kv_pool_slots_per_layer_ = 0;
        if (opts_.kv_quant == core::KvCacheQuant::K8V4 ||
            opts_.kv_quant == core::KvCacheQuant::Q4_0) {
            const std::uint32_t slots =
                tiered_kv_.active ? tiered_kv_.total_phys_slots
                                  : (max_seqs * max_blocks_per_seq + 8U);
            cpu_kv_pool_slots_per_layer_ = slots;
            cpu_kv_k_block_bytes_ = core::kv_block_k_bytes(
                core::kKvBlockTokens, cfg.num_key_value_heads, cfg.head_dim,
                sizeof(std::uint16_t), opts_.kv_quant);
            cpu_kv_v_block_bytes_ = core::kv_block_v_bytes(
                core::kKvBlockTokens, cfg.num_key_value_heads, cfg.head_dim,
                sizeof(std::uint16_t), opts_.kv_quant);
            const std::size_t total_slots =
                static_cast<std::size_t>(cfg.num_hidden_layers) * slots;
            cpu_kv_k_bytes_pool_.assign(total_slots * cpu_kv_k_block_bytes_, 0U);
            cpu_kv_v_bytes_pool_.assign(total_slots * cpu_kv_v_block_bytes_, 0U);
            cpu_k8v4_v_tmp_.assign(cfg.head_dim, 0.0f);
        } else if (tiered_kv_.active) {
            const std::size_t blk_floats =
                static_cast<std::size_t>(core::kKvBlockTokens) * cfg.num_key_value_heads *
                cfg.head_dim;
            cpu_kv_half_block_floats_ = blk_floats;
            const std::size_t total_pool_floats =
                static_cast<std::size_t>(cfg.num_hidden_layers) * tiered_kv_.total_phys_slots *
                blk_floats;
            cpu_kv_k_pool_.assign(total_pool_floats, 0.0f);
            cpu_kv_v_pool_.assign(total_pool_floats, 0.0f);
            if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8) {
                mode_b_q_sum_.assign(cfg.num_attention_heads, 0.0f);
                mode_b_q_pos_.assign(
                    static_cast<std::size_t>(cfg.num_attention_heads) * cfg.head_dim, 0.0f);
                mode_b_q_neg_.assign(
                    static_cast<std::size_t>(cfg.num_attention_heads) * cfg.head_dim, 0.0f);
            }
        }
        return core::Status::Ok();
    }

    core::Status load_from_gguf(const core::ModelConfig& cfg,
                                const core::GgufModelLoader& loader,
                                std::uint32_t max_batch_tokens) override {
        if (auto st = core::validate_model_config(cfg); !st.ok()) {
            return st;
        }
        quant_weights_.clear();
        gguf_linear_weights_.clear();
        gguf_embed_.reset();
        gguf_lm_head_.reset();
        float_buffers_.clear();
        fp16_buffers_.clear();
        tiered_kv_.reset();
        cpu_kv_k_pool_.clear();
        cpu_kv_v_pool_.clear();
        handles_ = core::ModelWeightHandles{};
        handles_.layers.resize(cfg.num_hidden_layers);
        cfg_ = cfg;
        split_codec_scratch_.assign(
            static_cast<std::size_t>(max_batch_tokens) * cfg.hidden_size, 0);
        stats_ = WeightMemoryStats{};
        last_logits_ptr_ = nullptr;
        last_logits_floats_ = 0;

        auto linear_bytes = [](const CpuGgufLinearWeight& w) -> std::uint64_t {
            return static_cast<std::uint64_t>(w.row_stride_bytes) * w.out_features;
        };

        auto add_float_slice = [&](const std::string& name,
                                   core::DeviceSlice& out_slice) -> core::Status {
            core::GgufTensorInfo info;
            auto res = loader.tensor_view(name, &info);
            if (!res.ok()) {
                return res.status();
            }
            if (core::ggml_type_is_quantized(info.type)) {
                return core::Status::InvalidArgument("Expected a dense tensor for " + name);
            }
            auto buf = std::make_unique<std::vector<float>>();
            buf->resize(static_cast<std::size_t>(info.element_count));
            if (!core::dequantize_row(info.type, res.value(), buf->data(), buf->size())) {
                return core::Status::InvalidArgument("Cannot convert GGUF tensor " + name +
                                                     " to float");
            }
            out_slice.ptr = buf->data();
            out_slice.byte_size = buf->size() * sizeof(float);
            stats_.total_resident_weight_bytes += out_slice.byte_size;
            float_buffers_.push_back(std::move(buf));
            return core::Status::Ok();
        };

        auto add_gguf_linear = [&](const std::string& prefix,
                                   std::uint32_t in_f,
                                   std::uint32_t out_f,
                                   bool opt_bias,
                                   core::QuantLinearHandle& out_handle,
                                   std::uint64_t& out_bytes) -> core::Status {
            auto w = std::make_unique<CpuGgufLinearWeight>();
            if (auto st = prepare_gguf_linear_for_cpu(loader, prefix, in_f, out_f, opt_bias, *w);
                !st.ok()) {
                return st;
            }
            out_bytes = linear_bytes(*w);
            stats_.total_resident_weight_bytes += out_bytes;
            out_handle.impl = w.get();
            out_handle.in_features = in_f;
            out_handle.out_features = out_f;
            out_handle.has_bias = !w->bias.empty();
            out_handle.layout = w->layout;
            gguf_linear_weights_.push_back(std::move(w));
            return core::Status::Ok();
        };

        if (loader.loads_embed()) {
            gguf_embed_ = std::make_unique<CpuGgufEmbedding>();
            if (auto st = prepare_gguf_embedding(loader, "model.embed_tokens.weight",
                                                 cfg.hidden_size, *gguf_embed_);
                !st.ok()) {
                return st;
            }
            if (gguf_embed_->vocab != cfg.vocab_size) {
                return core::Status::InvalidArgument(
                    "GGUF token_embd rows do not match the vocabulary size");
            }
            handles_.embed_tokens.ptr = gguf_embed_.get();
            handles_.embed_tokens.byte_size = gguf_embed_->row_stride_bytes * gguf_embed_->vocab;
            stats_.total_resident_weight_bytes += handles_.embed_tokens.byte_size;
        }

        if (loader.loads_lm_head()) {
            if (auto st = add_float_slice("model.norm.weight", handles_.final_norm_w);
                !st.ok()) {
                return st;
            }
            if (loader.find_tensor("lm_head.weight") != nullptr) {
                gguf_lm_head_ = std::make_unique<CpuGgufLinearWeight>();
                if (auto st = prepare_gguf_linear_for_cpu(loader, "lm_head", cfg.hidden_size,
                                                          cfg.vocab_size, false, *gguf_lm_head_);
                    !st.ok()) {
                    return st;
                }
                handles_.lm_head_w.ptr = gguf_lm_head_.get();
                handles_.lm_head_w.byte_size = linear_bytes(*gguf_lm_head_);
            } else if (cfg.tie_word_embeddings) {
                if (!gguf_embed_) {
                    return core::Status::NotFound(
                        "Tied lm_head needs model.embed_tokens.weight");
                }
                auto w = std::make_unique<CpuGgufLinearWeight>();
                w->layout = core::ggml_type_is_quantized(gguf_embed_->type)
                                ? core::QuantLinearLayout::GgufBlocks
                                : core::QuantLinearLayout::DenseF16;
                w->type = gguf_embed_->type;
                w->data = gguf_embed_->data;
                w->in_features = cfg.hidden_size;
                w->out_features = gguf_embed_->vocab;
                w->row_stride_bytes = gguf_embed_->row_stride_bytes;
                handles_.lm_head_w.ptr = w.get();
                handles_.lm_head_w.byte_size = linear_bytes(*w);
                gguf_lm_head_ = std::move(w);
            } else {
                return core::Status::NotFound(
                    "Untied model is missing output.weight; refusing to alias embeddings");
            }
            stats_.total_resident_weight_bytes += handles_.lm_head_w.byte_size;
            stats_.active_decode_weight_bytes =
                static_cast<std::uint64_t>(cfg.hidden_size) * sizeof(std::uint16_t) +
                handles_.final_norm_w.byte_size + handles_.lm_head_w.byte_size;
        }

        const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
        const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        const core::ModelExecutionSpec exec_spec = core::make_default_execution_spec(cfg);
        std::uint32_t max_in_features = std::max({cfg.hidden_size, q_dim});

        recurrent_layout_ = core::RecurrentStateLayout{};
        recurrent_state_buf_.clear();
        if (exec_spec.num_linear_recurrent_layers() > 0U) {
            auto lay_res = core::RecurrentStateLayout::from_execution_spec(
                exec_spec, core::RecurrentStateLayout::kDefaultAlignmentBytes);
            if (!lay_res.ok()) {
                return lay_res.status();
            }
            recurrent_layout_ = std::move(lay_res.value());
            const std::uint32_t max_seqs_rs = std::max<std::uint32_t>(1U, opts_.max_seqs);
            recurrent_state_buf_.assign(
                static_cast<std::size_t>(recurrent_layout_.total_pool_bytes(max_seqs_rs)), 0U);
        }

        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string lp = "model.layers." + std::to_string(l);
            auto& lw = handles_.layers[l];
            const auto& ls = exec_spec.layers[l];
            std::uint64_t b_q = 0, b_k = 0, b_v = 0, b_o = 0;
            if (auto st = add_float_slice(lp + ".input_layernorm.weight",
                                          lw.input_layernorm_w);
                !st.ok()) {
                return st;
            }
            if (ls.attn_kind == core::LayerAttnKind::LinearRecurrent) {
                const std::uint32_t z_dim = ls.ssm_num_v_heads * ls.ssm_v_head_dim;
                std::uint64_t b_qkv = 0, b_z = 0, b_a = 0, b_b = 0, b_out = 0;
                if (auto st = add_gguf_linear(lp + ".linear_attn.in_proj_qkv", cfg.hidden_size,
                                              ls.conv_channels, false, lw.ssm_qkv_proj, b_qkv);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_gguf_linear(lp + ".linear_attn.in_proj_z", cfg.hidden_size,
                                              z_dim, false, lw.ssm_gate_proj, b_z);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_gguf_linear(lp + ".linear_attn.in_proj_a", cfg.hidden_size,
                                              ls.ssm_num_v_heads, false, lw.ssm_alpha_proj, b_a);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_gguf_linear(lp + ".linear_attn.in_proj_b", cfg.hidden_size,
                                              ls.ssm_num_v_heads, false, lw.ssm_beta_proj, b_b);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_float_slice(lp + ".linear_attn.conv1d.weight", lw.ssm_conv1d_w);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_float_slice(lp + ".linear_attn.A_log", lw.ssm_a_w);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_float_slice(lp + ".linear_attn.dt_bias", lw.ssm_dt_bias_w);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_float_slice(lp + ".linear_attn.norm.weight", lw.ssm_norm_w);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_gguf_linear(lp + ".linear_attn.out_proj", z_dim,
                                              cfg.hidden_size, false, lw.ssm_out_proj, b_out);
                    !st.ok()) {
                    return st;
                }
                max_in_features = std::max(max_in_features, z_dim);
                stats_.active_decode_weight_bytes +=
                    b_qkv + b_z + b_a + b_b + b_out + lw.ssm_conv1d_w.byte_size +
                    lw.ssm_a_w.byte_size + lw.ssm_dt_bias_w.byte_size + lw.ssm_norm_w.byte_size;
            } else {
                const std::uint32_t q_out_dim = ls.has_attn_output_gate ? (2U * q_dim) : q_dim;
                if (auto st = add_gguf_linear(lp + ".self_attn.q_proj", cfg.hidden_size, q_out_dim,
                                              cfg.use_qkv_bias, lw.q_proj, b_q);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_gguf_linear(lp + ".self_attn.k_proj", cfg.hidden_size, kv_dim,
                                              cfg.use_qkv_bias, lw.k_proj, b_k);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_gguf_linear(lp + ".self_attn.v_proj", cfg.hidden_size, kv_dim,
                                              cfg.use_qkv_bias, lw.v_proj, b_v);
                    !st.ok()) {
                    return st;
                }
                if (cfg.use_qk_norm) {
                    if (auto st = add_float_slice(lp + ".self_attn.q_norm.weight", lw.q_norm_w);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = add_float_slice(lp + ".self_attn.k_norm.weight", lw.k_norm_w);
                        !st.ok()) {
                        return st;
                    }
                }
                if (auto st = add_gguf_linear(lp + ".self_attn.o_proj", q_dim, cfg.hidden_size,
                                              false, lw.o_proj, b_o);
                    !st.ok()) {
                    return st;
                }
            }
            if (auto st = add_float_slice(lp + ".post_attention_layernorm.weight",
                                          lw.post_attn_layernorm_w);
                !st.ok()) {
                return st;
            }
            stats_.active_decode_weight_bytes +=
                lw.input_layernorm_w.byte_size + lw.post_attn_layernorm_w.byte_size +
                lw.q_norm_w.byte_size + lw.k_norm_w.byte_size + b_q + b_k + b_v + b_o;

            if (cfg.arch == core::ModelArchKind::Dense) {
                max_in_features = std::max(max_in_features, cfg.intermediate_size);
                std::uint64_t b_g = 0, b_u = 0, b_d = 0;
                if (auto st = add_gguf_linear(lp + ".mlp.gate_proj", cfg.hidden_size,
                                              cfg.intermediate_size, false, lw.gate_proj, b_g);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_gguf_linear(lp + ".mlp.up_proj", cfg.hidden_size,
                                              cfg.intermediate_size, false, lw.up_proj, b_u);
                    !st.ok()) {
                    return st;
                }
                if (auto st = add_gguf_linear(lp + ".mlp.down_proj", cfg.intermediate_size,
                                              cfg.hidden_size, false, lw.down_proj, b_d);
                    !st.ok()) {
                    return st;
                }
                stats_.active_decode_weight_bytes += b_g + b_u + b_d;
            } else {
                max_in_features = std::max(max_in_features, cfg.moe_intermediate_size);
                if (auto st = add_float_slice(lp + ".mlp.gate.weight", lw.moe_router_w);
                    !st.ok()) {
                    return st;
                }
                stats_.active_decode_weight_bytes += lw.moe_router_w.byte_size;
                lw.experts.resize(cfg.num_experts);
                std::uint64_t per_expert_bytes = 0;
                for (std::uint32_t e = 0; e < cfg.num_experts; ++e) {
                    const std::string ep = lp + ".mlp.experts." + std::to_string(e);
                    std::uint64_t bg = 0, bu = 0, bd = 0;
                    if (auto st = add_gguf_linear(ep + ".gate_proj", cfg.hidden_size,
                                                  cfg.moe_intermediate_size, false,
                                                  lw.experts[e].gate_proj, bg);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = add_gguf_linear(ep + ".up_proj", cfg.hidden_size,
                                                  cfg.moe_intermediate_size, false,
                                                  lw.experts[e].up_proj, bu);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = add_gguf_linear(ep + ".down_proj", cfg.moe_intermediate_size,
                                                  cfg.hidden_size, false,
                                                  lw.experts[e].down_proj, bd);
                        !st.ok()) {
                        return st;
                    }
                    if (e == 0) {
                        per_expert_bytes = bg + bu + bd;
                    }
                }
                stats_.active_decode_weight_bytes +=
                    per_expert_bytes * cfg.num_experts_per_tok;

                if (cfg.shared_expert_intermediate_size > 0) {
                    max_in_features = std::max(max_in_features,
                                               cfg.shared_expert_intermediate_size);
                    const std::string sp = lp + ".mlp.shared_expert";
                    std::uint64_t sg = 0, su = 0, sd = 0;
                    if (auto st = add_gguf_linear(
                            sp + ".gate_proj", cfg.hidden_size,
                            cfg.shared_expert_intermediate_size, false,
                            lw.shared_expert.gate_proj, sg);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = add_gguf_linear(sp + ".up_proj", cfg.hidden_size,
                                                  cfg.shared_expert_intermediate_size, false,
                                                  lw.shared_expert.up_proj, su);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = add_gguf_linear(sp + ".down_proj",
                                                  cfg.shared_expert_intermediate_size,
                                                  cfg.hidden_size, false,
                                                  lw.shared_expert.down_proj, sd);
                        !st.ok()) {
                        return st;
                    }
                    stats_.active_decode_weight_bytes += sg + su + sd;
                    if (loader.find_tensor(lp + ".mlp.shared_expert_gate.weight") != nullptr) {
                        if (auto st = add_float_slice(lp + ".mlp.shared_expert_gate.weight",
                                                      lw.shared_expert_gate_w);
                            !st.ok()) {
                            return st;
                        }
                        stats_.active_decode_weight_bytes += lw.shared_expert_gate_w.byte_size;
                    }
                }
            }
        }

        max_batch_tokens = std::max(8U, max_batch_tokens);
        prealloc_qx_.reserve_for(max_batch_tokens, max_in_features, cfg.group_size);
        prealloc_sampler_.reserve(cfg.vocab_size);
        speculative_probabilities_.resize(static_cast<std::size_t>(7U) * cfg.vocab_size);
        speculative_history_.resize(std::max(opts_.max_seq_len, max_batch_tokens + 64U) + 8U);
        for (std::uint32_t i = 0; i < speculative_snapshots_.size(); ++i) {
            speculative_snapshots_[i] = {SpeculativeDistribution::kMagic,
                SpeculativeDistribution::Cpu, cfg.vocab_size,
                speculative_probabilities_.data() + static_cast<std::size_t>(i) * cfg.vocab_size,
                nullptr};
        }
        prealloc_router_probs_.resize(
            static_cast<std::size_t>(max_batch_tokens) *
            std::max<std::uint32_t>(1, cfg.num_experts));

        const std::uint32_t half_dim = cfg.head_dim / 2;
        prealloc_inv_freq_.resize(half_dim);
        for (std::uint32_t d = 0; d < half_dim; ++d) {
            prealloc_inv_freq_[d] =
                1.0f / std::pow(cfg.rope_theta, static_cast<float>(2U * d) / cfg.head_dim);
        }
        cached_rope_theta_ = cfg.rope_theta;

        const std::uint32_t max_seqs = std::max<std::uint32_t>(1U, opts_.max_seqs);
        const std::uint32_t max_seq_len =
            std::max<std::uint32_t>(opts_.max_seq_len, max_batch_tokens + 64U);
        const std::uint32_t max_blocks_per_seq =
            (max_seq_len + core::kKvBlockTokens - 1U) / core::kKvBlockTokens;
        const std::uint32_t t0_cap =
            (opts_.kv_tier.tier0_kv_blocks_cap > 0U)
                ? opts_.kv_tier.tier0_kv_blocks_cap
                : (max_seqs * max_blocks_per_seq);
        if ((opts_.kv_quant == core::KvCacheQuant::K8V4 ||
             opts_.kv_quant == core::KvCacheQuant::Q4_0) &&
            (cfg.head_dim % core::kKvQ4BlockElems) != 0U) {
            return core::Status::InvalidArgument(
                "K8V4/Q4_0 KV cache requires head_dim to be a multiple of 32");
        }
        if (auto st = tiered_kv_.initialize(
                opts_.kv_tier, cfg.num_hidden_layers, cfg.num_key_value_heads,
                cfg.num_attention_heads, cfg.head_dim, core::kKvBlockTokens, max_seqs,
                max_blocks_per_seq, sizeof(float), t0_cap, opts_.kv_quant);
            !st.ok()) {
            return st;
        }
        cpu_kv_k_bytes_pool_.clear();
        cpu_kv_v_bytes_pool_.clear();
        cpu_kv_k_block_bytes_ = 0;
        cpu_kv_v_block_bytes_ = 0;
        cpu_kv_pool_slots_per_layer_ = 0;
        if (opts_.kv_quant == core::KvCacheQuant::K8V4 ||
            opts_.kv_quant == core::KvCacheQuant::Q4_0) {
            const std::uint32_t slots =
                tiered_kv_.active ? tiered_kv_.total_phys_slots
                                  : (max_seqs * max_blocks_per_seq + 8U);
            cpu_kv_pool_slots_per_layer_ = slots;
            cpu_kv_k_block_bytes_ = core::kv_block_k_bytes(
                core::kKvBlockTokens, cfg.num_key_value_heads, cfg.head_dim,
                sizeof(std::uint16_t), opts_.kv_quant);
            cpu_kv_v_block_bytes_ = core::kv_block_v_bytes(
                core::kKvBlockTokens, cfg.num_key_value_heads, cfg.head_dim,
                sizeof(std::uint16_t), opts_.kv_quant);
            const std::size_t total_slots =
                static_cast<std::size_t>(cfg.num_hidden_layers) * slots;
            cpu_kv_k_bytes_pool_.assign(total_slots * cpu_kv_k_block_bytes_, 0U);
            cpu_kv_v_bytes_pool_.assign(total_slots * cpu_kv_v_block_bytes_, 0U);
            cpu_k8v4_v_tmp_.assign(cfg.head_dim, 0.0f);
        } else if (tiered_kv_.active) {
            const std::size_t blk_floats =
                static_cast<std::size_t>(core::kKvBlockTokens) * cfg.num_key_value_heads *
                cfg.head_dim;
            cpu_kv_half_block_floats_ = blk_floats;
            const std::size_t total_pool_floats =
                static_cast<std::size_t>(cfg.num_hidden_layers) *
                tiered_kv_.total_phys_slots * blk_floats;
            cpu_kv_k_pool_.assign(total_pool_floats, 0.0f);
            cpu_kv_v_pool_.assign(total_pool_floats, 0.0f);
            if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8) {
                mode_b_q_sum_.assign(cfg.num_attention_heads, 0.0f);
                mode_b_q_pos_.assign(
                    static_cast<std::size_t>(cfg.num_attention_heads) * cfg.head_dim, 0.0f);
                mode_b_q_neg_.assign(
                    static_cast<std::size_t>(cfg.num_attention_heads) * cfg.head_dim, 0.0f);
            }
        }
        return core::Status::Ok();
    }

    const core::ModelWeightHandles& model_weights() const noexcept override { return handles_; }
    WeightMemoryStats weight_stats() const noexcept override { return stats_; }

    core::Status embedding_lookup(const core::DeviceSlice& embed_table,
                                  const std::int32_t* token_ids,
                                  void* out_hidden,
                                  std::uint32_t num_tokens,
                                  std::uint32_t hidden_size) override {
        if (tiered_kv_.active) {
            ++tiered_kv_.step_id;
            cur_layer_idx_ = 0;
            kv_ensured_this_step_ = false;
        } else if (opts_.kv_quant == core::KvCacheQuant::K8V4 ||
                   opts_.kv_quant == core::KvCacheQuant::Q4_0) {
            cur_layer_idx_ = 0;
        }
        if (gguf_embed_ && embed_table.ptr == gguf_embed_.get()) {
            auto* dst = static_cast<float*>(out_hidden);
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                const std::int32_t tid = token_ids[t];
                if (tid < 0 || static_cast<std::uint32_t>(tid) >= gguf_embed_->vocab) {
                    return core::Status::InvalidArgument("Token ID out of embedding range");
                }
                const std::uint8_t* row = gguf_embed_->data +
                                          static_cast<std::size_t>(tid) *
                                              gguf_embed_->row_stride_bytes;
                float* out_row = dst + static_cast<std::size_t>(t) * hidden_size;
                if (gguf_embed_->type == core::GgmlType::F16) {
                    fp16_row_to_f32(reinterpret_cast<const std::uint16_t*>(row), out_row,
                                    hidden_size);
                } else if (!core::dequantize_row(gguf_embed_->type, row, out_row, hidden_size)) {
                    return core::Status::InternalError("GGUF embedding dequantisation failed");
                }
            }
            return core::Status::Ok();
        }
        const auto* table = static_cast<const std::uint16_t*>(embed_table.ptr);
        auto* dst = static_cast<float*>(out_hidden);
        const std::size_t vocab = embed_table.byte_size / (sizeof(std::uint16_t) * hidden_size);
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            const std::int32_t tid = token_ids[t];
            if (tid < 0 || static_cast<std::size_t>(tid) >= vocab) {
                return core::Status::InvalidArgument("Token ID out of embedding range");
            }
            fp16_row_to_f32(table + static_cast<std::size_t>(tid) * hidden_size,
                            dst + static_cast<std::size_t>(t) * hidden_size, hidden_size);
        }
        return core::Status::Ok();
    }


    core::Status export_residual_f16(const void* residual, void* dst_host,
                                     std::uint32_t num_tokens,
                                     std::uint32_t hidden_size) override {
        if (!residual || !dst_host || num_tokens == 0U || hidden_size == 0U) {
            return core::Status::InvalidArgument("Invalid CPU split export args");
        }
        // CPU activations are FP32; the wire format is row-major FP16.
        const auto* src = static_cast<const float*>(residual);
        auto* dst = static_cast<std::uint16_t*>(dst_host);
        const std::size_t n = static_cast<std::size_t>(num_tokens) * hidden_size;
        for (std::size_t i = 0; i < n; ++i) dst[i] = f32_to_fp16_bits(src[i]);
        return core::Status::Ok();
    }

    core::Status import_residual_f16(const void* src_host, void* hidden, void* residual,
                                     std::uint32_t num_tokens,
                                     std::uint32_t hidden_size) override {
        if (!src_host || !hidden || !residual || num_tokens == 0U || hidden_size == 0U) {
            return core::Status::InvalidArgument("Invalid CPU split import args");
        }
        const auto* src = static_cast<const std::uint16_t*>(src_host);
        auto* h = static_cast<float*>(hidden);
        auto* r = static_cast<float*>(residual);
        const std::size_t n = static_cast<std::size_t>(num_tokens) * hidden_size;
        // Both entry points get the same values: layer 0 must start from the
        // embedding-equivalent state exactly once.
        for (std::size_t i = 0; i < n; ++i) {
            const float v = fp16_bits_to_f32(src[i]);
            h[i] = v;
            r[i] = v;
        }
        return core::Status::Ok();
    }

    bool supports_int8_codec() const noexcept override { return true; }

    core::Status export_residual_int8(const void* residual, void* dst_wire,
                                      std::uint32_t num_tokens,
                                      std::uint32_t hidden_size) override {
        if (!residual || !dst_wire || num_tokens == 0U || hidden_size == 0U ||
            split_codec_scratch_.size() <
                static_cast<std::size_t>(num_tokens) * hidden_size) {
            return core::Status::InvalidArgument("Invalid CPU INT8 split export args");
        }
        if (auto st = export_residual_f16(residual, split_codec_scratch_.data(), num_tokens,
                                          hidden_size);
            !st.ok()) {
            return st;
        }
        if (!core::encode_activation_int8(split_codec_scratch_.data(), num_tokens, hidden_size,
                                          static_cast<std::uint8_t*>(dst_wire))) {
            return core::Status::InvalidArgument("CPU INT8 encode failed");
        }
        return core::Status::Ok();
    }

    core::Status import_residual_int8(const void* src_wire, void* hidden, void* residual,
                                      std::uint32_t num_tokens,
                                      std::uint32_t hidden_size) override {
        if (!src_wire || !hidden || !residual || num_tokens == 0U || hidden_size == 0U ||
            split_codec_scratch_.size() <
                static_cast<std::size_t>(num_tokens) * hidden_size) {
            return core::Status::InvalidArgument("Invalid CPU INT8 split import args");
        }
        if (!core::decode_activation_int8(static_cast<const std::uint8_t*>(src_wire), num_tokens,
                                          hidden_size, split_codec_scratch_.data())) {
            return core::Status::InvalidArgument("CPU INT8 decode failed");
        }
        return import_residual_f16(split_codec_scratch_.data(), hidden, residual, num_tokens,
                                   hidden_size);
    }

    core::Status rmsnorm_residual(const void* x_ptr,
                                  void* residual_io_ptr,
                                  const core::DeviceSlice& weight,
                                  void* out_ptr,
                                  float eps,
                                  std::uint32_t rows,
                                  std::uint32_t hidden_size) override {
        const auto* x = static_cast<const float*>(x_ptr);
        auto* res = static_cast<float*>(residual_io_ptr);
        const auto* w = static_cast<const float*>(weight.ptr);
        auto* out = static_cast<float*>(out_ptr);

        for (std::uint32_t r = 0; r < rows; ++r) {
            const std::size_t base = static_cast<std::size_t>(r) * hidden_size;
            double ss = 0.0;
            if (res) {
                for (std::uint32_t c = 0; c < hidden_size; ++c) {
                    const float v = res[base + c] + x[base + c];
                    res[base + c] = v;
                    ss += static_cast<double>(v) * static_cast<double>(v);
                }
                const float inv_rms = static_cast<float>(
                    1.0 / std::sqrt(ss / static_cast<double>(hidden_size) + eps));
                for (std::uint32_t c = 0; c < hidden_size; ++c) {
                    out[base + c] = res[base + c] * inv_rms * w[c];
                }
            } else {
                for (std::uint32_t c = 0; c < hidden_size; ++c) {
                    const float v = x[base + c];
                    ss += static_cast<double>(v) * static_cast<double>(v);
                }
                const float inv_rms = static_cast<float>(
                    1.0 / std::sqrt(ss / static_cast<double>(hidden_size) + eps));
                for (std::uint32_t c = 0; c < hidden_size; ++c) {
                    out[base + c] = x[base + c] * inv_rms * w[c];
                }
            }
        }
        return core::Status::Ok();
    }

    core::Status linear_quant(const void* x_ptr,
                              const core::QuantLinearHandle& weight,
                              void* out_ptr,
                              std::uint32_t batch_rows) override {
        if (weight.layout != core::QuantLinearLayout::W4A8) {
            const auto* gw = static_cast<const CpuGgufLinearWeight*>(weight.impl);
            if (!gw) {
                return core::Status::InvalidArgument("Null CpuGgufLinearWeight handle");
            }
            const auto* x = static_cast<const float*>(x_ptr);
            auto* y = static_cast<float*>(out_ptr);
            const std::size_t approx_work =
                static_cast<std::size_t>(batch_rows) * gw->out_features * gw->in_features;
            if (active_threads_ <= 1 || gw->out_features <= 64 || approx_work <= 32768ULL) {
                if (!cpu_gguf_linear_gemv(*gw, x, y, batch_rows, 0, gw->out_features)) {
                    return core::Status::InternalError("GGUF linear GEMV failed");
                }
                return core::Status::Ok();
            }
            team_->parallel_for(gw->out_features, [&](std::size_t r0, std::size_t r1) {
                (void)cpu_gguf_linear_gemv(*gw, x, y, batch_rows,
                                           static_cast<std::uint32_t>(r0),
                                           static_cast<std::uint32_t>(r1));
            });
            return core::Status::Ok();
        }
        const auto* qw = static_cast<const CpuQuantLinearWeight*>(weight.impl);
        if (!qw) {
            return core::Status::InvalidArgument("Null CpuQuantLinearWeight handle");
        }
        const auto* x = static_cast<const float*>(x_ptr);
        auto* y = static_cast<float*>(out_ptr);
        const std::uint8_t* qz_ptr = qw->qzeros.empty() ? nullptr : qw->qzeros.data();
        const float* bias_ptr = qw->bias.empty() ? nullptr : qw->bias.data();

        prepare_w4a8_activations(x, batch_rows, qw->in_features, qw->group_size, prealloc_qx_);
        const std::size_t approx_work_bytes =
            static_cast<std::size_t>(batch_rows) * qw->packed_w.size();
        if (active_threads_ <= 1 || qw->out_features <= 64 || approx_work_bytes <= 98304ULL) {
            group_int4_w4a8_gemm_dispatch(
                topo_.isa, qw->packed_w.data(), qw->scales_f16.data(), qz_ptr, qw->zero_mode,
                bias_ptr, prealloc_qx_, y, qw->out_features, 0, qw->out_features,
                qw->weight_row_stride_bytes, qw->scale_row_stride_elems);
            return core::Status::Ok();
        }
        team_->parallel_for(qw->out_features, [&](std::size_t r0, std::size_t r1) {
            group_int4_w4a8_gemm_dispatch(
                topo_.isa, qw->packed_w.data(), qw->scales_f16.data(), qz_ptr, qw->zero_mode,
                bias_ptr, prealloc_qx_, y, qw->out_features, static_cast<std::uint32_t>(r0),
                static_cast<std::uint32_t>(r1), qw->weight_row_stride_bytes,
                qw->scale_row_stride_elems);
        });
        return core::Status::Ok();
    }

    core::Status inject_token_embeddings(const float* features,
                                         const std::int32_t* rows,
                                         std::uint32_t num_rows,
                                         void* hidden,
                                         std::uint32_t hidden_size) override {
        if (!features || !rows || !hidden || hidden_size == 0) {
            return core::Status::InvalidArgument("Invalid CPU embedding injection args");
        }
        auto* dst = static_cast<float*>(hidden);
        for (std::uint32_t r = 0; r < num_rows; ++r) {
            const std::int32_t row = rows[r];
            if (row < 0) return core::Status::InvalidArgument("Negative vision token row");
            std::memcpy(dst + static_cast<std::size_t>(row) * hidden_size,
                        features + static_cast<std::size_t>(r) * hidden_size,
                        static_cast<std::size_t>(hidden_size) * sizeof(float));
        }
        return core::Status::Ok();
    }

    core::Status qk_norm_rope_and_append_kv(void* q_buf_ptr,
                                            void* k_buf_ptr,
                                            const void* v_buf_ptr,
                                            const core::DeviceSlice& q_norm_w,
                                            const core::DeviceSlice& k_norm_w,
                                            void* kv_cache_k_ptr,
                                            void* kv_cache_v_ptr,
                                            const std::int32_t* block_table,
                                            const std::int32_t* positions,
                                            const std::int32_t* token_seq_slots,
                                            std::uint32_t num_tokens,
                                            std::uint32_t num_q_heads,
                                            std::uint32_t num_kv_heads,
                                            std::uint32_t head_dim,
                                            std::uint32_t block_size,
                                            std::uint32_t max_blocks_per_seq,
                                            float rope_theta,
                                            float rms_eps,
                                            const float* rope_inv_freq = nullptr) override {
        return qk_norm_rope_impl(q_buf_ptr, k_buf_ptr, v_buf_ptr, q_norm_w, k_norm_w,
                                 kv_cache_k_ptr, kv_cache_v_ptr, block_table, positions,
                                 token_seq_slots, num_tokens, num_q_heads, num_kv_heads, head_dim,
                                 block_size, max_blocks_per_seq, rope_theta, rms_eps,
                                 rope_inv_freq, nullptr, nullptr, nullptr, 16U, 24U);
    }

    core::Status qk_norm_rope_and_append_kv_mrope(
        void* q_buf_ptr, void* k_buf_ptr, const void* v_buf_ptr, const core::DeviceSlice& q_norm_w,
        const core::DeviceSlice& k_norm_w, void* kv_cache_k_ptr, void* kv_cache_v_ptr,
        const std::int32_t* block_table, const std::int32_t* positions,
        const std::int32_t* token_seq_slots, std::uint32_t num_tokens,
        std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
        std::uint32_t block_size, std::uint32_t max_blocks_per_seq, float rope_theta,
        float rms_eps, const float* rope_inv_freq, const std::int32_t* positions_t,
        const std::int32_t* positions_h, const std::int32_t* positions_w,
        std::uint32_t mrope_s0, std::uint32_t mrope_s1) override {
        return qk_norm_rope_impl(q_buf_ptr, k_buf_ptr, v_buf_ptr, q_norm_w, k_norm_w,
                                 kv_cache_k_ptr, kv_cache_v_ptr, block_table, positions,
                                 token_seq_slots, num_tokens, num_q_heads, num_kv_heads, head_dim,
                                 block_size, max_blocks_per_seq, rope_theta, rms_eps,
                                 rope_inv_freq, positions_t, positions_h, positions_w, mrope_s0,
                                 mrope_s1);
    }

    core::Status qk_norm_rope_impl(void* q_buf_ptr,
                                   void* k_buf_ptr,
                                   const void* v_buf_ptr,
                                   const core::DeviceSlice& q_norm_w,
                                   const core::DeviceSlice& k_norm_w,
                                   void* kv_cache_k_ptr,
                                   void* kv_cache_v_ptr,
                                   const std::int32_t* block_table,
                                   const std::int32_t* positions,
                                   const std::int32_t* token_seq_slots,
                                   std::uint32_t num_tokens,
                                   std::uint32_t num_q_heads,
                                   std::uint32_t num_kv_heads,
                                   std::uint32_t head_dim,
                                   std::uint32_t block_size,
                                   std::uint32_t max_blocks_per_seq,
                                   float rope_theta,
                                   float rms_eps,
                                   const float* rope_inv_freq,
                                   const std::int32_t* mrope_t,
                                   const std::int32_t* mrope_h,
                                   const std::int32_t* mrope_w,
                                   std::uint32_t mrope_s0,
                                   std::uint32_t mrope_s1) {
        auto* q_buf = static_cast<float*>(q_buf_ptr);
        auto* k_buf = static_cast<float*>(k_buf_ptr);
        const auto* v_buf = static_cast<const float*>(v_buf_ptr);
        const auto* q_nw = static_cast<const float*>(q_norm_w.ptr);
        const auto* k_nw = static_cast<const float*>(k_norm_w.ptr);
        auto* kc = static_cast<float*>(kv_cache_k_ptr);
        auto* vc = static_cast<float*>(kv_cache_v_ptr);

        const std::uint32_t q_dim = num_q_heads * head_dim;
        const std::uint32_t kv_dim = num_kv_heads * head_dim;
        const std::uint32_t half_dim = head_dim / 2;
        const bool use_prealloc_freq =
            rope_inv_freq == nullptr && half_dim == prealloc_inv_freq_.size() &&
            rope_theta == cached_rope_theta_;
        // A scaled table from core always wins; otherwise fall back to the cached
        // unscaled frequencies and finally to the inline formula.
        const float* freq_table =
            rope_inv_freq != nullptr ? rope_inv_freq
                                     : (use_prealloc_freq ? prealloc_inv_freq_.data() : nullptr);

        auto apply_head_norm = [&](float* head, const float* norm_w) {
            if (!norm_w) {
                return;
            }
            double ss = 0.0;
            for (std::uint32_t d = 0; d < head_dim; ++d) {
                ss += static_cast<double>(head[d]) * static_cast<double>(head[d]);
            }
            const float inv =
                static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(head_dim) + rms_eps));
            for (std::uint32_t d = 0; d < head_dim; ++d) {
                head[d] = head[d] * inv * norm_w[d];
            }
        };

        auto apply_rope_cached = [&](float* head,
                                     const float* cos_tbl,
                                     const float* sin_tbl,
                                     std::int32_t pos) {
            if (cos_tbl && sin_tbl) {
                for (std::uint32_t d = 0; d < half_dim; ++d) {
                    const float c = cos_tbl[d];
                    const float s = sin_tbl[d];
                    const float x0 = head[d];
                    const float x1 = head[d + half_dim];
                    head[d] = x0 * c - x1 * s;
                    head[d + half_dim] = x1 * c + x0 * s;
                }
            } else {
                for (std::uint32_t d = 0; d < half_dim; ++d) {
                    const float freq =
                        freq_table
                            ? freq_table[d]
                            : (1.0f / std::pow(rope_theta, static_cast<float>(2U * d) / head_dim));
                    const float angle = static_cast<float>(pos) * freq;
                    const float c = std::cos(angle);
                    const float s = std::sin(angle);
                    const float x0 = head[d];
                    const float x1 = head[d + half_dim];
                    head[d] = x0 * c - x1 * s;
                    head[d + half_dim] = x1 * c + x0 * s;
                }
            }
        };

        if (tiered_kv_.active && !kv_ensured_this_step_) {
            const std::uint32_t max_seqs = tiered_kv_.cfg.max_seqs;
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                if (positions[t] == 0) {
                    tiered_kv_.free_sequence(static_cast<std::uint32_t>(token_seq_slots[t]),
                                             [](std::int32_t) {});
                }
            }
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
                const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
                if (seq_slot >= max_seqs) {
                    return core::Status::InvalidArgument("CPU seq_slot out of KV tier bounds");
                }
                const std::uint32_t lb = pos / block_size;
                if (lb >= tiered_kv_.cfg.max_blocks_per_seq) {
                    return core::Status::InvalidArgument("CPU KV block exceeds max_blocks_per_seq");
                }
                const std::size_t row =
                    static_cast<std::size_t>(seq_slot) * tiered_kv_.cfg.max_blocks_per_seq;
                std::int32_t phys = tiered_kv_.logical_to_phys[row + lb];
                if (phys < 0) {
                    if (tiered_kv_.free_phys_top > 0) {
                        phys = tiered_kv_.free_phys_stack[--tiered_kv_.free_phys_top];
                    } else {
                        const std::uint32_t active_blks = lb + 1U;
                        const std::int32_t victim_lb =
                            tiered_kv_.mgr.select_eviction_victim_block(seq_slot, active_blks);
                        if (victim_lb < 0) {
                            return core::Status::NotSupported(
                                "Tier-0 CPU KV pool full with no unpinned eviction victim");
                        }
                        const std::int32_t vphys = tiered_kv_.logical_to_phys[row + victim_lb];
                        const bool is_k8v4 = (opts_.kv_quant == core::KvCacheQuant::K8V4 ||
                              opts_.kv_quant == core::KvCacheQuant::Q4_0);
                        const std::size_t half_floats = cpu_kv_half_block_floats_;
                        for (std::uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
                            if (is_k8v4) {
                                const std::size_t slot_idx =
                                    static_cast<std::size_t>(l) * tiered_kv_.total_phys_slots +
                                    static_cast<std::size_t>(vphys);
                                tiered_kv_.k_ptrs_tmp[l] =
                                    cpu_kv_k_bytes_pool_.data() + slot_idx * cpu_kv_k_block_bytes_;
                                tiered_kv_.v_ptrs_tmp[l] =
                                    cpu_kv_v_bytes_pool_.data() + slot_idx * cpu_kv_v_block_bytes_;
                            } else {
                                const std::size_t off =
                                    (static_cast<std::size_t>(l) * tiered_kv_.total_phys_slots +
                                     static_cast<std::size_t>(vphys)) *
                                    half_floats;
                                tiered_kv_.k_ptrs_tmp[l] = cpu_kv_k_pool_.data() + off;
                                tiered_kv_.v_ptrs_tmp[l] = cpu_kv_v_pool_.data() + off;
                            }
                        }
                        if (auto st = tiered_kv_.mgr.offload_block_from_tier0(
                                seq_slot, static_cast<std::uint32_t>(victim_lb),
                                tiered_kv_.k_ptrs_tmp.data(), tiered_kv_.v_ptrs_tmp.data(),
                                tiered_kv_.step_id);
                            !st.ok()) {
                            return st;
                        }
                        tiered_kv_.logical_to_phys[row + victim_lb] = -1;
                        tiered_kv_.append_block_table[row + victim_lb] = -1;
                        phys = vphys;
                    }
                    tiered_kv_.logical_to_phys[row + lb] = phys;
                    tiered_kv_.append_block_table[row + lb] = phys;
                    tiered_kv_.register_tier0_block(seq_slot, lb, phys, tiered_kv_.step_id);
                } else {
                    tiered_kv_.register_tier0_block(seq_slot, lb, phys, tiered_kv_.step_id);
                }
            }
            if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8 &&
                tiered_kv_.has_offloaded_blocks() && num_tokens == 1U) {
                (void)tiered_kv_.mgr.submit_mode_b_speculative_prefetch(
                    static_cast<std::uint32_t>(token_seq_slots[0]), 0U);
            }
            kv_ensured_this_step_ = true;
        }

        const std::int32_t* active_bt =
            tiered_kv_.active ? tiered_kv_.append_block_table.data() : block_table;
        const std::uint32_t active_bt_stride =
            tiered_kv_.active ? tiered_kv_.cfg.max_blocks_per_seq : max_blocks_per_seq;
        if (tiered_kv_.active && opts_.kv_quant != core::KvCacheQuant::K8V4 &&
            opts_.kv_quant != core::KvCacheQuant::Q4_0) {
            const std::size_t layer_off =
                static_cast<std::size_t>(cur_layer_idx_) * tiered_kv_.total_phys_slots *
                cpu_kv_half_block_floats_;
            kc = cpu_kv_k_pool_.data() + layer_off;
            vc = cpu_kv_v_pool_.data() + layer_off;
        }

        float cos_stack[256];
        float sin_stack[256];

        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            const std::int32_t pos = positions[t];
            const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
            const std::uint32_t logical_blk = static_cast<std::uint32_t>(pos) / block_size;
            const std::uint32_t slot_in_blk = static_cast<std::uint32_t>(pos) % block_size;
            const std::int32_t phys_blk =
                active_bt[static_cast<std::size_t>(seq_slot) * active_bt_stride + logical_blk];
            if (phys_blk < 0) {
                return core::Status::NotFound("Unallocated KV block during append");
            }

            const float* cos_ptr = nullptr;
            const float* sin_ptr = nullptr;
            if (half_dim <= 256) {
                for (std::uint32_t d = 0; d < half_dim; ++d) {
                    const float freq =
                        freq_table
                            ? freq_table[d]
                            : (1.0f / std::pow(rope_theta, static_cast<float>(2U * d) / head_dim));
                    std::int32_t rope_pos = pos;
                    if (mrope_t && mrope_h && mrope_w) {
                        rope_pos = d < mrope_s0
                                       ? mrope_t[t]
                                       : (d < mrope_s0 + mrope_s1 ? mrope_h[t] : mrope_w[t]);
                    }
                    const float angle = static_cast<float>(rope_pos) * freq;
                    cos_stack[d] = std::cos(angle);
                    sin_stack[d] = std::sin(angle);
                }
                cos_ptr = cos_stack;
                sin_ptr = sin_stack;
            }

            float* q_tok = q_buf + static_cast<std::size_t>(t) * q_dim;
            for (std::uint32_t h = 0; h < num_q_heads; ++h) {
                float* q_head = q_tok + static_cast<std::size_t>(h) * head_dim;
                apply_head_norm(q_head, q_nw);
                apply_rope_cached(q_head, cos_ptr, sin_ptr, pos);
            }

            float* k_tok = k_buf + static_cast<std::size_t>(t) * kv_dim;
            const float* v_tok = v_buf + static_cast<std::size_t>(t) * kv_dim;
            const std::size_t kv_dst_base =
                (static_cast<std::size_t>(phys_blk) * block_size + slot_in_blk) * kv_dim;

            for (std::uint32_t kh = 0; kh < num_kv_heads; ++kh) {
                float* k_head = k_tok + static_cast<std::size_t>(kh) * head_dim;
                apply_head_norm(k_head, k_nw);
                apply_rope_cached(k_head, cos_ptr, sin_ptr, pos);
                if (opts_.kv_quant == core::KvCacheQuant::K8V4 ||
                    opts_.kv_quant == core::KvCacheQuant::Q4_0) {
                    const std::size_t slot_idx =
                        static_cast<std::size_t>(cur_layer_idx_) * cpu_kv_pool_slots_per_layer_ +
                        static_cast<std::size_t>(phys_blk);
                    std::uint8_t* k_blk =
                        cpu_kv_k_bytes_pool_.data() + slot_idx * cpu_kv_k_block_bytes_;
                    std::uint8_t* v_blk =
                        cpu_kv_v_bytes_pool_.data() + slot_idx * cpu_kv_v_block_bytes_;
                    if (opts_.kv_quant == core::KvCacheQuant::Q4_0) {
                        float tmp_k[512];
                        float tmp_v[512];
                        std::vector<float> heap_k, heap_v;
                        float* rk = tmp_k;
                        float* rv = tmp_v;
                        if (head_dim > 512U) {
                            heap_k.resize(head_dim);
                            heap_v.resize(head_dim);
                            rk = heap_k.data();
                            rv = heap_v.data();
                        }
                        std::memcpy(rk, k_head, head_dim * sizeof(float));
                        std::memcpy(rv, v_tok + static_cast<std::size_t>(kh) * head_dim,
                                    head_dim * sizeof(float));
                        core::kv_apply_hadamard_r(rk, head_dim);
                        core::kv_apply_hadamard_r(rv, head_dim);
                        core::kv_q4_write_head(k_blk, num_kv_heads, head_dim, slot_in_blk, kh, rk);
                        core::kv_q4_write_head(v_blk, num_kv_heads, head_dim, slot_in_blk, kh, rv);
                    } else {
                        core::kv_q8_write_head(k_blk, block_size, num_kv_heads, head_dim,
                                               slot_in_blk, kh, k_head);
                        core::kv_q4_write_head(v_blk, num_kv_heads, head_dim, slot_in_blk, kh,
                                               v_tok + static_cast<std::size_t>(kh) * head_dim);
                    }
                } else {
                    std::memcpy(kc + kv_dst_base + static_cast<std::size_t>(kh) * head_dim, k_head,
                                head_dim * sizeof(float));
                    std::memcpy(vc + kv_dst_base + static_cast<std::size_t>(kh) * head_dim,
                                v_tok + static_cast<std::size_t>(kh) * head_dim,
                                head_dim * sizeof(float));
                }
            }
        }
        return core::Status::Ok();
    }

    core::Status paged_attention(const void* q_buf_ptr,
                                 const void* kv_cache_k_ptr,
                                 const void* kv_cache_v_ptr,
                                 const std::int32_t* block_table,
                                 const std::int32_t* seq_lens,
                                 const std::int32_t* positions,
                                 const std::int32_t* token_seq_slots,
                                 void* attn_out_ptr,
                                 std::uint32_t num_tokens,
                                 std::uint32_t num_q_heads,
                                 std::uint32_t num_kv_heads,
                                 std::uint32_t head_dim,
                                 std::uint32_t block_size,
                                 std::uint32_t max_blocks_per_seq) override {
        const auto* q_buf = static_cast<const float*>(q_buf_ptr);
        const auto* kc = static_cast<const float*>(kv_cache_k_ptr);
        const auto* vc = static_cast<const float*>(kv_cache_v_ptr);
        auto* out_buf = static_cast<float*>(attn_out_ptr);

        const std::int32_t* active_bt = block_table;
        const std::int32_t* active_seq_lens = seq_lens;
        std::uint32_t active_bt_stride = max_blocks_per_seq;

        if (tiered_kv_.active) {
            const std::size_t layer_off =
                static_cast<std::size_t>(cur_layer_idx_) * tiered_kv_.total_phys_slots *
                cpu_kv_half_block_floats_;
            kc = cpu_kv_k_pool_.data() + layer_off;
            vc = cpu_kv_v_pool_.data() + layer_off;
            float* kc_mut = cpu_kv_k_pool_.data() + layer_off;
            float* vc_mut = cpu_kv_v_pool_.data() + layer_off;

            if (!tiered_kv_.has_offloaded_blocks()) {
                active_bt = tiered_kv_.append_block_table.data();
                active_bt_stride = tiered_kv_.cfg.max_blocks_per_seq;
            } else if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8) {
                const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[0]);
                const std::uint32_t pos_last =
                    static_cast<std::uint32_t>(positions[num_tokens - 1U]);
                const std::uint32_t true_seq_len = std::min<std::uint32_t>(
                    static_cast<std::uint32_t>(seq_lens[seq_slot]), pos_last + 1U);
                const std::uint32_t total_blks = (true_seq_len + block_size - 1U) / block_size;
                for (std::uint32_t s = 0; s < tiered_kv_.stage_slots_total; ++s) {
                    const std::size_t phys_s =
                        static_cast<std::size_t>(tiered_kv_.stage_phys_slots[s]);
                    tiered_kv_.stage_k_ptrs_tmp[s] = kc_mut + phys_s * cpu_kv_half_block_floats_;
                    tiered_kv_.stage_v_ptrs_tmp[s] = vc_mut + phys_s * cpu_kv_half_block_floats_;
                }
                const std::uint32_t query_rows = num_tokens <= 8U ? num_tokens : 1U;
                const float* q_rep = query_rows > 1U ? q_buf :
                    q_buf + static_cast<std::size_t>(num_tokens - 1U) * num_q_heads * head_dim;
                const std::uint32_t end_lb =
                    std::min(total_blks, tiered_kv_.cfg.max_blocks_per_seq);
                const float* ext_scores = nullptr;
                const std::uint8_t* layer_meta =
                    tiered_kv_.mgr.layer_page_meta_ptr(cur_layer_idx_);
                const std::size_t meta_stride = tiered_kv_.mgr.page_meta_bytes_per_block();
                if (query_rows == 1U && layer_meta && meta_stride > 0U && end_lb > 0U) {
                    const auto t_sc0 = std::chrono::steady_clock::now();
                    prepare_mode_b_query_split(q_rep, num_q_heads, head_dim,
                                               mode_b_q_sum_.data(), mode_b_q_pos_.data(),
                                               mode_b_q_neg_.data());
                    const std::uint8_t* seq_meta =
                        layer_meta + static_cast<std::size_t>(seq_slot) *
                                         tiered_kv_.cfg.max_blocks_per_seq * meta_stride;
                    float* scores_out = tiered_kv_.mode_b_lb_scores_tmp.data();
                    const std::size_t chunk = std::max<std::size_t>(
                        32U, ((end_lb / (std::max<std::uint32_t>(1U, active_threads_) * 2U)) +
                              15U) &
                                 ~std::size_t(15U));
                    team_->parallel_for(
                        end_lb,
                        [&](std::size_t b0, std::size_t e0) {
                            score_mode_b_metadata_simd_range(
                                topo_.isa, seq_meta, meta_stride, static_cast<std::uint32_t>(b0),
                                static_cast<std::uint32_t>(e0), mode_b_q_sum_.data(),
                                mode_b_q_pos_.data(), mode_b_q_neg_.data(), num_q_heads,
                                num_kv_heads, head_dim, scores_out);
                        },
                        chunk);
                    tiered_kv_.mgr.record_external_score_ns(static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t_sc0)
                            .count()));
                    ext_scores = scores_out;
                }
                std::uint32_t topk_cnt = 0;
                std::uint32_t dirty_cnt = 0;
                if (auto st = tiered_kv_.mgr.resolve_mode_b_layer_cached(
                        seq_slot, cur_layer_idx_, total_blks, q_rep, num_q_heads,
                        tiered_kv_.stage_k_ptrs_tmp.data(), tiered_kv_.stage_v_ptrs_tmp.data(),
                        tiered_kv_.selected_lbs_tmp.data(), topk_cnt, nullptr, dirty_cnt,
                        ext_scores, query_rows);
                    !st.ok()) {
                    return st;
                }
                (void)tiered_kv_.build_mode_b_compact_table_from_slots(
                    seq_slot, true_seq_len, block_size, tiered_kv_.selected_lbs_tmp.data(),
                    topk_cnt);
                active_bt = tiered_kv_.compact_block_table.data();
                active_seq_lens = tiered_kv_.compact_seq_lens.data();
                active_bt_stride = tiered_kv_.compact_max_blocks;
            } else {
                // Mode A lossless restore + layer-ahead async prefetch (L -> L+1).
                const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[0]);
                const std::uint32_t true_seq_len = std::min<std::uint32_t>(
                    static_cast<std::uint32_t>(seq_lens[seq_slot]),
                    static_cast<std::uint32_t>(positions[0]) + 1U);
                const std::uint32_t total_blks = (true_seq_len + block_size - 1U) / block_size;
                const std::size_t row_l =
                    static_cast<std::size_t>(seq_slot) * tiered_kv_.cfg.max_blocks_per_seq;
                const std::size_t row_c =
                    static_cast<std::size_t>(seq_slot) * tiered_kv_.compact_max_blocks;

                tiered_kv_.restore_lbs_tmp.clear();
                for (std::uint32_t lb = 0; lb < total_blks; ++lb) {
                    if (tiered_kv_.logical_to_phys[row_l + lb] < 0 &&
                        tiered_kv_.mgr.block_tier(seq_slot, lb) != core::KvResidencyTier::Unallocated) {
                        tiered_kv_.restore_lbs_tmp.push_back(lb);
                    }
                }
                const std::uint32_t bank = cur_layer_idx_ & 1U;
                if (!tiered_kv_.restore_lbs_tmp.empty()) {
                    if (cur_layer_idx_ + 1U < cfg_.num_hidden_layers) {
                        if (auto st = tiered_kv_.mgr.submit_layer_restore_prefetch(
                                seq_slot, cur_layer_idx_ + 1U, tiered_kv_.restore_lbs_tmp.data(),
                                tiered_kv_.restore_lbs_tmp.size(), (cur_layer_idx_ + 1U) & 1U);
                            !st.ok()) {
                            return st;
                        }
                    }
                    const std::size_t bank_base =
                        static_cast<std::size_t>(bank) * tiered_kv_.stage_cap_per_bank;
                    for (std::size_t i = 0; i < tiered_kv_.restore_lbs_tmp.size(); ++i) {
                        const std::size_t phys_s =
                            static_cast<std::size_t>(tiered_kv_.stage_phys_slots[bank_base + i]);
                        if (opts_.kv_quant == core::KvCacheQuant::K8V4 ||
                            opts_.kv_quant == core::KvCacheQuant::Q4_0) {
                            const std::size_t slot_idx =
                                static_cast<std::size_t>(cur_layer_idx_) *
                                    cpu_kv_pool_slots_per_layer_ +
                                phys_s;
                            tiered_kv_.stage_k_ptrs_tmp[i] =
                                cpu_kv_k_bytes_pool_.data() + slot_idx * cpu_kv_k_block_bytes_;
                            tiered_kv_.stage_v_ptrs_tmp[i] =
                                cpu_kv_v_bytes_pool_.data() + slot_idx * cpu_kv_v_block_bytes_;
                        } else {
                            tiered_kv_.stage_k_ptrs_tmp[i] =
                                kc_mut + phys_s * cpu_kv_half_block_floats_;
                            tiered_kv_.stage_v_ptrs_tmp[i] =
                                vc_mut + phys_s * cpu_kv_half_block_floats_;
                        }
                    }
                    if (auto st = tiered_kv_.mgr.wait_and_materialize_layer_restore(
                            seq_slot, cur_layer_idx_, tiered_kv_.restore_lbs_tmp.data(),
                            tiered_kv_.restore_lbs_tmp.size(), tiered_kv_.stage_k_ptrs_tmp.data(),
                            tiered_kv_.stage_v_ptrs_tmp.data(), bank);
                        !st.ok()) {
                        return st;
                    }
                }
                const std::size_t bank_base =
                    static_cast<std::size_t>(bank) * tiered_kv_.stage_cap_per_bank;
                std::size_t r_idx = 0;
                for (std::uint32_t lb = 0; lb < total_blks; ++lb) {
                    const std::int32_t p = tiered_kv_.logical_to_phys[row_l + lb];
                    if (p >= 0) {
                        tiered_kv_.compact_block_table[row_c + lb] = p;
                    } else {
                        tiered_kv_.compact_block_table[row_c + lb] =
                            tiered_kv_.stage_phys_slots[bank_base + r_idx++];
                    }
                }
                active_bt = tiered_kv_.compact_block_table.data();
                active_bt_stride = tiered_kv_.compact_max_blocks;
            }
        }

        const std::uint32_t q_dim = num_q_heads * head_dim;
        const std::uint32_t kv_dim = num_kv_heads * head_dim;
        const std::uint32_t gqa_group = num_q_heads / num_kv_heads;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

        auto run_attn_head = [&](std::uint32_t t, std::uint32_t qh) {
            const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
            const std::uint32_t q_pos = static_cast<std::uint32_t>(positions[t]);
            const std::uint32_t visible_true = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(seq_lens[seq_slot]), q_pos + 1U);
            const std::uint32_t active_len = static_cast<std::uint32_t>(active_seq_lens[seq_slot]);
            const std::uint32_t true_len = static_cast<std::uint32_t>(seq_lens[seq_slot]);
            const std::uint32_t hidden_suffix = true_len - visible_true;
            const std::uint32_t max_kv = active_seq_lens == seq_lens ? visible_true :
                (active_len > hidden_suffix ? active_len - hidden_suffix : 0U);
            const std::int32_t* seq_blocks =
                active_bt + static_cast<std::size_t>(seq_slot) * active_bt_stride;

            const float* q_tok = q_buf + static_cast<std::size_t>(t) * q_dim;
            float* out_tok = out_buf + static_cast<std::size_t>(t) * q_dim;
            const std::uint32_t kvh = qh / gqa_group;
            const float* q_head = q_tok + static_cast<std::size_t>(qh) * head_dim;
            float* o_head = out_tok + static_cast<std::size_t>(qh) * head_dim;
            std::fill(o_head, o_head + head_dim, 0.0f);

            // For Q4_0, rotate Q once into the Hadamard space (zero inverse FWHT in loop).
            float q_rot_stack[512];
            std::vector<float> q_rot_heap;
            const float* q_eff = q_head;
            const bool is_q4 = (opts_.kv_quant == core::KvCacheQuant::Q4_0);
            if (is_q4) {
                float* qr = q_rot_stack;
                if (head_dim > 512U) {
                    q_rot_heap.resize(head_dim);
                    qr = q_rot_heap.data();
                }
                std::memcpy(qr, q_head, head_dim * sizeof(float));
                core::kv_apply_hadamard_r(qr, head_dim);
                q_eff = qr;
            }

            // Online FlashAttention-style softmax accumulation requires zero score buffers.
            float m_i = -1e30f;
            float l_i = 0.0f;
            const std::uint32_t num_blks = (max_kv + block_size - 1U) / block_size;
            for (std::uint32_t lb = 0; lb < num_blks; ++lb) {
                const std::int32_t phys_blk = seq_blocks[lb];
                const std::uint32_t p_in_blk_end =
                    std::min<std::uint32_t>(block_size, max_kv - lb * block_size);
                const std::size_t blk_base =
                    static_cast<std::size_t>(phys_blk) * block_size * kv_dim +
                    static_cast<std::size_t>(kvh) * head_dim;

                for (std::uint32_t sb = 0; sb < p_in_blk_end; ++sb) {
                    const std::size_t slot_off = blk_base + static_cast<std::size_t>(sb) * kv_dim;
                    float dot = 0.0f;
                    const float* v_head = nullptr;
                    if (is_q4 || opts_.kv_quant == core::KvCacheQuant::K8V4) {
                        const std::size_t slot_idx =
                            static_cast<std::size_t>(cur_layer_idx_) * cpu_kv_pool_slots_per_layer_ +
                            static_cast<std::size_t>(phys_blk);
                        const std::uint8_t* k_blk =
                            cpu_kv_k_bytes_pool_.data() + slot_idx * cpu_kv_k_block_bytes_;
                        const std::uint8_t* v_blk =
                            cpu_kv_v_bytes_pool_.data() + slot_idx * cpu_kv_v_block_bytes_;
                        dot = is_q4 ? core::kv_q4_dot_head(k_blk, num_kv_heads, head_dim, sb,
                                                           kvh, q_eff)
                                    : core::kv_q8_dot_head(k_blk, block_size, num_kv_heads,
                                                           head_dim, sb, kvh, q_eff);
                        float v_tmp_stack[512];
                        std::vector<float> v_tmp_heap;
                        float* v_dst = v_tmp_stack;
                        if (head_dim > 512U) {
                            v_tmp_heap.resize(head_dim);
                            v_dst = v_tmp_heap.data();
                        }
                        core::kv_q4_dequant_head(v_blk, num_kv_heads, head_dim, sb, kvh, v_dst);
                        v_head = v_dst;
                    } else {
                        const float* k_head = kc + slot_off;
                        v_head = vc + slot_off;
#if defined(__aarch64__) || defined(_M_ARM64)
                        float32x4_t d0 = vdupq_n_f32(0.0f);
                        float32x4_t d1 = vdupq_n_f32(0.0f);
                        std::uint32_t d = 0;
                        for (; d + 8 <= head_dim; d += 8) {
                            d0 = vfmaq_f32(d0, vld1q_f32(q_head + d), vld1q_f32(k_head + d));
                            d1 = vfmaq_f32(d1, vld1q_f32(q_head + d + 4), vld1q_f32(k_head + d + 4));
                        }
                        dot = vaddvq_f32(vaddq_f32(d0, d1));
                        for (; d < head_dim; ++d) {
                            dot += q_head[d] * k_head[d];
                        }
#else
                        for (std::uint32_t d = 0; d < head_dim; ++d) {
                            dot += q_head[d] * k_head[d];
                        }
#endif
                    }
                    const float score = dot * inv_sqrt_d;
                    if (score > m_i) {
                        const float alpha = std::exp(m_i - score);
                        const float p_ij = 1.0f;
                        l_i = l_i * alpha + p_ij;
                        m_i = score;
#if defined(__aarch64__) || defined(_M_ARM64)
                        std::uint32_t d = 0;
                        for (; d + 8 <= head_dim; d += 8) {
                            const float32x4_t o0 = vld1q_f32(o_head + d);
                            const float32x4_t o1 = vld1q_f32(o_head + d + 4);
                            const float32x4_t v0 = vld1q_f32(v_head + d);
                            const float32x4_t v1 = vld1q_f32(v_head + d + 4);
                            vst1q_f32(o_head + d, vaddq_f32(vmulq_n_f32(o0, alpha), v0));
                            vst1q_f32(o_head + d + 4, vaddq_f32(vmulq_n_f32(o1, alpha), v1));
                        }
                        for (; d < head_dim; ++d) {
                            o_head[d] = o_head[d] * alpha + v_head[d];
                        }
#else
                        for (std::uint32_t d = 0; d < head_dim; ++d) {
                            o_head[d] = o_head[d] * alpha + v_head[d];
                        }
#endif
                    } else {
                        const float p_ij = std::exp(score - m_i);
                        l_i += p_ij;
#if defined(__aarch64__) || defined(_M_ARM64)
                        std::uint32_t d = 0;
                        for (; d + 8 <= head_dim; d += 8) {
                            const float32x4_t o0 = vld1q_f32(o_head + d);
                            const float32x4_t o1 = vld1q_f32(o_head + d + 4);
                            vst1q_f32(o_head + d, vfmaq_n_f32(o0, vld1q_f32(v_head + d), p_ij));
                            vst1q_f32(o_head + d + 4,
                                      vfmaq_n_f32(o1, vld1q_f32(v_head + d + 4), p_ij));
                        }
                        for (; d < head_dim; ++d) {
                            o_head[d] += p_ij * v_head[d];
                        }
#else
                        for (std::uint32_t d = 0; d < head_dim; ++d) {
                            o_head[d] += p_ij * v_head[d];
                        }
#endif
                    }
                }
            }
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            for (std::uint32_t d = 0; d < head_dim; ++d) {
                o_head[d] *= inv_l;
            }
            if (is_q4) {
                core::kv_apply_hadamard_rt(o_head, head_dim);
            }
        };

        const std::uint32_t total_tasks = num_tokens * num_q_heads;
        if (active_threads_ <= 1 || total_tasks <= 4 ||
            (num_tokens == 1 && static_cast<std::uint32_t>(positions[0]) < 128)) {
            for (std::uint32_t idx = 0; idx < total_tasks; ++idx) {
                run_attn_head(idx / num_q_heads, idx % num_q_heads);
            }
        } else {
            team_->parallel_for(
                total_tasks,
                [&](std::size_t i0, std::size_t i1) {
                    for (std::size_t idx = i0; idx < i1; ++idx) {
                        const std::uint32_t u = static_cast<std::uint32_t>(idx);
                        run_attn_head(u / num_q_heads, u % num_q_heads);
                    }
                },
                1);
        }
        if (tiered_kv_.active || opts_.kv_quant == core::KvCacheQuant::K8V4 ||
            opts_.kv_quant == core::KvCacheQuant::Q4_0) {
            ++cur_layer_idx_;
        }
        return core::Status::Ok();
    }

    core::Status swiglu(const void* gate_ptr,
                        const void* up_ptr,
                        void* out_ptr,
                        std::uint32_t rows,
                        std::uint32_t inter_dim) override {
        const auto* gate = static_cast<const float*>(gate_ptr);
        const auto* up = static_cast<const float*>(up_ptr);
        auto* out = static_cast<float*>(out_ptr);
        const std::size_t n = static_cast<std::size_t>(rows) * inter_dim;
        for (std::size_t i = 0; i < n; ++i) {
            const float g = gate[i];
            const float silu = g / (1.0f + std::exp(-g));
            out[i] = silu * up[i];
        }
        return core::Status::Ok();
    }

    core::Status add_residual(const void* addend_ptr,
                              void* accum_io_ptr,
                              std::uint32_t count) override {
        const auto* addend = static_cast<const float*>(addend_ptr);
        auto* accum = static_cast<float*>(accum_io_ptr);
        for (std::uint32_t i = 0; i < count; ++i) {
            accum[i] += addend[i];
        }
        return core::Status::Ok();
    }

    core::Status moe_router_topk(const void* hidden_ptr,
                                   const core::DeviceSlice& router_w,
                                   std::int32_t* topk_ids_out,
                                   float* topk_weights_out,
                                   std::uint32_t num_tokens,
                                   std::uint32_t hidden_size,
                                   std::uint32_t num_experts,
                                   std::uint32_t top_k,
                                   bool norm_topk_prob) override {
        const auto* hidden = static_cast<const float*>(hidden_ptr);
        const auto* rw = static_cast<const float*>(router_w.ptr);

        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            const float* h_row = hidden + static_cast<std::size_t>(t) * hidden_size;
            float* probs = prealloc_router_probs_.data() + static_cast<std::size_t>(t) * num_experts;

            float max_logit = -1e30f;
            for (std::uint32_t e = 0; e < num_experts; ++e) {
                const float* rw_row = rw + static_cast<std::size_t>(e) * hidden_size;
                float acc = 0.0f;
                for (std::uint32_t c = 0; c < hidden_size; ++c) {
                    acc += h_row[c] * rw_row[c];
                }
                probs[e] = acc;
                max_logit = std::max(max_logit, acc);
            }

            double sum_exp = 0.0;
            for (std::uint32_t e = 0; e < num_experts; ++e) {
                const double ex = std::exp(static_cast<double>(probs[e] - max_logit));
                probs[e] = static_cast<float>(ex);
                sum_exp += ex;
            }
            const float inv_sum = static_cast<float>(1.0 / sum_exp);
            for (std::uint32_t e = 0; e < num_experts; ++e) {
                probs[e] *= inv_sum;
            }

            std::int32_t* dst_ids = topk_ids_out + static_cast<std::size_t>(t) * top_k;
            float* dst_w = topk_weights_out + static_cast<std::size_t>(t) * top_k;
            float weight_sum = 0.0f;
            for (std::uint32_t k = 0; k < top_k; ++k) {
                std::uint32_t best_e = 0;
                float best_p = -1.0f;
                for (std::uint32_t e = 0; e < num_experts; ++e) {
                    if (probs[e] > best_p) {
                        best_p = probs[e];
                        best_e = e;
                    }
                }
                dst_ids[k] = static_cast<std::int32_t>(best_e);
                dst_w[k] = best_p;
                weight_sum += best_p;
                probs[best_e] = -2.0f; // Exclude already selected expert without allocating.
            }
            if (norm_topk_prob && weight_sum > 0.0f) {
                const float inv_w = 1.0f / weight_sum;
                for (std::uint32_t k = 0; k < top_k; ++k) {
                    dst_w[k] *= inv_w;
                }
            }
        }
        return core::Status::Ok();
    }

    core::Status moe_grouped_forward_and_combine(
        const void* hidden_ptr,
        const std::vector<core::ExpertWeightsHandles>& experts,
        const std::int32_t* topk_ids,
        const float* topk_weights,
        void* expert_gate_scratch,
        void* expert_up_scratch,
        void* expert_out_scratch,
        void* out_accum_ptr,
        std::uint32_t num_tokens,
        std::uint32_t hidden_size,
        std::uint32_t moe_inter_size,
        std::uint32_t top_k) override {
        const auto* hidden = static_cast<const float*>(hidden_ptr);
        auto* gate_buf = static_cast<float*>(expert_gate_scratch);
        auto* up_buf = static_cast<float*>(expert_up_scratch);
        auto* exp_out = static_cast<float*>(expert_out_scratch);
        auto* accum = static_cast<float*>(out_accum_ptr);
        std::fill(accum, accum + static_cast<std::size_t>(num_tokens) * hidden_size, 0.0f);

        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            const float* tok_in = hidden + static_cast<std::size_t>(t) * hidden_size;
            float* tok_accum = accum + static_cast<std::size_t>(t) * hidden_size;
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::int32_t eid = topk_ids[static_cast<std::size_t>(t) * top_k + k];
                if (eid < 0 || static_cast<std::size_t>(eid) >= experts.size()) {
                    return core::Status::InvalidArgument("MoE expert ID out of range");
                }
                const float w_k = topk_weights[static_cast<std::size_t>(t) * top_k + k];
                const auto& ex = experts[static_cast<std::size_t>(eid)];

                if (auto st = linear_quant(tok_in, ex.gate_proj, gate_buf, 1); !st.ok()) {
                    return st;
                }
                if (auto st = linear_quant(tok_in, ex.up_proj, up_buf, 1); !st.ok()) {
                    return st;
                }
                if (auto st = swiglu(gate_buf, up_buf, gate_buf, 1, moe_inter_size); !st.ok()) {
                    return st;
                }
                if (auto st = linear_quant(gate_buf, ex.down_proj, exp_out, 1); !st.ok()) {
                    return st;
                }
                for (std::uint32_t c = 0; c < hidden_size; ++c) {
                    tok_accum[c] += w_k * exp_out[c];
                }
            }
        }
        return core::Status::Ok();
    }

    core::Status moe_shared_expert_add(
        const void* hidden_ptr,
        const core::ExpertWeightsHandles& shared_expert,
        const core::DeviceSlice& shared_expert_gate_w,
        void* shared_gate_scratch,
        void* shared_up_scratch,
        void* shared_out_scratch,
        void* accum_io_ptr,
        std::uint32_t num_tokens,
        std::uint32_t hidden_size,
        std::uint32_t shared_inter_size) override {
        if (auto st = linear_quant(hidden_ptr, shared_expert.gate_proj, shared_gate_scratch, num_tokens);
            !st.ok()) {
            return st;
        }
        if (auto st = linear_quant(hidden_ptr, shared_expert.up_proj, shared_up_scratch, num_tokens);
            !st.ok()) {
            return st;
        }
        if (auto st = swiglu(shared_gate_scratch, shared_up_scratch, shared_gate_scratch, num_tokens,
                             shared_inter_size);
            !st.ok()) {
            return st;
        }
        if (auto st = linear_quant(shared_gate_scratch, shared_expert.down_proj, shared_out_scratch,
                                   num_tokens);
            !st.ok()) {
            return st;
        }

        const auto* hidden = static_cast<const float*>(hidden_ptr);
        const auto* sh_out = static_cast<const float*>(shared_out_scratch);
        const auto* gate_w = static_cast<const float*>(shared_expert_gate_w.ptr);
        auto* accum = static_cast<float*>(accum_io_ptr);

        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            float scale = 1.0f;
            if (gate_w) {
                const float* h_row = hidden + static_cast<std::size_t>(t) * hidden_size;
                float logit = 0.0f;
                for (std::uint32_t c = 0; c < hidden_size; ++c) {
                    logit += h_row[c] * gate_w[c];
                }
                scale = 1.0f / (1.0f + std::exp(-logit));
            }
            float* dst = accum + static_cast<std::size_t>(t) * hidden_size;
            const float* src = sh_out + static_cast<std::size_t>(t) * hidden_size;
            for (std::uint32_t c = 0; c < hidden_size; ++c) {
                dst[c] += scale * src[c];
            }
        }
        return core::Status::Ok();
    }

    core::Status gather_rows(const void* src_ptr,
                             const std::int32_t* row_indices,
                             void* dst_ptr,
                             std::uint32_t num_rows,
                             std::uint32_t row_elems) override {
        const auto* src = static_cast<const float*>(src_ptr);
        auto* dst = static_cast<float*>(dst_ptr);
        for (std::uint32_t r = 0; r < num_rows; ++r) {
            const std::int32_t src_idx = row_indices[r];
            std::memcpy(dst + static_cast<std::size_t>(r) * row_elems,
                        src + static_cast<std::size_t>(src_idx) * row_elems,
                        row_elems * sizeof(float));
        }
        return core::Status::Ok();
    }

    core::Status lm_head_logits(const void* hidden_ptr,
                                const core::DeviceSlice& lm_head_w,
                                float* logits_out,
                                std::uint32_t num_seqs,
                                std::uint32_t hidden_size,
                                std::uint32_t vocab_size) override {
        last_logits_ptr_ = logits_out;
        last_logits_floats_ = static_cast<std::size_t>(num_seqs) * vocab_size;
        const auto* hidden = static_cast<const float*>(hidden_ptr);
        if (gguf_lm_head_ && lm_head_w.ptr == gguf_lm_head_.get()) {
            const CpuGgufLinearWeight& gw = *gguf_lm_head_;
            for (std::uint32_t s = 0; s < num_seqs; ++s) {
                const float* h = hidden + static_cast<std::size_t>(s) * hidden_size;
                float* out = logits_out + static_cast<std::size_t>(s) * vocab_size;
                if (active_threads_ <= 1 || vocab_size <= 64) {
                    if (!cpu_gguf_linear_gemv(gw, h, out, 1, 0, vocab_size)) {
                        return core::Status::InternalError("GGUF lm_head GEMV failed");
                    }
                } else {
                    team_->parallel_for(vocab_size, [&](std::size_t r0, std::size_t r1) {
                        (void)cpu_gguf_linear_gemv(gw, h, out, 1,
                                                   static_cast<std::uint32_t>(r0),
                                                   static_cast<std::uint32_t>(r1));
                    });
                }
            }
            return core::Status::Ok();
        }
        const auto* lm_w = static_cast<const std::uint16_t*>(lm_head_w.ptr);
        const std::size_t lm_chunk = std::max<std::size_t>(
            16,
            std::min<std::size_t>(
                256,
                (vocab_size / (std::max<std::uint32_t>(1U, active_threads_) * 8U) + 3U) &
                    ~std::size_t(3)));
        team_->parallel_for(
            vocab_size,
            [&](std::size_t v0, std::size_t v1) {
                fp16_weights_f32_gemm_dispatch(
                    topo_.isa, lm_w, hidden, logits_out, num_seqs, vocab_size, hidden_size,
                    static_cast<std::uint32_t>(v0), static_cast<std::uint32_t>(v1));
            },
            lm_chunk);
        return core::Status::Ok();
    }

    core::Status sample_batch(const float* logits,
                              std::uint32_t num_seqs,
                              std::uint32_t vocab_size,
                              const std::int32_t* const* history_ptrs,
                              const std::uint32_t* history_lens,
                              const core::SamplingParams& params,
                              std::uint64_t* rng_states,
                              std::int32_t* sampled_ids_out) override {
        for (std::uint32_t s = 0; s < num_seqs; ++s) {
            const std::int32_t* hist = history_ptrs ? history_ptrs[s] : nullptr;
            const std::uint32_t hlen = history_lens ? history_lens[s] : 0;
            sampled_ids_out[s] = core::sample_next_token(
                logits + static_cast<std::size_t>(s) * vocab_size, vocab_size, hist, hlen, params,
                rng_states[s], prealloc_sampler_);
        }
        return core::Status::Ok();
    }

    core::Status snapshot_distribution(const float* logits, std::uint32_t row,
        std::uint32_t vocab, const std::int32_t* history, std::uint32_t history_len,
        const core::SamplingParams& params, std::uint32_t slot, core::DeviceSlice& out,
        float& probability, std::int32_t& sampled_id, std::uint64_t& rng) override {
        if (!logits || vocab == 0U || vocab != cfg_.vocab_size ||
            slot >= speculative_snapshots_.size())
            return core::Status::InvalidArgument("Invalid CPU speculative snapshot");
        const std::uint32_t active = params.vocab_limit ? std::min(params.vocab_limit, vocab) : vocab;
        auto& snapshot = speculative_snapshots_[slot];
        snapshot.vocab = active;
        auto* probs = static_cast<float*>(snapshot.probabilities);
        speculative_distribution(logits + static_cast<std::size_t>(row) * vocab,
                                 active, history, history_len, params, probs);
        sampled_id = speculative_draw(probs, active, rng, params.temperature <= 0.0f);
        probability = probs[sampled_id];
        if (params.temperature <= 0.0f) {
            // Confidence is the actual penalized model softmax, while the
            // proposal distribution stays one-hot for exact greedy verification.
            const float* work = prealloc_sampler_.logits_copy.data();
            double denominator = 0.0;
            for (std::uint32_t v = 0; v < active; ++v)
                denominator += std::exp(static_cast<double>(work[v] - work[sampled_id]));
            probability = static_cast<float>(1.0 / denominator);
        }
        out = {&snapshot, sizeof(snapshot)};
        return core::Status::Ok();
    }

    core::Status verify_speculative(const float* logits, std::uint32_t rows,
        std::uint32_t vocab, const core::DeviceSlice* drafts, const std::int32_t* ids,
        std::uint32_t count, const std::int32_t* history, std::uint32_t history_len,
        const core::SamplingParams& params, std::uint64_t& rng,
        std::uint32_t& accepted, std::int32_t& correction) override {
        accepted = 0;
        if (!logits || vocab == 0U || vocab != cfg_.vocab_size || count > 6U ||
            rows < count + 1U ||
            (count && (!ids || (params.temperature > 0.0f && !drafts))) ||
            history_len + count > speculative_history_.size() || (history_len && !history))
            return core::Status::InvalidArgument("Invalid CPU speculative verification");
        const std::uint32_t active = params.vocab_limit ? std::min(params.vocab_limit, vocab) : vocab;
        for (std::uint32_t i = 0; i < count; ++i) {
            if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= active)
                return core::Status::InvalidArgument("Invalid speculative draft token");
            if (params.temperature <= 0.0f) continue;
            if (!drafts[i].ptr || drafts[i].byte_size != sizeof(SpeculativeDistribution))
                return core::Status::InvalidArgument("Invalid speculative distribution descriptor");
            const auto& q = *static_cast<const SpeculativeDistribution*>(drafts[i].ptr);
            if (q.magic != SpeculativeDistribution::kMagic || q.backend != SpeculativeDistribution::Cpu ||
                q.vocab != active || !q.probabilities)
                return core::Status::NotSupported("Speculative distribution backend mismatch");
        }
        if (history_len) std::copy_n(history, history_len, speculative_history_.data());
        auto* p = speculative_probabilities_.data() + static_cast<std::size_t>(6U) * vocab;
        for (std::uint32_t i = 0; i <= count; ++i) {
            speculative_distribution(logits + static_cast<std::size_t>(i) * vocab, active,
                speculative_history_.data(), history_len + i, params, p);
            if (i == count) {
                correction = speculative_draw(p, active, rng, params.temperature <= 0.0f);
                return core::Status::Ok();
            }
            const auto id = ids[i];
            const float* q = nullptr;
            if (params.temperature > 0.0f) {
                q = static_cast<const float*>(
                    static_cast<const SpeculativeDistribution*>(drafts[i].ptr)->probabilities);
            }
            const bool accept = params.temperature <= 0.0f
                ? p[id] == 1.0f
                : (q && q[id] > 0.0f && speculative_uniform(rng) < std::min(1.0, static_cast<double>(p[id]) / q[id]));
            if (!accept) {
                if (params.temperature > 0.0f) {
                    double mass = 0.0;
                    for (std::uint32_t v = 0; v < active; ++v) {
                        p[v] = std::max(0.0f, p[v] - q[v]);
                        mass += p[v];
                    }
                    if (mass <= 0.0) return core::Status::InternalError("Empty speculative residual");
                    for (std::uint32_t v = 0; v < active; ++v) p[v] = static_cast<float>(p[v] / mass);
                }
                correction = speculative_draw(p, active, rng, params.temperature <= 0.0f);
                return core::Status::Ok();
            }
            speculative_history_[history_len + i] = id;
            ++accepted;
        }
        return core::Status::InternalError("Unreachable speculative verification state");
    }

    void rollback_kv_sequence(std::uint32_t slot, std::uint32_t total_tokens) noexcept override {
        tiered_kv_.rollback_sequence(slot, total_tokens, [](std::int32_t) {});
        kv_ensured_this_step_ = false;
    }

    void unbind_kv_sequence_slot(std::uint32_t seq_slot) noexcept override {
        reset_recurrent_slot(static_cast<std::int32_t>(seq_slot));
    }

    std::size_t recurrent_state_bytes_per_seq() const noexcept override {
        return static_cast<std::size_t>(recurrent_layout_.total_bytes_per_seq);
    }

    void reset_recurrent_slot(std::int32_t slot_id) noexcept override {
        if (slot_id >= 0 && !recurrent_state_buf_.empty() &&
            recurrent_layout_.total_bytes_per_seq > 0ULL) {
            const std::uint64_t off =
                static_cast<std::uint64_t>(slot_id) * recurrent_layout_.total_bytes_per_seq;
            if (off + recurrent_layout_.total_bytes_per_seq <= recurrent_state_buf_.size()) {
                std::memset(recurrent_state_buf_.data() + off, 0,
                            static_cast<std::size_t>(recurrent_layout_.total_bytes_per_seq));
            }
        }
    }

    core::Status export_recurrent_state(std::int32_t slot_id,
                                        void* dst_host,
                                        std::size_t size) const override {
        const std::size_t bytes = recurrent_state_bytes_per_seq();
        if (slot_id < 0 || !dst_host || size < bytes || bytes == 0U) {
            return core::Status::InvalidArgument("Invalid CPU export_recurrent_state arguments");
        }
        const std::uint64_t off =
            static_cast<std::uint64_t>(slot_id) * recurrent_layout_.total_bytes_per_seq;
        if (off + bytes > recurrent_state_buf_.size()) {
            return core::Status::InvalidArgument("CPU recurrent state slot_id out of bounds");
        }
        std::memcpy(dst_host, recurrent_state_buf_.data() + off, bytes);
        return core::Status::Ok();
    }

    core::Status import_recurrent_state(std::int32_t slot_id,
                                        const void* src_host,
                                        std::size_t size) override {
        const std::size_t bytes = recurrent_state_bytes_per_seq();
        if (slot_id < 0 || !src_host || size < bytes || bytes == 0U) {
            return core::Status::InvalidArgument("Invalid CPU import_recurrent_state arguments");
        }
        const std::uint64_t off =
            static_cast<std::uint64_t>(slot_id) * recurrent_layout_.total_bytes_per_seq;
        if (off + bytes > recurrent_state_buf_.size()) {
            return core::Status::InvalidArgument("CPU recurrent state slot_id out of bounds");
        }
        std::memcpy(recurrent_state_buf_.data() + off, src_host, bytes);
        return core::Status::Ok();
    }

    core::Status apply_attn_output_gate(void* attn_out_ptr,
                                          const void* gate_ptr,
                                          std::uint32_t count) override {
        auto* out = static_cast<float*>(attn_out_ptr);
        const auto* gate = static_cast<const float*>(gate_ptr);
        for (std::uint32_t i = 0; i < count; ++i) {
            const float g = gate[i];
            const float sig = 1.0f / (1.0f + std::exp(-g));
            out[i] *= sig;
        }
        return core::Status::Ok();
    }

    core::Status linear_q_gate_deinterleave(const void* norm_out,
                                            const core::QuantLinearHandle& q_full_proj,
                                            void* q_full_scratch,
                                            void* q_out,
                                            void* gate_out,
                                            std::uint32_t num_tokens,
                                            std::uint32_t num_q_heads,
                                            std::uint32_t head_dim) override {
        if (auto st = linear_quant(norm_out, q_full_proj, q_full_scratch, num_tokens); !st.ok()) {
            return st;
        }
        const std::size_t head_bytes = static_cast<std::size_t>(head_dim) * sizeof(float);
        const std::size_t total_heads = static_cast<std::size_t>(num_tokens) * num_q_heads;
        const auto* src = static_cast<const std::uint8_t*>(q_full_scratch);
        auto* q_dst = static_cast<std::uint8_t*>(q_out);
        auto* g_dst = static_cast<std::uint8_t*>(gate_out);
        for (std::size_t h = 0; h < total_heads; ++h) {
            std::memcpy(q_dst + h * head_bytes, src + (2ULL * h) * head_bytes, head_bytes);
            std::memcpy(g_dst + h * head_bytes, src + (2ULL * h + 1ULL) * head_bytes, head_bytes);
        }
        return core::Status::Ok();
    }

    core::Status qk_norm_rope_and_append_kv_partial(
        void* q_buf_ptr, void* k_buf_ptr, const void* v_buf_ptr,
        const core::DeviceSlice& q_norm_w, const core::DeviceSlice& k_norm_w,
        void* kv_cache_k_ptr, void* kv_cache_v_ptr,
        const std::int32_t* block_table, const std::int32_t* positions,
        const std::int32_t* token_seq_slots, std::uint32_t num_tokens,
        std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
        std::uint32_t rotary_dim, bool rope_is_imrope,
        std::uint32_t block_size, std::uint32_t max_blocks_per_seq,
        float rope_theta, float rms_eps, const float* rope_inv_freq) override {
        (void)rope_is_imrope;
        if (rotary_dim == 0U || rotary_dim >= head_dim) {
            return qk_norm_rope_and_append_kv(
                q_buf_ptr, k_buf_ptr, v_buf_ptr, q_norm_w, k_norm_w, kv_cache_k_ptr,
                kv_cache_v_ptr, block_table, positions, token_seq_slots, num_tokens,
                num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                rope_theta, rms_eps, rope_inv_freq);
        }
        auto* q_buf = static_cast<float*>(q_buf_ptr);
        auto* k_buf = static_cast<float*>(k_buf_ptr);
        const auto* v_buf = static_cast<const float*>(v_buf_ptr);
        const auto* q_nw = static_cast<const float*>(q_norm_w.ptr);
        const auto* k_nw = static_cast<const float*>(k_norm_w.ptr);
        auto* kc = static_cast<float*>(kv_cache_k_ptr);
        auto* vc = static_cast<float*>(kv_cache_v_ptr);

        const std::uint32_t q_dim = num_q_heads * head_dim;
        const std::uint32_t kv_dim = num_kv_heads * head_dim;
        const std::uint32_t half_rot = rotary_dim / 2U;

        auto apply_head_norm = [&](float* head, const float* norm_w) {
            if (!norm_w) return;
            double ss = 0.0;
            for (std::uint32_t d = 0; d < head_dim; ++d) {
                ss += static_cast<double>(head[d]) * static_cast<double>(head[d]);
            }
            const float inv =
                static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(head_dim) + rms_eps));
            for (std::uint32_t d = 0; d < head_dim; ++d) {
                head[d] = head[d] * inv * norm_w[d];
            }
        };

        std::vector<float> inv_freq(half_rot);
        for (std::uint32_t d = 0; d < half_rot; ++d) {
            inv_freq[d] =
                1.0f / std::pow(rope_theta, static_cast<float>(2U * d) / static_cast<float>(rotary_dim));
        }

        auto apply_partial_imrope = [&](float* head, const float* cos_tbl, const float* sin_tbl) {
            for (std::uint32_t d = 0; d < half_rot; ++d) {
                const float c = cos_tbl[d];
                const float s = sin_tbl[d];
                const float x0 = head[d];
                const float x1 = head[d + half_rot];
                head[d] = x0 * c - x1 * s;
                head[d + half_rot] = x1 * c + x0 * s;
            }
        };

        std::vector<float> cos_tbl(half_rot);
        std::vector<float> sin_tbl(half_rot);
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            const std::int32_t pos = positions[t];
            const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
            const std::uint32_t logical_blk = static_cast<std::uint32_t>(pos) / block_size;
            const std::uint32_t slot_in_blk = static_cast<std::uint32_t>(pos) % block_size;
            const std::int32_t phys_blk =
                block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + logical_blk];
            if (phys_blk < 0) {
                return core::Status::NotFound("Unallocated KV block during partial RoPE append");
            }
            for (std::uint32_t d = 0; d < half_rot; ++d) {
                const float angle = static_cast<float>(pos) * inv_freq[d];
                cos_tbl[d] = std::cos(angle);
                sin_tbl[d] = std::sin(angle);
            }
            float* q_tok = q_buf + static_cast<std::size_t>(t) * q_dim;
            for (std::uint32_t h = 0; h < num_q_heads; ++h) {
                float* q_head = q_tok + static_cast<std::size_t>(h) * head_dim;
                apply_head_norm(q_head, q_nw);
                apply_partial_imrope(q_head, cos_tbl.data(), sin_tbl.data());
            }
            float* k_tok = k_buf + static_cast<std::size_t>(t) * kv_dim;
            const float* v_tok = v_buf + static_cast<std::size_t>(t) * kv_dim;
            const std::size_t kv_dst_base =
                (static_cast<std::size_t>(phys_blk) * block_size + slot_in_blk) * kv_dim;
            for (std::uint32_t kh = 0; kh < num_kv_heads; ++kh) {
                float* k_head = k_tok + static_cast<std::size_t>(kh) * head_dim;
                apply_head_norm(k_head, k_nw);
                apply_partial_imrope(k_head, cos_tbl.data(), sin_tbl.data());
                std::memcpy(kc + kv_dst_base + static_cast<std::size_t>(kh) * head_dim, k_head,
                            static_cast<std::size_t>(head_dim) * sizeof(float));
                std::memcpy(vc + kv_dst_base + static_cast<std::size_t>(kh) * head_dim,
                            v_tok + static_cast<std::size_t>(kh) * head_dim,
                            static_cast<std::size_t>(head_dim) * sizeof(float));
            }
        }
        return core::Status::Ok();
    }

    core::Status gated_deltanet_layer(const void* norm_out_ptr,
                                      void* out_proj_ptr,
                                      const core::LayerWeightHandles& lw,
                                      const core::LayerSpec& ls,
                                      const std::int32_t* token_seq_slots,
                                      std::uint32_t num_tokens,
                                      std::uint32_t hidden_size,
                                      float rms_eps) override {
        (void)hidden_size;
        const auto* slot_layout = recurrent_layout_.find_by_slot(ls.state_slot_idx);
        if (!slot_layout) {
            return core::Status::InvalidArgument(
                "Missing RecurrentStateLayout entry for LinearRecurrent layer");
        }
        const std::uint32_t conv_k = ls.conv_kernel_size;
        const std::uint32_t conv_c = ls.conv_channels;
        const std::uint32_t n_k = ls.ssm_num_k_heads;
        const std::uint32_t n_v = ls.ssm_num_v_heads;
        const std::uint32_t k_dim = ls.ssm_k_head_dim;
        const std::uint32_t v_dim = ls.ssm_v_head_dim;
        const std::uint32_t z_dim = n_v * v_dim;
        const std::uint32_t hist_k = conv_k - 1U;

        std::vector<float> qkv_buf(static_cast<std::size_t>(num_tokens) * conv_c);
        std::vector<float> z_buf(static_cast<std::size_t>(num_tokens) * z_dim);
        std::vector<float> alpha_buf(static_cast<std::size_t>(num_tokens) * n_v);
        std::vector<float> beta_buf(static_cast<std::size_t>(num_tokens) * n_v);
        std::vector<float> attn_out_buf(static_cast<std::size_t>(num_tokens) * z_dim);

        if (auto st = linear_quant(norm_out_ptr, lw.ssm_qkv_proj, qkv_buf.data(), num_tokens);
            !st.ok()) return st;
        if (auto st = linear_quant(norm_out_ptr, lw.ssm_gate_proj, z_buf.data(), num_tokens);
            !st.ok()) return st;
        if (auto st = linear_quant(norm_out_ptr, lw.ssm_alpha_proj, alpha_buf.data(), num_tokens);
            !st.ok()) return st;
        if (auto st = linear_quant(norm_out_ptr, lw.ssm_beta_proj, beta_buf.data(), num_tokens);
            !st.ok()) return st;

        const auto* conv_w = static_cast<const float*>(lw.ssm_conv1d_w.ptr);
        const auto* ssm_a = static_cast<const float*>(lw.ssm_a_w.ptr);
        const auto* dt_bias = static_cast<const float*>(lw.ssm_dt_bias_w.ptr);
        const auto* ssm_norm = static_cast<const float*>(lw.ssm_norm_w.ptr);

        std::vector<float> conv_out(conv_c);
        std::vector<float> delta(v_dim);
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(k_dim));
        const std::size_t q_offset = 0U;
        const std::size_t k_offset = static_cast<std::size_t>(n_k) * k_dim;
        const std::size_t v_offset = 2ULL * static_cast<std::size_t>(n_k) * k_dim;

        auto l2_norm = [&](float* vec, std::uint32_t dim) {
            double ss = 0.0;
            for (std::uint32_t i = 0; i < dim; ++i) {
                ss += static_cast<double>(vec[i]) * static_cast<double>(vec[i]);
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss + static_cast<double>(rms_eps)));
            for (std::uint32_t i = 0; i < dim; ++i) {
                vec[i] *= inv;
            }
        };

        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
            const std::uint64_t seq_base =
                static_cast<std::uint64_t>(seq_slot) * recurrent_layout_.total_bytes_per_seq;
            if (seq_base + recurrent_layout_.total_bytes_per_seq > recurrent_state_buf_.size()) {
                return core::Status::InvalidArgument("Recurrent state seq_slot out of bounds");
            }
            auto* conv_state = reinterpret_cast<float*>(
                recurrent_state_buf_.data() + seq_base + slot_layout->conv_offset);
            auto* ssm_state = reinterpret_cast<float*>(
                recurrent_state_buf_.data() + seq_base + slot_layout->ssm_offset);

            const float* x_t = qkv_buf.data() + static_cast<std::size_t>(t) * conv_c;
            for (std::uint32_t c = 0; c < conv_c; ++c) {
                float* cs = conv_state + static_cast<std::size_t>(c) * hist_k;
                const float* cw = conv_w + static_cast<std::size_t>(c) * conv_k;
                float acc = 0.0f;
                for (std::uint32_t k = 0; k < hist_k; ++k) {
                    acc += cs[k] * cw[k];
                }
                acc += x_t[c] * cw[hist_k];
                for (std::uint32_t k = 0; k + 1U < hist_k; ++k) {
                    cs[k] = cs[k + 1U];
                }
                cs[hist_k - 1U] = x_t[c];
                // SiLU activation after causal conv1d.
                conv_out[c] = acc / (1.0f + std::exp(-acc));
            }

            float* q_all = conv_out.data() + q_offset;
            float* k_all = conv_out.data() + k_offset;
            const float* v_all = conv_out.data() + v_offset;
            for (std::uint32_t hk = 0; hk < n_k; ++hk) {
                l2_norm(q_all + static_cast<std::size_t>(hk) * k_dim, k_dim);
                l2_norm(k_all + static_cast<std::size_t>(hk) * k_dim, k_dim);
            }

            const float* a_t = alpha_buf.data() + static_cast<std::size_t>(t) * n_v;
            const float* b_t = beta_buf.data() + static_cast<std::size_t>(t) * n_v;
            const float* z_t = z_buf.data() + static_cast<std::size_t>(t) * z_dim;
            float* o_t = attn_out_buf.data() + static_cast<std::size_t>(t) * z_dim;

            for (std::uint32_t hv = 0; hv < n_v; ++hv) {
                // Match llama.cpp head broadcast: iq1 = iv1 % neq1.
                const std::uint32_t hk = hv % n_k;
                const float* q_h = q_all + static_cast<std::size_t>(hk) * k_dim;
                const float* k_h = k_all + static_cast<std::size_t>(hk) * k_dim;
                const float* v_h = v_all + static_cast<std::size_t>(hv) * v_dim;
                const float* z_h = z_t + static_cast<std::size_t>(hv) * v_dim;
                float* o_h = o_t + static_cast<std::size_t>(hv) * v_dim;
                float* s_h = ssm_state + static_cast<std::size_t>(hv) * v_dim * k_dim;

                const float beta_val = 1.0f / (1.0f + std::exp(-b_t[hv]));
                const float ab = a_t[hv] + dt_bias[hv];
                const float sp = ab > 20.0f ? ab : std::log1p(std::exp(ab));
                const float decay = std::exp(sp * ssm_a[hv]);

                // 1. Decay state: S *= exp(g)
                const std::size_t s_elems = static_cast<std::size_t>(v_dim) * k_dim;
                for (std::size_t idx = 0; idx < s_elems; ++idx) {
                    s_h[idx] *= decay;
                }
                // 2. Delta: delta[j] = (v[j] - dot(S[j,:], k)) * beta
                for (std::uint32_t j = 0; j < v_dim; ++j) {
                    const float* s_row = s_h + static_cast<std::size_t>(j) * k_dim;
                    float sum = 0.0f;
                    for (std::uint32_t i = 0; i < k_dim; ++i) {
                        sum += s_row[i] * k_h[i];
                    }
                    delta[j] = (v_h[j] - sum) * beta_val;
                }
                // 3. Outer update: S[j, i] += delta[j] * k[i]
                for (std::uint32_t j = 0; j < v_dim; ++j) {
                    float* s_row = s_h + static_cast<std::size_t>(j) * k_dim;
                    const float dj = delta[j];
                    for (std::uint32_t i = 0; i < k_dim; ++i) {
                        s_row[i] += dj * k_h[i];
                    }
                }
                // 4. Query output: o[j] = dot(S[j, :], q) * (1 / sqrt(k_dim))
                double ss_o = 0.0;
                for (std::uint32_t j = 0; j < v_dim; ++j) {
                    const float* s_row = s_h + static_cast<std::size_t>(j) * k_dim;
                    float sum = 0.0f;
                    for (std::uint32_t i = 0; i < k_dim; ++i) {
                        sum += s_row[i] * q_h[i];
                    }
                    const float oj = sum * q_scale;
                    o_h[j] = oj;
                    ss_o += static_cast<double>(oj) * static_cast<double>(oj);
                }
                // 5. Gated RMSNorm: RMSNorm(o, ssm_norm, eps) * SiLU(z)
                const float inv_rms = static_cast<float>(
                    1.0 / std::sqrt(ss_o / static_cast<double>(v_dim) + static_cast<double>(rms_eps)));
                for (std::uint32_t j = 0; j < v_dim; ++j) {
                    const float normed = o_h[j] * inv_rms * ssm_norm[j];
                    const float zj = z_h[j];
                    o_h[j] = normed * (zj / (1.0f + std::exp(-zj)));
                }
            }
        }

        return linear_quant(attn_out_buf.data(), lw.ssm_out_proj, out_proj_ptr, num_tokens);
    }

private:
    static double speculative_uniform(std::uint64_t& state) noexcept {
        state += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return static_cast<double>((z ^ (z >> 31)) >> 11) / 9007199254740992.0;
    }

    void speculative_distribution(const float* logits, std::uint32_t vocab,
        const std::int32_t* history, std::uint32_t history_len,
        const core::SamplingParams& params, float* probs) {
        std::fill_n(probs, vocab, 0.0f);
        std::copy_n(logits, vocab, prealloc_sampler_.logits_copy.data());
        float* work = prealloc_sampler_.logits_copy.data();
        if (params.repetition_penalty != 1.0f && history) {
            for (std::uint32_t h = 0; h < history_len; ++h) {
                const auto id = history[h];
                if (id >= 0 && static_cast<std::uint32_t>(id) < vocab) {
                    work[id] = work[id] > 0.0f ? work[id] / params.repetition_penalty
                                             : work[id] * params.repetition_penalty;
                }
            }
        }
        if (params.temperature <= 0.0f) {
            const auto best = std::max_element(work, work + vocab) - work;
            probs[best] = 1.0f;
            return;
        }
        auto* candidates = prealloc_sampler_.candidates.data();
        for (std::uint32_t v = 0; v < vocab; ++v)
            candidates[v] = {work[v], static_cast<std::int32_t>(v)};
        const auto k = params.top_k == 0U ? vocab : std::min(params.top_k, vocab);
        const auto greater = [](const auto& a, const auto& b) {
            return a.logit > b.logit || (a.logit == b.logit && a.token_id < b.token_id);
        };
        if (k < vocab) std::nth_element(candidates, candidates + k, candidates + vocab, greater);
        std::sort(candidates, candidates + k, greater);
        const float max_logit = candidates[0].logit;
        double sum = 0.0;
        for (std::uint32_t i = 0; i < k; ++i) {
            candidates[i].logit = static_cast<float>(std::exp(
                static_cast<double>(candidates[i].logit - max_logit) / params.temperature));
            sum += candidates[i].logit;
        }
        double mass = 0.0;
        std::uint32_t cutoff = 0;
        const double top_p = std::clamp<double>(params.top_p, 1e-6, 1.0);
        for (; cutoff < k; ++cutoff) {
            mass += candidates[cutoff].logit / sum;
            // Match sample_next_token's minimum-two nucleus support for k > 1.
            if (mass >= top_p && cutoff > 0U) { ++cutoff; break; }
        }
        for (std::uint32_t i = 0; i < cutoff; ++i)
            probs[candidates[i].token_id] = static_cast<float>(candidates[i].logit / (sum * mass));
    }

    static std::int32_t speculative_draw(const float* probs, std::uint32_t vocab,
        std::uint64_t& rng, bool greedy) noexcept {
        if (greedy) return static_cast<std::int32_t>(std::max_element(probs, probs + vocab) - probs);
        const double u = speculative_uniform(rng);
        double cumulative = 0.0;
        std::int32_t last = 0;
        for (std::uint32_t v = 0; v < vocab; ++v) {
            if (probs[v] > 0.0f) last = static_cast<std::int32_t>(v);
            cumulative += probs[v];
            if (u < cumulative) return static_cast<std::int32_t>(v);
        }
        return last;
    }

    CpuSessionOptions opts_;
    core::CpuTopology topo_;
    core::ModelConfig cfg_;
    std::uint32_t active_threads_ = 1;
    bool prefer_p_core_only_ = false;
    std::unique_ptr<detail::PersistentTeam> team_;
    core::ModelWeightHandles handles_;
    WeightMemoryStats stats_;
    std::vector<std::unique_ptr<CpuQuantLinearWeight>> quant_weights_;
    std::vector<std::unique_ptr<CpuGgufLinearWeight>> gguf_linear_weights_;
    std::unique_ptr<CpuGgufEmbedding> gguf_embed_;
    std::unique_ptr<CpuGgufLinearWeight> gguf_lm_head_;
    std::vector<std::unique_ptr<std::vector<float>>> float_buffers_;
    std::vector<std::unique_ptr<std::vector<std::uint16_t>>> fp16_buffers_;

    TieredKvRuntime tiered_kv_;
    std::vector<float> cpu_kv_k_pool_;
    std::vector<float> cpu_kv_v_pool_;
    std::vector<std::uint8_t> cpu_kv_k_bytes_pool_;
    std::vector<std::uint8_t> cpu_kv_v_bytes_pool_;
    std::size_t cpu_kv_k_block_bytes_ = 0;
    std::size_t cpu_kv_v_block_bytes_ = 0;
    std::uint32_t cpu_kv_pool_slots_per_layer_ = 0;
    std::vector<float> cpu_k8v4_v_tmp_;
    std::size_t cpu_kv_half_block_floats_ = 0;
    std::uint32_t cur_layer_idx_ = 0;
    bool kv_ensured_this_step_ = false;
    const float* last_logits_ptr_ = nullptr;
    std::size_t last_logits_floats_ = 0;
    // Staging for the INT8 codec; sized at load so the step path never allocates.
    std::vector<std::uint16_t> split_codec_scratch_;

    PreparedW4A8Input prealloc_qx_;
    core::SamplerScratch prealloc_sampler_;
    std::array<SpeculativeDistribution, 6> speculative_snapshots_{};
    std::vector<float> speculative_probabilities_;
    std::vector<std::int32_t> speculative_history_;
    std::vector<float> prealloc_router_probs_;
    std::vector<float> prealloc_inv_freq_;
    std::vector<float> mode_b_q_sum_;
    std::vector<float> mode_b_q_pos_;
    std::vector<float> mode_b_q_neg_;
    float cached_rope_theta_ = 0.0f;
    core::RecurrentStateLayout recurrent_layout_;
    std::vector<std::uint8_t> recurrent_state_buf_;
};

} // namespace

struct CpuColdExpertRunner::Impl {
    core::CpuTopology topo;
    std::uint32_t active_threads = 1;
    bool prefer_p_core_only = false;
    std::unique_ptr<detail::PersistentTeam> team;

    std::uint32_t max_tokens = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t moe_inter_size = 0;
    std::uint32_t top_k = 0;
    std::uint32_t group_size = 128;

    std::vector<float> x_norm_f32;
    std::vector<PreparedW4A8Input> qx_tok;
    std::vector<PreparedW4A8Input> qx_inter;
    std::vector<float> gate_f32;
    std::vector<float> up_f32;
    std::vector<float> inter_f32;
    std::vector<float> down_f32;
    std::vector<float> accum_f32;
};

CpuColdExpertRunner::CpuColdExpertRunner() : impl_(std::make_unique<Impl>()) {}
CpuColdExpertRunner::~CpuColdExpertRunner() = default;

core::Status CpuColdExpertRunner::initialize(std::uint32_t max_batch_tokens,
                                             std::uint32_t hidden_size,
                                             std::uint32_t moe_inter_size,
                                             std::uint32_t top_k,
                                             std::uint32_t group_size,
                                             const std::string& profile_path,
                                             std::uint32_t threads_override) {
    if (max_batch_tokens == 0 || hidden_size == 0 || moe_inter_size == 0 || top_k == 0 ||
        group_size == 0) {
        return core::Status::InvalidArgument("CpuColdExpertRunner dimensions must be > 0");
    }

    auto sys = pal::create_sys_probe();
    if (sys) {
        if (auto t = sys->probe_cpu_topology(); t.ok()) {
            impl_->topo = t.value();
        }
    }
    CpuSessionOptions opts;
    opts.profile_path = profile_path;
    opts.threads_override = threads_override;
    const CpuThreadPolicy policy = resolve_cpu_thread_policy(impl_->topo, opts);
    impl_->active_threads = policy.threads;
    impl_->prefer_p_core_only = policy.prefer_p_core_only;
    impl_->team = std::make_unique<detail::PersistentTeam>(
        impl_->active_threads, sys.get(), impl_->prefer_p_core_only);

    impl_->max_tokens = max_batch_tokens;
    impl_->hidden_size = hidden_size;
    impl_->moe_inter_size = moe_inter_size;
    impl_->top_k = top_k;
    impl_->group_size = group_size;

    const std::size_t max_slots = static_cast<std::size_t>(max_batch_tokens) * top_k;
    impl_->x_norm_f32.resize(static_cast<std::size_t>(max_batch_tokens) * hidden_size);
    impl_->qx_tok.resize(max_batch_tokens);
    for (auto& qx : impl_->qx_tok) {
        qx.reserve_for(1U, hidden_size, group_size);
    }
    impl_->qx_inter.resize(max_slots);
    for (auto& qx : impl_->qx_inter) {
        qx.reserve_for(1U, moe_inter_size, group_size);
    }
    impl_->gate_f32.resize(max_slots * moe_inter_size);
    impl_->up_f32.resize(max_slots * moe_inter_size);
    impl_->inter_f32.resize(max_slots * moe_inter_size);
    impl_->down_f32.resize(max_slots * hidden_size);
    impl_->accum_f32.resize(static_cast<std::size_t>(max_batch_tokens) * hidden_size);
    return core::Status::Ok();
}

std::uint32_t CpuColdExpertRunner::active_threads() const noexcept {
    return impl_ ? impl_->active_threads : 1U;
}

void CpuColdExpertRunner::evaluate_cold_experts_f16(const std::uint16_t* x_norm_f16,
                                                    std::uint32_t num_tokens,
                                                    const CpuColdSlotSpec* slots,
                                                    std::uint32_t num_slots,
                                                    const core::ExpertBlobLayout& layout,
                                                    std::uint16_t* out_accum_f16) noexcept {
    const std::uint32_t H = impl_->hidden_size;
    const std::uint32_t I = impl_->moe_inter_size;
    const std::uint32_t G = impl_->group_size;
    if (num_tokens == 0 || num_slots == 0) {
        if (out_accum_f16 && num_tokens > 0) {
            std::memset(out_accum_f16, 0,
                        static_cast<std::size_t>(num_tokens) * H * sizeof(std::uint16_t));
        }
        return;
    }

    for (std::uint32_t t = 0; t < num_tokens; ++t) {
        float* xt = impl_->x_norm_f32.data() + static_cast<std::size_t>(t) * H;
        fp16_row_to_f32(x_norm_f16 + static_cast<std::size_t>(t) * H, xt, H);
        prepare_w4a8_activations(xt, 1U, H, G, impl_->qx_tok[t]);
    }

    const std::size_t total_i = static_cast<std::size_t>(num_slots) * I;
    const std::size_t chunk_i =
        std::max<std::size_t>(32U, ((total_i / (impl_->active_threads * 4U)) + 15U) & ~std::size_t(15U));
    impl_->team->parallel_for(
        total_i,
        [&](std::size_t b0, std::size_t e0) {
            std::size_t cur = b0;
            while (cur < e0) {
                const std::uint32_t c = static_cast<std::uint32_t>(cur / I);
                const std::uint32_t rb = static_cast<std::uint32_t>(cur % I);
                const std::uint32_t re =
                    static_cast<std::uint32_t>(std::min<std::size_t>(I, rb + (e0 - cur)));
                const auto& sl = slots[c];
                const std::uint8_t* blob = sl.expert_blob;
                const auto& qx_t = impl_->qx_tok[sl.token_idx];

                float* gc = impl_->gate_f32.data() + static_cast<std::size_t>(c) * I;
                float* uc = impl_->up_f32.data() + static_cast<std::size_t>(c) * I;
                float* ic = impl_->inter_f32.data() + static_cast<std::size_t>(c) * I;

                const std::uint8_t* g_qz =
                    layout.gate_qz_bytes ? (blob + layout.gate_qz_off) : nullptr;
                const std::uint8_t* u_qz =
                    layout.up_qz_bytes ? (blob + layout.up_qz_off) : nullptr;

                group_int4_w4a8_gemm_dispatch(
                    impl_->topo.isa, blob + layout.gate_w_off,
                    reinterpret_cast<const std::uint16_t*>(blob + layout.gate_s_off), g_qz,
                    layout.zero_mode, nullptr, qx_t, gc, I, rb, re, H / 2U, H / G);
                group_int4_w4a8_gemm_dispatch(
                    impl_->topo.isa, blob + layout.up_w_off,
                    reinterpret_cast<const std::uint16_t*>(blob + layout.up_s_off), u_qz,
                    layout.zero_mode, nullptr, qx_t, uc, I, rb, re, H / 2U, H / G);

                for (std::uint32_t r = rb; r < re; ++r) {
                    const float g = gc[r];
                    ic[r] = (g / (1.0f + std::exp(-g))) * uc[r];
                }
                cur += (re - rb);
            }
        },
        chunk_i);

    for (std::uint32_t c = 0; c < num_slots; ++c) {
        prepare_w4a8_activations(
            impl_->inter_f32.data() + static_cast<std::size_t>(c) * I, 1U, I, G,
            impl_->qx_inter[c]);
    }

    const std::size_t chunk_h =
        std::max<std::size_t>(32U, ((H / (impl_->active_threads * 4U)) + 15U) & ~std::size_t(15U));
    impl_->team->parallel_for(
        H,
        [&](std::size_t b0, std::size_t e0) {
            const std::uint32_t rb = static_cast<std::uint32_t>(b0);
            const std::uint32_t re = static_cast<std::uint32_t>(e0);
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                float* acc_t = impl_->accum_f32.data() + static_cast<std::size_t>(t) * H;
                for (std::uint32_t r = rb; r < re; ++r) {
                    acc_t[r] = 0.0f;
                }
            }
            for (std::uint32_t c = 0; c < num_slots; ++c) {
                const auto& sl = slots[c];
                const std::uint8_t* blob = sl.expert_blob;
                float* dc = impl_->down_f32.data() + static_cast<std::size_t>(c) * H;
                const std::uint8_t* d_qz =
                    layout.down_qz_bytes ? (blob + layout.down_qz_off) : nullptr;
                group_int4_w4a8_gemm_dispatch(
                    impl_->topo.isa, blob + layout.down_w_off,
                    reinterpret_cast<const std::uint16_t*>(blob + layout.down_s_off), d_qz,
                    layout.zero_mode, nullptr, impl_->qx_inter[c], dc, H, rb, re, I / 2U, I / G);

                const float w = sl.weight;
                float* acc_t =
                    impl_->accum_f32.data() + static_cast<std::size_t>(sl.token_idx) * H;
                for (std::uint32_t r = rb; r < re; ++r) {
                    acc_t[r] += w * dc[r];
                }
            }
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                const float* acc_t = impl_->accum_f32.data() + static_cast<std::size_t>(t) * H;
                std::uint16_t* out_t = out_accum_f16 + static_cast<std::size_t>(t) * H;
                for (std::uint32_t r = rb; r < re; ++r) {
                    out_t[r] = f32_to_fp16_bits(acc_t[r]);
                }
            }
        },
        chunk_h);
}

std::unique_ptr<IExecutionSession> create_cpu_execution_session(const CpuSessionOptions& opts) {
    return std::make_unique<CpuExecutionSession>(opts);
}

} // namespace udf::backends
