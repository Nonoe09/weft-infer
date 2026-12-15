#include "cuda_gguf_hybrid.hpp"

#include "../cpu/cpu_thread_team.hpp"
#include "udf/backends/cpu_kernels.hpp"
#include "udf/core/gguf_quant.hpp"
#include "udf/pal/sys_probe.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace udf::backends {

namespace {

constexpr std::uint32_t kMaxRopeStackDim = 256U;
using HLinearRole = CudaGgufHybridWorker::LinearRole;

const char* linear_name(HLinearRole role) noexcept {
    using R = HLinearRole;
    switch (role) {
        case R::Q: return "self_attn.q_proj";
        case R::K: return "self_attn.k_proj";
        case R::V: return "self_attn.v_proj";
        case R::O: return "self_attn.o_proj";
        case R::Gate: return "mlp.gate_proj";
        case R::Up: return "mlp.up_proj";
        case R::Down: return "mlp.down_proj";
    }
    return "";
}

std::uint32_t linear_out(HLinearRole role, const core::ModelConfig& cfg) noexcept {
    using R = HLinearRole;
    switch (role) {
        case R::Q: return cfg.num_attention_heads * cfg.head_dim;
        case R::K:
        case R::V: return cfg.num_key_value_heads * cfg.head_dim;
        case R::O: return cfg.hidden_size;
        case R::Gate:
        case R::Up: return cfg.intermediate_size;
        case R::Down: return cfg.hidden_size;
    }
    return 0;
}

std::uint32_t linear_in(HLinearRole role, const core::ModelConfig& cfg) noexcept {
    using R = HLinearRole;
    switch (role) {
        case R::Q:
        case R::K:
        case R::V:
        case R::Gate:
        case R::Up: return cfg.hidden_size;
        case R::O: return cfg.num_attention_heads * cfg.head_dim;
        case R::Down: return cfg.intermediate_size;
    }
    return 0;
}

bool linear_bias(HLinearRole role, const core::ModelConfig& cfg) noexcept {
    using R = HLinearRole;
    return cfg.use_qkv_bias && (role == R::Q || role == R::K || role == R::V);
}

}  // namespace

CudaGgufHybridWorker::CudaGgufHybridWorker() = default;
CudaGgufHybridWorker::~CudaGgufHybridWorker() = default;

core::Status CudaGgufHybridWorker::prepare(const core::ModelConfig& cfg,
                                           std::uint32_t gpu_layers,
                                           std::uint32_t max_batch_tokens,
                                           std::uint32_t max_seqs,
                                           std::size_t /*scratch_bytes2*/,
                                           const core::ActivationScratchpadPlan& scratch2,
                                           const core::PagedKvPoolPlan& kv_plan,
                                           std::uint32_t cpu_threads_override) {
    (void)max_batch_tokens;
    (void)max_seqs;
    cfg_ = cfg;
    total_layers_ = cfg.num_hidden_layers;
    gpu_layers_ = std::min(gpu_layers, total_layers_);
    suffix_layers_ = total_layers_ - gpu_layers_;
    max_tokens_ = std::max<std::uint32_t>(scratch2.max_tokens, 8U);
    max_seqs_ = std::max<std::uint32_t>(scratch2.max_seqs, 8U);
    head_dim_ = cfg.head_dim;
    num_kv_heads_ = cfg.num_key_value_heads;
    if (head_dim_ == 0 || head_dim_ > kMaxRopeStackDim + 256U) {
        return core::Status::NotSupported("Hybrid offload requires a supported head_dim");
    }

    auto plan4 = core::ActivationScratchpadPlan::build(cfg, max_tokens_, max_seqs_, sizeof(float));
    if (!plan4.ok()) {
        return plan4.status();
    }
    scratch4_ = plan4.value();

    kv_num_blocks_ = kv_plan.num_blocks;
    kv_block_tokens_ = kv_plan.block_size;
    kv_dim_ = cfg.num_key_value_heads * cfg.head_dim;
    kv_half_block_elems_ = static_cast<std::size_t>(kv_block_tokens_) * kv_dim_;
    kv_layer_elems_ = static_cast<std::size_t>(kv_num_blocks_) * kv_half_block_elems_;

    const std::size_t elem4 = sizeof(float);
    const std::size_t t_elems = static_cast<std::size_t>(max_tokens_);
    const std::size_t h_elems = cfg_.hidden_size;
    const std::size_t s_rows = std::max<std::size_t>(max_tokens_, max_seqs_);
    const std::size_t end_a4 = scratch4_.o_proj_out + t_elems * h_elems * elem4;
    const std::size_t end_b4 = scratch4_.mlp_down + t_elems * h_elems * elem4;
    const std::size_t end_lh4 = scratch4_.last_hidden + s_rows * h_elems * elem4;
    const std::size_t shadow_bytes =
        std::max({end_a4, end_b4, end_lh4});
    try {
        shadow_.assign(shadow_bytes, 0U);
        if (suffix_layers_ > 0 && kv_layer_elems_ > 0) {
            const std::size_t total_elems =
                static_cast<std::size_t>(suffix_layers_) * kv_layer_elems_;
            host_kv_k_.assign(total_elems, 0U);
            host_kv_v_.assign(total_elems, 0U);
        }
    } catch (const std::bad_alloc&) {
        host_kv_k_.clear();
        host_kv_k_.shrink_to_fit();
        host_kv_v_.clear();
        host_kv_v_.shrink_to_fit();
        shadow_.clear();
        shadow_.shrink_to_fit();
        return core::Status::NotSupported(
            "Hybrid offload host KV / activation buffer exceeds available Host RAM");
    }

    active_threads_ = cpu_threads_override;
    if (active_threads_ == 0U) {
        active_threads_ = 1U;
        if (auto sys = pal::create_sys_probe()) {
            if (auto topo = sys->probe_cpu_topology(); topo.ok()) {
                const auto& t = topo.value();
                if (t.performance_cores > 0U && t.performance_cores <= t.physical_cores) {
                    active_threads_ = t.performance_cores;
                } else if (t.physical_cores > 0U) {
                    active_threads_ = t.physical_cores;
                } else {
                    active_threads_ = std::max<std::uint32_t>(1U, t.logical_cores);
                }
            }
        }
    }
    active_threads_ = std::max<std::uint32_t>(1U, active_threads_);
    {
        auto sys = pal::create_sys_probe();
        team_ = std::make_unique<detail::PersistentTeam>(active_threads_, sys.get(), false);
    }

    const std::uint32_t half_dim = head_dim_ / 2U;
    inv_freq_.resize(half_dim);
    for (std::uint32_t d = 0; d < half_dim; ++d) {
        inv_freq_[d] = 1.0f / std::pow(cfg_.rope_theta,
                                       static_cast<float>(2U * d) / static_cast<float>(head_dim_));
    }
    cached_rope_theta_ = cfg_.rope_theta;
    sampler_.reserve(cfg_.vocab_size);
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::load_float_vector(const core::GgufModelLoader& loader,
                                                     const std::string& name,
                                                     core::DeviceSlice& out_slice) {
    core::GgufTensorInfo info;
    auto res = loader.tensor_view(name, &info);
    if (!res.ok()) {
        return res.status();
    }
    if (core::ggml_type_is_quantized(info.type)) {
        return core::Status::InvalidArgument("Expected dense tensor for hybrid host slice: " +
                                             name);
    }
    const std::size_t elems = static_cast<std::size_t>(info.element_count);
    auto buf = std::make_unique<std::vector<float>>();
    try {
        buf->assign(elems, 0.0f);
    } catch (const std::bad_alloc&) {
        return core::Status::NotSupported("Host RAM exhausted while loading " + name);
    }
    if (!core::dequantize_row(info.type, res.value(), buf->data(), elems)) {
        return core::Status::InvalidArgument("Cannot convert GGUF tensor: " + name);
    }
    out_slice.ptr = buf->data();
    out_slice.byte_size = elems * sizeof(float);
    host_weight_bytes_ += out_slice.byte_size;
    host_float_buffers_.push_back(std::move(buf));
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::add_linear(const core::GgufModelLoader& loader,
                                              const std::string& prefix,
                                              std::uint32_t in_f,
                                              std::uint32_t out_f,
                                              bool opt_bias,
                                              LinearRole role,
                                              std::uint32_t layer,
                                              core::QuantLinearHandle& handle,
                                              std::uint64_t& bytes) {
    auto entry = std::make_unique<CpuLinearEntry>();
    entry->role = role;
    entry->layer = layer;
    if (auto st = prepare_gguf_linear_for_cpu(loader, prefix, in_f, out_f, opt_bias,
                                              entry->weight);
        !st.ok()) {
        return st;
    }
    entry->weight.in_features = in_f;
    entry->weight.out_features = out_f;
    if (auto st = repack_gguf_linear_for_cpu(entry->weight, 64U); !st.ok()) {
        return st;
    }
    bytes = static_cast<std::uint64_t>(entry->weight.row_stride_bytes) * out_f;
    if (!entry->weight.bias.empty()) {
        bytes += static_cast<std::uint64_t>(entry->weight.bias.size()) * sizeof(float);
    }
    host_weight_bytes_ += bytes;
    handle.impl = &entry->weight;
    handle.in_features = in_f;
    handle.out_features = out_f;
    handle.has_bias = !entry->weight.bias.empty();
    handle.layout = entry->weight.layout;
    linear_map_.emplace(handle.impl, entry.get());
    linears_.push_back(std::move(entry));
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::load_embed(const core::ModelConfig& cfg,
                                              const core::GgufModelLoader& loader,
                                              core::DeviceSlice& handle_slice) {
    if (has_embed_) {
        handle_slice.ptr = const_cast<std::uint8_t*>(embed_.data);
        handle_slice.byte_size = embed_.row_stride_bytes * embed_.vocab;
        return core::Status::Ok();
    }
    if (auto st = prepare_gguf_embedding(loader, "model.embed_tokens.weight", cfg.hidden_size,
                                         embed_);
        !st.ok()) {
        return st;
    }
    if (embed_.vocab != cfg.vocab_size) {
        return core::Status::InvalidArgument("GGUF embedding vocab mismatch");
    }
    has_embed_ = true;
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(embed_.row_stride_bytes) * embed_.vocab;
    host_weight_bytes_ += bytes;
    handle_slice.ptr = const_cast<std::uint8_t*>(embed_.data);
    handle_slice.byte_size = static_cast<std::size_t>(bytes);
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::load_layer(std::uint32_t layer,
                                              const core::ModelConfig& cfg,
                                              const core::GgufModelLoader& loader,
                                              core::LayerWeightHandles& handles,
                                              std::uint64_t& out_bytes) {
    out_bytes = 0;
    const std::string lp = "model.layers." + std::to_string(layer);
    std::uint64_t before = host_weight_bytes_;
    if (auto st = load_float_vector(loader, lp + ".input_layernorm.weight",
                                    handles.input_layernorm_w);
        !st.ok()) {
        return st;
    }
    if (cfg.use_qk_norm) {
        if (auto st = load_float_vector(loader, lp + ".self_attn.q_norm.weight",
                                        handles.q_norm_w);
            !st.ok()) {
            return st;
        }
        if (auto st = load_float_vector(loader, lp + ".self_attn.k_norm.weight",
                                        handles.k_norm_w);
            !st.ok()) {
            return st;
        }
    }
    if (auto st = load_float_vector(loader, lp + ".post_attention_layernorm.weight",
                                    handles.post_attn_layernorm_w);
        !st.ok()) {
        return st;
    }

    struct Spec {
        LinearRole role;
        core::QuantLinearHandle* handle;
    };
    const Spec specs[] = {
        {LinearRole::Q, &handles.q_proj},
        {LinearRole::K, &handles.k_proj},
        {LinearRole::V, &handles.v_proj},
        {LinearRole::O, &handles.o_proj},
        {LinearRole::Gate, &handles.gate_proj},
        {LinearRole::Up, &handles.up_proj},
        {LinearRole::Down, &handles.down_proj},
    };
    for (const auto& spec : specs) {
        std::uint64_t bytes = 0;
        const std::string prefix = lp + "." + linear_name(spec.role);
        if (auto st = add_linear(loader, prefix, linear_in(spec.role, cfg),
                                 linear_out(spec.role, cfg), linear_bias(spec.role, cfg),
                                 spec.role, layer, *spec.handle, bytes);
            !st.ok()) {
            return st;
        }
    }
    out_bytes = host_weight_bytes_ - before;
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::load_head(const core::ModelConfig& cfg,
                                             const core::GgufModelLoader& loader,
                                             core::ModelWeightHandles& handles,
                                             std::uint64_t& out_bytes) {
    out_bytes = 0;
    const std::uint64_t before = host_weight_bytes_;
    if (auto st = load_float_vector(loader, "model.norm.weight", handles.final_norm_w);
        !st.ok()) {
        return st;
    }
    lm_head_weight_ = CpuGgufLinearWeight{};
    lm_head_tied_ = false;
    if (loader.find_tensor("lm_head.weight") != nullptr) {
        if (auto st = prepare_gguf_linear_for_cpu(loader, "lm_head", cfg.hidden_size,
                                                  cfg.vocab_size, false, lm_head_weight_);
            !st.ok()) {
            return st;
        }
        lm_head_weight_.in_features = cfg.hidden_size;
        lm_head_weight_.out_features = cfg.vocab_size;
        const std::uint64_t bytes =
            static_cast<std::uint64_t>(lm_head_weight_.row_stride_bytes) * cfg.vocab_size;
        host_weight_bytes_ += bytes;
    } else if (cfg.tie_word_embeddings) {
        if (!has_embed_) {
            if (auto st = prepare_gguf_embedding(loader, "model.embed_tokens.weight",
                                                 cfg.hidden_size, embed_);
                !st.ok()) {
                return st;
            }
            has_embed_ = true;
            host_weight_bytes_ +=
                static_cast<std::uint64_t>(embed_.row_stride_bytes) * embed_.vocab;
        }
        lm_head_weight_.layout = core::ggml_type_is_quantized(embed_.type)
                                     ? core::QuantLinearLayout::GgufBlocks
                                     : core::QuantLinearLayout::DenseF16;
        lm_head_weight_.type = embed_.type;
        lm_head_weight_.data = embed_.data;
        lm_head_weight_.in_features = cfg.hidden_size;
        lm_head_weight_.out_features = cfg.vocab_size;
        lm_head_weight_.row_stride_bytes = embed_.row_stride_bytes;
        lm_head_tied_ = true;
    } else {
        return core::Status::NotFound("Untied GGUF is missing output.weight");
    }
    handles.lm_head_w.ptr = const_cast<std::uint8_t*>(lm_head_weight_.data);
    handles.lm_head_w.byte_size =
        static_cast<std::size_t>(lm_head_weight_.row_stride_bytes) * cfg.vocab_size;
    out_bytes = host_weight_bytes_ - before;
    return core::Status::Ok();
}

bool CudaGgufHybridWorker::owns_linear(const void* impl) const noexcept {
    return impl != nullptr && linear_map_.find(impl) != linear_map_.end();
}

const CudaGgufHybridWorker::CpuLinearEntry* CudaGgufHybridWorker::find_linear(
    const void* impl) const noexcept {
    const auto it = linear_map_.find(impl);
    return it == linear_map_.end() ? nullptr : it->second;
}

core::Status CudaGgufHybridWorker::cpu_embed(const std::int32_t* token_ids,
                                             std::uint32_t num_tokens,
                                             std::uint32_t hidden_size) {
    if (!has_embed_ || !token_ids || num_tokens == 0U || num_tokens > max_tokens_ ||
        hidden_size != cfg_.hidden_size) {
        return core::Status::InvalidArgument("Invalid hybrid CPU embedding arguments");
    }
    step_tokens_ = num_tokens;
    float* hidden = slot(scratch4_.hidden_state);
    float* residual = slot(scratch4_.residual);
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
        const std::int32_t tid = token_ids[t];
        if (tid < 0 || static_cast<std::uint32_t>(tid) >= embed_.vocab) {
            return core::Status::InvalidArgument("Token ID out of embedding range");
        }
        const std::uint8_t* row = embed_.data +
                                  static_cast<std::size_t>(tid) * embed_.row_stride_bytes;
        float* dst = hidden + static_cast<std::size_t>(t) * hidden_size;
        if (!core::dequantize_row(embed_.type, row, dst, hidden_size)) {
            return core::Status::InternalError("GGUF embedding dequantisation failed");
        }
        std::memcpy(residual + static_cast<std::size_t>(t) * hidden_size, dst,
                    static_cast<std::size_t>(hidden_size) * sizeof(float));
    }
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::cpu_inject_vision(const float* features,
                                                     const std::int32_t* rows,
                                                     std::uint32_t num_rows,
                                                     std::uint32_t hidden_size) {
    if (!features || !rows || num_rows == 0U || hidden_size != cfg_.hidden_size) {
        return core::Status::InvalidArgument("Invalid hybrid vision injection args");
    }
    float* hidden = slot(scratch4_.hidden_state);
    float* residual = slot(scratch4_.residual);
    for (std::uint32_t r = 0; r < num_rows; ++r) {
        const std::int32_t row = rows[r];
        if (row < 0 || static_cast<std::uint32_t>(row) >= step_tokens_) {
            return core::Status::InvalidArgument("Vision token row out of hybrid batch bounds");
        }
        const std::size_t dst_off = static_cast<std::size_t>(row) * hidden_size;
        const float* src = features + static_cast<std::size_t>(r) * hidden_size;
        std::memcpy(hidden + dst_off, src, static_cast<std::size_t>(hidden_size) * sizeof(float));
        std::memcpy(residual + dst_off, src,
                    static_cast<std::size_t>(hidden_size) * sizeof(float));
    }
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::load_residual_f16(const std::uint16_t* src,
                                                     std::uint32_t rows,
                                                     std::uint32_t hidden_size) {
    if (!src || rows == 0U || rows > max_tokens_ || hidden_size != cfg_.hidden_size) {
        return core::Status::InvalidArgument("Invalid hybrid residual bridge args");
    }
    cpu_qact_src_ = nullptr;
    step_tokens_ = rows;
    float* residual = slot(scratch4_.residual);
    const std::size_t n = static_cast<std::size_t>(rows) * hidden_size;
    for (std::size_t i = 0; i < n; ++i) {
        residual[i] = core::gguf_fp16_to_f32(src[i]);
    }
    return core::Status::Ok();
}

namespace {

template <typename Fn>
void parallel_rows(detail::PersistentTeam* team, std::uint32_t threads, std::uint32_t rows,
                   Fn&& fn) {
    if (!team || threads <= 1U || rows <= 1U) {
        for (std::uint32_t r = 0; r < rows; ++r) fn(r);
        return;
    }
    team->parallel_for(rows, [&](std::size_t b, std::size_t e) {
        for (std::size_t r = b; r < e; ++r) fn(static_cast<std::uint32_t>(r));
    });
}

}  // namespace

core::Status CudaGgufHybridWorker::cpu_rmsnorm_input(std::uint32_t rows,
                                                     std::uint32_t hidden_size,
                                                     const float* weight, float eps) {
    if (!weight || rows == 0U || rows > max_tokens_ || hidden_size != cfg_.hidden_size) {
        return core::Status::InvalidArgument("Invalid hybrid input RMSNorm args");
    }
    cpu_qact_src_ = nullptr;
    const float* x = slot(scratch4_.residual);
    float* out = slot(scratch4_.norm_out);
    parallel_rows(team_.get(), active_threads_, rows, [&](std::uint32_t r) {
        const std::size_t base = static_cast<std::size_t>(r) * hidden_size;
        double ss = 0.0;
        for (std::uint32_t c = 0; c < hidden_size; ++c) {
            const double v = x[base + c];
            ss += v * v;
        }
        const float inv = static_cast<float>(
            1.0 / std::sqrt(ss / static_cast<double>(hidden_size) + static_cast<double>(eps)));
        for (std::uint32_t c = 0; c < hidden_size; ++c) {
            out[base + c] = x[base + c] * inv * weight[c];
        }
    });
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::cpu_rmsnorm_post(std::uint32_t rows,
                                                    std::uint32_t hidden_size,
                                                    const float* weight, float eps) {
    if (!weight || rows == 0U || rows > max_tokens_ || hidden_size != cfg_.hidden_size) {
        return core::Status::InvalidArgument("Invalid hybrid post RMSNorm args");
    }
    cpu_qact_src_ = nullptr;
    const float* x = slot(scratch4_.o_proj_out);
    float* residual = slot(scratch4_.residual);
    float* out = slot(scratch4_.norm_out);
    parallel_rows(team_.get(), active_threads_, rows, [&](std::uint32_t r) {
        const std::size_t base = static_cast<std::size_t>(r) * hidden_size;
        double ss = 0.0;
        for (std::uint32_t c = 0; c < hidden_size; ++c) {
            const float v = residual[base + c] + x[base + c];
            residual[base + c] = v;
            ss += static_cast<double>(v) * static_cast<double>(v);
        }
        const float inv = static_cast<float>(
            1.0 / std::sqrt(ss / static_cast<double>(hidden_size) + static_cast<double>(eps)));
        for (std::uint32_t c = 0; c < hidden_size; ++c) {
            out[base + c] = residual[base + c] * inv * weight[c];
        }
    });
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::cpu_rmsnorm_final(std::uint32_t rows,
                                                     std::uint32_t hidden_size,
                                                     const float* weight, float eps) {
    if (!weight || rows == 0U || rows > std::max(max_tokens_, max_seqs_) ||
        hidden_size != cfg_.hidden_size) {
        return core::Status::InvalidArgument("Invalid hybrid final RMSNorm args");
    }
    float* x = slot(scratch4_.last_hidden);
    parallel_rows(team_.get(), active_threads_, rows, [&](std::uint32_t r) {
        const std::size_t base = static_cast<std::size_t>(r) * hidden_size;
        double ss = 0.0;
        for (std::uint32_t c = 0; c < hidden_size; ++c) {
            const double v = x[base + c];
            ss += v * v;
        }
        const float inv = static_cast<float>(
            1.0 / std::sqrt(ss / static_cast<double>(hidden_size) + static_cast<double>(eps)));
        for (std::uint32_t c = 0; c < hidden_size; ++c) {
            x[base + c] = x[base + c] * inv * weight[c];
        }
    });
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::cpu_linear(const CpuLinearEntry& entry,
                                              std::uint32_t batch_rows) {
    if (batch_rows == 0U || batch_rows > max_tokens_) {
        return core::Status::InvalidArgument("Invalid hybrid linear batch rows");
    }
    const float* x = nullptr;
    float* y = nullptr;
    switch (entry.role) {
        case LinearRole::Q:
            x = slot(scratch4_.norm_out);
            y = slot(scratch4_.q_buf);
            break;
        case LinearRole::K:
            x = slot(scratch4_.norm_out);
            y = slot(scratch4_.k_buf);
            break;
        case LinearRole::V:
            x = slot(scratch4_.norm_out);
            y = slot(scratch4_.v_buf);
            break;
        case LinearRole::O:
            x = slot(scratch4_.attn_out);
            y = slot(scratch4_.o_proj_out);
            break;
        case LinearRole::Gate:
            x = slot(scratch4_.norm_out);
            y = slot(scratch4_.mlp_gate);
            break;
        case LinearRole::Up:
            x = slot(scratch4_.norm_out);
            y = slot(scratch4_.mlp_up);
            break;
        case LinearRole::Down:
            x = slot(scratch4_.mlp_swiglu);
            y = slot(scratch4_.mlp_down);
            break;
    }
    if (!x || !y) {
        return core::Status::InvalidArgument("Hybrid linear shadow slot unavailable");
    }
    const CpuGgufLinearWeight& w = entry.weight;
    const std::size_t approx_work =
        static_cast<std::size_t>(batch_rows) * w.out_features * w.in_features;
    if (cpu_qact_src_ != x || cpu_qact_rows_ != batch_rows ||
        cpu_qact_cols_ != w.in_features || (w.in_features % 32U) != 0U) {
        prepare_cpu_q8_activation(x, batch_rows, w.in_features, cpu_qact_);
        cpu_qact_src_ = x;
        cpu_qact_rows_ = batch_rows;
        cpu_qact_cols_ = w.in_features;
    }
    auto run_rows = [&](std::uint32_t r0, std::uint32_t r1) -> bool {
        if ((w.in_features % 32U) == 0U && cpu_qact_src_ == x) {
            return cpu_gguf_linear_gemv_q8(w, cpu_qact_, y, r0, r1);
        }
        return cpu_gguf_linear_gemv(w, x, y, batch_rows, r0, r1);
    };
    if (active_threads_ <= 1U || w.out_features <= 64U || approx_work <= 32768ULL || !team_) {
        if (!run_rows(0U, w.out_features)) {
            return core::Status::InternalError("Hybrid GGUF linear GEMV failed");
        }
        return core::Status::Ok();
    }
    std::atomic<bool> failed{false};
    team_->parallel_for(w.out_features, [&](std::size_t r0, std::size_t r1) {
        if (!run_rows(static_cast<std::uint32_t>(r0), static_cast<std::uint32_t>(r1))) {
            failed.store(true, std::memory_order_relaxed);
        }
    });
    if (failed.load(std::memory_order_relaxed)) {
        return core::Status::InternalError("Hybrid GGUF linear GEMV failed");
    }
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::export_last_hidden_f16(std::uint16_t* dst,
                                                          std::uint32_t rows,
                                                          std::uint32_t hidden_size) const {
    if (!dst || rows == 0U || rows > std::max(max_tokens_, max_seqs_) ||
        hidden_size != cfg_.hidden_size) {
        return core::Status::InvalidArgument("Invalid hybrid last_hidden export args");
    }
    const float* src = slot(scratch4_.last_hidden);
    const std::size_t n = static_cast<std::size_t>(rows) * hidden_size;
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = core::gguf_f32_to_fp16(src[i]);
    }
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::cpu_qk_norm_rope(
    const core::DeviceSlice& q_norm_w, const core::DeviceSlice& k_norm_w,
    const std::int32_t* block_table, const std::int32_t* positions,
    const std::int32_t* token_seq_slots, std::uint32_t num_tokens, std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t block_size,
    std::uint32_t max_blocks_per_seq, float rope_theta, float rms_eps,
    const float* rope_inv_freq, std::uint32_t layer_rel, const std::int32_t* mrope_t,
    const std::int32_t* mrope_h, const std::int32_t* mrope_w, std::uint32_t mrope_s0,
    std::uint32_t mrope_s1) {
    if (layer_rel >= suffix_layers_ || suffix_layers_ == 0U || !block_table || !positions ||
        !token_seq_slots || num_tokens == 0U || num_tokens > max_tokens_ || head_dim == 0U ||
        head_dim > kMaxRopeStackDim || num_kv_heads == 0U || block_size == 0U ||
        max_blocks_per_seq == 0U) {
        return core::Status::InvalidArgument("Invalid hybrid QK norm/RoPE args");
    }
    float* q_buf = slot(scratch4_.q_buf);
    float* k_buf = slot(scratch4_.k_buf);
    const float* v_buf = slot(scratch4_.v_buf);
    const float* q_nw = static_cast<const float*>(q_norm_w.ptr);
    const float* k_nw = static_cast<const float*>(k_norm_w.ptr);
    const std::uint32_t q_dim = num_q_heads * head_dim;
    const std::uint32_t kv_dim = num_kv_heads * head_dim;
    const std::uint32_t half_dim = head_dim / 2U;
    const bool use_cached_freq = rope_inv_freq == nullptr && inv_freq_.size() == half_dim &&
                                 rope_theta == cached_rope_theta_;
    const float* freq_table =
        rope_inv_freq ? rope_inv_freq : (use_cached_freq ? inv_freq_.data() : nullptr);
    const bool mrope = mrope_t != nullptr && mrope_h != nullptr && mrope_w != nullptr;

    auto norm_head = [&](float* head, const float* w) {
        if (!w) return;
        double ss = 0.0;
        for (std::uint32_t d = 0; d < head_dim; ++d) {
            ss += static_cast<double>(head[d]) * static_cast<double>(head[d]);
        }
        const float inv = static_cast<float>(
            1.0 / std::sqrt(ss / static_cast<double>(head_dim) + static_cast<double>(rms_eps)));
        for (std::uint32_t d = 0; d < head_dim; ++d) {
            head[d] = head[d] * inv * w[d];
        }
    };
    auto rope_head = [&](float* head, const float* cos_tbl, const float* sin_tbl) {
        for (std::uint32_t d = 0; d < half_dim; ++d) {
            const float c = cos_tbl[d];
            const float s = sin_tbl[d];
            const float x0 = head[d];
            const float x1 = head[d + half_dim];
            head[d] = x0 * c - x1 * s;
            head[d + half_dim] = x1 * c + x0 * s;
        }
    };

    float cos_tbl[kMaxRopeStackDim];
    float sin_tbl[kMaxRopeStackDim];
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
        const std::int32_t pos = positions[t];
        const std::uint32_t seq_slot = static_cast<std::uint32_t>(token_seq_slots[t]);
        if (pos < 0 || token_seq_slots[t] < 0 || seq_slot >= max_seqs_) {
            return core::Status::InvalidArgument("Hybrid QK norm/RoPE token bounds");
        }
        const std::uint32_t logical_blk = static_cast<std::uint32_t>(pos) / block_size;
        const std::uint32_t slot_in_blk = static_cast<std::uint32_t>(pos) % block_size;
        if (logical_blk >= max_blocks_per_seq) {
            return core::Status::InvalidArgument("Hybrid QK norm/RoPE block bounds");
        }
        const std::int32_t phys_blk =
            block_table[static_cast<std::size_t>(seq_slot) * max_blocks_per_seq + logical_blk];
        if (phys_blk < 0 || static_cast<std::uint32_t>(phys_blk) >= kv_num_blocks_) {
            return core::Status::NotFound("Unallocated KV block during hybrid append");
        }
        for (std::uint32_t d = 0; d < half_dim; ++d) {
            const float freq =
                freq_table ? freq_table[d]
                           : (1.0f / std::pow(rope_theta,
                                              static_cast<float>(2U * d) / head_dim));
            std::int32_t rope_pos = pos;
            if (mrope) {
                rope_pos = d < mrope_s0
                               ? mrope_t[t]
                               : (d < mrope_s0 + mrope_s1 ? mrope_h[t] : mrope_w[t]);
            }
            const float angle = static_cast<float>(rope_pos) * freq;
            cos_tbl[d] = std::cos(angle);
            sin_tbl[d] = std::sin(angle);
        }
        float* q_tok = q_buf + static_cast<std::size_t>(t) * q_dim;
        for (std::uint32_t h = 0; h < num_q_heads; ++h) {
            float* q_head = q_tok + static_cast<std::size_t>(h) * head_dim;
            norm_head(q_head, q_nw);
            rope_head(q_head, cos_tbl, sin_tbl);
        }
        float* k_tok = k_buf + static_cast<std::size_t>(t) * kv_dim;
        const float* v_tok = v_buf + static_cast<std::size_t>(t) * kv_dim;
        const std::size_t kv_base =
            static_cast<std::size_t>(layer_rel) * kv_layer_elems_ +
            (static_cast<std::size_t>(phys_blk) * kv_block_tokens_ + slot_in_blk) * kv_dim_;
        for (std::uint32_t kh = 0; kh < num_kv_heads; ++kh) {
            float* k_head = k_tok + static_cast<std::size_t>(kh) * head_dim;
            norm_head(k_head, k_nw);
            rope_head(k_head, cos_tbl, sin_tbl);
            const std::size_t dst = kv_base + static_cast<std::size_t>(kh) * head_dim;
            const float* v_head = v_tok + static_cast<std::size_t>(kh) * head_dim;
            for (std::uint32_t d = 0; d < head_dim; ++d) {
                host_kv_k_[dst + d] = core::gguf_f32_to_fp16(k_head[d]);
                host_kv_v_[dst + d] = core::gguf_f32_to_fp16(v_head[d]);
            }
        }
    }
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::cpu_paged_attention(
    const std::int32_t* block_table, const std::int32_t* seq_lens,
    const std::int32_t* positions, const std::int32_t* token_seq_slots,
    std::uint32_t num_tokens, std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::uint32_t block_size, std::uint32_t max_blocks_per_seq,
    std::uint32_t layer_rel) {
    if (layer_rel >= suffix_layers_ || suffix_layers_ == 0U || !block_table || !seq_lens ||
        !positions || !token_seq_slots || num_tokens == 0U || num_tokens > max_tokens_ ||
        num_q_heads == 0U || num_kv_heads == 0U || head_dim == 0U || block_size == 0U ||
        (num_q_heads % num_kv_heads) != 0U) {
        return core::Status::InvalidArgument("Invalid hybrid paged attention args");
    }
    const float* q_buf = slot(scratch4_.q_buf);
    float* out_buf = slot(scratch4_.attn_out);
    const std::uint32_t q_dim = num_q_heads * head_dim;
    const std::uint32_t gqa_group = num_q_heads / num_kv_heads;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const std::uint16_t* k_layer =
        host_kv_k_.data() + static_cast<std::size_t>(layer_rel) * kv_layer_elems_;
    const std::uint16_t* v_layer =
        host_kv_v_.data() + static_cast<std::size_t>(layer_rel) * kv_layer_elems_;
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
        const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
        if (token_seq_slots[t] < 0 || slot >= max_seqs_ || positions[t] < 0) {
            return core::Status::InvalidArgument("Hybrid attention token bounds");
        }
    }
    std::atomic<bool> bad_block{false};
    auto run_head = [&](std::uint32_t t, std::uint32_t qh) {
        const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
        const std::uint32_t q_pos = static_cast<std::uint32_t>(positions[t]);
        const std::uint32_t seq_len = static_cast<std::uint32_t>(seq_lens[slot]);
        const std::uint32_t visible = std::min(seq_len, q_pos + 1U);
        const int32_t* seq_blocks =
            block_table + static_cast<std::size_t>(slot) * max_blocks_per_seq;
        const float* q_row = q_buf + static_cast<std::size_t>(t) * q_dim;
        float* out_row = out_buf + static_cast<std::size_t>(t) * q_dim;
        const std::uint32_t kvh = qh / gqa_group;
        const float* q_head = q_row + static_cast<std::size_t>(qh) * head_dim;
        float* o_head = out_row + static_cast<std::size_t>(qh) * head_dim;
        std::fill(o_head, o_head + head_dim, 0.0f);
        float m_i = -1e30f;
        float l_i = 0.0f;
        const std::uint32_t num_blks = (visible + block_size - 1U) / block_size;
        for (std::uint32_t lb = 0; lb < num_blks; ++lb) {
            const std::int32_t phys = seq_blocks[lb];
            if (phys < 0 || static_cast<std::uint32_t>(phys) >= kv_num_blocks_) {
                bad_block.store(true, std::memory_order_relaxed);
                return;
            }
            const std::uint32_t p_in_blk_end =
                std::min(block_size, visible - lb * block_size);
            const std::size_t blk_base =
                static_cast<std::size_t>(phys) * kv_block_tokens_ * kv_dim_ +
                static_cast<std::size_t>(kvh) * head_dim;
            for (std::uint32_t sb = 0; sb < p_in_blk_end; ++sb) {
                const std::size_t slot_off = blk_base + static_cast<std::size_t>(sb) * kv_dim_;
                const std::uint16_t* k_head = k_layer + slot_off;
                const std::uint16_t* v_head = v_layer + slot_off;
                float dot = 0.0f;
                for (std::uint32_t d = 0; d < head_dim; ++d) {
                    dot += q_head[d] * core::gguf_fp16_to_f32(k_head[d]);
                }
                const float score = dot * inv_sqrt_d;
                if (score > m_i) {
                    const float alpha = std::exp(m_i - score);
                    l_i = l_i * alpha + 1.0f;
                    m_i = score;
                    for (std::uint32_t d = 0; d < head_dim; ++d) {
                        o_head[d] = o_head[d] * alpha + core::gguf_fp16_to_f32(v_head[d]);
                    }
                } else {
                    const float p_ij = std::exp(score - m_i);
                    l_i += p_ij;
                    for (std::uint32_t d = 0; d < head_dim; ++d) {
                        o_head[d] += p_ij * core::gguf_fp16_to_f32(v_head[d]);
                    }
                }
            }
        }
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (std::uint32_t d = 0; d < head_dim; ++d) {
            o_head[d] *= inv_l;
        }
    };
    const std::uint32_t total_tasks = num_tokens * num_q_heads;
    if (active_threads_ <= 1U || total_tasks <= 4U ||
        (num_tokens == 1U && static_cast<std::uint32_t>(positions[0]) < 128U) || !team_) {
        for (std::uint32_t idx = 0; idx < total_tasks; ++idx) {
            run_head(idx / num_q_heads, idx % num_q_heads);
            if (bad_block.load(std::memory_order_relaxed)) break;
        }
    } else {
        team_->parallel_for(total_tasks, [&](std::size_t i0, std::size_t i1) {
            for (std::size_t idx = i0; idx < i1; ++idx) {
                if (bad_block.load(std::memory_order_relaxed)) return;
                const std::uint32_t u = static_cast<std::uint32_t>(idx);
                run_head(u / num_q_heads, u % num_q_heads);
            }
        }, 1);
    }
    if (bad_block.load(std::memory_order_relaxed)) {
        return core::Status::NotFound("Unallocated KV block during hybrid attention");
    }
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::cpu_swiglu(std::uint32_t rows, std::uint32_t inter_dim) {
    if (rows == 0U || rows > max_tokens_ || inter_dim == 0U ||
        inter_dim != cfg_.intermediate_size) {
        return core::Status::InvalidArgument("Invalid hybrid SwiGLU args");
    }
    cpu_qact_src_ = nullptr;
    const float* gate = slot(scratch4_.mlp_gate);
    const float* up = slot(scratch4_.mlp_up);
    float* out = slot(scratch4_.mlp_swiglu);
    const std::size_t n = static_cast<std::size_t>(rows) * inter_dim;
    auto body = [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
    };
    if (team_ && active_threads_ > 1U && n > 4096U) {
        team_->parallel_for(n, [&](std::size_t b, std::size_t e) { body(b, e); });
    } else {
        body(0, n);
    }
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::cpu_add_residual(std::uint32_t count) {
    if (count == 0U || count > max_tokens_ * cfg_.hidden_size) {
        return core::Status::InvalidArgument("Invalid hybrid add_residual args");
    }
    const float* addend = slot(scratch4_.mlp_down);
    float* accum = slot(scratch4_.residual);
    for (std::uint32_t i = 0; i < count; ++i) {
        accum[i] += addend[i];
    }
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::cpu_gather_rows(const std::int32_t* row_indices,
                                                   std::uint32_t num_rows,
                                                   std::uint32_t row_elems) {
    if (!row_indices || num_rows == 0U || num_rows > std::max(max_tokens_, max_seqs_) ||
        row_elems != cfg_.hidden_size) {
        return core::Status::InvalidArgument("Invalid hybrid gather_rows args");
    }
    const float* src = slot(scratch4_.residual);
    float* dst = slot(scratch4_.last_hidden);
    for (std::uint32_t r = 0; r < num_rows; ++r) {
        const std::int32_t idx = row_indices[r];
        if (idx < 0 || static_cast<std::uint32_t>(idx) >= step_tokens_) {
            return core::Status::InvalidArgument("Hybrid gather row out of range");
        }
        std::memcpy(dst + static_cast<std::size_t>(r) * row_elems,
                    src + static_cast<std::size_t>(idx) * row_elems,
                    static_cast<std::size_t>(row_elems) * sizeof(float));
    }
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::cpu_lm_head(float* logits_out, std::uint32_t num_seqs,
                                               std::uint32_t hidden_size,
                                               std::uint32_t vocab_size) {
    if (!logits_out || !lm_head_weight_.data || num_seqs == 0U ||
        num_seqs > std::max(max_tokens_, max_seqs_) || hidden_size != cfg_.hidden_size ||
        vocab_size != cfg_.vocab_size) {
        return core::Status::InvalidArgument("Invalid hybrid LM head args");
    }
    const float* hidden = slot(scratch4_.last_hidden);
    for (std::uint32_t s = 0; s < num_seqs; ++s) {
        const float* h = hidden + static_cast<std::size_t>(s) * hidden_size;
        float* out = logits_out + static_cast<std::size_t>(s) * vocab_size;
        if (active_threads_ <= 1U || vocab_size <= 64U || !team_) {
            if (!cpu_gguf_linear_gemv(lm_head_weight_, h, out, 1U, 0U, vocab_size)) {
                return core::Status::InternalError("Hybrid lm_head GEMV failed");
            }
        } else {
            std::atomic<bool> failed{false};
            team_->parallel_for(vocab_size, [&](std::size_t r0, std::size_t r1) {
                if (!cpu_gguf_linear_gemv(lm_head_weight_, h, out, 1U,
                                          static_cast<std::uint32_t>(r0),
                                          static_cast<std::uint32_t>(r1))) {
                    failed.store(true, std::memory_order_relaxed);
                }
            });
            if (failed.load(std::memory_order_relaxed)) {
                return core::Status::InternalError("Hybrid lm_head GEMV failed");
            }
        }
    }
    return core::Status::Ok();
}

core::Status CudaGgufHybridWorker::cpu_sample_batch(
    const float* logits, std::uint32_t num_seqs, std::uint32_t vocab_size,
    const std::int32_t* const* history_ptrs, const std::uint32_t* history_lens,
    const core::SamplingParams& params, std::uint64_t* rng_states,
    std::int32_t* sampled_ids_out) {
    if (!logits || !rng_states || !sampled_ids_out || num_seqs == 0U ||
        num_seqs > max_seqs_ || vocab_size != cfg_.vocab_size) {
        return core::Status::InvalidArgument("Invalid hybrid CPU sampling args");
    }
    for (std::uint32_t s = 0; s < num_seqs; ++s) {
        const std::int32_t* hist = history_ptrs ? history_ptrs[s] : nullptr;
        const std::uint32_t hlen = history_lens ? history_lens[s] : 0U;
        sampled_ids_out[s] = core::sample_next_token(
            logits + static_cast<std::size_t>(s) * vocab_size, vocab_size, hist, hlen, params,
            rng_states[s], sampler_);
    }
    return core::Status::Ok();
}

}  // namespace udf::backends
