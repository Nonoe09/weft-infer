#include "cuda_kernels.cuh"
#include "cuda_vision_kernels.cuh"
#include "cuda_gguf_kernels.cuh"
#include "cuda_gguf_hybrid.hpp"
#include "cuda_cross_device_link.hpp"
#include "cuda_device_pool.hpp"
#include "cuda_gpu_stage.hpp"
#include "../cpu/cpu_thread_team.hpp"
#include "udf/pal/sys_probe.hpp"
#include "udf/backends/compute_backend.hpp"
#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/backends/kv_tier_helper.hpp"
#include "udf/backends/speculative_distribution.hpp"
#include "udf/core/hetero_planner.hpp"
#include "udf/core/multi_gpu_planner.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/gguf_quant.hpp"
#include "udf/core/paged_kv_layout.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/core/scratchpad.hpp"
#include "udf/core/vram_arena.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <vector>

#include <chrono>
#include <cstdlib>

namespace udf::backends {

namespace {

struct WeftMoeProfStats {
    bool enabled = false;
    bool inited = false;
    std::uint64_t prefill_calls = 0, decode_calls = 0;
    std::uint64_t total_layers_hint = 48;
    double p_mig_ms = 0, p_sync_ms = 0, p_sort_ms = 0, p_gpu_ms = 0, p_cpu_ms = 0, p_total_ms = 0;
    double d_mig_ms = 0, d_sync_ms = 0, d_sort_ms = 0, d_gpu_ms = 0, d_cpu_ms = 0, d_total_ms = 0;
    std::uint64_t d_hot_evals = 0, d_cold_evals = 0, d_migs = 0, d_gpu_kernels = 0;
    std::uint64_t p_hot_evals = 0, p_cold_evals = 0, p_migs = 0, p_gpu_kernels = 0;
    std::uint32_t cpu_threads = 0;
    bool is_hybrid = false;
    bool fused_active = false;
    void init() {
        if (inited) return;
        inited = true;
        const char* e = std::getenv("WEFT_PROFILE_MOE");
        enabled = (e && e[0] == '1');
    }
    ~WeftMoeProfStats() {
        if (!enabled || (prefill_calls == 0 && decode_calls == 0)) return;
        std::fprintf(stderr,
                     "\n=== WEFT_PROFILE_MOE (hybrid=%d fused=%d cpu_threads=%u) ===\n",
                     is_hybrid ? 1 : 0, fused_active ? 1 : 0, cpu_threads);
        if (prefill_calls) {
            std::fprintf(stderr,
                         "PREFILL calls=%llu | total=%.2fms | mig=%.2fms sync=%.2fms sort+h2d=%.2fms "
                         "gpu_hot=%.2fms cpu_cold=%.2fms | hot=%llu cold=%llu migs=%llu kernels=%llu\n",
                         static_cast<unsigned long long>(prefill_calls), p_total_ms, p_mig_ms,
                         p_sync_ms, p_sort_ms, p_gpu_ms, p_cpu_ms,
                         static_cast<unsigned long long>(p_hot_evals),
                         static_cast<unsigned long long>(p_cold_evals),
                         static_cast<unsigned long long>(p_migs),
                         static_cast<unsigned long long>(p_gpu_kernels));
        }
        if (decode_calls) {
            const double steps =
                std::max(1.0, static_cast<double>(decode_calls) / static_cast<double>(total_layers_hint));
            std::fprintf(stderr,
                         "DECODE calls=%llu (~%.1f tok) | total=%.2fms (%.3f ms/tok) | "
                         "mig=%.2fms (%.3f) sync=%.2fms (%.3f) sort+h2d=%.2fms (%.3f) "
                         "gpu_hot=%.2fms (%.3f) cpu_cold=%.2fms (%.3f) | "
                         "hot=%llu cold=%llu migs=%llu kernels=%llu\n",
                         static_cast<unsigned long long>(decode_calls), steps, d_total_ms,
                         d_total_ms / steps, d_mig_ms, d_mig_ms / steps, d_sync_ms,
                         d_sync_ms / steps, d_sort_ms, d_sort_ms / steps, d_gpu_ms,
                         d_gpu_ms / steps, d_cpu_ms, d_cpu_ms / steps,
                         static_cast<unsigned long long>(d_hot_evals),
                         static_cast<unsigned long long>(d_cold_evals),
                         static_cast<unsigned long long>(d_migs),
                         static_cast<unsigned long long>(d_gpu_kernels));
        }
    }
};

WeftMoeProfStats& weft_moe_prof() {
    static WeftMoeProfStats st;
    st.init();
    return st;
}

inline double weft_now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace


namespace {

constexpr std::size_t align_up(std::size_t val, std::size_t align) noexcept {
    return (val + align - 1ULL) & ~(align - 1ULL);
}

std::uint16_t f32_to_fp16(float f) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000U;
    std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    std::uint32_t mant = bits & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mant = (mant | 0x800000U) >> (1 - exp);
        return static_cast<std::uint16_t>(sign | ((mant + 0x1000U) >> 13));
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) |
                                      ((mant + 0x1000U) >> 13));
}

float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000U)) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;
    std::uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            std::uint32_t m = mant;
            std::uint32_t e = 127 - 14;
            while ((m & 0x0400U) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            f_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000U | (mant << 13);
    } else {
        f_bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

float bf16_to_f32(std::uint16_t b) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

core::Status unpack_gptq_qzeros_to_rowmajor(const std::int32_t* qzeros,
                                            std::uint32_t num_groups,
                                            std::uint32_t out_features,
                                            std::uint8_t* dst_rowmajor,
                                            std::size_t dst_row_stride_elems) {
    if (!qzeros || !dst_rowmajor || (out_features % 8U) != 0U) {
        return core::Status::InvalidArgument("Invalid GPTQ qzeros unpack arguments");
    }
    const std::uint32_t packed_cols = out_features / 8U;
    for (std::uint32_t g = 0; g < num_groups; ++g) {
        for (std::uint32_t n_blk = 0; n_blk < packed_cols; ++n_blk) {
            const std::uint32_t word = static_cast<std::uint32_t>(qzeros[g * packed_cols + n_blk]);
            for (std::uint32_t sub = 0; sub < 8U; ++sub) {
                const std::uint32_t raw_z = (word >> (sub * 4U)) & 0x0FU;
                const std::uint8_t z = static_cast<std::uint8_t>(std::min<std::uint32_t>(raw_z + 1U, 15U));
                const std::uint32_t n = n_blk * 8U + sub;
                dst_rowmajor[static_cast<std::size_t>(n) * dst_row_stride_elems + g] = z;
            }
        }
    }
    return core::Status::Ok();
}

std::string read_profile_text(const std::string& explicit_path) {
    std::array<std::string, 3> candidates = {explicit_path, "profile.json", "build/profile.json"};
    for (const auto& path : candidates) {
        if (path.empty()) {
            continue;
        }
        std::ifstream ifs(path);
        if (!ifs) {
            continue;
        }
        return std::string((std::istreambuf_iterator<char>(ifs)),
                           std::istreambuf_iterator<char>());
    }
    return {};
}

std::uint32_t extract_cuda_crossover_from_profile(const std::string& json_text) {
    if (json_text.empty()) {
        return 4U;
    }
    const std::size_t cp = json_text.find("\"pcie_crossover\"");
    if (cp == std::string::npos) {
        return 4U;
    }
    const std::size_t win_end = std::min(json_text.size(), cp + 600);
    const std::string_view win(json_text.data() + cp, win_end - cp);
    const std::size_t kp = win.find("\"crossover_batch_size\"");
    if (kp == std::string_view::npos) {
        return 4U;
    }
    std::size_t cur = win.find(':', kp);
    if (cur == std::string_view::npos) {
        return 4U;
    }
    ++cur;
    while (cur < win.size() &&
           (win[cur] == ' ' || win[cur] == '\t' || win[cur] == '\n')) {
        ++cur;
    }
    const unsigned long val = std::strtoul(std::string(win.substr(cur, 16)).c_str(), nullptr, 10);
    return (val > 0UL) ? static_cast<std::uint32_t>(val) : 4U;
}

bool is_decode_bucket(std::uint32_t tokens) noexcept {
    return tokens >= 1U && tokens <= 8U;
}

bool graph_debug_enabled() noexcept {
    static const bool enabled = std::getenv("WEFT_GRAPH_DEBUG") != nullptr;
    return enabled;
}





} // namespace

class CudaExecutionSession final : public IExecutionSession {
public:
    explicit CudaExecutionSession(const CudaSessionOptions& opts) : opts_(opts) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
            init_error_ = "No usable CUDA device available";
            return;
        }

        const bool multi_requested =
            (opts_.device_indices.size() > 1U) || opts_.allow_virtual_multi_stage;
        const std::string prof_txt = read_profile_text(opts_.profile_path);
        crossover_batch_size_ = extract_cuda_crossover_from_profile(prof_txt);

        if (!multi_requested) {
            const int target_dev = !opts_.device_indices.empty()
                                       ? opts_.device_indices[0]
                                       : static_cast<int>(opts_.device_index);
            if (target_dev < 0 || target_dev >= count) {
                init_error_ = "No usable CUDA device available";
                return;
            }
            cuda::ScopedCudaDevice dev_guard(target_dev);
            if (!dev_guard.ok()) {
                init_error_ = "cudaSetDevice failed";
                return;
            }
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, target_dev) != cudaSuccess) {
                init_error_ = "cudaGetDeviceProperties failed";
                return;
            }
            std::size_t free_b = 0;
            std::size_t total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                init_error_ = "cudaMemGetInfo failed";
                return;
            }

            core::GpuDeviceInfo info;
            info.device_id = target_dev;
            info.name = prop.name;
            info.sm_major = prop.major;
            info.sm_minor = prop.minor;
            info.total_vram_bytes = static_cast<std::uint64_t>(total_b);
            info.free_vram_bytes = static_cast<std::uint64_t>(free_b);
            info.caps.has_native_bf16 = (prop.major >= 8);
            info.caps.has_dp4a = (prop.major > 6) || (prop.major == 6 && prop.minor >= 1);
            info.caps.max_shared_mem_bytes = static_cast<std::uint32_t>(prop.sharedMemPerBlock);

            auto stg = std::make_unique<CudaGpuStage>();
            stg->stage_idx = 0;
            if (auto st = stg->init_device_context(info, 0ULL); !st.ok()) {
                init_error_ = st.message();
                return;
            }
            std::size_t free_after = free_b;
            std::size_t total_after = total_b;
            if (cudaMemGetInfo(&free_after, &total_after) == cudaSuccess) {
                info.free_vram_bytes = static_cast<std::uint64_t>(free_after);
                info.total_vram_bytes = static_cast<std::uint64_t>(total_after);
            }
            const auto budgets = core::compute_multi_gpu_stage_budgets(
                {info}, opts_.vram_budget_bytes, opts_.tensor_split);
            stg->vram_budget_bytes = budgets.empty() ? 0ULL : budgets[0];
            stg->tc_ok = stg->ctx.info.caps.has_native_bf16 && (std::getenv("WEFT_TC_VERIFY") != nullptr);
            if (stg->tc_ok) {
                (void)stg->ensure_tc_partial(static_cast<std::size_t>(8U) * 8U * 40960U);
            }
            stages_.push_back(std::move(stg));
            device_ready_ = true;
            return;
        }

        // Multi-Stage initialization (real multi-GPU or single-GPU virtual multi-stage).
        std::vector<int> stage_dev_ids;
        if (opts_.device_indices.size() > 1U) {
            stage_dev_ids = opts_.device_indices;
        } else {
            const int base_dev = !opts_.device_indices.empty()
                                     ? opts_.device_indices[0]
                                     : static_cast<int>(opts_.device_index);
            stage_dev_ids = {base_dev, base_dev};
        }

        std::vector<int> unique_phys;
        for (int dev_id : stage_dev_ids) {
            if (dev_id < 0 || dev_id >= count) {
                init_error_ = "Requested CUDA device index out of range: " + std::to_string(dev_id);
                return;
            }
            if (std::find(unique_phys.begin(), unique_phys.end(), dev_id) == unique_phys.end()) {
                unique_phys.push_back(dev_id);
            }
        }
        virtual_multi_stage_ = (stage_dev_ids.size() > unique_phys.size());

        core::MultiGpuPolicy phys_policy;
        phys_policy.mode = core::MultiGpuSelectionMode::Explicit;
        phys_policy.explicit_device_ids = unique_phys;
        phys_policy.disable_p2p = opts_.disable_p2p || virtual_multi_stage_;
        auto pool_res = cuda::CudaDevicePool::create(phys_policy);
        if (!pool_res.ok()) {
            init_error_ = pool_res.status().message();
            return;
        }
        device_pool_ = std::move(pool_res.value());

        planner_policy_.mode = core::MultiGpuSelectionMode::Explicit;
        planner_policy_.explicit_device_ids = stage_dev_ids;
        planner_policy_.tensor_split = opts_.tensor_split;
        planner_policy_.disable_p2p = phys_policy.disable_p2p;
        planner_policy_.allow_virtual_multi_stage = virtual_multi_stage_;

        std::vector<core::GpuDeviceInfo> init_stage_infos;
        init_stage_infos.reserve(stage_dev_ids.size());
        stages_.reserve(stage_dev_ids.size());
        for (std::size_t si = 0; si < stage_dev_ids.size(); ++si) {
            const int dev_id = stage_dev_ids[si];
            const cuda::CudaDeviceContext* pctx = device_pool_->find_by_device_id(dev_id);
            if (!pctx) {
                init_error_ = "Missing physical CudaDeviceContext for device " + std::to_string(dev_id);
                reset_allocations();
                return;
            }
            init_stage_infos.push_back(pctx->info);
            auto stg = std::make_unique<CudaGpuStage>();
            stg->stage_idx = static_cast<int>(si);
            if (auto st = stg->init_device_context(pctx->info, pctx->active_p2p_peer_mask); !st.ok()) {
                init_error_ = st.message();
                reset_allocations();
                return;
            }
            stg->tc_ok = stg->ctx.info.caps.has_native_bf16 && (std::getenv("WEFT_TC_VERIFY") != nullptr);
            if (stg->tc_ok) {
                cuda::ScopedCudaDevice dev_guard(stg->device_id);
                (void)stg->ensure_tc_partial(static_cast<std::size_t>(8U) * 8U * 40960U);
            }
            stages_.push_back(std::move(stg));
        }
        multi_stage_requested_ = true;
        refresh_planner_devices_from_stages();
        device_ready_ = true;
    }

    ~CudaExecutionSession() override { reset_allocations(); }

    void set_progress_callback(std::function<void(int)> cb) override {
        progress_cb_ = std::move(cb);
    }

    std::string backend_name() const override { return "cuda"; }
    std::uint64_t wired_budget_bytes() const noexcept override {
        std::uint64_t total = 0;
        for (const auto& s : stages_) total += s->vram_budget_bytes;
        return total;
    }
    std::uint64_t allocated_device_bytes() const noexcept override {
        std::uint64_t total = 0;
        for (const auto& s : stages_) total += s->allocated_vram_bytes;
        return total;
    }
    ArenaTelemetry arena_telemetry() const noexcept override {
        ArenaTelemetry t;
        if (stages_.empty()) return t;
        const auto& s0 = *stages_[0];
        const auto st = s0.arena.stats();
        t.page_bytes = st.page_bytes;
        t.kv_blocks_per_page = st.kv_blocks_per_page;
        t.kv_slab_pages = st.kv_slab_pages;
        t.peak_kv_slab_pages = st.peak_kv_slab_pages;
        t.active_kv_blocks = st.active_kv_blocks;
        t.peak_kv_blocks = st.peak_active_kv_blocks;
        t.hetero_mode = s0.hetero_plan.effective_policy;
        t.hetero_offload_active = s0.hetero_offload_active;
        t.hot_expert_hits = hetero_hot_hits_;
        t.hot_expert_misses = hetero_hot_misses_;
        t.cpu_cold_expert_evals = hetero_cpu_cold_evals_;
        t.pcie_cold_weight_h2d_bytes = hetero_pcie_cold_h2d_bytes_;
        for (const auto& s : stages_) {
            const auto ss = s->arena.stats();
            t.total_pages += ss.total_pages;
            t.budget_total_pages += s->hetero_plan.budget_total_pages;
            t.hot_expert_capacity_slots += s->hetero_plan.hot_expert_slots;
            t.arena_evictions += ss.evictions;
        }
        tiered_kv_.fill_telemetry(t);
        return t;
    }
    OffloadTelemetry offload_telemetry() const noexcept override {
        OffloadTelemetry o = offload_info_;
        if (gguf_moe_) {
            std::uint32_t total_exp = 0;
            std::uint32_t total_hot_slots = 0;
            std::uint64_t total_migs = 0;
            std::uint64_t total_hot = 0;
            std::uint64_t total_evals = 0;
            std::uint64_t total_host = 0;
            for (const auto& s : stages_) {
                total_exp += s->gguf_moe_total_experts;
                total_hot_slots += s->gguf_moe_hot_slots;
                total_migs += s->moe_migrations;
                total_hot += s->moe_hot_evals;
                total_evals += s->moe_total_evals;
                total_host += s->gguf_moe_host_bytes;
            }
            o.total_experts = total_exp;
            if (gguf_moe_hybrid_) {
                o.moe_hybrid = true;
                o.gpu_experts = total_hot_slots;
                o.hot_migrations = total_migs;
                o.ram_expert_mb = static_cast<double>(total_host) / (1024.0 * 1024.0);
                o.ram_weights_mb = o.ram_expert_mb;
                o.active = true;
                o.hot_hit_rate = total_evals > 0
                                     ? static_cast<double>(total_hot) / static_cast<double>(total_evals)
                                     : 0.0;
            } else {
                o.gpu_experts = total_exp;
                o.hot_hit_rate = 1.0;
            }
        }
        return o;
    }
    MultiGpuTelemetry multi_gpu_telemetry() const override {
        MultiGpuTelemetry t;
        t.active = (stages_.size() > 1U);
        t.virtual_multi_stage = virtual_multi_stage_;
        t.lm_head_returns_to_stage0 = lm_head_returns_to_stage0_;
        t.link_mode = link_mode_str_;
        t.stages.reserve(stages_.size());
        for (const auto& s : stages_) {
            MultiGpuStageTelemetry st;
            st.stage_index = s->stage_idx;
            st.device_id = s->device_id;
            st.layer_start = s->layer_start;
            st.layer_end = s->layer_end;
            st.allocated_vram_bytes = s->allocated_vram_bytes;
            st.hot_expert_slots = gguf_moe_hybrid_ ? s->gguf_moe_hot_slots : s->gguf_moe_total_experts;
            st.hot_expert_hits = s->moe_hot_evals;
            st.cold_expert_evals = s->moe_cold_evals;
            st.hot_migrations = s->moe_migrations;
            t.stages.push_back(std::move(st));
        }
        return t;
    }
    std::string multi_gpu_plan_summary() const override {
        if (active_multi_plan_.stages.empty()) return {};
        return active_multi_plan_.format_plan_summary();
    }
    std::uint64_t graph_replay_count() const noexcept override {
        if (stages_.empty()) return 0;
        std::uint64_t total = 0;
        for (const auto& s : stages_) {
            total += s->head_graph_replays;
        }
        if (stages_.size() > 1U && total == 0) {
            total = stages_.front()->body_graph_replays;
        }
        return total;
    }
    core::Status synchronize() override {
        for (const auto& s : stages_) {
            if (!s || !s->ctx.compute_stream) continue;
            cuda::ScopedCudaDevice dev_guard(s->device_id);
            const cudaError_t err = cudaStreamSynchronize(s->ctx.compute_stream);
            if (err != cudaSuccess) {
                return core::Status::InternalError(std::string("CUDA synchronize failed: ") +
                                                   cudaGetErrorString(err));
            }
        }
        return core::Status::Ok();
    }
    void hint_decode_step(std::uint32_t num_tokens) noexcept override {
        if (graph_debug_enabled())
            std::fprintf(stderr, "[gdbg] hint tok=%u\n", num_tokens);
        decode_hint_tokens_ = num_tokens;
    }
    std::size_t activation_elem_bytes() const noexcept override { return sizeof(std::uint16_t); }
    bool manages_own_kv_pool() const noexcept override { return true; }

    /// Stages the scaled RoPE table on the device the first time this host pointer
    /// is seen; the engine reuses one table for the whole run.
    const float* upload_rope_inv_freq(CudaGpuStage& s, const float* host, std::uint32_t head_dim) {
        if (!host || head_dim < 2U) return nullptr;
        const std::size_t floats = head_dim / 2U;
        if (!s.d_rope_inv_freq) {
            cuda::ScopedCudaDevice dev_guard(s.device_id);
            void* p = s.alloc_device_bytes(64U * sizeof(float));
            if (!p) {
                s.d_rope_inv_freq = nullptr;
                return nullptr;
            }
            s.d_rope_inv_freq = static_cast<float*>(p);
            s.cached_rope_inv_host = nullptr;
        }
        if (s.cached_rope_inv_host != host || s.cached_rope_inv_floats != floats) {
            if (cudaMemcpyAsync(s.d_rope_inv_freq, host, floats * sizeof(float),
                                cudaMemcpyHostToDevice, s.ctx.compute_stream) != cudaSuccess) {
                return nullptr;
            }
            s.cached_rope_inv_host = host;
            s.cached_rope_inv_floats = floats;
        }
        return s.d_rope_inv_freq;
    }

    /// Opens a step for a tail stage, which never calls embedding_lookup.
    core::Status begin_step(std::uint32_t num_tokens, const void* host_scratch) override {
        if (!device_ready_ || stages_.empty() || !stages_[0]->d_scratch) {
            return core::Status::NotSupported("CudaExecutionSession not initialized");
        }
        if (num_tokens == 0 || num_tokens > scratch_plan_.max_tokens) {
            return core::Status::InvalidArgument("num_tokens exceeds CUDA scratchpad capacity");
        }
        abort_active_step();
        if (host_scratch) host_scratch_base_ = static_cast<const std::uint8_t*>(host_scratch);
        step_active_ = true;
        ++hetero_step_id_;
        if (tiered_kv_.active) {
            ++tiered_kv_.step_id;
        }
        step_num_tokens_ = num_tokens;
        // Activations are injected directly, so there is no embedding to mirror.
        pending_embed_residual_mirror_ = false;
        cur_layer_idx_ = 0;
        active_stage_idx_ = 0;
        gather_done_this_step_ = false;
        hiradix_dirty_this_step_ = false;
        for (auto& s : stages_) {
            s->kv_meta_copied_this_step = false;
            s->pending_fuse.reset();
        }
        return core::Status::Ok();
    }

    void bind_host_scratch(const void* base) noexcept override {
        if (base) host_scratch_base_ = static_cast<const std::uint8_t*>(base);
    }

    core::Status swap_out_kv_blocks(std::uint32_t seq_slot,
                                    std::uint32_t start_block,
                                    std::uint32_t end_block) override {
        if (!tiered_kv_.active || stages_.empty()) {
            return core::Status::NotSupported("CUDA KV tiering not active (use --kv-cache-dir or --vram-budget)");
        }
        if (seq_slot >= tiered_kv_.cfg.max_seqs || end_block > tiered_kv_.cfg.max_blocks_per_seq) {
            return core::Status::InvalidArgument("Invalid swap_out_kv_blocks range");
        }
        if (auto st = synchronize(); !st.ok()) {
            return st;
        }
        const std::size_t row =
            static_cast<std::size_t>(seq_slot) * tiered_kv_.cfg.max_blocks_per_seq;
        for (std::uint32_t lb = start_block; lb < end_block; ++lb) {
            const std::int32_t phys = tiered_kv_.logical_to_phys[row + lb];
            if (phys < 0) {
                continue;
            }
            if (auto st = offload_phys_block_to_kv_tier(seq_slot, lb, phys); !st.ok()) {
                return st;
            }
            free_slot_all_stages(phys);
            tiered_kv_.logical_to_phys[row + lb] = -1;
            tiered_kv_.append_block_table[row + lb] = -1;
            tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] = phys;
        }
        return core::Status::Ok();
    }

    [[nodiscard]] std::uint32_t kv_layers() const noexcept {
        return hybrid_active_ ? hybrid_gpu_layers_ : cfg_.num_hidden_layers;
    }

    void set_single_stage_full_range(const core::ModelConfig& cfg) noexcept {
        if (stages_.empty()) return;
        auto& s0 = *stages_[0];
        s0.layer_start = 0U;
        s0.layer_end = (hybrid_active_ && hybrid_gpu_layers_ < cfg.num_hidden_layers)
                           ? hybrid_gpu_layers_
                           : cfg.num_hidden_layers;
        s0.has_embd = (!hybrid_active_ || hybrid_gpu_layers_ > 0U);
        s0.has_final_norm = (!hybrid_active_ || hybrid_gpu_head_);
        s0.has_lm_head = (!hybrid_active_ || hybrid_gpu_head_);
        head_stage_idx_ = 0U;
        active_stage_idx_ = 0U;
        lm_head_returns_to_stage0_ = false;
    }

    core::Status prepare_stage_runtime(CudaGpuStage& s,
                                       const core::ModelConfig& cfg,
                                       std::uint32_t max_batch_tokens,
                                       std::uint32_t head_capacity,
                                       std::uint32_t max_seqs,
                                       std::uint32_t max_seq_len,
                                       bool allocate_head) {
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok()) {
            return core::Status::InternalError("ScopedCudaDevice failed in prepare_stage_runtime");
        }
        if (auto st = s.staging_ring.init(s.device_id); !st.ok()) {
            return st;
        }

        std::size_t scratch_alloc_bytes = scratch_plan_.total_bytes;
        if (hybrid_active_ && !allocate_head) {
            const std::size_t elem2 = sizeof(std::uint16_t);
            const std::size_t t = static_cast<std::size_t>(max_batch_tokens);
            const std::size_t h = cfg_.hidden_size;
            const std::size_t end_a = scratch_plan_.o_proj_out + t * h * elem2;
            const std::size_t end_b = scratch_plan_.mlp_down + t * h * elem2;
            scratch_alloc_bytes = align_up(std::max(end_a, end_b), 256ULL);
        }
        if (stages_.size() > 1U) {
            scratch_alloc_bytes = std::max(scratch_alloc_bytes, scratch_plan_.total_bytes);
        }
        s.d_scratch_bytes = scratch_alloc_bytes;
        s.d_scratch = static_cast<std::uint8_t*>(s.alloc_device_bytes(scratch_alloc_bytes));
        if (!s.d_scratch) {
            return core::Status::NotSupported(
                "CUDA scratchpad allocation exceeds --vram-budget / safe_working_set_bytes");
        }
        cudaMemsetAsync(s.d_scratch, 0, scratch_alloc_bytes, s.ctx.compute_stream);

        {
            const std::uint32_t xq_rows = std::max(max_batch_tokens, head_capacity);
            std::uint64_t max_in = cfg.hidden_size;
            max_in = std::max<std::uint64_t>(max_in, cfg.intermediate_size);
            max_in = std::max<std::uint64_t>(max_in, cfg.moe_intermediate_size);
            max_in = std::max<std::uint64_t>(max_in, cfg.shared_expert_intermediate_size);
            if (max_in >= 32ULL) {
                const std::size_t xq_bytes =
                    static_cast<std::size_t>(xq_rows) *
                    static_cast<std::size_t>(max_in / 32ULL) *
                    sizeof(cuda_kernels::CudaQ8Block);
                s.d_xq = static_cast<cuda_kernels::CudaQ8Block*>(s.alloc_device_bytes(xq_bytes));
                s.d_xq_bytes = s.d_xq ? xq_bytes : 0U;
            }
        }

        {
            const std::size_t attn_partial_bytes =
                16ULL * static_cast<std::size_t>(cfg_.num_attention_heads) * 8ULL *
                (static_cast<std::size_t>(cfg_.head_dim) + 2ULL) * sizeof(float);
            s.d_attn_partial = static_cast<float*>(s.alloc_device_bytes(attn_partial_bytes));
            s.d_attn_partial_bytes = s.d_attn_partial ? attn_partial_bytes : 0U;
        }

        if (!hybrid_active_ && stages_.size() == 1U) {
            s.d_int8_wire = static_cast<std::uint8_t*>(s.alloc_device_bytes(
                static_cast<std::size_t>(max_batch_tokens) * (cfg.hidden_size + 2U)));
            if (!s.d_int8_wire) {
                return core::Status::NotSupported(
                    "CUDA INT8 wire staging exceeds --vram-budget / safe_working_set_bytes");
            }
        }

        const std::uint32_t stage_layers = std::max<std::uint32_t>(1U, s.layer_count());
        std::size_t cur = 0;
        auto alloc_meta = [&](std::size_t bytes) {
            cur = align_up(cur, 256);
            const std::size_t off = cur;
            cur += bytes;
            return off;
        };
        s.meta_layout = CudaMetaLayout{};
        s.meta_layout.token_ids_off = alloc_meta(max_batch_tokens * sizeof(std::int32_t));
        s.meta_layout.positions_off = alloc_meta(max_batch_tokens * sizeof(std::int32_t));
        s.meta_layout.positions_t_off = alloc_meta(max_batch_tokens * sizeof(std::int32_t));
        s.meta_layout.positions_h_off = alloc_meta(max_batch_tokens * sizeof(std::int32_t));
        s.meta_layout.positions_w_off = alloc_meta(max_batch_tokens * sizeof(std::int32_t));
        s.meta_layout.token_seq_slots_off = alloc_meta(max_batch_tokens * sizeof(std::int32_t));
        s.meta_layout.last_token_indices_off = alloc_meta(head_capacity * sizeof(std::int32_t));
        s.meta_layout.block_table_off =
            alloc_meta(static_cast<std::size_t>(max_seqs) * kv_plan_.max_blocks_per_seq *
                       sizeof(std::int32_t));
        s.meta_layout.seq_lens_off = alloc_meta(max_seqs * sizeof(std::int32_t));
        s.meta_layout.out_tokens_off = alloc_meta(head_capacity * sizeof(std::int32_t));
        s.meta_layout.rng_states_off = alloc_meta(head_capacity * sizeof(std::uint64_t));
        s.meta_layout.sample_dyn_off = alloc_meta(sizeof(cuda_kernels::CudaSampleDynamicMeta));
        s.meta_layout.rep_history_lens_off = alloc_meta(head_capacity * sizeof(std::uint32_t));
        s.meta_layout.rep_history_cap_ints = max_seq_len + 64U;
        s.meta_layout.rep_history_off =
            alloc_meta(static_cast<std::size_t>(head_capacity) *
                       s.meta_layout.rep_history_cap_ints * sizeof(std::int32_t));
        const std::uint32_t meta_stage_extra =
            2U * std::min(kv_plan_.max_blocks_per_seq,
                          std::max<std::uint32_t>(opts_.kv_tier.kv_sparse_topk, 256U));
        s.meta_layout.arena_kv_off256_off =
            alloc_meta(static_cast<std::size_t>(stage_layers) *
                       (kv_plan_.num_blocks + meta_stage_extra) * sizeof(std::uint32_t));
        const std::uint32_t compact_bt_stride = std::max(
            kv_plan_.max_blocks_per_seq,
            opts_.kv_tier.sink_blocks + opts_.kv_tier.recent_window_blocks +
                std::min(kv_plan_.max_blocks_per_seq,
                         std::max<std::uint32_t>(opts_.kv_tier.kv_sparse_topk, 256U)) +
                4U);
        s.meta_layout.compact_block_table_off =
            alloc_meta(static_cast<std::size_t>(stage_layers) * max_seqs *
                       compact_bt_stride * sizeof(std::int32_t));
        s.meta_layout.compact_seq_lens_off =
            alloc_meta(static_cast<std::size_t>(stage_layers) * max_seqs * sizeof(std::int32_t));
        s.meta_layout.total_bytes = align_up(cur, 256);

        if (cudaHostAlloc(&s.h_meta_pinned, s.meta_layout.total_bytes, cudaHostAllocDefault) !=
            cudaSuccess) {
            return core::Status::InternalError("Failed to allocate pinned step metadata");
        }
        std::memset(s.h_meta_pinned, 0, s.meta_layout.total_bytes);
        s.d_meta = static_cast<std::uint8_t*>(s.alloc_device_bytes(s.meta_layout.total_bytes));

        if (allocate_head) {
            const std::size_t partials_bytes =
                static_cast<std::size_t>(head_capacity) * CudaGpuStage::kMaxSampleStages * 128ULL *
                sizeof(cuda_kernels::CudaSampleCandidate);
            s.d_sample_partials = static_cast<cuda_kernels::CudaSampleCandidate*>(
                s.alloc_device_bytes(partials_bytes));
            if (!s.d_meta || !s.d_sample_partials) {
                return core::Status::NotSupported(
                    "CUDA metadata/sampling buffer exceeds VRAM budget");
            }

            const std::size_t row_bytes =
                static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float);
            s.d_spec_probabilities =
                static_cast<float*>(s.alloc_device_bytes((6U + head_capacity) * row_bytes));
            s.d_spec_workspace.keys_in = static_cast<float*>(s.alloc_device_bytes(row_bytes));
            const std::size_t partial_row_bytes = std::max(row_bytes,
                static_cast<std::size_t>(head_capacity) *
                    ((cfg_.vocab_size + 255U) / 256U) * sizeof(float));
            s.d_spec_workspace.keys_out =
                static_cast<float*>(s.alloc_device_bytes(partial_row_bytes));
            s.d_spec_workspace.ids_in =
                static_cast<std::int32_t*>(s.alloc_device_bytes(row_bytes));
            s.d_spec_workspace.ids_out =
                static_cast<std::int32_t*>(s.alloc_device_bytes(partial_row_bytes));
            s.d_spec_workspace.conf_sums =
                static_cast<float*>(s.alloc_device_bytes(partial_row_bytes));
            s.d_spec_workspace.sort_bytes =
                cuda_kernels::speculative_sort_scratch_bytes(cfg_.vocab_size);
            s.d_spec_workspace.sort_temp = s.alloc_device_bytes(s.d_spec_workspace.sort_bytes);
            s.d_spec_drafts =
                static_cast<const float**>(s.alloc_device_bytes(6U * sizeof(float*)));
            s.d_spec_ids =
                static_cast<std::int32_t*>(s.alloc_device_bytes(6U * sizeof(std::int32_t)));
            s.d_spec_result = static_cast<cuda_kernels::CudaSpecResult*>(
                s.alloc_device_bytes(sizeof(cuda_kernels::CudaSpecResult)));
            if (!s.d_spec_probabilities || !s.d_spec_workspace.keys_in ||
                !s.d_spec_workspace.keys_out || !s.d_spec_workspace.ids_in ||
                !s.d_spec_workspace.ids_out || !s.d_spec_workspace.conf_sums ||
                !s.d_spec_workspace.sort_temp || !s.d_spec_drafts || !s.d_spec_ids ||
                !s.d_spec_result) {
                return core::Status::NotSupported("CUDA speculative scratch exceeds VRAM budget");
            }
            for (std::uint32_t i = 0; i < s.spec_snapshots.size(); ++i) {
                auto& descriptor = s.spec_snapshots[i];
                descriptor.backend = SpeculativeDistribution::Cuda;
                descriptor.vocab = cfg_.vocab_size;
                descriptor.probabilities =
                    s.d_spec_probabilities + static_cast<std::size_t>(i) * cfg_.vocab_size;
                descriptor.device = reinterpret_cast<void*>(
                    static_cast<std::uintptr_t>(s.device_id) + 1U);
            }
        } else if (!s.d_meta) {
            return core::Status::NotSupported("CUDA metadata buffer exceeds VRAM budget");
        }
        return core::Status::Ok();
    }

    core::Status prepare_runtime(const core::ModelConfig& cfg, std::uint32_t max_batch_tokens) {
        cfg_ = cfg;
        stats_ = WeightMemoryStats{};
        handles_ = core::ModelWeightHandles{};
        handles_.layers.resize(cfg.num_hidden_layers);
        if (stages_.size() == 1U) {
            hybrid_gpu_head_ = hybrid_active_ && hybrid_gpu_layers_ > 0U;
        }

        max_batch_tokens = std::max<std::uint32_t>(8U, max_batch_tokens);
        const std::uint32_t head_capacity = std::max<std::uint32_t>(8U, opts_.max_seqs);
        const std::uint32_t max_seqs = std::max<std::uint32_t>(1U, opts_.max_seqs);
        const std::uint32_t max_seq_len =
            std::max<std::uint32_t>(opts_.max_seq_len, max_batch_tokens + 64U);

        auto sp_res = core::ActivationScratchpadPlan::build(
            cfg_, max_batch_tokens, head_capacity, sizeof(std::uint16_t));
        if (!sp_res.ok()) {
            return sp_res.status();
        }
        scratch_plan_ = sp_res.value();

        auto kv_res = core::PagedKvPoolPlan::build(
            cfg_, max_seq_len, max_seqs, 0, sizeof(std::uint16_t), opts_.kv_quant);
        if (!kv_res.ok()) {
            return kv_res.status();
        }
        kv_plan_ = kv_res.value();

        if (hybrid_active_ && hybrid_gpu_layers_ == 0U && stages_.size() == 1U) {
            stages_[0]->d_scratch_bytes = 0;
            return core::Status::Ok();
        }

        for (std::size_t si = 0; si < stages_.size(); ++si) {
            const bool alloc_head =
                (stages_.size() == 1U) ? (!hybrid_active_ || hybrid_gpu_head_)
                                       : (si == head_stage_idx_);
            if (auto st = prepare_stage_runtime(
                    *stages_[si], cfg, max_batch_tokens, head_capacity, max_seqs, max_seq_len,
                    alloc_head);
                !st.ok()) {
                return st;
            }
        }

        if (hybrid_active_) {
            cuda::ScopedCudaDevice dev_guard(stages_.front()->device_id);
            const std::size_t bridge_bytes =
                static_cast<std::size_t>(max_batch_tokens) * cfg_.hidden_size *
                sizeof(std::uint16_t);
            if (cudaHostAlloc(&h_hybrid_bridge_, bridge_bytes, cudaHostAllocDefault) !=
                cudaSuccess) {
                return core::Status::InternalError(
                    "Failed to allocate pinned hybrid activation bridge");
            }
            h_hybrid_bridge_bytes_ = bridge_bytes;
        }
        return core::Status::Ok();
    }

    core::Status alloc_slot_all_stages(std::int32_t slot) noexcept {
        for (std::size_t si = 0; si < stages_.size(); ++si) {
            if (stages_[si]->layer_count() == 0U) continue;
            if (auto st = stages_[si]->alloc_phys_block_arena_handles(slot); !st.ok()) {
                for (std::size_t ri = 0; ri < si; ++ri) {
                    if (stages_[ri]->layer_count() > 0U) {
                        stages_[ri]->free_phys_block_arena_handles(slot);
                    }
                }
                return st;
            }
        }
        return core::Status::Ok();
    }

    void free_slot_all_stages(std::int32_t slot) noexcept {
        for (auto& sp : stages_) {
            if (sp && sp->layer_count() > 0U) {
                sp->free_phys_block_arena_handles(slot);
            }
        }
    }

    static core::Status sync_compute_to_dma(CudaGpuStage& stg) noexcept {
        cuda::ScopedCudaDevice dev_guard(stg.device_id);
        if (!dev_guard.ok()) {
            return core::Status::InternalError("ScopedCudaDevice failed in sync_compute_to_dma");
        }
        if (stg.kv_dma_sync_event && stg.ctx.compute_stream && stg.ctx.dma_stream) {
            if (cudaEventRecord(stg.kv_dma_sync_event, stg.ctx.compute_stream) != cudaSuccess ||
                cudaStreamWaitEvent(stg.ctx.dma_stream, stg.kv_dma_sync_event, 0) != cudaSuccess) {
                (void)cudaGetLastError();
                return core::Status::InternalError("Failed to sync compute_stream -> dma_stream");
            }
        }
        return core::Status::Ok();
    }

    static core::Status sync_dma_to_compute(CudaGpuStage& stg) noexcept {
        cuda::ScopedCudaDevice dev_guard(stg.device_id);
        if (!dev_guard.ok()) {
            return core::Status::InternalError("ScopedCudaDevice failed in sync_dma_to_compute");
        }
        if (stg.kv_dma_sync_event && stg.ctx.dma_stream && stg.ctx.compute_stream) {
            if (cudaEventRecord(stg.kv_dma_sync_event, stg.ctx.dma_stream) != cudaSuccess ||
                cudaStreamWaitEvent(stg.ctx.compute_stream, stg.kv_dma_sync_event, 0) != cudaSuccess) {
                (void)cudaGetLastError();
                return core::Status::InternalError("Failed to sync dma_stream -> compute_stream");
            }
        }
        return core::Status::Ok();
    }

    KvTierOptions clamp_moe_kv_tier_opts(std::uint32_t total_gpu_layers,
                                         std::uint64_t kv_block_bytes,
                                         bool& io_enable_kv_tier) const {
        KvTierOptions eff = opts_.kv_tier;
        if (!io_enable_kv_tier || !gguf_moe_hybrid_) {
            return eff;
        }
        std::uint64_t cold_bytes = 0ULL;
        if (pending_multi_plan_ && pending_multi_plan_->cpu_stage.cold_expert_bytes > 0ULL) {
            cold_bytes = pending_multi_plan_->cpu_stage.cold_expert_bytes;
        } else {
            for (const auto& sp : stages_) {
                const std::uint64_t hot_est =
                    static_cast<std::uint64_t>(sp->gguf_moe_hot_slots) * sp->gguf_moe_slot_stride;
                cold_bytes += (sp->gguf_moe_host_bytes > hot_est)
                                  ? (sp->gguf_moe_host_bytes - hot_est)
                                  : 0ULL;
            }
        }
        const std::uint64_t host_avail = query_host_avail_ram_bytes();
        if (host_avail == 0ULL) {
            return eff;
        }
        std::uint64_t net_ram_budget = 0ULL;
        if (pending_multi_plan_ && pending_multi_plan_->host_kv_tier_budget_bytes > 0ULL) {
            net_ram_budget = pending_multi_plan_->host_kv_tier_budget_bytes;
        } else {
            const std::uint64_t safe_85 = (host_avail * 85ULL) / 100ULL;
            net_ram_budget = (safe_85 > cold_bytes) ? (safe_85 - cold_bytes) : 0ULL;
        }
        const std::uint64_t min_tier1_bytes = std::max<std::uint64_t>(
            static_cast<std::uint64_t>(std::max(1U, total_gpu_layers)) * kv_block_bytes,
            64ULL * 1024ULL);
        if (net_ram_budget < min_tier1_bytes) {
            std::fprintf(stderr,
                         "[moe-kv-tier] host RAM budget after cold experts (%llu MiB) < minimum Tier-1 (%llu KiB); ",
                         static_cast<unsigned long long>(net_ram_budget / (1024ULL * 1024ULL)),
                         static_cast<unsigned long long>(min_tier1_bytes / 1024ULL));
            if (!eff.kv_cache_dir.empty()) {
                std::fprintf(stderr, "disabling RAM Tier-1 and keeping NVMe Tier-2 / GPU KV\n");
                eff.ram_kv_budget_bytes = 1ULL;
            } else {
                std::fprintf(stderr, "gracefully disabling tiered KV (GPU-only KV)\n");
                io_enable_kv_tier = false;
            }
        } else {
            const std::uint64_t req =
                eff.ram_kv_budget_bytes > 0ULL ? eff.ram_kv_budget_bytes : (512ULL * 1024ULL * 1024ULL);
            eff.ram_kv_budget_bytes = std::min(req, net_ram_budget);
        }
        return eff;
    }

    void init_hiradix_tracking(std::uint32_t max_seqs) {
        phys_to_slot_.assign(kv_plan_.num_blocks, -1);
        slot_to_phys_.assign(tiered_kv_.tier0_pool_slots, -1);
        phys_last_step_.assign(kv_plan_.num_blocks, 0ULL);
        hiradix_pinned_tmp_.assign(kv_plan_.num_blocks, 0U);
        hiradix_max_lb_tmp_.assign(max_seqs, -1);
        hiradix_pending_phys_.clear();
        hiradix_pending_slot_.clear();
        hiradix_pending_copy_.clear();
        hiradix_pending_phys_.reserve(kv_plan_.num_blocks);
        hiradix_pending_slot_.reserve(kv_plan_.num_blocks);
        hiradix_pending_copy_.reserve(kv_plan_.num_blocks);
    }

    core::Status finalize_stage_runtime(CudaGpuStage& s,
                                        const core::ModelConfig& cfg,
                                        std::uint32_t max_seqs,
                                        std::uint32_t max_batch_tokens,
                                        bool allow_kv_tier,
                                        const KvTierOptions* preclamped_tier_opts = nullptr) {
        (void)cfg;
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok()) {
            return core::Status::InternalError("ScopedCudaDevice failed in finalize_stage_runtime");
        }
        if (hybrid_active_ && hybrid_gpu_layers_ == 0U && stages_.size() == 1U) {
            s.hetero_plan = core::HeteroPlan{};
            s.hetero_offload_active = false;
            s.slot_bound_highwater.assign(max_seqs, 0U);
            s.slot_bound_blocks.assign(
                static_cast<std::size_t>(max_seqs) * kv_plan_.max_blocks_per_seq, -1);
            s.phys_blk_refcnt.assign(kv_plan_.num_blocks, 0);
            return core::Status::Ok();
        }

        const std::uint32_t stage_layers = s.layer_count();
        const std::uint64_t kv_block_bytes = kv_plan_.kv_pair_block_bytes();
        CudaHeteroSwapLayout swap_layout{};
        if (stages_.size() == 1U && cfg_.arch == core::ModelArchKind::SparseMoE &&
            cfg_.num_experts > 0 && active_gguf_loader_ == nullptr) {
            expert_blob_layout_ = core::ExpertBlobLayout::compute(
                cfg_.hidden_size, cfg_.moe_intermediate_size, cfg_.group_size,
                cfg_.quant_zero_mode);
            std::size_t sc = 0;
            auto alloc_s = [&](std::size_t bytes) {
                sc = align_up(sc, 256);
                const std::size_t off = sc;
                sc += bytes;
                return off;
            };
            const std::size_t s_max =
                static_cast<std::size_t>(max_batch_tokens) * cfg_.num_experts_per_tok;
            swap_layout.x_bytes =
                static_cast<std::size_t>(max_batch_tokens) * cfg_.hidden_size *
                sizeof(std::uint16_t);
            swap_layout.topk_ids_bytes = s_max * sizeof(std::int32_t);
            swap_layout.topk_w_bytes = s_max * sizeof(float);
            swap_layout.cold_accum_off = alloc_s(swap_layout.x_bytes);
            swap_layout.hot_off256_off = alloc_s(s_max * sizeof(std::uint32_t));
            swap_layout.gather_toks_off = alloc_s(s_max * sizeof(std::int32_t));
            swap_layout.gather_w_off = alloc_s(s_max * sizeof(float));
            swap_layout.gather_x_off = alloc_s(swap_layout.x_bytes);
            swap_layout.dev_total_bytes = align_up(sc, 256);

            std::size_t hc = 0;
            auto alloc_h = [&](std::size_t bytes) {
                hc = align_up(hc, 256);
                const std::size_t off = hc;
                hc += bytes;
                return off;
            };
            swap_layout.h_x_off = alloc_h(swap_layout.x_bytes);
            swap_layout.h_topk_ids_off = alloc_h(swap_layout.topk_ids_bytes);
            swap_layout.h_topk_w_off = alloc_h(swap_layout.topk_w_bytes);
            swap_layout.h_cold_accum_off = alloc_h(swap_layout.x_bytes);
            swap_layout.h_hot_off256_off = alloc_h(s_max * sizeof(std::uint32_t));
            swap_layout.h_gather_toks_off = alloc_h(s_max * sizeof(std::int32_t));
            swap_layout.h_gather_w_off = alloc_h(s_max * sizeof(float));
            swap_layout.host_total_bytes = align_up(hc, 256);
        }

        const bool explicit_kv_tier = allow_kv_tier && (
            !opts_.kv_tier.kv_cache_dir.empty() || opts_.kv_tier.ram_kv_budget_bytes > 0 ||
            opts_.kv_tier.kv_sparse_offload != core::KvSparseOffloadMode::Off ||
            opts_.kv_tier.tier0_kv_blocks_cap > 0 || opts_.kv_tier.disk_policy_override >= 0);
        const std::uint64_t approx_static_bytes =
            s.allocated_vram_bytes + align_up(swap_layout.dev_total_bytes, 256ULL);
        std::uint64_t effective_budget_bytes = s.vram_budget_bytes;
        if (s.device_ready) {
            std::size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > 0) {
                const std::uint64_t kReserveBytes =
                    (stages_.size() > 1U)
                        ? std::min<std::uint64_t>(256ULL * 1024ULL * 1024ULL,
                                                  std::max<std::uint64_t>(64ULL << 20, s.vram_budget_bytes / 8ULL))
                        : (256ULL * 1024ULL * 1024ULL);
                effective_budget_bytes = core::effective_budget_with_live_free(
                    s.vram_budget_bytes, s.allocated_vram_bytes,
                    static_cast<std::uint64_t>(free_b), kReserveBytes);
            }
        }
        const std::uint64_t stage_kv_bytes =
            static_cast<std::uint64_t>(stage_layers) * kv_plan_.num_blocks * kv_block_bytes;
        const bool kv_overflows_budget =
            allow_kv_tier && !hybrid_active_ && !gguf_moe_hybrid_ && (effective_budget_bytes > 0) &&
            (approx_static_bytes + stage_kv_bytes > effective_budget_bytes);
        bool enable_kv_tier = false;
        KvTierOptions eff_tier_opts = preclamped_tier_opts ? *preclamped_tier_opts : opts_.kv_tier;
        if (stages_.size() > 1U) {
            enable_kv_tier = allow_kv_tier && tiered_kv_.active;
        } else {
            enable_kv_tier =
                allow_kv_tier && (explicit_kv_tier || (!hybrid_active_ && kv_overflows_budget));
            if (enable_kv_tier && gguf_moe_hybrid_ && !preclamped_tier_opts) {
                eff_tier_opts = clamp_moe_kv_tier_opts(stage_layers, kv_block_bytes, enable_kv_tier);
            }
        }
        const bool use_hiradix =
            enable_kv_tier && (opts_.kv_tier.radix_prefix_cache || hybrid_active_ ||
                               gguf_moe_hybrid_ || stages_.size() > 1U);
        if (use_hiradix && opts_.kv_tier.kv_sparse_offload != core::KvSparseOffloadMode::Off) {
            return core::Status::NotSupported(
                "Mode B INT8 KV sparsity cannot be combined with HiRadix tiering");
        }
        if (opts_.kv_quant != core::KvCacheQuant::Fp16 &&
            opts_.kv_tier.kv_sparse_offload != core::KvSparseOffloadMode::Off) {
            return core::Status::NotSupported(
                "Quantized KV tiering cannot be combined with Mode B INT8 sparsity");
        }

        core::HeteroPlannerInput hpi;
        hpi.memory_arch = core::MemoryArchitecture::Discrete;
        hpi.model_arch =
            active_gguf_loader_ != nullptr ? core::ModelArchKind::Dense : cfg_.arch;
        hpi.policy = opts_.hetero_mode;
        hpi.effective_vram_budget_bytes = effective_budget_bytes;
        hpi.resident_skeleton_bytes = approx_static_bytes;

        if (stages_.size() > 1U && enable_kv_tier) {
            hpi.required_kv_bytes =
                static_cast<std::uint64_t>(tiered_kv_.total_phys_slots) *
                static_cast<std::uint64_t>(stage_layers) * kv_block_bytes;
        } else if (enable_kv_tier) {
            const std::uint64_t per_logical_blk_bytes =
                static_cast<std::uint64_t>(stage_layers) * kv_block_bytes;
            const std::uint32_t min_pinned = std::min(
                kv_plan_.num_blocks,
                opts_.kv_tier.sink_blocks + opts_.kv_tier.recent_window_blocks + 1U);
            const std::uint32_t est_stage =
                use_hiradix
                    ? 0U
                    : 2U * std::max<std::uint32_t>(
                               1U,
                               (opts_.kv_tier.kv_sparse_offload ==
                                core::KvSparseOffloadMode::Int8)
                                   ? std::min(opts_.kv_tier.kv_sparse_topk,
                                              kv_plan_.max_blocks_per_seq)
                                   : std::min<std::uint32_t>(
                                         kv_plan_.max_blocks_per_seq, 256U));
            std::uint32_t req_cap = kv_plan_.num_blocks;
            if (eff_tier_opts.tier0_kv_blocks_cap > 0U) {
                req_cap = std::min(kv_plan_.num_blocks, eff_tier_opts.tier0_kv_blocks_cap);
            } else if (effective_budget_bytes > approx_static_bytes && per_logical_blk_bytes > 0) {
                const std::uint64_t fit_total =
                    (effective_budget_bytes - approx_static_bytes) / per_logical_blk_bytes;
                const std::uint64_t fit_t0 =
                    (fit_total > est_stage) ? (fit_total - est_stage) : min_pinned;
                req_cap = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(
                    fit_t0, min_pinned, kv_plan_.num_blocks));
            }
            if (auto st = tiered_kv_.initialize(
                    eff_tier_opts, stage_layers, cfg.num_key_value_heads,
                    cfg.num_attention_heads, cfg.head_dim, kv_plan_.block_size, max_seqs,
                    kv_plan_.max_blocks_per_seq, sizeof(std::uint16_t), req_cap,
                    opts_.kv_quant, use_hiradix);
                !st.ok()) {
                return st;
            }
            hiradix_active_ = use_hiradix && tiered_kv_.active;
            hpi.required_kv_bytes =
                static_cast<std::uint64_t>(tiered_kv_.total_phys_slots) * per_logical_blk_bytes;
        } else {
            hpi.required_kv_bytes = stage_kv_bytes;
        }
        hpi.kv_block_bytes = kv_block_bytes;
        hpi.expert_slot_bytes =
            (active_gguf_loader_ != nullptr || stages_.size() > 1U) ? 0ULL
                                                                    : expert_blob_layout_.total_bytes;
        hpi.total_moe_experts =
            (active_gguf_loader_ == nullptr && stages_.size() == 1U &&
             cfg_.arch == core::ModelArchKind::SparseMoE)
                ? (cfg_.num_hidden_layers * cfg_.num_experts)
                : 0U;
        hpi.crossover_batch_size = crossover_batch_size_;

        auto hp_res = core::HeteroPlan::build(hpi);
        if (!hp_res.ok()) {
            return hp_res.status();
        }
        s.hetero_plan = hp_res.value();
        s.hetero_offload_active = s.hetero_plan.cpu_cold_expert_offload;

        if (stages_.size() == 1U && cfg_.arch == core::ModelArchKind::SparseMoE &&
            cfg_.num_experts > 0 && active_loader_ != nullptr) {
            if (!s.hetero_offload_active) {
                for (std::uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
                    const std::string lp = "model.layers." + std::to_string(l);
                    std::uint64_t ex_active = 0;
                    if (auto st = load_moe_experts_layer(lp, l, handles_.layers[l].experts,
                                                         ex_active);
                        !st.ok()) {
                        return st;
                    }
                    stats_.active_decode_weight_bytes +=
                        static_cast<std::uint64_t>(cfg_.num_experts_per_tok) * ex_active;
                }
                if (auto st = s.staging_ring.drain(); !st.ok()) {
                    return st;
                }
            } else {
                if (auto st = setup_hetero_moe_resources(max_batch_tokens, swap_layout); !st.ok()) {
                    return st;
                }
            }
        }

        if (auto st = s.arena.initialize(s.hetero_plan.arena_pages, s.hetero_plan.arena_page_bytes,
                                         kv_block_bytes);
            !st.ok()) {
            return st;
        }
        const std::uint64_t arena_bytes = s.hetero_plan.arena_bytes();
        const std::uint64_t pre_arena_allocated = s.allocated_vram_bytes;
        s.d_arena = static_cast<std::uint8_t*>(s.alloc_device_bytes(arena_bytes));
        if (!s.d_arena) {
            std::size_t free_b = 0, total_b = 0;
            (void)cudaMemGetInfo(&free_b, &total_b);
            std::ostringstream oss;
            oss << "Unified VRAM Arena allocation exceeds --vram-budget / safe_working_set_bytes"
                << " (stage=" << s.stage_idx
                << ", arena=" << (arena_bytes / (1024ULL * 1024ULL)) << " MiB, allocated="
                << (pre_arena_allocated / (1024ULL * 1024ULL)) << " MiB, budget="
                << (s.vram_budget_bytes / (1024ULL * 1024ULL)) << " MiB, free="
                << (free_b / (1024ULL * 1024ULL)) << " MiB, total="
                << (total_b / (1024ULL * 1024ULL)) << " MiB, budget_exceeded="
                << ((pre_arena_allocated + arena_bytes > s.vram_budget_bytes) ? 1 : 0) << ")";
            return core::Status::NotSupported(oss.str());
        }
        s.arena_kv_slots_per_layer =
            (allow_kv_tier && tiered_kv_.active) ? tiered_kv_.total_phys_slots : kv_plan_.num_blocks;
        s.arena_kv_handles.assign(
            static_cast<std::size_t>(std::max<std::uint32_t>(1U, stage_layers)) *
                s.arena_kv_slots_per_layer,
            -1);
        s.phys_blk_refcnt.assign(s.arena_kv_slots_per_layer, 0);
        s.slot_bound_highwater.assign(max_seqs, 0U);
        s.slot_bound_blocks.assign(
            static_cast<std::size_t>(max_seqs) * kv_plan_.max_blocks_per_seq, -1);
        if (stages_.size() == 1U && allow_kv_tier && hiradix_active_) {
            init_hiradix_tracking(max_seqs);
        }

        if (allow_kv_tier && tiered_kv_.active && stage_layers > 0U) {
            if (!s.kv_dma_sync_event &&
                cudaEventCreateWithFlags(&s.kv_dma_sync_event, cudaEventDisableTiming) !=
                    cudaSuccess) {
                return core::Status::InternalError(
                    "Failed to create per-stage KV DMA synchronization event");
            }
            const std::size_t q_read_b =
                static_cast<std::size_t>(max_batch_tokens) * cfg_.num_attention_heads *
                cfg_.head_dim * sizeof(std::uint16_t);
            const std::size_t meta_offload_b =
                (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8)
                    ? (static_cast<std::size_t>(stage_layers) *
                       tiered_kv_.mgr.page_meta_bytes_per_block())
                    : 0ULL;
            const std::size_t bounce_slot_mult =
                hiradix_active_
                    ? static_cast<std::size_t>(core::KvTierManager::kGlobalRestoreBatchBlocks)
                    : 1ULL;
            const std::size_t bounce_kv_b =
                bounce_slot_mult *
                static_cast<std::size_t>(std::max<std::uint32_t>(
                    stage_layers, tiered_kv_.stage_slots_total)) *
                kv_block_bytes;
            s.h_kv_bounce_bytes = align_up(bounce_kv_b, 256ULL) + align_up(q_read_b, 256ULL) +
                                  align_up(meta_offload_b, 256ULL);
            if (cudaHostAlloc(&s.h_kv_bounce_pinned, s.h_kv_bounce_bytes, cudaHostAllocDefault) !=
                cudaSuccess) {
                return core::Status::InternalError(
                    "Failed to allocate CUDA pinned KV tier bounce buffer");
            }
            s.h_q_readback_offset = align_up(bounce_kv_b, 256ULL);
            s.h_meta_offload_offset = s.h_q_readback_offset + align_up(q_read_b, 256ULL);

            if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8) {
                const std::size_t scores_cap = kv_plan_.max_blocks_per_seq;
                const std::size_t scores_b = scores_cap * sizeof(float);
                s.d_meta_scores = static_cast<float*>(s.alloc_device_bytes(scores_b));
                if (s.d_meta_scores &&
                    cudaHostAlloc(&s.h_meta_scores_pinned, scores_b, cudaHostAllocDefault) ==
                        cudaSuccess) {
                    s.h_meta_scores_cap_floats = scores_cap;
                    s.d_page_meta_stride = tiered_kv_.mgr.page_meta_bytes_per_block();
                    s.d_page_meta_total_uids = tiered_kv_.mgr.total_uids();
                    const std::size_t total_meta_b =
                        static_cast<std::size_t>(stage_layers) *
                        s.d_page_meta_total_uids * s.d_page_meta_stride;
                    if (total_meta_b > 0ULL) {
                        s.d_page_meta = static_cast<std::uint8_t*>(s.alloc_device_bytes(total_meta_b));
                        if (s.d_page_meta) {
                            s.d_page_meta_bytes = total_meta_b;
                            cudaMemsetAsync(s.d_page_meta, 0, total_meta_b, s.ctx.compute_stream);
                        }
                    }
                }
            }

            auto* off_ptr = reinterpret_cast<std::uint32_t*>(
                s.meta_host_ptr(s.meta_layout.arena_kv_off256_off));
            for (std::uint32_t slot_i = 0; slot_i < tiered_kv_.stage_slots_total; ++slot_i) {
                const std::int32_t phys = tiered_kv_.stage_phys_slots[slot_i];
                for (std::uint32_t l = 0; l < stage_layers; ++l) {
                    auto bres = s.arena.alloc_kv_block();
                    if (!bres.ok()) {
                        return bres.status();
                    }
                    const std::size_t idx =
                        static_cast<std::size_t>(l) * s.arena_kv_slots_per_layer +
                        static_cast<std::uint32_t>(phys);
                    s.arena_kv_handles[idx] = static_cast<std::int32_t>(bres.value());
                    off_ptr[idx] =
                        static_cast<std::uint32_t>(s.arena.kv_block_offset_bytes(bres.value()) >> 8);
                }
            }
            cudaMemcpyAsync(s.d_meta + s.meta_layout.arena_kv_off256_off,
                            s.meta_host_ptr(s.meta_layout.arena_kv_off256_off),
                            s.arena_kv_handles.size() * sizeof(std::uint32_t),
                            cudaMemcpyHostToDevice, s.ctx.compute_stream);
        }

        if (stages_.size() == 1U && s.hetero_offload_active && s.hetero_plan.hot_expert_slots > 0) {
            const std::uint32_t total_exp = cfg_.num_hidden_layers * cfg_.num_experts;
            const std::uint32_t preload_n = std::min(s.hetero_plan.hot_expert_slots, total_exp);
            for (std::uint32_t k = 0; k < preload_n; ++k) {
                bool hit = false;
                auto slot_res = s.arena.acquire_expert_slot(static_cast<std::int32_t>(k), 0ULL, hit);
                if (!slot_res.ok()) {
                    return slot_res.status();
                }
                const std::uint32_t pid = slot_res.value();
                const std::uint8_t* src_blob =
                    host_cold_base_ + static_cast<std::size_t>(k) * expert_blob_layout_.total_bytes;
                if (auto st = s.staging_ring.upload_host_span_chunked(
                        s.d_arena + s.arena.page_offset_bytes(pid), src_blob,
                        expert_blob_layout_.total_bytes);
                    !st.ok()) {
                    return st;
                }
                s.arena.set_promoting(pid, false);
                stats_.total_resident_weight_bytes += expert_blob_layout_.total_bytes;
            }
            if (auto st = s.staging_ring.drain(); !st.ok()) {
                return st;
            }
        }
        return core::Status::Ok();
    }

    core::Status finalize_runtime(const core::ModelConfig& cfg,
                                  std::uint32_t max_seqs,
                                  std::uint32_t max_batch_tokens,
                                  int* out_failed_stage = nullptr) {
        if (stages_.size() == 1U) {
            if (out_failed_stage) *out_failed_stage = 0;
            return finalize_stage_runtime(
                *stages_[0], cfg, max_seqs, max_batch_tokens, /*allow_kv_tier=*/true);
        }

        const std::uint64_t kv_block_bytes = kv_plan_.kv_pair_block_bytes();
        const bool explicit_kv_tier =
            !opts_.kv_tier.kv_cache_dir.empty() || opts_.kv_tier.ram_kv_budget_bytes > 0 ||
            opts_.kv_tier.kv_sparse_offload != core::KvSparseOffloadMode::Off ||
            opts_.kv_tier.tier0_kv_blocks_cap > 0 || opts_.kv_tier.disk_policy_override >= 0;
        bool enable_multi_kv_tier = explicit_kv_tier;
        if (enable_multi_kv_tier &&
            opts_.kv_tier.kv_sparse_offload != core::KvSparseOffloadMode::Off) {
            return core::Status::NotSupported(
                "Multi-stage tiered KV uses HiRadix and cannot combine with Mode B INT8 sparsity");
        }
        KvTierOptions eff_tier_opts =
            enable_multi_kv_tier
                ? clamp_moe_kv_tier_opts(kv_layers(), kv_block_bytes, enable_multi_kv_tier)
                : opts_.kv_tier;

        if (enable_multi_kv_tier && kv_layers() > 0U) {
            const std::uint32_t min_pinned = std::min(
                kv_plan_.num_blocks,
                opts_.kv_tier.sink_blocks + opts_.kv_tier.recent_window_blocks + 1U);
            std::uint32_t req_cap = kv_plan_.num_blocks;
            if (eff_tier_opts.tier0_kv_blocks_cap > 0U) {
                req_cap = std::min(kv_plan_.num_blocks, eff_tier_opts.tier0_kv_blocks_cap);
            } else {
                for (const auto& sp : stages_) {
                    const std::uint32_t sl = sp->layer_count();
                    if (sl == 0U) continue;
                    cuda::ScopedCudaDevice dev_guard(sp->device_id);
                    std::uint64_t eff_b = sp->vram_budget_bytes;
                    std::size_t free_b = 0, total_b = 0;
                    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > 0) {
                        const std::uint64_t kRes = std::min<std::uint64_t>(
                            256ULL * 1024ULL * 1024ULL,
                            std::max<std::uint64_t>(64ULL << 20, sp->vram_budget_bytes / 8ULL));
                        eff_b = core::effective_budget_with_live_free(
                            sp->vram_budget_bytes, sp->allocated_vram_bytes,
                            static_cast<std::uint64_t>(free_b), kRes);
                    }
                    const std::uint64_t per_blk = static_cast<std::uint64_t>(sl) * kv_block_bytes;
                    if (eff_b > sp->allocated_vram_bytes && per_blk > 0ULL) {
                        const std::uint64_t fit = (eff_b - sp->allocated_vram_bytes) / per_blk;
                        req_cap = std::min(
                            req_cap,
                            static_cast<std::uint32_t>(std::clamp<std::uint64_t>(
                                fit, min_pinned, kv_plan_.num_blocks)));
                    }
                }
            }
            if (auto st = tiered_kv_.initialize(
                    eff_tier_opts, kv_layers(), cfg.num_key_value_heads,
                    cfg.num_attention_heads, cfg.head_dim, kv_plan_.block_size, max_seqs,
                    kv_plan_.max_blocks_per_seq, sizeof(std::uint16_t), req_cap,
                    opts_.kv_quant, /*hiradix_mode=*/true);
                !st.ok()) {
                return st;
            }
            hiradix_active_ = tiered_kv_.active;
            if (hiradix_active_) {
                init_hiradix_tracking(max_seqs);
            }
        }

        for (std::size_t si = 0; si < stages_.size(); ++si) {
            if (out_failed_stage) *out_failed_stage = static_cast<int>(si);
            if (auto st = finalize_stage_runtime(
                    *stages_[si], cfg, max_seqs, max_batch_tokens,
                    /*allow_kv_tier=*/enable_multi_kv_tier, &eff_tier_opts);
                !st.ok()) {
                return st;
            }
        }
        return create_cross_device_links();
    }

    core::Status create_cross_device_links() {
        forward_links_.clear();
        tied_return_link_.reset();
        link_mode_str_.clear();
        if (stages_.size() <= 1U) {
            return core::Status::Ok();
        }
        const std::size_t link_staging_bytes = std::max<std::size_t>(
            4ULL * 1024ULL * 1024ULL,
            static_cast<std::size_t>(scratch_plan_.max_tokens) * cfg_.hidden_size *
                sizeof(std::uint16_t));
        const bool force_pinned =
            opts_.disable_p2p || virtual_multi_stage_ ||
            (device_pool_ && !device_pool_->p2p_enabled());

        bool any_p2p = false;
        bool any_pinned = false;
        forward_links_.reserve(stages_.size() - 1U);
        for (std::size_t i = 0; i + 1U < stages_.size(); ++i) {
            auto link_res = cuda::CrossDeviceLink::create(
                stages_[i]->ctx, stages_[i + 1U]->ctx, link_staging_bytes, force_pinned);
            if (!link_res.ok()) {
                return link_res.status();
            }
            if (link_res.value()->mode() == cuda::CrossDeviceTransferMode::P2P) {
                any_p2p = true;
            } else {
                any_pinned = true;
            }
            forward_links_.push_back(std::move(link_res.value()));
        }

        if (lm_head_returns_to_stage0_) {
            const std::size_t ret_staging_bytes = std::max<std::size_t>(
                1024ULL * 1024ULL,
                static_cast<std::size_t>(scratch_plan_.max_tokens) * cfg_.hidden_size *
                    sizeof(std::uint16_t));
            auto ret_res = cuda::CrossDeviceLink::create(
                stages_.back()->ctx, stages_.front()->ctx, ret_staging_bytes, force_pinned);
            if (!ret_res.ok()) {
                return ret_res.status();
            }
            if (ret_res.value()->mode() == cuda::CrossDeviceTransferMode::P2P) {
                any_p2p = true;
            } else {
                any_pinned = true;
            }
            tied_return_link_ = std::move(ret_res.value());
        }

        if (any_p2p && any_pinned) {
            link_mode_str_ = "Mixed";
        } else if (any_p2p) {
            link_mode_str_ = "P2P";
        } else {
            link_mode_str_ = "PinnedStaging";
        }
        return core::Status::Ok();
    }

    CudaGpuStage& stage_for_layer(std::uint32_t layer_idx) noexcept {
        for (auto& s : stages_) {
            if (layer_idx >= s->layer_start && layer_idx < s->layer_end) {
                return *s;
            }
        }
        return *stages_.front();
    }

    static std::uint64_t query_host_avail_ram_bytes() noexcept {
        if (auto sys = pal::create_sys_probe()) {
            if (auto mem = sys->probe_host_memory(); mem.ok()) {
                return mem.value().available_ram_bytes;
            }
        }
        return 16ULL * 1024ULL * 1024ULL * 1024ULL;
    }

    void refresh_planner_devices_from_stages() {
        if (!multi_stage_requested_ || stages_.empty()) return;
        std::vector<core::GpuDeviceInfo> stage_infos;
        stage_infos.reserve(stages_.size());
        for (const auto& s : stages_) {
            core::GpuDeviceInfo info = s->ctx.info;
            cuda::ScopedCudaDevice dev_guard(s->device_id);
            std::size_t free_b = 0;
            std::size_t total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                info.free_vram_bytes = static_cast<std::uint64_t>(free_b);
                info.total_vram_bytes = static_cast<std::uint64_t>(total_b);
            }
            stage_infos.push_back(std::move(info));
        }
        const auto stage_budgets = core::compute_multi_gpu_stage_budgets(
            stage_infos, opts_.vram_budget_bytes, opts_.tensor_split);
        planner_devices_.clear();
        std::vector<int> seen_phys;
        for (std::size_t si = 0; si < stages_.size(); ++si) {
            stages_[si]->vram_budget_bytes = stage_budgets[si];
            const int dev_id = stages_[si]->device_id;
            if (std::find(seen_phys.begin(), seen_phys.end(), dev_id) != seen_phys.end()) {
                continue;
            }
            seen_phys.push_back(dev_id);
            core::GpuDeviceInfo pinfo = stage_infos[si];
            pinfo.free_vram_bytes = stage_budgets[si];
            planner_devices_.push_back(std::move(pinfo));
        }
    }

    static std::uint64_t safetensors_quant_linear_bytes(const core::SafetensorsWeightLoader& loader,
                                                        const std::string& prefix,
                                                        std::uint32_t in_f,
                                                        std::uint32_t out_f,
                                                        std::uint32_t group_size,
                                                        core::QuantZeroMode zmode) {
        const std::uint32_t num_groups = std::max<std::uint32_t>(1U, in_f / std::max(1U, group_size));
        std::uint64_t b = static_cast<std::uint64_t>(out_f) * (in_f / 2U) +
                          static_cast<std::uint64_t>(out_f) * num_groups * sizeof(std::uint16_t);
        if (zmode == core::QuantZeroMode::AsymmetricPerGroup) {
            b += static_cast<std::uint64_t>(out_f) * num_groups;
        }
        if (loader.find_tensor(prefix + ".bias") != nullptr) {
            b += static_cast<std::uint64_t>(out_f) * sizeof(float);
        }
        return b;
    }

    static std::uint64_t safetensors_dense_elems_bytes(const core::SafetensorsWeightLoader& loader,
                                                       const std::string& name,
                                                       std::size_t elem_size) {
        core::LogicalTensorDescriptor desc;
        if (!loader.tensor_view(name, &desc).ok()) return 0ULL;
        std::size_t elems = 1;
        for (auto d : desc.shape) elems *= static_cast<std::size_t>(d);
        return static_cast<std::uint64_t>(elems) * elem_size;
    }

    core::ModelLayoutSpec build_safetensors_layout_spec(const core::ModelConfig& cfg,
                                                        const core::SafetensorsWeightLoader& loader,
                                                        std::uint32_t max_batch_tokens) const {
        core::ModelLayoutSpec spec;
        spec.config = cfg;
        spec.cublas_workspace_bytes = 32ULL * 1024ULL * 1024ULL;
        spec.token_embd_bytes = safetensors_dense_elems_bytes(
            loader, "model.embed_tokens.weight", sizeof(std::uint16_t));
        spec.final_norm_bytes = safetensors_dense_elems_bytes(
            loader, "model.norm.weight", sizeof(float));
        if (loader.find_tensor("lm_head.weight") != nullptr) {
            spec.lm_head_bytes =
                safetensors_dense_elems_bytes(loader, "lm_head.weight", sizeof(std::uint16_t));
            spec.tied_embeddings = false;
        } else {
            spec.tied_embeddings = cfg.tie_word_embeddings;
            spec.lm_head_bytes = spec.tied_embeddings ? 0ULL : spec.token_embd_bytes;
        }

        const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
        const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        spec.layer_total_bytes.assign(cfg.num_hidden_layers, 0ULL);
        spec.layer_expert_bytes.assign(cfg.num_hidden_layers, 0ULL);
        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string lp = "model.layers." + std::to_string(l);
            std::uint64_t lb = 0;
            lb += safetensors_dense_elems_bytes(
                loader, lp + ".input_layernorm.weight", sizeof(float));
            lb += safetensors_quant_linear_bytes(
                loader, lp + ".self_attn.q_proj", cfg.hidden_size, q_dim, cfg.group_size,
                cfg.quant_zero_mode);
            lb += safetensors_quant_linear_bytes(
                loader, lp + ".self_attn.k_proj", cfg.hidden_size, kv_dim, cfg.group_size,
                cfg.quant_zero_mode);
            lb += safetensors_quant_linear_bytes(
                loader, lp + ".self_attn.v_proj", cfg.hidden_size, kv_dim, cfg.group_size,
                cfg.quant_zero_mode);
            if (cfg.use_qk_norm) {
                lb += safetensors_dense_elems_bytes(
                    loader, lp + ".self_attn.q_norm.weight", sizeof(float));
                lb += safetensors_dense_elems_bytes(
                    loader, lp + ".self_attn.k_norm.weight", sizeof(float));
            }
            lb += safetensors_quant_linear_bytes(
                loader, lp + ".self_attn.o_proj", q_dim, cfg.hidden_size, cfg.group_size,
                cfg.quant_zero_mode);
            lb += safetensors_dense_elems_bytes(
                loader, lp + ".post_attention_layernorm.weight", sizeof(float));
            if (cfg.arch == core::ModelArchKind::Dense) {
                lb += safetensors_quant_linear_bytes(
                    loader, lp + ".mlp.gate_proj", cfg.hidden_size, cfg.intermediate_size,
                    cfg.group_size, cfg.quant_zero_mode);
                lb += safetensors_quant_linear_bytes(
                    loader, lp + ".mlp.up_proj", cfg.hidden_size, cfg.intermediate_size,
                    cfg.group_size, cfg.quant_zero_mode);
                lb += safetensors_quant_linear_bytes(
                    loader, lp + ".mlp.down_proj", cfg.intermediate_size, cfg.hidden_size,
                    cfg.group_size, cfg.quant_zero_mode);
            }
            spec.layer_total_bytes[l] = lb;
        }

        const std::uint32_t head_cap = std::max<std::uint32_t>(8U, opts_.max_seqs);
        if (auto sp = core::ActivationScratchpadPlan::build(
                cfg, std::max<std::uint32_t>(8U, max_batch_tokens), head_cap,
                sizeof(std::uint16_t));
            sp.ok()) {
            spec.max_layer_scratchpad_bytes = sp.value().total_bytes + (32ULL << 20);
        }
        return spec;
    }

    core::ModelLayoutSpec build_gguf_layout_spec(const core::ModelConfig& cfg,
                                                 const core::GgufModelLoader& loader,
                                                 std::uint32_t max_batch_tokens) const {
        core::ModelLayoutSpec spec;
        spec.config = cfg;
        spec.cublas_workspace_bytes = 32ULL * 1024ULL * 1024ULL;
        auto tbytes = [&](const std::string& name) -> std::uint64_t {
            core::GgufTensorInfo info;
            if (loader.tensor_view(name, &info).ok()) {
                return static_cast<std::uint64_t>(info.byte_size);
            }
            return 0ULL;
        };
        auto f32_bytes = [&](const std::string& name) -> std::uint64_t {
            core::GgufTensorInfo info;
            if (loader.tensor_view(name, &info).ok()) {
                return static_cast<std::uint64_t>(info.element_count) * sizeof(float);
            }
            return 0ULL;
        };
        auto lin_bytes = [&](const std::string& pfx) -> std::uint64_t {
            std::uint64_t b = tbytes(pfx + ".weight");
            if (loader.find_tensor(pfx + ".bias") != nullptr) {
                b += f32_bytes(pfx + ".bias");
            }
            return b;
        };

        spec.token_embd_bytes = tbytes("model.embed_tokens.weight");
        spec.final_norm_bytes = f32_bytes("model.norm.weight");
        if (loader.find_tensor("lm_head.weight") != nullptr) {
            spec.lm_head_bytes = tbytes("lm_head.weight");
            spec.tied_embeddings = false;
        } else {
            spec.tied_embeddings = cfg.tie_word_embeddings;
            spec.lm_head_bytes = 0ULL;
        }

        const bool is_moe = (cfg.arch == core::ModelArchKind::SparseMoE && cfg.num_experts > 0U);
        spec.layer_total_bytes.assign(cfg.num_hidden_layers, 0ULL);
        spec.layer_expert_bytes.assign(cfg.num_hidden_layers, 0ULL);
        std::uint64_t max_slot_stride = 0ULL;

        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string lp = "model.layers." + std::to_string(l);
            std::uint64_t skel = 0ULL;
            skel += f32_bytes(lp + ".input_layernorm.weight");
            skel += lin_bytes(lp + ".self_attn.q_proj");
            skel += lin_bytes(lp + ".self_attn.k_proj");
            skel += lin_bytes(lp + ".self_attn.v_proj");
            if (cfg.use_qk_norm) {
                skel += f32_bytes(lp + ".self_attn.q_norm.weight");
                skel += f32_bytes(lp + ".self_attn.k_norm.weight");
            }
            skel += lin_bytes(lp + ".self_attn.o_proj");
            skel += f32_bytes(lp + ".post_attention_layernorm.weight");

            std::uint64_t ex_bytes = 0ULL;
            if (!is_moe) {
                skel += lin_bytes(lp + ".mlp.gate_proj");
                skel += lin_bytes(lp + ".mlp.up_proj");
                skel += lin_bytes(lp + ".mlp.down_proj");
            } else {
                skel += f32_bytes(lp + ".mlp.gate.weight");
                const std::uint64_t g_b = tbytes(lp + ".mlp.experts.gate_proj.weight");
                const std::uint64_t u_b = tbytes(lp + ".mlp.experts.up_proj.weight");
                const std::uint64_t d_b = tbytes(lp + ".mlp.experts.down_proj.weight");
                ex_bytes = g_b + u_b + d_b;
                const std::uint64_t per_e =
                    align_up(g_b / cfg.num_experts, 256ULL) +
                    align_up(u_b / cfg.num_experts, 256ULL) +
                    align_up(d_b / cfg.num_experts, 256ULL);
                max_slot_stride = std::max(max_slot_stride, per_e);
                if (cfg.shared_expert_intermediate_size > 0) {
                    const std::string sp = lp + ".mlp.shared_expert";
                    skel += lin_bytes(sp + ".gate_proj");
                    skel += lin_bytes(sp + ".up_proj");
                    skel += lin_bytes(sp + ".down_proj");
                    if (loader.find_tensor(lp + ".mlp.shared_expert_gate.weight") != nullptr) {
                        skel += f32_bytes(lp + ".mlp.shared_expert_gate.weight");
                    }
                }
            }
            spec.layer_expert_bytes[l] = ex_bytes;
            spec.layer_total_bytes[l] = skel + ex_bytes;
        }
        spec.expert_slot_bytes = max_slot_stride;

        const std::uint32_t head_cap = std::max<std::uint32_t>(8U, opts_.max_seqs);
        if (auto sp = core::ActivationScratchpadPlan::build(
                cfg, std::max<std::uint32_t>(8U, max_batch_tokens), head_cap,
                sizeof(std::uint16_t));
            sp.ok()) {
            const std::uint64_t gemm_b =
                static_cast<std::uint64_t>(cfg.hidden_size) *
                std::max<std::uint64_t>(cfg.hidden_size, cfg.intermediate_size) *
                sizeof(std::uint16_t);
            spec.max_layer_scratchpad_bytes = sp.value().total_bytes + gemm_b + (32ULL << 20);
        }
        return spec;
    }

    core::PlanRequest build_plan_request(std::uint32_t max_batch_tokens,
                                         core::MultiGpuRunMode mode) const {
        core::PlanRequest req;
        req.target_context_tokens =
            std::max<std::uint32_t>(opts_.max_seq_len, std::max<std::uint32_t>(8U, max_batch_tokens) + 64U);
        req.max_seqs = std::max<std::uint32_t>(1U, opts_.max_seqs);
        req.max_batch_tokens = std::max<std::uint32_t>(8U, max_batch_tokens);
        req.kv_quant = opts_.kv_quant;
        req.mode = mode;
        req.host_avail_ram_bytes = query_host_avail_ram_bytes();
        req.requested_gpu_layers = opts_.gpu_layers;
        std::uint64_t min_free = ~0ULL;
        for (const auto& d : planner_devices_) {
            min_free = std::min(min_free, d.free_vram_bytes);
        }
        if (min_free == ~0ULL) min_free = 0ULL;
        req.cuda_context_reserve_bytes =
            std::min<std::uint64_t>(256ULL * 1024ULL * 1024ULL, min_free / 8ULL);
        req.fragmentation_reserve_ratio = 0.08;
        return req;
    }

    void apply_multi_gpu_plan_to_stages(const core::MultiGpuLoadPlan& plan) {
        lm_head_returns_to_stage0_ = plan.lm_head_returns_to_stage0;
        const std::size_t n_assign = std::min(stages_.size(), plan.stages.size());
        for (std::size_t i = 0; i < stages_.size(); ++i) {
            auto& s = *stages_[i];
            if (i < n_assign) {
                const auto& sp = plan.stages[i];
                s.layer_start = sp.layer_start;
                s.layer_end = sp.layer_end;
                s.has_embd = sp.has_token_embd;
                s.has_final_norm = sp.has_final_norm;
                s.has_lm_head = sp.has_lm_head;
                s.hot_expert_budget_bytes = sp.hot_expert_budget_bytes;
                s.hot_expert_slots = sp.hot_expert_slots;
                const std::uint64_t planned_limit = sp.free_vram_bytes;
                if (s.vram_budget_bytes == 0 || planned_limit < s.vram_budget_bytes) {
                    s.vram_budget_bytes = planned_limit;
                }
            } else {
                s.layer_start = 0;
                s.layer_end = 0;
                s.has_embd = false;
                s.has_final_norm = false;
                s.has_lm_head = false;
                s.hot_expert_budget_bytes = 0;
                s.hot_expert_slots = 0;
            }
        }
        std::size_t last_active = 0;
        for (std::size_t i = 0; i < stages_.size(); ++i) {
            if (stages_[i]->layer_count() > 0) last_active = i;
        }
        head_stage_idx_ = lm_head_returns_to_stage0_ ? 0U : last_active;
        active_stage_idx_ = 0U;
    }

    core::Status load_from_safetensors(const core::ModelConfig& cfg,
                                       const core::SafetensorsWeightLoader& loader,
                                       std::uint32_t max_batch_tokens) override {
        if (!device_ready_) {
            return core::Status::NotSupported(init_error_.empty() ? "CUDA unavailable" : init_error_);
        }
        if (auto st = core::validate_model_config(cfg); !st.ok()) {
            return st;
        }

        reset_device_resources_only();
        active_loader_ = &loader;
        active_gguf_loader_ = nullptr;
        hybrid_active_ = false;
        hybrid_gpu_layers_ = cfg.num_hidden_layers;
        hybrid_gpu_head_ = false;
        gguf_moe_ = false;
        gguf_moe_hybrid_ = false;

        if (!multi_stage_requested_) {
            set_single_stage_full_range(cfg);
            return load_safetensors_attempt(cfg, loader, max_batch_tokens, nullptr);
        }

        refresh_planner_devices_from_stages();
        const auto spec = build_safetensors_layout_spec(cfg, loader, max_batch_tokens);
        const auto req = build_plan_request(max_batch_tokens, core::MultiGpuRunMode::PureGpuDense);
        auto plan_res =
            core::MultiGpuContextPlanner::plan(spec, planner_devices_, planner_policy_, req);
        if (!plan_res.ok()) {
            return plan_res.status();
        }
        core::MultiGpuLoadPlan plan = std::move(plan_res.value());
        if (plan.cpu_stage.active) {
            return core::Status::NotSupported(
                "Safetensors multi-GPU CPU hybrid fallback is unsupported; reduce context or layers");
        }
        for (int attempt = 0; attempt < 2; ++attempt) {
            int failed_stage = -1;
            apply_multi_gpu_plan_to_stages(plan);
            auto st = load_safetensors_attempt(cfg, loader, max_batch_tokens, &failed_stage);
            if (st.ok()) {
                active_multi_plan_ = std::move(plan);
                return core::Status::Ok();
            }
            reset_device_resources_only();
            if (attempt == 0 && failed_stage >= 0 &&
                static_cast<std::size_t>(failed_stage) < stages_.size() &&
                st.code() == core::StatusCode::NotSupported) {
                const int dev_id = stages_[static_cast<std::size_t>(failed_stage)]->device_id;
                cuda::ScopedCudaDevice dev_guard(dev_id);
                std::size_t free_b = 0, total_b = 0;
                std::uint64_t actual_free =
                    plan.stages[static_cast<std::size_t>(failed_stage)].free_vram_bytes * 7ULL / 10ULL;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    const std::uint32_t share_count = static_cast<std::uint32_t>(
                        std::count_if(stages_.begin(), stages_.end(),
                                      [dev_id](const auto& p) { return p->device_id == dev_id; }));
                    actual_free = std::min(actual_free, static_cast<std::uint64_t>(free_b) /
                                                            std::max(1U, share_count));
                }
                auto replan = core::MultiGpuContextPlanner::replan_after_allocation_failure(
                    spec, planner_devices_, planner_policy_, req, plan, failed_stage, actual_free);
                if (replan.ok() && !replan.value().cpu_stage.active) {
                    plan = std::move(replan.value());
                    continue;
                }
            }
            return st;
        }
        return core::Status::InternalError("Unexpected retry exit in load_from_safetensors");
    }

    core::Status load_safetensors_attempt(const core::ModelConfig& cfg,
                                          const core::SafetensorsWeightLoader& loader,
                                          std::uint32_t max_batch_tokens,
                                          int* out_failed_stage) {
        if (progress_cb_) progress_cb_(0);
        if (auto st = prepare_runtime(cfg, max_batch_tokens); !st.ok()) {
            return st;
        }
        const std::uint32_t max_seqs = std::max<std::uint32_t>(1U, opts_.max_seqs);

        if (loader.wants_embed()) {
            auto& s0 = *stages_[0];
            if (out_failed_stage) *out_failed_stage = s0.stage_idx;
            cuda::ScopedCudaDevice dev_guard(s0.device_id);
            if (auto st = load_fp16_slice(s0, loader, "model.embed_tokens.weight",
                                         handles_.embed_tokens);
                !st.ok()) {
                return st;
            }
        }
        if (loader.wants_lm_head()) {
            auto& hs = *stages_[head_stage_idx_];
            if (out_failed_stage) *out_failed_stage = hs.stage_idx;
            cuda::ScopedCudaDevice dev_guard(hs.device_id);
            if (auto st = load_f32_slice(hs, "model.norm.weight", handles_.final_norm_w); !st.ok()) {
                return st;
            }
            if (loader.find_tensor("lm_head.weight") != nullptr) {
                if (auto st = load_fp16_slice(hs, loader, "lm_head.weight", handles_.lm_head_w);
                    !st.ok()) {
                    return st;
                }
            } else if (cfg.tie_word_embeddings) {
                if (!handles_.embed_tokens.ptr || head_stage_idx_ != 0U) {
                    return core::Status::NotFound("Tied lm_head needs model.embed_tokens.weight on stage 0");
                }
                handles_.lm_head_w = handles_.embed_tokens;
            } else {
                return core::Status::NotFound(
                    "Untied model is missing lm_head.weight; refusing to alias embeddings");
            }
        }

        stats_.active_decode_weight_bytes =
            static_cast<std::uint64_t>(cfg.hidden_size) * sizeof(std::uint16_t) +
            handles_.final_norm_w.byte_size + handles_.lm_head_w.byte_size;
        if (progress_cb_) progress_cb_(5);

        const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
        const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            CudaGpuStage& ls = stage_for_layer(l);
            if (out_failed_stage) *out_failed_stage = ls.stage_idx;
            cuda::ScopedCudaDevice dev_guard(ls.device_id);

            const std::string lp = "model.layers." + std::to_string(l);
            auto& lw = handles_.layers[l];

            if (auto st = load_f32_slice(ls, lp + ".input_layernorm.weight", lw.input_layernorm_w);
                !st.ok()) {
                return st;
            }

            std::uint64_t b_qkv = 0;
            if (auto st = load_qkv_projections(ls, lp, cfg.hidden_size, q_dim, kv_dim,
                                               cfg.use_qkv_bias, lw.q_proj, lw.k_proj, lw.v_proj,
                                               b_qkv);
                !st.ok()) {
                return st;
            }

            if (cfg.use_qk_norm) {
                if (auto st = load_f32_slice(ls, lp + ".self_attn.q_norm.weight", lw.q_norm_w);
                    !st.ok()) {
                    return st;
                }
                if (auto st = load_f32_slice(ls, lp + ".self_attn.k_norm.weight", lw.k_norm_w);
                    !st.ok()) {
                    return st;
                }
            }

            std::uint64_t b_o = 0;
            if (auto st = load_quant_linear(
                    ls, lp + ".self_attn.o_proj", q_dim, cfg.hidden_size, false, lw.o_proj, b_o);
                !st.ok()) {
                return st;
            }
            if (auto st = load_f32_slice(
                    ls, lp + ".post_attention_layernorm.weight", lw.post_attn_layernorm_w);
                !st.ok()) {
                return st;
            }

            stats_.active_decode_weight_bytes +=
                lw.input_layernorm_w.byte_size + lw.post_attn_layernorm_w.byte_size +
                lw.q_norm_w.byte_size + lw.k_norm_w.byte_size + b_qkv + b_o;

            if (cfg.arch == core::ModelArchKind::Dense) {
                std::uint64_t b_gu = 0;
                std::uint64_t b_d = 0;
                if (auto st = load_gate_up_projections(
                        ls, lp + ".mlp", cfg.hidden_size, cfg.intermediate_size, lw.gate_proj,
                        lw.up_proj, b_gu);
                    !st.ok()) {
                    return st;
                }
                if (auto st = load_quant_linear(
                        ls, lp + ".mlp.down_proj", cfg.intermediate_size, cfg.hidden_size, false,
                        lw.down_proj, b_d);
                    !st.ok()) {
                    return st;
                }
                stats_.active_decode_weight_bytes += b_gu + b_d;
            } else {
                if (auto st = load_f32_slice(ls, lp + ".mlp.gate.weight", lw.moe_router_w);
                    !st.ok()) {
                    return st;
                }
                stats_.active_decode_weight_bytes += lw.moe_router_w.byte_size;

                if (cfg.shared_expert_intermediate_size > 0) {
                    std::uint64_t sgu = 0;
                    std::uint64_t sd = 0;
                    const std::string sp = lp + ".mlp.shared_expert";
                    if (auto st = load_gate_up_projections(
                            ls, sp, cfg.hidden_size, cfg.shared_expert_intermediate_size,
                            lw.shared_expert.gate_proj, lw.shared_expert.up_proj, sgu);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = load_quant_linear(
                            ls, sp + ".down_proj", cfg.shared_expert_intermediate_size,
                            cfg.hidden_size, false, lw.shared_expert.down_proj, sd);
                        !st.ok()) {
                        return st;
                    }
                    stats_.active_decode_weight_bytes += sgu + sd;
                    if (loader.find_tensor(lp + ".mlp.shared_expert_gate.weight") != nullptr) {
                        if (auto st = load_f32_slice(ls, lp + ".mlp.shared_expert_gate.weight",
                                                     lw.shared_expert_gate_w);
                            !st.ok()) {
                            return st;
                        }
                        stats_.active_decode_weight_bytes += lw.shared_expert_gate_w.byte_size;
                    }
                }
            }
            if (progress_cb_) {
                const std::uint32_t layers = std::max<std::uint32_t>(1U, cfg.num_hidden_layers);
                progress_cb_(5 + static_cast<int>(((l + 1U) * 90ULL) / layers));
            }
        }

        for (auto& s : stages_) {
            cuda::ScopedCudaDevice dev_guard(s->device_id);
            if (auto st = s->staging_ring.drain(); !st.ok()) {
                return st;
            }
        }

        if (auto st = finalize_runtime(cfg, max_seqs, max_batch_tokens, out_failed_stage); !st.ok()) {
            return st;
        }
        if (progress_cb_) progress_cb_(100);

        tmp_f16_.clear();
        tmp_f16_.shrink_to_fit();
        tmp_u8_.clear();
        tmp_u8_.shrink_to_fit();
        tmp_f32_.clear();
        tmp_f32_.shrink_to_fit();
        if (auto st = synchronize(); !st.ok()) {
            return st;
        }
        offload_info_.active = false;
        offload_info_.gpu_layers = cfg.num_hidden_layers;
        offload_info_.total_layers = cfg.num_hidden_layers;
        offload_info_.ram_weights_mb = 0.0;
        return core::Status::Ok();
    }

    core::Status load_from_gguf(const core::ModelConfig& cfg,
                                const core::GgufModelLoader& loader,
                                std::uint32_t max_batch_tokens) override {
        if (!device_ready_) {
            return core::Status::NotSupported(init_error_.empty() ? "CUDA unavailable" : init_error_);
        }
        if (auto st = core::validate_model_config(cfg); !st.ok()) return st;

        reset_device_resources_only();
        active_loader_ = nullptr;
        active_gguf_loader_ = &loader;
        gguf_moe_ = cfg.arch == core::ModelArchKind::SparseMoE && cfg.num_experts > 0U;

        if (!multi_stage_requested_) {
            {
                cuda::ScopedCudaDevice dev_guard(stages_[0]->device_id);
                std::size_t free_b = 0;
                std::size_t total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    core::GpuDeviceInfo info = stages_[0]->ctx.info;
                    info.free_vram_bytes = static_cast<std::uint64_t>(free_b);
                    info.total_vram_bytes = static_cast<std::uint64_t>(total_b);
                    const auto b = core::compute_multi_gpu_stage_budgets(
                        {info}, opts_.vram_budget_bytes, opts_.tensor_split);
                    if (!b.empty()) {
                        stages_[0]->vram_budget_bytes = b[0];
                    }
                }
            }
            hybrid_gpu_layers_ = cfg.num_hidden_layers;
            hybrid_active_ = false;
            gguf_moe_hybrid_ = gguf_moe_ && opts_.gguf_moe_hybrid;
            if (gguf_moe_) {
                const auto spec = build_gguf_layout_spec(cfg, loader, max_batch_tokens);
                std::uint64_t expert_bytes = 0ULL;
                std::uint64_t non_expert_bytes =
                    spec.token_embd_bytes + spec.final_norm_bytes +
                    (spec.tied_embeddings ? 0ULL : spec.lm_head_bytes);
                for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
                    expert_bytes += spec.layer_expert_bytes[l];
                    non_expert_bytes += spec.layer_total_bytes[l] - spec.layer_expert_bytes[l];
                }
                if (expert_bytes > 0ULL) {
                    const std::uint32_t max_seqs = std::max<std::uint32_t>(1U, opts_.max_seqs);
                    const std::uint32_t kv_max_seq = std::max<std::uint32_t>(
                        opts_.max_seq_len, std::max<std::uint32_t>(8U, max_batch_tokens) + 64U);
                    auto kvp = core::PagedKvPoolPlan::build(
                        cfg, kv_max_seq, max_seqs, 0, sizeof(std::uint16_t), opts_.kv_quant);
                    std::uint64_t kv_bytes = 0ULL;
                    if (kvp.ok()) {
                        const std::uint32_t blocks =
                            opts_.kv_tier.tier0_kv_blocks_cap > 0U
                                ? std::min(kvp.value().num_blocks,
                                           opts_.kv_tier.tier0_kv_blocks_cap)
                                : kvp.value().num_blocks;
                        const std::uint64_t blk_bytes = kvp.value().kv_pair_block_bytes();
                        kv_bytes = static_cast<std::uint64_t>(cfg.num_hidden_layers) *
                                   static_cast<std::uint64_t>(blocks) * blk_bytes;
                    }
                    const std::uint64_t min_skel_kv =
                        non_expert_bytes + kv_bytes + spec.max_layer_scratchpad_bytes;
                    const std::uint64_t budget = stages_[0]->vram_budget_bytes;
                    if (budget == 0ULL || min_skel_kv > budget) {
                        active_gguf_loader_ = nullptr;
                        return core::Status::ResourceExhausted(
                            "GGUF SparseMoE minimum attention skeleton + KV requires " +
                            std::to_string(min_skel_kv / (1024ULL * 1024ULL)) +
                            " MiB VRAM (non-expert=" +
                            std::to_string(non_expert_bytes / (1024ULL * 1024ULL)) +
                            " MiB, kv=" + std::to_string(kv_bytes / (1024ULL * 1024ULL)) +
                            " MiB), exceeding GPU budget (" +
                            std::to_string(budget / (1024ULL * 1024ULL)) + " MiB)");
                    }
                    if (!gguf_moe_hybrid_ && min_skel_kv + expert_bytes > budget) {
                        gguf_moe_hybrid_ = true;
                        if (opts_.hot_expert_slots == 0U && spec.expert_slot_bytes > 0ULL) {
                            const std::uint64_t rem = budget - min_skel_kv;
                            stages_[0]->hot_expert_slots = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                static_cast<std::uint64_t>(cfg.num_hidden_layers) * cfg.num_experts,
                                rem / spec.expert_slot_bytes));
                        }
                    }
                }
            } else if (opts_.gpu_layers >= 0) {
                hybrid_gpu_layers_ = std::min<std::uint32_t>(
                    static_cast<std::uint32_t>(opts_.gpu_layers), cfg.num_hidden_layers);
                hybrid_active_ = hybrid_gpu_layers_ < cfg.num_hidden_layers;
            }
            if (hybrid_active_ && (!loader.loads_embed() || !loader.loads_lm_head())) {
                active_gguf_loader_ = nullptr;
                return core::Status::NotSupported(
                    "Hybrid GGUF offload requires a full model with embeddings and LM head");
            }
            set_single_stage_full_range(cfg);
            auto st = load_gguf_attempt(cfg, loader, max_batch_tokens, nullptr, nullptr);
            active_gguf_loader_ = nullptr;
            return st;
        }

        if (!loader.loads_embed() || !loader.loads_lm_head()) {
            active_gguf_loader_ = nullptr;
            return core::Status::NotSupported(
                "Multi-stage CUDA execution requires a full GGUF model with embeddings and LM head");
        }

        refresh_planner_devices_from_stages();
        const auto spec = build_gguf_layout_spec(cfg, loader, max_batch_tokens);
        core::MultiGpuRunMode req_mode = core::MultiGpuRunMode::Auto;
        if (gguf_moe_) {
            req_mode = core::MultiGpuRunMode::MoeHybrid;
        } else if (opts_.gpu_layers >= 0 &&
                   static_cast<std::uint32_t>(opts_.gpu_layers) < cfg.num_hidden_layers) {
            req_mode = core::MultiGpuRunMode::DenseCpuHybrid;
        }
        const auto req = build_plan_request(max_batch_tokens, req_mode);
        auto plan_res =
            core::MultiGpuContextPlanner::plan(spec, planner_devices_, planner_policy_, req);
        if (!plan_res.ok()) {
            active_gguf_loader_ = nullptr;
            return plan_res.status();
        }
        core::MultiGpuLoadPlan plan = std::move(plan_res.value());

        for (int attempt = 0; attempt < 2; ++attempt) {
            int failed_stage = -1;
            apply_multi_gpu_plan_to_stages(plan);
            hybrid_active_ =
                !gguf_moe_ && plan.cpu_stage.active &&
                (plan.cpu_stage.layer_end > plan.cpu_stage.layer_start);
            hybrid_gpu_layers_ = hybrid_active_ ? plan.cpu_stage.layer_start : cfg.num_hidden_layers;
            hybrid_gpu_head_ = hybrid_active_ && !plan.cpu_stage.has_lm_head;
            if (gguf_moe_) {
                bool all_fit = true;
                for (std::size_t si = 0; si < plan.stages.size(); ++si) {
                    if (plan.stages[si].layer_count() > 0 &&
                        plan.stages[si].hot_expert_slots <
                            plan.stages[si].layer_count() * cfg.num_experts) {
                        all_fit = false;
                        break;
                    }
                }
                gguf_moe_hybrid_ = opts_.gguf_moe_hybrid || opts_.hot_expert_slots > 0U || !all_fit;
            } else {
                gguf_moe_hybrid_ = false;
            }

            auto st = load_gguf_attempt(cfg, loader, max_batch_tokens, &plan, &failed_stage);
            if (st.ok()) {
                active_multi_plan_ = std::move(plan);
                active_gguf_loader_ = nullptr;
                return core::Status::Ok();
            }
            reset_device_resources_only();
            if (attempt == 0 && failed_stage >= 0 &&
                static_cast<std::size_t>(failed_stage) < stages_.size() &&
                st.code() == core::StatusCode::NotSupported) {
                const int dev_id = stages_[static_cast<std::size_t>(failed_stage)]->device_id;
                cuda::ScopedCudaDevice dev_guard(dev_id);
                std::size_t free_b = 0, total_b = 0;
                std::uint64_t actual_free =
                    plan.stages[static_cast<std::size_t>(failed_stage)].free_vram_bytes * 7ULL / 10ULL;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    const std::uint32_t share_count = static_cast<std::uint32_t>(
                        std::count_if(stages_.begin(), stages_.end(),
                                      [dev_id](const auto& p) { return p->device_id == dev_id; }));
                    actual_free = std::min(actual_free, static_cast<std::uint64_t>(free_b) /
                                                            std::max(1U, share_count));
                }
                auto replan = core::MultiGpuContextPlanner::replan_after_allocation_failure(
                    spec, planner_devices_, planner_policy_, req, plan, failed_stage, actual_free);
                if (replan.ok()) {
                    plan = std::move(replan.value());
                    continue;
                }
            }
            active_gguf_loader_ = nullptr;
            return st;
        }
        active_gguf_loader_ = nullptr;
        return core::Status::InternalError("Unexpected retry exit in load_from_gguf");
    }

    core::Status load_gguf_attempt(const core::ModelConfig& cfg,
                                   const core::GgufModelLoader& loader,
                                   std::uint32_t max_batch_tokens,
                                   const core::MultiGpuLoadPlan* multi_plan,
                                   int* out_failed_stage) {
        pending_multi_plan_ = multi_plan;
        struct PlanGuard {
            const core::MultiGpuLoadPlan*& ref;
            ~PlanGuard() { ref = nullptr; }
        } plan_guard{pending_multi_plan_};
        if (progress_cb_) progress_cb_(0);
        if (auto st = prepare_runtime(cfg, max_batch_tokens); !st.ok()) {
            return st;
        }
        if (gguf_moe_) {
            if (auto st = prepare_gguf_moe(cfg, loader, out_failed_stage); !st.ok()) {
                return st;
            }
        }
        if (hybrid_active_) {
            hybrid_ = std::make_unique<CudaGgufHybridWorker>();
            if (auto st = hybrid_->prepare(cfg, hybrid_gpu_layers_, max_batch_tokens,
                                           opts_.max_seqs, scratch_plan_.total_bytes,
                                           scratch_plan_, kv_plan_,
                                           opts_.cpu_threads_override);
                !st.ok()) {
                return st;
            }
        }
        for (auto& s : stages_) {
            if (s->layer_count() == 0 && !s->has_final_norm && !s->has_lm_head) continue;
            if (!hybrid_active_ || s->layer_count() > 0 || (hybrid_gpu_head_ && s->stage_idx == static_cast<int>(head_stage_idx_))) {
                allocate_gemm_staging(*s, cfg);
            }
        }

        std::size_t load_total_bytes = 0;
        for (const auto& t : loader.reader().tensors()) load_total_bytes += t.byte_size;
        if (load_total_bytes == 0) load_total_bytes = 1;
        std::size_t load_done_bytes = 0;
        int last_progress = -1;
        auto report_weight_progress = [&](std::size_t delta) {
            load_done_bytes += delta;
            if (!progress_cb_) return;
            const int pct = static_cast<int>(
                std::min<std::uint64_t>(100ULL, (load_done_bytes * 100ULL) / load_total_bytes));
            if (pct != last_progress) {
                last_progress = pct;
                progress_cb_(pct);
            }
        };

        auto layout = [](core::GgmlType t, std::uint32_t& elems, std::uint32_t& bytes) {
            elems = core::ggml_type_block_elems(t);
            bytes = core::ggml_type_block_bytes(t);
            return elems != 0 && bytes != 0;
        };

        auto load_raw = [&](CudaGpuStage& stg, const std::string& name, std::uint32_t cols,
                            core::GgmlType& type, std::uint32_t& block_elems,
                            std::uint32_t& block_bytes, std::size_t& row_stride,
                            void*& d_ptr) -> core::Status {
            cuda::ScopedCudaDevice dev_guard(stg.device_id);
            core::GgufTensorInfo info;
            auto res = loader.tensor_view(name, &info);
            if (!res.ok()) return res.status();
            if (info.n_dims != 2 || info.dims[0] != cols) {
                return core::Status::InvalidArgument("GGUF tensor shape mismatch: " + name);
            }
            if (!layout(info.type, block_elems, block_bytes)) {
                return core::Status::NotSupported(std::string("Unsupported GGUF type ") +
                                                  core::ggml_type_name(info.type));
            }
            row_stride = core::gguf_row_bytes(info.type, cols);
            if (row_stride == 0) return core::Status::InvalidArgument("GGUF row alignment");
            type = info.type;
            d_ptr = stg.alloc_device_bytes(static_cast<std::size_t>(info.byte_size));
            if (!d_ptr) return core::Status::NotSupported("GGUF weight exceeds VRAM budget: " + name);
            if (auto st = stg.staging_ring.upload_host_span_chunked(
                    d_ptr, res.value(), static_cast<std::size_t>(info.byte_size));
                !st.ok()) {
                return st;
            }
            stats_.total_resident_weight_bytes += info.byte_size;
            report_weight_progress(static_cast<std::size_t>(info.byte_size));
            return core::Status::Ok();
        };

        auto load_f32 = [&](CudaGpuStage& stg, const std::string& name,
                            core::DeviceSlice& out) -> core::Status {
            cuda::ScopedCudaDevice dev_guard(stg.device_id);
            core::GgufTensorInfo info;
            auto res = loader.tensor_view(name, &info);
            if (!res.ok()) return res.status();
            if (core::ggml_type_is_quantized(info.type))
                return core::Status::InvalidArgument("Expected dense GGUF tensor: " + name);
            const std::size_t elems = static_cast<std::size_t>(info.element_count);
            std::vector<float> host(elems);
            if (!core::dequantize_row(info.type, res.value(), host.data(), elems))
                return core::Status::InvalidArgument("Cannot convert GGUF tensor: " + name);
            void* d = stg.alloc_device_bytes(elems * sizeof(float));
            if (!d) return core::Status::NotSupported("GGUF float slice exceeds VRAM budget");
            if (cudaMemcpyAsync(d, host.data(), elems * sizeof(float), cudaMemcpyHostToDevice,
                                stg.ctx.compute_stream) != cudaSuccess) {
                return core::Status::InternalError("GGUF float upload failed");
            }
            out.ptr = d;
            out.byte_size = elems * sizeof(float);
            stats_.total_resident_weight_bytes += out.byte_size;
            report_weight_progress(out.byte_size);
            return core::Status::Ok();
        };

        auto load_linear = [&](CudaGpuStage& stg, const std::string& prefix, std::uint32_t in_f,
                               std::uint32_t out_f, bool opt_bias,
                               core::QuantLinearHandle& handle,
                               std::uint64_t& out_bytes) -> core::Status {
            cuda::ScopedCudaDevice dev_guard(stg.device_id);
            auto w = std::make_unique<CudaGgufLinearWeight>();
            if (auto st = load_raw(stg, prefix + ".weight", in_f, w->type, w->block_elems,
                                   w->block_bytes, w->row_stride_bytes, w->d_w); !st.ok()) {
                return st;
            }
            w->in_features = in_f;
            w->out_features = out_f;
            out_bytes = static_cast<std::uint64_t>(w->row_stride_bytes) * out_f;
            if (opt_bias && loader.find_tensor(prefix + ".bias") != nullptr) {
                core::GgufTensorInfo bi;
                auto bres = loader.tensor_view(prefix + ".bias", &bi);
                if (!bres.ok()) return bres.status();
                std::vector<float> host(static_cast<std::size_t>(bi.element_count));
                if (!core::dequantize_row(bi.type, bres.value(), host.data(), host.size()))
                    return core::Status::InvalidArgument("Cannot convert GGUF bias");
                if (host.size() != out_f) return core::Status::InvalidArgument("GGUF bias size");
                w->d_bias = static_cast<float*>(stg.alloc_device_bytes(host.size() * sizeof(float)));
                if (!w->d_bias) return core::Status::NotSupported("GGUF bias exceeds VRAM budget");
                if (cudaMemcpyAsync(w->d_bias, host.data(), host.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stg.ctx.compute_stream) != cudaSuccess)
                    return core::Status::InternalError("GGUF bias upload failed");
                w->has_bias = true;
                out_bytes += host.size() * sizeof(float);
                report_weight_progress(host.size() * sizeof(float));
            }
            handle.impl = w.get();
            handle.in_features = in_f;
            handle.out_features = out_f;
            handle.has_bias = w->has_bias;
            handle.layout = core::QuantLinearLayout::GgufBlocks;
            stg.gguf_linear_weights.push_back(std::move(w));
            return core::Status::Ok();
        };

        auto load_tensor = [&](CudaGpuStage& stg, const std::string& name, std::uint32_t cols,
                               std::unique_ptr<CudaGgufTensor>& out) -> core::Status {
            cuda::ScopedCudaDevice dev_guard(stg.device_id);
            auto t = std::make_unique<CudaGgufTensor>();
            core::GgufTensorInfo info;
            auto res = loader.tensor_view(name, &info);
            if (!res.ok()) return res.status();
            if (info.n_dims != 2 || info.dims[0] != cols)
                return core::Status::InvalidArgument("GGUF tensor shape mismatch: " + name);
            if (!layout(info.type, t->block_elems, t->block_bytes))
                return core::Status::NotSupported("Unsupported GGUF embedding type");
            t->type = info.type;
            t->rows = static_cast<std::uint32_t>(info.dims[1]);
            t->cols = cols;
            t->row_stride_bytes = core::gguf_row_bytes(info.type, cols);
            if (t->row_stride_bytes == 0) return core::Status::InvalidArgument("GGUF embed row");
            t->d_data = stg.alloc_device_bytes(static_cast<std::size_t>(info.byte_size));
            if (!t->d_data) return core::Status::NotSupported("GGUF embedding exceeds VRAM budget");
            if (auto st = stg.staging_ring.upload_host_span_chunked(
                    t->d_data, res.value(), static_cast<std::size_t>(info.byte_size));
                !st.ok()) {
                return st;
            }
            stats_.total_resident_weight_bytes += info.byte_size;
            report_weight_progress(static_cast<std::size_t>(info.byte_size));
            out = std::move(t);
            return core::Status::Ok();
        };

        if (loader.loads_embed()) {
            if (hybrid_active_ && hybrid_gpu_layers_ == 0U) {
                if (auto st = hybrid_->load_embed(cfg, loader, handles_.embed_tokens); !st.ok())
                    return st;
            } else {
                auto& s0 = *stages_[0];
                if (out_failed_stage) *out_failed_stage = s0.stage_idx;
                if (auto st = load_tensor(s0, "model.embed_tokens.weight", cfg.hidden_size,
                                          s0.gguf_embed);
                    !st.ok()) return st;
                if (s0.gguf_embed->rows != cfg.vocab_size)
                    return core::Status::InvalidArgument("GGUF embedding vocab mismatch");
                handles_.embed_tokens.ptr = s0.gguf_embed->d_data;
                handles_.embed_tokens.byte_size =
                    static_cast<std::size_t>(s0.gguf_embed->row_stride_bytes) * s0.gguf_embed->rows;
            }
        }
        if (loader.loads_lm_head()) {
            if (hybrid_active_ && !hybrid_gpu_head_) {
                std::uint64_t head_bytes = 0;
                if (auto st = hybrid_->load_head(cfg, loader, handles_, head_bytes); !st.ok())
                    return st;
                stats_.total_resident_weight_bytes += head_bytes;
                stats_.active_decode_weight_bytes += head_bytes;
                report_weight_progress(static_cast<std::size_t>(head_bytes));
            } else {
                auto& hs = *stages_[head_stage_idx_];
                if (out_failed_stage) *out_failed_stage = hs.stage_idx;
                if (auto st = load_f32(hs, "model.norm.weight", handles_.final_norm_w); !st.ok())
                    return st;
                if (loader.find_tensor("lm_head.weight") != nullptr) {
                    auto w = std::make_unique<CudaGgufLinearWeight>();
                    if (auto st = load_raw(hs, "lm_head.weight", cfg.hidden_size, w->type,
                                           w->block_elems, w->block_bytes, w->row_stride_bytes,
                                           w->d_w); !st.ok()) return st;
                    w->in_features = cfg.hidden_size;
                    w->out_features = cfg.vocab_size;
                    handles_.lm_head_w.ptr = w->d_w;
                    handles_.lm_head_w.byte_size =
                        static_cast<std::size_t>(w->row_stride_bytes) * w->out_features;
                    hs.gguf_lm_head = std::move(w);
                } else if (cfg.tie_word_embeddings) {
                    auto& s0 = *stages_[0];
                    if (!s0.gguf_embed || head_stage_idx_ != 0U)
                        return core::Status::NotFound("Tied lm_head needs embedding on stage 0");
                    auto w = std::make_unique<CudaGgufLinearWeight>();
                    w->type = s0.gguf_embed->type;
                    w->in_features = cfg.hidden_size;
                    w->out_features = cfg.vocab_size;
                    w->block_elems = s0.gguf_embed->block_elems;
                    w->block_bytes = s0.gguf_embed->block_bytes;
                    w->row_stride_bytes = s0.gguf_embed->row_stride_bytes;
                    w->d_w = s0.gguf_embed->d_data;
                    handles_.lm_head_w.ptr = w->d_w;
                    handles_.lm_head_w.byte_size = handles_.embed_tokens.byte_size;
                    hs.gguf_lm_head = std::move(w);
                } else {
                    return core::Status::NotFound("Untied GGUF is missing output.weight");
                }
                stats_.active_decode_weight_bytes =
                    static_cast<std::uint64_t>(cfg.hidden_size) * sizeof(std::uint16_t) +
                    handles_.final_norm_w.byte_size + handles_.lm_head_w.byte_size;
            }
        }

        const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
        const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string lp = "model.layers." + std::to_string(l);
            auto& lw = handles_.layers[l];
            if (hybrid_active_ && l >= hybrid_gpu_layers_) {
                std::uint64_t host_bytes = 0;
                if (auto st = hybrid_->load_layer(l, cfg, loader, lw, host_bytes); !st.ok())
                    return st;
                stats_.total_resident_weight_bytes += host_bytes;
                stats_.active_decode_weight_bytes += host_bytes;
                report_weight_progress(static_cast<std::size_t>(host_bytes));
                continue;
            }

            CudaGpuStage& ls = stage_for_layer(l);
            if (out_failed_stage) *out_failed_stage = ls.stage_idx;
            cuda::ScopedCudaDevice dev_guard(ls.device_id);

            std::uint64_t b_q = 0, b_k = 0, b_v = 0, b_o = 0;
            if (auto st = load_f32(ls, lp + ".input_layernorm.weight", lw.input_layernorm_w);
                !st.ok()) return st;
            if (auto st = load_linear(ls, lp + ".self_attn.q_proj", cfg.hidden_size, q_dim,
                                      cfg.use_qkv_bias, lw.q_proj, b_q); !st.ok()) return st;
            if (auto st = load_linear(ls, lp + ".self_attn.k_proj", cfg.hidden_size, kv_dim,
                                      cfg.use_qkv_bias, lw.k_proj, b_k); !st.ok()) return st;
            if (auto st = load_linear(ls, lp + ".self_attn.v_proj", cfg.hidden_size, kv_dim,
                                      cfg.use_qkv_bias, lw.v_proj, b_v); !st.ok()) return st;
            if (cfg.use_qk_norm) {
                if (auto st = load_f32(ls, lp + ".self_attn.q_norm.weight", lw.q_norm_w); !st.ok()) return st;
                if (auto st = load_f32(ls, lp + ".self_attn.k_norm.weight", lw.k_norm_w); !st.ok()) return st;
            }
            if (auto st = load_linear(ls, lp + ".self_attn.o_proj", q_dim, cfg.hidden_size,
                                      false, lw.o_proj, b_o); !st.ok()) return st;
            if (auto st = load_f32(ls, lp + ".post_attention_layernorm.weight",
                                   lw.post_attn_layernorm_w); !st.ok()) return st;
            stats_.active_decode_weight_bytes += lw.input_layernorm_w.byte_size +
                lw.post_attn_layernorm_w.byte_size + lw.q_norm_w.byte_size +
                lw.k_norm_w.byte_size + b_q + b_k + b_v + b_o;
            if (cfg.arch == core::ModelArchKind::Dense) {
                std::uint64_t b_g = 0, b_u = 0, b_d = 0;
                if (auto st = load_linear(ls, lp + ".mlp.gate_proj", cfg.hidden_size,
                                          cfg.intermediate_size, false, lw.gate_proj, b_g); !st.ok()) return st;
                if (auto st = load_linear(ls, lp + ".mlp.up_proj", cfg.hidden_size,
                                          cfg.intermediate_size, false, lw.up_proj, b_u); !st.ok()) return st;
                if (auto st = load_linear(ls, lp + ".mlp.down_proj", cfg.intermediate_size,
                                          cfg.hidden_size, false, lw.down_proj, b_d); !st.ok()) return st;
                stats_.active_decode_weight_bytes += b_g + b_u + b_d;
            } else {
                if (auto st = load_f32(ls, lp + ".mlp.gate.weight", lw.moe_router_w); !st.ok()) return st;
                auto& meta = *ls.gguf_moe_layers[l - ls.layer_start];
                if (gguf_moe_hybrid_) {
                    lw.experts.resize(1U);
                    lw.experts[0].gate_proj.impl = &meta;
                    lw.experts[0].gate_proj.layout = core::QuantLinearLayout::GgufBlocks;
                    lw.experts[0].gate_proj.in_features = cfg.hidden_size;
                    lw.experts[0].gate_proj.out_features = cfg.moe_intermediate_size;
                    lw.experts[0].up_proj.impl = &meta;
                    lw.experts[0].up_proj.layout = core::QuantLinearLayout::GgufBlocks;
                    lw.experts[0].down_proj.impl = &meta;
                    lw.experts[0].down_proj.layout = core::QuantLinearLayout::GgufBlocks;
                    stats_.active_decode_weight_bytes +=
                        static_cast<std::uint64_t>(
                            meta.gate.slice_bytes + meta.up.slice_bytes + meta.down.slice_bytes) *
                        cfg.num_experts_per_tok;
                } else {
                    lw.experts.resize(cfg.num_experts);
                    auto upload_proj = [&](const GgufMoeProjMeta& p, int which) -> core::Status {
                        const std::size_t total =
                            p.slice_bytes * static_cast<std::size_t>(cfg.num_experts);
                        void* d = ls.alloc_device_bytes(total);
                        if (!d) {
                            return core::Status::NotSupported(
                                "GGUF MoE packed expert tensor exceeds VRAM budget");
                        }
                        if (auto st = ls.staging_ring.upload_host_span_chunked(
                                d, p.host_base, total);
                            !st.ok()) {
                            return st;
                        }
                        stats_.total_resident_weight_bytes += total;
                        report_weight_progress(total);
                        for (std::uint32_t e = 0; e < cfg.num_experts; ++e) {
                            auto w = std::make_unique<CudaGgufLinearWeight>();
                            w->type = p.type;
                            w->in_features = p.in_features;
                            w->out_features = p.out_features;
                            w->block_elems = p.block_elems;
                            w->block_bytes = p.block_bytes;
                            w->row_stride_bytes = p.row_stride_bytes;
                            w->d_w = static_cast<std::uint8_t*>(d) +
                                     static_cast<std::size_t>(e) * p.slice_bytes;
                            core::QuantLinearHandle& h =
                                which == 0   ? lw.experts[e].gate_proj
                                : which == 1 ? lw.experts[e].up_proj
                                             : lw.experts[e].down_proj;
                            h.impl = w.get();
                            h.in_features = p.in_features;
                            h.out_features = p.out_features;
                            h.has_bias = false;
                            h.layout = core::QuantLinearLayout::GgufBlocks;
                            ls.gguf_linear_weights.push_back(std::move(w));
                        }
                        return core::Status::Ok();
                    };
                    if (auto st = upload_proj(meta.gate, 0); !st.ok()) return st;
                    if (auto st = upload_proj(meta.up, 1); !st.ok()) return st;
                    if (auto st = upload_proj(meta.down, 2); !st.ok()) return st;
                    const std::uint64_t per_expert =
                        static_cast<std::uint64_t>(meta.gate.slice_bytes) +
                        static_cast<std::uint64_t>(meta.up.slice_bytes) +
                        static_cast<std::uint64_t>(meta.down.slice_bytes);
                    stats_.active_decode_weight_bytes += per_expert * cfg.num_experts_per_tok;
                }
                if (cfg.shared_expert_intermediate_size > 0) {
                    const std::string sp = lp + ".mlp.shared_expert";
                    std::uint64_t sg = 0, su = 0, sd = 0;
                    if (auto st = load_linear(ls, sp + ".gate_proj", cfg.hidden_size,
                                              cfg.shared_expert_intermediate_size, false,
                                              lw.shared_expert.gate_proj, sg); !st.ok()) return st;
                    if (auto st = load_linear(ls, sp + ".up_proj", cfg.hidden_size,
                                              cfg.shared_expert_intermediate_size, false,
                                              lw.shared_expert.up_proj, su); !st.ok()) return st;
                    if (auto st = load_linear(ls, sp + ".down_proj",
                                              cfg.shared_expert_intermediate_size,
                                              cfg.hidden_size, false,
                                              lw.shared_expert.down_proj, sd); !st.ok()) return st;
                    stats_.active_decode_weight_bytes += sg + su + sd;
                    if (loader.find_tensor(lp + ".mlp.shared_expert_gate.weight") != nullptr) {
                        if (auto st = load_f32(ls, lp + ".mlp.shared_expert_gate.weight",
                                               lw.shared_expert_gate_w); !st.ok()) return st;
                        stats_.active_decode_weight_bytes += lw.shared_expert_gate_w.byte_size;
                    }
                }
            }
        }
        const std::uint32_t max_seqs = std::max<std::uint32_t>(1U, opts_.max_seqs);
        for (auto& s : stages_) {
            cuda::ScopedCudaDevice dev_guard(s->device_id);
            if (auto st = s->staging_ring.drain(); !st.ok()) {
                return st;
            }
        }
        // Step 2A: Build per-layer device expert pointer tables AFTER all experts are uploaded.
        if (gguf_moe_ && !gguf_moe_hybrid_) {
            const std::uint32_t E = cfg.num_experts;
            for (auto& sp : stages_) {
                cuda::ScopedCudaDevice dev_guard(sp->device_id);
                if (!dev_guard.ok()) continue;
                bool all_ready = true;
                for (std::uint32_t l = sp->layer_start; l < sp->layer_end; ++l) {
                    if (l - sp->layer_start >= sp->gguf_moe_layers.size() ||
                        !sp->gguf_moe_layers[l - sp->layer_start]) {
                        all_ready = false;
                        continue;
                    }
                    auto& meta = *sp->gguf_moe_layers[l - sp->layer_start];
                    const auto& experts = handles_.layers[l].experts;
                    if (experts.size() != E) {
                        all_ready = false;
                        continue;
                    }
                    bool ok_layer = true;
                    core::GgmlType gt = core::GgmlType::F16;
                    core::GgmlType ut = core::GgmlType::F16;
                    core::GgmlType dt = core::GgmlType::F16;
                    std::vector<const void*> g_ptrs(E, nullptr);
                    std::vector<const void*> u_ptrs(E, nullptr);
                    std::vector<const void*> d_ptrs(E, nullptr);
                    for (std::uint32_t e = 0; e < E; ++e) {
                        const auto* gw = static_cast<const CudaGgufLinearWeight*>(
                            experts[e].gate_proj.impl);
                        const auto* uw = static_cast<const CudaGgufLinearWeight*>(
                            experts[e].up_proj.impl);
                        const auto* dw = static_cast<const CudaGgufLinearWeight*>(
                            experts[e].down_proj.impl);
                        if (!gw || !uw || !dw || !gw->d_w || !uw->d_w || !dw->d_w) {
                            ok_layer = false;
                            break;
                        }
                        if (e == 0U) {
                            gt = gw->type;
                            ut = uw->type;
                            dt = dw->type;
                        } else if (gw->type != gt || uw->type != ut || dw->type != dt) {
                            ok_layer = false;
                            break;
                        }
                        g_ptrs[e] = gw->d_w;
                        u_ptrs[e] = uw->d_w;
                        d_ptrs[e] = dw->d_w;
                    }
                    if (ok_layer && gt == ut &&
                        cuda_kernels::gguf_moe_fused_supported(static_cast<std::uint32_t>(gt)) &&
                        cuda_kernels::gguf_moe_fused_supported(static_cast<std::uint32_t>(dt)) &&
                        (cfg.hidden_size & 31U) == 0U &&
                        (cfg.moe_intermediate_size & 31U) == 0U) {
                        const std::size_t ptr_bytes =
                            static_cast<std::size_t>(E) * sizeof(const void*);
                        meta.d_gate_ptrs =
                            static_cast<const void**>(sp->alloc_device_bytes(ptr_bytes));
                        meta.d_up_ptrs =
                            static_cast<const void**>(sp->alloc_device_bytes(ptr_bytes));
                        meta.d_down_ptrs =
                            static_cast<const void**>(sp->alloc_device_bytes(ptr_bytes));
                        if (meta.d_gate_ptrs && meta.d_up_ptrs && meta.d_down_ptrs &&
                            cudaMemcpy(meta.d_gate_ptrs, g_ptrs.data(), ptr_bytes,
                                       cudaMemcpyHostToDevice) == cudaSuccess &&
                            cudaMemcpy(meta.d_up_ptrs, u_ptrs.data(), ptr_bytes,
                                       cudaMemcpyHostToDevice) == cudaSuccess &&
                            cudaMemcpy(meta.d_down_ptrs, d_ptrs.data(), ptr_bytes,
                                       cudaMemcpyHostToDevice) == cudaSuccess) {
                            meta.fused_decode_ready = true;
                        } else {
                            all_ready = false;
                        }
                    } else {
                        all_ready = false;
                    }
                }
                sp->moe_fused_all_layers_ready = all_ready;
            }
        }
        if (auto st = finalize_runtime(cfg, max_seqs, max_batch_tokens, out_failed_stage); !st.ok()) {
            return st;
        }
        if (progress_cb_) progress_cb_(100);
        if (auto st = synchronize(); !st.ok()) {
            return st;
        }
        offload_info_.active = hybrid_active_ && hybrid_gpu_layers_ > 0U;
        offload_info_.gpu_layers = hybrid_active_ ? hybrid_gpu_layers_ : cfg.num_hidden_layers;
        offload_info_.total_layers = cfg.num_hidden_layers;
        offload_info_.ram_weights_mb = hybrid_ ? hybrid_->ram_weights_mb() : 0.0;
        return core::Status::Ok();
    }

    const core::ModelWeightHandles& model_weights() const noexcept override { return handles_; }
    WeightMemoryStats weight_stats() const noexcept override { return stats_; }

    [[nodiscard]] bool all_stages_full_gpu_resident() const noexcept {
        if (stages_.empty()) return false;
        for (const auto& stg : stages_) {
            if (stg->layer_count() > 0U && !stg->hetero_plan.full_gpu_resident) return false;
        }
        return true;
    }

    [[nodiscard]] bool all_stages_moe_fused_ready() const noexcept {
        if (stages_.empty() || gguf_moe_hybrid_) return false;
        for (const auto& stg : stages_) {
            if (stg->layer_count() > 0U && !stg->moe_fused_all_layers_ready) return false;
        }
        return true;
    }

    [[nodiscard]] bool stage_graph_eligible(std::uint32_t num_tokens) const noexcept {
        const bool moe_ok = !gguf_moe_ || (all_stages_moe_fused_ready() && num_tokens == 1U);
        return !tiered_kv_.active && !partial_stage_ && !hybrid_active_ && moe_ok &&
               !virtual_multi_stage_ && all_stages_full_gpu_resident() &&
               opts_.enable_cuda_graphs && is_decode_bucket(num_tokens);
    }

    core::Status finish_or_replay_stage_body_graph(CudaGpuStage& s, bool sync_after_capture) {
        if (s.capturing_body) {
            cudaGraph_t raw_graph = nullptr;
            const cudaError_t body_end = cudaStreamEndCapture(s.ctx.compute_stream, &raw_graph);
            s.capturing_body = false;
            if (body_end != cudaSuccess) {
                if (raw_graph) cudaGraphDestroy(raw_graph);
                return abort_with(core::Status::InternalError(
                    std::string("CUDA body graph capture failed: ") + cudaGetErrorString(body_end)));
            }
            if (raw_graph != nullptr) {
                cudaGraphExec_t exec = nullptr;
                const cudaError_t bi =
                    cudaGraphInstantiate(&exec, raw_graph, nullptr, nullptr, 0);
                if (graph_debug_enabled())
                    std::fprintf(stderr, "[gdbg] stage=%d body instantiate %s tok=%u\n",
                                 s.stage_idx, bi == cudaSuccess ? "ok" : cudaGetErrorString(bi),
                                 s.body_bucket);
                if (bi == cudaSuccess) {
                    s.graph_body[s.body_bucket] = exec;
                    const cudaError_t gl = cudaGraphLaunch(exec, s.ctx.compute_stream);
                    if (gl != cudaSuccess) {
                        cudaGraphDestroy(raw_graph);
                        return abort_with(core::Status::InternalError(
                            std::string("CUDA body graph launch failed: ") + cudaGetErrorString(gl)));
                    }
                    if (sync_after_capture) {
                        (void)cudaStreamSynchronize(s.ctx.compute_stream);
                    }
                }
                cudaGraphDestroy(raw_graph);
            }
        } else if (s.replaying_body) {
            s.replaying_body = false;
            ++s.body_graph_replays;
            const cudaError_t gl = cudaGraphLaunch(s.graph_body[s.body_bucket], s.ctx.compute_stream);
            if (gl != cudaSuccess)
                return abort_with(core::Status::InternalError(
                    std::string("CUDA body graph replay failed: ") + cudaGetErrorString(gl)));
        }
        return core::Status::Ok();
    }

    void begin_or_arm_stage_body_graph(CudaGpuStage& s, std::uint32_t num_tokens, bool graph_bucket) {
        if (!graph_bucket) return;
        if (s.graph_body[num_tokens] != nullptr) {
            s.replaying_body = true;
            s.body_bucket = num_tokens;
            return;
        }
        const cudaError_t bb =
            cudaStreamBeginCapture(s.ctx.compute_stream, cudaStreamCaptureModeThreadLocal);
        if (bb == cudaSuccess) {
            s.capturing_body = true;
            s.body_bucket = num_tokens;
        } else {
            if (graph_debug_enabled())
                std::fprintf(stderr, "[gdbg] stage=%d body BeginCapture failed: %s\n",
                             s.stage_idx, cudaGetErrorString(bb));
            (void)cudaGetLastError();
        }
    }

    core::Status copy_last_step_logits(float* dst, std::size_t num_floats) const override {
        if (hybrid_active_ && !hybrid_gpu_head_phase_) {
            if (!dst || !hybrid_last_logits_host_ || num_floats == 0 ||
                hybrid_last_logits_floats_ < num_floats) {
                return core::Status::InvalidArgument(
                    "No valid hybrid logits snapshot available");
            }
            std::memcpy(dst, hybrid_last_logits_host_, num_floats * sizeof(float));
            return core::Status::Ok();
        }
        if (stages_.empty()) {
            return core::Status::InvalidArgument("No valid CUDA logits snapshot available");
        }
        const auto& hs = *stages_[head_stage_idx_];
        if (!dst || !hs.d_scratch || num_floats == 0 ||
            last_lm_logits_floats_ < num_floats ||
            last_lm_logits_off_ + num_floats * sizeof(float) > hs.d_scratch_bytes) {
            return core::Status::InvalidArgument("No valid CUDA logits snapshot available");
        }
        cuda::ScopedCudaDevice dev_guard(hs.device_id);
        if (cudaMemcpy(dst, hs.d_scratch + last_lm_logits_off_, num_floats * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            return core::Status::InternalError("cudaMemcpy D2H logits snapshot failed");
        }
        return core::Status::Ok();
    }

    // -------------------------------------------------------------------------
    // IKernelExecutor Step Pipeline (Pinned Metadata + Fused Linear + Bucketed CUDA Graph)
    // -------------------------------------------------------------------------
    core::Status embedding_lookup(const core::DeviceSlice& embed_table,
                                  const std::int32_t* token_ids,
                                  void* out_hidden,
                                  std::uint32_t num_tokens,
                                  std::uint32_t hidden_size) override {
        if (!device_ready_ || stages_.empty()) {
            return core::Status::NotSupported("CudaExecutionSession not initialized");
        }
        if (num_tokens == 0 || num_tokens > scratch_plan_.max_tokens) {
            return core::Status::InvalidArgument("num_tokens exceeds CUDA scratchpad capacity");
        }
        if (hybrid_active_ && hybrid_gpu_layers_ == 0U && stages_.size() == 1U) {
            abort_active_step();
            host_scratch_base_ = static_cast<const std::uint8_t*>(out_hidden);
            step_active_ = true;
            ++hetero_step_id_;
            if (tiered_kv_.active) ++tiered_kv_.step_id;
            step_num_tokens_ = num_tokens;
            cur_layer_idx_ = 0;
            active_stage_idx_ = 0;
            gather_done_this_step_ = false;
            pending_embed_residual_mirror_ = false;
            for (auto& stg : stages_) {
                stg->kv_meta_copied_this_step = false;
                stg->pending_fuse.reset();
            }
            if (auto st = hybrid_->cpu_embed(token_ids, num_tokens, hidden_size); !st.ok()) {
                return abort_with(st);
            }
            hybrid_cpu_phase_ = true;
            hybrid_final_stage_ = false;
            hybrid_cur_layer_ = 0;
            return core::Status::Ok();
        }
        auto& s0 = *stages_[0];
        if (!s0.d_scratch) {
            return core::Status::NotSupported("CudaExecutionSession not initialized");
        }
        if (!embed_table.ptr) {
            return core::Status::InvalidArgument("Null embed_tokens DeviceSlice");
        }

        abort_active_step();
        host_scratch_base_ = static_cast<const std::uint8_t*>(out_hidden);
        step_active_ = true;
        ++hetero_step_id_;
        if (tiered_kv_.active) {
            ++tiered_kv_.step_id;
        }
        step_num_tokens_ = num_tokens;
        pending_embed_residual_mirror_ = true;
        cur_layer_idx_ = 0;
        active_stage_idx_ = 0;
        gather_done_this_step_ = false;
        hiradix_dirty_this_step_ = false;
        for (auto& stg : stages_) {
            stg->xq_valid = false;
            stg->kv_meta_copied_this_step = false;
            stg->pending_fuse.reset();
        }
        if (hybrid_active_) {
            hybrid_cpu_phase_ = false;
            hybrid_final_stage_ = false;
            hybrid_gpu_head_phase_ = false;
            hybrid_cur_layer_ = hybrid_gpu_layers_;
        }

        cuda::ScopedCudaDevice dev_guard(s0.device_id);
        const std::size_t bytes = static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t);
        std::memcpy(s0.meta_host_ptr(s0.meta_layout.token_ids_off), token_ids, bytes);

        if (graph_debug_enabled())
            std::fprintf(stderr, "[gdbg] embed tok=%u hint=%u\n", num_tokens, decode_hint_tokens_);
        const bool graph_bucket =
            (decode_hint_tokens_ == num_tokens) && stage_graph_eligible(num_tokens);
        step_decode_shape_ = graph_bucket;
        decode_hint_tokens_ = 0;
        if (graph_debug_enabled()) {
            std::fprintf(stderr,
                         "[gdbg] body tok=%u bucket=%d graph_bucket=%d\n",
                         num_tokens, static_cast<int>(is_decode_bucket(num_tokens)),
                         static_cast<int>(graph_bucket));
        }
        begin_or_arm_stage_body_graph(s0, num_tokens, graph_bucket);
        if (s0.replaying_body) {
            return core::Status::Ok();
        }

        cudaMemcpyAsync(s0.d_meta + s0.meta_layout.token_ids_off,
                        s0.meta_host_ptr(s0.meta_layout.token_ids_off), bytes,
                        cudaMemcpyHostToDevice, s0.ctx.compute_stream);
        if (s0.gguf_embed && embed_table.ptr == s0.gguf_embed->d_data) {
            cuda_kernels::CudaGgufEmbedParams p{num_tokens, hidden_size, cfg_.vocab_size,
                static_cast<std::uint32_t>(s0.gguf_embed->type),
                static_cast<std::uint32_t>(s0.gguf_embed->row_stride_bytes),
                s0.gguf_embed->block_elems, s0.gguf_embed->block_bytes, 0};
            cuda_kernels::launch_embed_gguf(
                s0.gguf_embed->d_data,
                reinterpret_cast<const std::int32_t*>(s0.d_meta + s0.meta_layout.token_ids_off),
                s0.d_scratch, p, s0.ctx.compute_stream);
        } else {
            cuda_kernels::launch_embed_tokens_f16(
                embed_table.ptr,
                reinterpret_cast<const std::int32_t*>(s0.d_meta + s0.meta_layout.token_ids_off),
                s0.d_scratch, num_tokens, hidden_size, cfg_.vocab_size, s0.ctx.compute_stream);
        }
        return core::Status::Ok();
    }


    core::Status export_residual_f16(const void* residual_ptr, void* dst_host,
                                     std::uint32_t num_tokens,
                                     std::uint32_t hidden_size) override {
        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        std::size_t off = 0;
        if (!dst_host || !s.resolve_scratch_offset(residual_ptr, host_scratch_base_, off)) {
            return abort_with(core::Status::InvalidArgument("Invalid CUDA split export args"));
        }
        if (cudaStreamSynchronize(s.ctx.compute_stream) != cudaSuccess) {
            return abort_with(core::Status::InternalError("CUDA split export sync failed"));
        }
        const std::size_t bytes = static_cast<std::size_t>(num_tokens) * hidden_size *
                                  sizeof(std::uint16_t);
        const cudaError_t copied = cudaMemcpy(dst_host, s.d_scratch + off, bytes,
                                              cudaMemcpyDeviceToHost);
        if (copied != cudaSuccess) {
            return abort_with(core::Status::InternalError(
                std::string("CUDA split export copy failed: ") + cudaGetErrorString(copied)));
        }
        return core::Status::Ok();
    }

    core::Status import_residual_f16(const void* src_host, void* hidden_ptr, void* residual_ptr,
                                     std::uint32_t num_tokens,
                                     std::uint32_t hidden_size) override {
        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        std::size_t h_off = 0;
        std::size_t r_off = 0;
        if (!src_host || !s.resolve_scratch_offset(hidden_ptr, host_scratch_base_, h_off) ||
            !s.resolve_scratch_offset(residual_ptr, host_scratch_base_, r_off)) {
            return abort_with(core::Status::InvalidArgument("Invalid CUDA split import args"));
        }
        const std::size_t bytes = static_cast<std::size_t>(num_tokens) * hidden_size *
                                  sizeof(std::uint16_t);
        for (std::size_t off : {h_off, r_off}) {
            const cudaError_t st = cudaMemcpyAsync(s.d_scratch + off, src_host, bytes,
                                                   cudaMemcpyHostToDevice, s.ctx.compute_stream);
            if (st != cudaSuccess) {
                return abort_with(core::Status::InternalError(
                    std::string("CUDA split import copy failed: ") + cudaGetErrorString(st)));
            }
        }
        return core::Status::Ok();
    }

    bool supports_int8_codec() const noexcept override { return true; }

    void set_partial_stage(bool partial) noexcept override { partial_stage_ = partial; }

    core::Status export_residual_int8(const void* residual_ptr, void* dst_wire,
                                      std::uint32_t num_tokens,
                                      std::uint32_t hidden_size) override {
        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        std::size_t off = 0;
        if (!dst_wire || num_tokens == 0U || hidden_size == 0U ||
            num_tokens > scratch_plan_.max_tokens ||
            !s.resolve_scratch_offset(residual_ptr, host_scratch_base_, off) || !s.d_int8_wire) {
            return abort_with(core::Status::InvalidArgument("Invalid CUDA INT8 split export args"));
        }
        if (cudaStreamSynchronize(s.ctx.compute_stream) != cudaSuccess) {
            return abort_with(core::Status::InternalError("CUDA INT8 export sync failed"));
        }
        cuda_kernels::launch_quantize_int8_per_token(s.d_scratch + off, s.d_int8_wire, num_tokens,
                                                     hidden_size, s.ctx.compute_stream);
        const std::size_t bytes = static_cast<std::size_t>(num_tokens) * (hidden_size + 2U);
        if (cudaMemcpyAsync(dst_wire, s.d_int8_wire, bytes, cudaMemcpyDeviceToHost,
                            s.ctx.compute_stream) != cudaSuccess ||
            cudaStreamSynchronize(s.ctx.compute_stream) != cudaSuccess) {
            return abort_with(core::Status::InternalError("CUDA INT8 export copy failed"));
        }
        return core::Status::Ok();
    }

    core::Status import_residual_int8(const void* src_wire, void* hidden_ptr,
                                      void* residual_ptr, std::uint32_t num_tokens,
                                      std::uint32_t hidden_size) override {
        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        std::size_t h_off = 0;
        std::size_t r_off = 0;
        if (!src_wire || num_tokens == 0U || hidden_size == 0U ||
            num_tokens > scratch_plan_.max_tokens || !s.d_int8_wire ||
            !s.resolve_scratch_offset(hidden_ptr, host_scratch_base_, h_off) ||
            !s.resolve_scratch_offset(residual_ptr, host_scratch_base_, r_off)) {
            return abort_with(core::Status::InvalidArgument("Invalid CUDA INT8 split import args"));
        }
        const std::size_t bytes = static_cast<std::size_t>(num_tokens) * (hidden_size + 2U);
        const cudaError_t st = cudaMemcpyAsync(s.d_int8_wire, src_wire, bytes,
                                               cudaMemcpyHostToDevice, s.ctx.compute_stream);
        if (st != cudaSuccess) {
            return abort_with(core::Status::InternalError(
                std::string("CUDA INT8 import copy failed: ") + cudaGetErrorString(st)));
        }
        cuda_kernels::launch_dequantize_int8_per_token(s.d_int8_wire, s.d_scratch + h_off,
                                                       s.d_scratch + r_off, num_tokens,
                                                       hidden_size, s.ctx.compute_stream);
        return core::Status::Ok();
    }

    core::Status rmsnorm_residual(const void* x_ptr,
                                    void* residual_io_ptr,
                                    const core::DeviceSlice& weight,
                                    void* out_ptr,
                                    float eps,
                                    std::uint32_t rows,
                                    std::uint32_t hidden_size) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone rmsnorm outside MvpEngine::step");
        }
        if (hybrid_active_) {
            if (!hybrid_cpu_phase_ && !gather_done_this_step_ &&
                cur_layer_idx_ == hybrid_gpu_layers_ && residual_io_ptr == nullptr) {
                auto& s = active_stage();
                cuda::ScopedCudaDevice dev_guard(s.device_id);
                flush_pending_fuse(s);
                if (auto st = finish_or_replay_stage_body_graph(s, false); !st.ok()) {
                    return st;
                }
                const std::size_t bytes =
                    static_cast<std::size_t>(rows) * hidden_size * sizeof(std::uint16_t);
                if (!h_hybrid_bridge_ || bytes > h_hybrid_bridge_bytes_ || !s.d_scratch) {
                    return abort_with(core::Status::InternalError(
                        "Hybrid activation bridge buffer unavailable"));
                }
                if (cudaStreamSynchronize(s.ctx.compute_stream) != cudaSuccess ||
                    cudaMemcpy(h_hybrid_bridge_, s.d_scratch + scratch_plan_.residual, bytes,
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
                    return abort_with(core::Status::InternalError(
                        "Hybrid GPU->CPU residual bridge copy failed"));
                }
                if (auto st = hybrid_->load_residual_f16(
                        static_cast<const std::uint16_t*>(h_hybrid_bridge_), rows, hidden_size);
                    !st.ok()) {
                    return abort_with(st);
                }
                hybrid_cpu_phase_ = true;
                hybrid_final_stage_ = false;
                hybrid_cur_layer_ = hybrid_gpu_layers_;
            }
            if (hybrid_cpu_phase_) {
                if (!weight.ptr) {
                    return abort_with(core::Status::InvalidArgument(
                        "Null hybrid RMSNorm weight"));
                }
                if (hybrid_final_stage_ && hybrid_gpu_head_) {
                    auto& hs = head_stage();
                    cuda::ScopedCudaDevice dev_guard(hs.device_id);
                    const std::size_t bytes =
                        static_cast<std::size_t>(rows) * hidden_size * sizeof(std::uint16_t);
                    if (!h_hybrid_bridge_ || bytes > h_hybrid_bridge_bytes_ || !hs.d_scratch) {
                        return abort_with(core::Status::InternalError(
                            "Hybrid GPU head bridge buffer unavailable"));
                    }
                    if (auto st = hybrid_->export_last_hidden_f16(
                            static_cast<std::uint16_t*>(h_hybrid_bridge_), rows, hidden_size);
                        !st.ok()) {
                        return abort_with(st);
                    }
                    const std::size_t lh_off = scratch_plan_.last_hidden;
                    std::size_t out_off = 0;
                    if (!hs.resolve_scratch_offset(out_ptr, host_scratch_base_, out_off)) {
                        return abort_with(core::Status::InvalidArgument(
                            "Out-of-bounds hybrid final norm out_ptr"));
                    }
                    cudaMemcpyAsync(hs.d_scratch + lh_off, h_hybrid_bridge_, bytes,
                                    cudaMemcpyHostToDevice, hs.ctx.compute_stream);
                    cuda_kernels::launch_rmsnorm_residual_f16(
                        hs.d_scratch + lh_off, hs.d_scratch + lh_off,
                        static_cast<const float*>(weight.ptr), hs.d_scratch + out_off, rows,
                        hidden_size, eps, 0U, hs.ctx.compute_stream);
                    hybrid_gpu_head_phase_ = true;
                    return core::Status::Ok();
                }
                const auto* w = static_cast<const float*>(weight.ptr);
                core::Status st = core::Status::Ok();
                if (hybrid_final_stage_) {
                    st = hybrid_->cpu_rmsnorm_final(rows, hidden_size, w, eps);
                } else if (residual_io_ptr != nullptr) {
                    st = hybrid_->cpu_rmsnorm_post(rows, hidden_size, w, eps);
                } else {
                    st = hybrid_->cpu_rmsnorm_input(rows, hidden_size, w, eps);
                }
                return st.ok() ? st : abort_with(st);
            }
        }

        // Multi-Stage inter-stage residual activation handoff before entering next layer.
        if (residual_io_ptr == nullptr && !gather_done_this_step_ &&
            active_stage_idx_ + 1U < stages_.size() &&
            cur_layer_idx_ == active_stage().layer_end &&
            cur_layer_idx_ < cfg_.num_hidden_layers) {
            auto& s_src = active_stage();
            {
                cuda::ScopedCudaDevice src_guard(s_src.device_id);
                flush_pending_fuse(s_src);
                if (auto st = finish_or_replay_stage_body_graph(s_src, false); !st.ok()) {
                    return st;
                }
            }
            std::size_t x_off = 0;
            if (!s_src.resolve_scratch_offset(x_ptr, host_scratch_base_, x_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds handoff rmsnorm x_ptr"));
            }
            const std::size_t next_idx = active_stage_idx_ + 1U;
            auto& s_dst = *stages_[next_idx];
            const std::size_t handoff_bytes =
                static_cast<std::size_t>(rows) * hidden_size * sizeof(std::uint16_t);
            if (active_stage_idx_ >= forward_links_.size() || !forward_links_[active_stage_idx_]) {
                return abort_with(core::Status::InternalError("Missing CrossDeviceLink between stages"));
            }
            if (auto st = forward_links_[active_stage_idx_]->transfer_async(
                    s_src.d_scratch + x_off, s_dst.d_scratch + x_off, handoff_bytes,
                    cuda::CrossDeviceActivationDtype::Fp16);
                !st.ok()) {
                return abort_with(st);
            }
            active_stage_idx_ = next_idx;
            if (s_dst.layer_count() > 0U) {
                cuda::ScopedCudaDevice dst_guard(s_dst.device_id);
                begin_or_arm_stage_body_graph(
                    s_dst, step_num_tokens_,
                    step_decode_shape_ && stage_graph_eligible(step_num_tokens_));
            }
        }

        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (s.replaying_body || s.replaying_head) {
            return core::Status::Ok();
        }
        s.xq_valid = false;
        flush_pending_fuse(s);

        std::size_t out_off = 0;
        if (!s.resolve_scratch_offset(out_ptr, host_scratch_base_, out_off) || !weight.ptr) {
            return abort_with(core::Status::InvalidArgument("Invalid CUDA rmsnorm arguments"));
        }
        std::size_t x_off = 0;
        std::size_t res_off = 0;
        std::uint32_t mode = 0U;
        if (residual_io_ptr != nullptr) {
            if (!s.resolve_scratch_offset(x_ptr, host_scratch_base_, x_off) ||
                !s.resolve_scratch_offset(residual_io_ptr, host_scratch_base_, res_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds rmsnorm pointers"));
            }
            mode = 1U;
        } else if (pending_embed_residual_mirror_) {
            if (!s.resolve_scratch_offset(x_ptr, host_scratch_base_, res_off)) {
                return abort_with(core::Status::InvalidArgument("Invalid residual target ptr"));
            }
            x_off = 0;
            mode = 2U;
            pending_embed_residual_mirror_ = false;
        } else {
            if (!s.resolve_scratch_offset(x_ptr, host_scratch_base_, x_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds rmsnorm x_ptr"));
            }
            res_off = x_off;
            mode = 0U;
        }

        cuda_kernels::launch_rmsnorm_residual_f16(
            s.d_scratch + x_off, s.d_scratch + res_off, static_cast<const float*>(weight.ptr),
            s.d_scratch + out_off, rows, hidden_size, eps, mode, s.ctx.compute_stream);
        return core::Status::Ok();
    }

    core::Status linear_quant(const void* x_ptr,
                              const core::QuantLinearHandle& weight,
                              void* out_ptr,
                              std::uint32_t batch_rows) override {
        if (hybrid_ && hybrid_->owns_linear(weight.impl)) {
            if (!hybrid_cpu_phase_) {
                return abort_with(core::Status::InvalidArgument(
                    "Hybrid CPU linear invoked before GPU->CPU layer transition"));
            }
            const auto* entry = hybrid_->find_linear(weight.impl);
            if (!entry) {
                return abort_with(core::Status::InvalidArgument("Unknown hybrid linear weight"));
            }
            (void)x_ptr;
            (void)out_ptr;
            if (auto st = hybrid_->cpu_linear(*entry, batch_rows); !st.ok()) {
                return abort_with(st);
            }
            return core::Status::Ok();
        }
        auto& s = step_active_ ? active_stage() : *stages_.front();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (weight.layout == core::QuantLinearLayout::GgufBlocks) {
            const auto* gw = static_cast<const CudaGgufLinearWeight*>(weight.impl);
            if (!gw || !gw->d_w) {
                return abort_with(core::Status::InvalidArgument("Null CudaGgufLinearWeight handle"));
            }
            cuda_kernels::CudaGgufLinearParams p{gw->in_features, gw->out_features, batch_rows,
                static_cast<std::uint32_t>(gw->type), gw->has_bias ? 1U : 0U,
                static_cast<std::uint32_t>(gw->row_stride_bytes), gw->block_elems,
                gw->block_bytes};
            if (step_active_) {
                if (s.replaying_body || s.replaying_head) return core::Status::Ok();
                std::size_t x_off = 0, out_off = 0;
                if (!s.resolve_scratch_offset(x_ptr, host_scratch_base_, x_off) ||
                    !s.resolve_scratch_offset(out_ptr, host_scratch_base_, out_off)) {
                    return abort_with(core::Status::InvalidArgument("Out-of-bounds GGUF linear ptr"));
                }
                const bool can_gemm =
                    batch_rows > 16U && !s.capturing_body && !s.capturing_head &&
                    s.ctx.cublas != nullptr && s.d_gemm_weight_f16 != nullptr &&
                    gguf_gemm_supported(gw->type);
                if (can_gemm) {
                    const std::size_t need = static_cast<std::size_t>(gw->out_features) *
                                             gw->in_features * sizeof(std::uint16_t);
                    if (need <= s.gemm_staging_bytes || gw->type == core::GgmlType::F16) {
                        if (auto st = run_gguf_gemm(s, *gw, s.d_scratch + x_off,
                                                    s.d_scratch + out_off, batch_rows);
                            !st.ok()) {
                            return abort_with(st);
                        }
                        return core::Status::Ok();
                    }
                }
                const bool q8_ok =
                    s.d_xq != nullptr && s.d_xq_bytes > 0U &&
                    cuda_kernels::gguf_mmvq_supported(p.type) &&
                    (gw->block_elems == 256U || gw->block_elems == 32U) &&
                    (gw->in_features % 32U) == 0U &&
                    static_cast<std::size_t>(batch_rows) *
                            static_cast<std::size_t>(gw->in_features / 32U) *
                            sizeof(cuda_kernels::CudaQ8Block) <= s.d_xq_bytes;
                if (q8_ok) {
                    if (!(s.xq_valid && s.xq_cached_x_off == x_off &&
                          s.xq_cached_rows == batch_rows &&
                          s.xq_cached_in == gw->in_features)) {
                        cuda_kernels::launch_quantize_x_q8(
                            s.d_scratch + x_off, s.d_xq, batch_rows, gw->in_features,
                            s.ctx.compute_stream);
                        s.xq_valid = true;
                        s.xq_cached_x_off = x_off;
                        s.xq_cached_rows = batch_rows;
                        s.xq_cached_in = gw->in_features;
                    }
                    cuda_kernels::launch_linear_gguf_q8(
                        gw->d_w, gw->d_bias, s.d_xq, s.d_scratch + out_off, p, s.ctx.compute_stream);
                    return core::Status::Ok();
                }
                cuda_kernels::launch_linear_gguf(gw->d_w, gw->d_bias,
                    s.d_scratch + x_off, s.d_scratch + out_off, p, s.ctx.compute_stream);
                return core::Status::Ok();
            }
            const std::size_t in_b =
                static_cast<std::size_t>(batch_rows) * gw->in_features * sizeof(std::uint16_t);
            const std::size_t out_b =
                static_cast<std::size_t>(batch_rows) * gw->out_features * sizeof(std::uint16_t);
            void* d_x = nullptr;
            void* d_y = nullptr;
            if (cudaMalloc(&d_x, in_b) != cudaSuccess || cudaMalloc(&d_y, out_b) != cudaSuccess) {
                cudaFree(d_x);
                cudaFree(d_y);
                return core::Status::InternalError("GGUF standalone CUDA alloc failed");
            }
            cudaMemcpyAsync(d_x, x_ptr, in_b, cudaMemcpyHostToDevice, s.ctx.compute_stream);
            const bool can_gemm =
                batch_rows > 16U && s.ctx.cublas != nullptr && s.d_gemm_weight_f16 != nullptr &&
                gguf_gemm_supported(gw->type);
            if (can_gemm) {
                const std::size_t need = static_cast<std::size_t>(gw->out_features) *
                                         gw->in_features * sizeof(std::uint16_t);
                if (need <= s.gemm_staging_bytes || gw->type == core::GgmlType::F16) {
                    if (auto gm = run_gguf_gemm(s, *gw, d_x, d_y, batch_rows); gm.ok()) {
                        cudaMemcpyAsync(out_ptr, d_y, out_b, cudaMemcpyDeviceToHost, s.ctx.compute_stream);
                        const cudaError_t synced = cudaStreamSynchronize(s.ctx.compute_stream);
                        cudaFree(d_x);
                        cudaFree(d_y);
                        if (synced != cudaSuccess) {
                            return core::Status::InternalError("GGUF standalone linear failed");
                        }
                        return core::Status::Ok();
                    }
                }
            }
            const bool q8_ok =
                cuda_kernels::gguf_mmvq_supported(p.type) &&
                (gw->block_elems == 256U || gw->block_elems == 32U) &&
                (gw->in_features % 32U) == 0U;
            if (q8_ok) {
                const std::size_t xq_b = static_cast<std::size_t>(batch_rows) *
                                         static_cast<std::size_t>(gw->in_features / 32U) *
                                         sizeof(cuda_kernels::CudaQ8Block);
                cuda_kernels::CudaQ8Block* d_xq = nullptr;
                if (cudaMalloc(&d_xq, xq_b) == cudaSuccess) {
                    cuda_kernels::launch_quantize_x_q8(d_x, d_xq, batch_rows, gw->in_features,
                                                       s.ctx.compute_stream);
                    cuda_kernels::launch_linear_gguf_q8(gw->d_w, gw->d_bias, d_xq, d_y, p,
                                                        s.ctx.compute_stream);
                    cudaMemcpyAsync(out_ptr, d_y, out_b, cudaMemcpyDeviceToHost, s.ctx.compute_stream);
                    const cudaError_t synced = cudaStreamSynchronize(s.ctx.compute_stream);
                    cudaFree(d_xq);
                    cudaFree(d_x);
                    cudaFree(d_y);
                    if (synced != cudaSuccess) {
                        return core::Status::InternalError("GGUF standalone q8 linear failed");
                    }
                    return core::Status::Ok();
                }
            }
            cuda_kernels::launch_linear_gguf(gw->d_w, gw->d_bias, d_x, d_y, p, s.ctx.compute_stream);
            cudaMemcpyAsync(out_ptr, d_y, out_b, cudaMemcpyDeviceToHost, s.ctx.compute_stream);
            const cudaError_t synced = cudaStreamSynchronize(s.ctx.compute_stream);
            cudaFree(d_x);
            cudaFree(d_y);
            if (synced != cudaSuccess) {
                return core::Status::InternalError("GGUF standalone linear failed");
            }
            return core::Status::Ok();
        }
        const auto* cw = static_cast<const CudaQuantLinearWeight*>(weight.impl);
        if (!cw) {
            return abort_with(core::Status::InvalidArgument("Null CudaQuantLinearWeight handle"));
        }

        if (step_active_) {
            if (s.replaying_body || s.replaying_head) {
                return core::Status::Ok();
            }
            std::size_t x_off = 0;
            std::size_t out_off = 0;
            if (!s.resolve_scratch_offset(x_ptr, host_scratch_base_, x_off) ||
                !s.resolve_scratch_offset(out_ptr, host_scratch_base_, out_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds linear_quant ptr"));
            }

            if (s.tc_ok && batch_rows >= 2U && batch_rows <= 8U && tc_eligible(cw)) {
                if (s.pending_fuse.active) {
                    const auto* held = s.pending_fuse.head;
                    bool held_done = false;
                    if (held && tc_eligible(held)) {
                        held_done = launch_tc_linear(s, held, s.d_scratch + s.pending_fuse.x_off,
                                                     s.d_scratch + s.pending_fuse.y0_off,
                                                     s.pending_fuse.batch_rows);
                    }
                    if (!held_done) flush_pending_fuse(s);
                    s.pending_fuse.reset();
                }
                if (launch_tc_linear(s, cw, s.d_scratch + x_off, s.d_scratch + out_off, batch_rows)) {
                    return core::Status::Ok();
                }
            }

            if (s.pending_fuse.active) {
                if (s.pending_fuse.x_off == x_off && s.pending_fuse.batch_rows == batch_rows) {
                    if (s.pending_fuse.count == 1 && s.pending_fuse.head->fused_p1 == cw) {
                        s.pending_fuse.y1_off = out_off;
                        s.pending_fuse.w1 = cw;
                        s.pending_fuse.count = 2;
                        if (s.pending_fuse.head->fused_p2 == nullptr) {
                            const auto* h = s.pending_fuse.head;
                            launch_fused_multi_w4a16(s, h, s.d_scratch + x_off,
                                                     s.d_scratch + s.pending_fuse.y0_off,
                                                     s.d_scratch + s.pending_fuse.y1_off, nullptr,
                                                     batch_rows);
                            s.pending_fuse.reset();
                        }
                        return core::Status::Ok();
                    }
                    if (s.pending_fuse.count == 2 && s.pending_fuse.head->fused_p2 == cw) {
                        const auto* h = s.pending_fuse.head;
                        launch_fused_multi_w4a16(s, h, s.d_scratch + x_off,
                                                 s.d_scratch + s.pending_fuse.y0_off,
                                                 s.d_scratch + s.pending_fuse.y1_off,
                                                 s.d_scratch + out_off, batch_rows);
                        s.pending_fuse.reset();
                        return core::Status::Ok();
                    }
                }
                flush_pending_fuse(s);
            }

            if (cw->fused_p1 != nullptr) {
                s.pending_fuse.active = true;
                s.pending_fuse.head = cw;
                s.pending_fuse.x_off = x_off;
                s.pending_fuse.y0_off = out_off;
                s.pending_fuse.batch_rows = batch_rows;
                s.pending_fuse.count = 1;
                return core::Status::Ok();
            }

            launch_single_linear(cw, s.d_scratch + x_off, s.d_scratch + out_off, batch_rows,
                                 s.ctx.compute_stream);
            return core::Status::Ok();
        }

        const std::size_t in_bytes =
            static_cast<std::size_t>(batch_rows) * cw->in_features * sizeof(std::uint16_t);
        const std::size_t out_bytes =
            static_cast<std::size_t>(batch_rows) * cw->out_features * sizeof(std::uint16_t);
        void* d_x = nullptr;
        void* d_y = nullptr;
        if (cudaMalloc(&d_x, in_bytes) != cudaSuccess ||
            cudaMalloc(&d_y, out_bytes) != cudaSuccess) {
            cudaFree(d_x);
            cudaFree(d_y);
            return core::Status::InternalError("Standalone CUDA linear_quant alloc failed");
        }
        cudaMemcpyAsync(d_x, x_ptr, in_bytes, cudaMemcpyHostToDevice, s.ctx.compute_stream);
        launch_single_linear(cw, d_x, d_y, batch_rows, s.ctx.compute_stream);
        cudaMemcpyAsync(out_ptr, d_y, out_bytes, cudaMemcpyDeviceToHost, s.ctx.compute_stream);
        cudaStreamSynchronize(s.ctx.compute_stream);
        cudaFree(d_y);
        cudaFree(d_x);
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
        if (hybrid_active_ && hybrid_cpu_phase_) {
            if (hybrid_cur_layer_ < hybrid_gpu_layers_) {
                return abort_with(core::Status::InvalidArgument(
                    "Hybrid CPU RoPE layer index out of range"));
            }
            if (auto st = hybrid_->cpu_qk_norm_rope(
                    q_norm_w, k_norm_w, block_table, positions, token_seq_slots, num_tokens,
                    num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                    rope_theta, rms_eps, rope_inv_freq,
                    hybrid_cur_layer_ - hybrid_gpu_layers_);
                !st.ok()) {
                return abort_with(st);
            }
            return core::Status::Ok();
        }
        if (!step_active_) {
            return core::Status::NotSupported("Standalone qk_norm_rope outside step");
        }

        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!s.kv_meta_copied_this_step) {
            if (max_blocks_per_seq > kv_plan_.max_blocks_per_seq) {
                return abort_with(core::Status::InvalidArgument(
                    "MvpEngine max_blocks_per_seq exceeds CudaSessionOptions::max_seq_len"));
            }
            std::uint32_t max_slot = 0;
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                if (token_seq_slots[t] < 0 ||
                    static_cast<std::uint32_t>(token_seq_slots[t]) >= kv_plan_.max_seqs) {
                    return abort_with(core::Status::InvalidArgument("seq_slot out of CUDA bounds"));
                }
                max_slot = std::max(max_slot, static_cast<std::uint32_t>(token_seq_slots[t]));
            }
            const std::size_t pos_b = static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t);
            const std::size_t bt_rows = s.capturing_body ? kv_plan_.max_seqs : (max_slot + 1U);
            const std::size_t bt_b =
                bt_rows * static_cast<std::size_t>(max_blocks_per_seq) * sizeof(std::int32_t);
            std::memcpy(s.meta_host_ptr(s.meta_layout.positions_off), positions, pos_b);
            std::memcpy(s.meta_host_ptr(s.meta_layout.token_seq_slots_off), token_seq_slots, pos_b);

            bool arena_kv_dirty = false;
            if (auto st = ensure_arena_kv_for_step(s, kv_cache_k_ptr, kv_cache_v_ptr, positions,
                                                   token_seq_slots, block_table, num_tokens,
                                                   block_size, max_blocks_per_seq, arena_kv_dirty);
                !st.ok()) {
                return abort_with(st);
            }

            if (tiered_kv_.active) {
                std::memcpy(s.meta_host_ptr(s.meta_layout.block_table_off),
                            tiered_kv_.append_block_table.data(), bt_b);
            } else {
                std::memcpy(s.meta_host_ptr(s.meta_layout.block_table_off), block_table, bt_b);
            }

            if (!s.replaying_body) {
                cudaMemcpyAsync(s.d_meta + s.meta_layout.positions_off,
                                s.meta_host_ptr(s.meta_layout.positions_off), pos_b,
                                cudaMemcpyHostToDevice, s.ctx.compute_stream);
                cudaMemcpyAsync(s.d_meta + s.meta_layout.token_seq_slots_off,
                                s.meta_host_ptr(s.meta_layout.token_seq_slots_off), pos_b,
                                cudaMemcpyHostToDevice, s.ctx.compute_stream);
                cudaMemcpyAsync(s.d_meta + s.meta_layout.block_table_off,
                                s.meta_host_ptr(s.meta_layout.block_table_off), bt_b,
                                cudaMemcpyHostToDevice, s.ctx.compute_stream);
                if (arena_kv_dirty || s.capturing_body) {
                    cudaMemcpyAsync(
                        s.d_meta + s.meta_layout.arena_kv_off256_off,
                        s.meta_host_ptr(s.meta_layout.arena_kv_off256_off),
                        s.arena_kv_handles.size() * sizeof(std::uint32_t),
                        cudaMemcpyHostToDevice, s.ctx.compute_stream);
                }
            }
            kv_max_seq_slots_this_step_ = max_slot + 1U;
            s.kv_meta_copied_this_step = true;
        }

        if (s.replaying_body) {
            return core::Status::Ok();
        }
        flush_pending_fuse(s);

        std::size_t q_off = 0, k_off = 0, v_off = 0;
        if (!s.resolve_scratch_offset(q_buf_ptr, host_scratch_base_, q_off) ||
            !s.resolve_scratch_offset(k_buf_ptr, host_scratch_base_, k_off) ||
            !s.resolve_scratch_offset(v_buf_ptr, host_scratch_base_, v_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds q/k/v scratch ptr"));
        }
        std::size_t kv_k_off = 0, kv_v_off = 0;
        if (!resolve_kv_offsets(kv_cache_k_ptr, kv_cache_v_ptr, kv_k_off, kv_v_off)) {
            return abort_with(core::Status::InvalidArgument("KV cache offset exceeds CUDA pool"));
        }

        const std::size_t local_layer =
            cur_layer_idx_ >= s.layer_start ? (cur_layer_idx_ - s.layer_start) : 0U;
        const auto* layer_kv_off256 =
            reinterpret_cast<const std::uint32_t*>(s.d_meta + s.meta_layout.arena_kv_off256_off) +
            local_layer * s.arena_kv_slots_per_layer;
        if (opts_.kv_quant == core::KvCacheQuant::Q4_0) {
            cuda_kernels::launch_qk_norm_rope_and_append_kv_q4(
                s.d_scratch + q_off, s.d_scratch + k_off, s.d_scratch + v_off,
                static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
                s.d_arena,
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.block_table_off),
                num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps,
                s.ctx.compute_stream,
                layer_kv_off256, static_cast<std::uint32_t>(kv_plan_.k_block_bytes),
                static_cast<std::uint32_t>(kv_plan_.v_block_bytes),
                upload_rope_inv_freq(s, rope_inv_freq, head_dim));
            return core::Status::Ok();
        }
        if (opts_.kv_quant == core::KvCacheQuant::K8V4) {
            cuda_kernels::launch_qk_norm_rope_and_append_kv_k8v4(
                s.d_scratch + q_off, s.d_scratch + k_off, s.d_scratch + v_off,
                static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
                s.d_arena,
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.block_table_off),
                num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps,
                s.ctx.compute_stream,
                layer_kv_off256, static_cast<std::uint32_t>(kv_plan_.k_block_bytes),
                static_cast<std::uint32_t>(kv_plan_.v_block_bytes),
                static_cast<std::uint32_t>(
                    core::kv_q8_scale_region_bytes(block_size, num_kv_heads)),
                upload_rope_inv_freq(s, rope_inv_freq, head_dim));
            return core::Status::Ok();
        }
        if (opts_.kv_quant == core::KvCacheQuant::Q8_0) {
            cuda_kernels::launch_qk_norm_rope_and_append_kv_q8(
                s.d_scratch + q_off, s.d_scratch + k_off, s.d_scratch + v_off,
                static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
                s.d_arena,
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.block_table_off),
                num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps,
                s.ctx.compute_stream,
                layer_kv_off256, static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes),
                static_cast<std::uint32_t>(
                    core::kv_q8_scale_region_bytes(block_size, num_kv_heads)),
                upload_rope_inv_freq(s, rope_inv_freq, head_dim));
            return core::Status::Ok();
        }
        const std::uint32_t v_half_elems =
            static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes >> 1);
        cuda_kernels::launch_qk_norm_rope_and_append_kv_f16(
            s.d_scratch + q_off, s.d_scratch + k_off, s.d_scratch + v_off,
            static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
            s.d_arena, s.d_arena,
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.block_table_off),
            num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
            q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps,
            s.ctx.compute_stream,
            layer_kv_off256, v_half_elems, upload_rope_inv_freq(s, rope_inv_freq, head_dim));
        return core::Status::Ok();
    }

    core::Status inject_token_embeddings(const float* features,
                                         const std::int32_t* rows,
                                         std::uint32_t num_rows,
                                         void* hidden,
                                         std::uint32_t hidden_size) override {
        if (hybrid_active_ && hybrid_gpu_layers_ == 0U && stages_.size() == 1U) {
            if (!step_active_ || !features || !rows || num_rows == 0 || hidden_size == 0) {
                return abort_with(core::Status::InvalidArgument(
                    "Invalid CUDA embedding injection args"));
            }
            if (auto st = hybrid_->cpu_inject_vision(features, rows, num_rows, hidden_size);
                !st.ok()) {
                return abort_with(st);
            }
            return core::Status::Ok();
        }
        auto& s0 = *stages_[0];
        if (!step_active_ || !s0.d_scratch || !features || !rows || num_rows == 0 ||
            hidden_size == 0) {
            return abort_with(core::Status::InvalidArgument("Invalid CUDA embedding injection args"));
        }
        if (s0.capturing_body || s0.replaying_body || s0.capturing_head || s0.replaying_head) {
            return abort_with(core::Status::NotSupported("Vision injection inside captured graph"));
        }
        cuda::ScopedCudaDevice dev_guard(s0.device_id);
        std::size_t hidden_off = 0;
        if (!s0.resolve_scratch_offset(hidden, host_scratch_base_, hidden_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds CUDA hidden ptr"));
        }
        const std::size_t fbytes = static_cast<std::size_t>(num_rows) * hidden_size * sizeof(float);
        const std::size_t rbytes = static_cast<std::size_t>(num_rows) * sizeof(std::int32_t);
        float* d_feat = nullptr;
        std::int32_t* d_rows = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_feat), fbytes) != cudaSuccess) {
            return abort_with(core::Status::InternalError("CUDA vision feature malloc failed"));
        }
        if (cudaMalloc(reinterpret_cast<void**>(&d_rows), rbytes) != cudaSuccess) {
            cudaFree(d_feat);
            return abort_with(core::Status::InternalError("CUDA vision row malloc failed"));
        }
        cudaMemcpyAsync(d_feat, features, fbytes, cudaMemcpyHostToDevice, s0.ctx.compute_stream);
        cudaMemcpyAsync(d_rows, rows, rbytes, cudaMemcpyHostToDevice, s0.ctx.compute_stream);
        cuda_kernels::launch_inject_token_embeddings_f32_to_f16(
            d_feat, d_rows, num_rows, s0.d_scratch + hidden_off, hidden_size,
            s0.ctx.compute_stream);
        if (cudaStreamSynchronize(s0.ctx.compute_stream) != cudaSuccess) {
            cudaFree(d_feat);
            cudaFree(d_rows);
            return abort_with(core::Status::InternalError("CUDA vision injection failed"));
        }
        cudaFree(d_feat);
        cudaFree(d_rows);
        return core::Status::Ok();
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
        if (hybrid_active_ && hybrid_cpu_phase_ && positions_t && positions_h && positions_w) {
            if (hybrid_cur_layer_ < hybrid_gpu_layers_) {
                return abort_with(core::Status::InvalidArgument(
                    "Hybrid CPU M-RoPE layer index out of range"));
            }
            if (auto st = hybrid_->cpu_qk_norm_rope(
                    q_norm_w, k_norm_w, block_table, positions, token_seq_slots, num_tokens,
                    num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                    rope_theta, rms_eps, rope_inv_freq,
                    hybrid_cur_layer_ - hybrid_gpu_layers_, positions_t, positions_h,
                    positions_w, mrope_s0, mrope_s1);
                !st.ok()) {
                return abort_with(st);
            }
            return core::Status::Ok();
        }
        if (!positions_t || !positions_h || !positions_w) {
            return qk_norm_rope_and_append_kv(
                q_buf_ptr, k_buf_ptr, v_buf_ptr, q_norm_w, k_norm_w, kv_cache_k_ptr, kv_cache_v_ptr,
                block_table, positions, token_seq_slots, num_tokens, num_q_heads, num_kv_heads,
                head_dim, block_size, max_blocks_per_seq, rope_theta, rms_eps, rope_inv_freq);
        }
        if (!step_active_) {
            return core::Status::NotSupported("Standalone qk_norm_rope outside step");
        }
        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!s.kv_meta_copied_this_step) {
            if (max_blocks_per_seq > kv_plan_.max_blocks_per_seq) {
                return abort_with(core::Status::InvalidArgument(
                    "MvpEngine max_blocks_per_seq exceeds CudaSessionOptions::max_seq_len"));
            }
            std::uint32_t max_slot = 0;
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                if (token_seq_slots[t] < 0 ||
                    static_cast<std::uint32_t>(token_seq_slots[t]) >= kv_plan_.max_seqs) {
                    return abort_with(core::Status::InvalidArgument("seq_slot out of CUDA bounds"));
                }
                max_slot = std::max(max_slot, static_cast<std::uint32_t>(token_seq_slots[t]));
            }
            const std::size_t pos_b = static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t);
            const std::size_t bt_rows = s.capturing_body ? kv_plan_.max_seqs : (max_slot + 1U);
            const std::size_t bt_b =
                bt_rows * static_cast<std::size_t>(max_blocks_per_seq) * sizeof(std::int32_t);
            std::memcpy(s.meta_host_ptr(s.meta_layout.positions_off), positions, pos_b);
            std::memcpy(s.meta_host_ptr(s.meta_layout.positions_t_off), positions_t, pos_b);
            std::memcpy(s.meta_host_ptr(s.meta_layout.positions_h_off), positions_h, pos_b);
            std::memcpy(s.meta_host_ptr(s.meta_layout.positions_w_off), positions_w, pos_b);
            std::memcpy(s.meta_host_ptr(s.meta_layout.token_seq_slots_off), token_seq_slots, pos_b);
            bool arena_kv_dirty = false;
            if (auto st = ensure_arena_kv_for_step(s, kv_cache_k_ptr, kv_cache_v_ptr, positions,
                                                   token_seq_slots, block_table, num_tokens,
                                                   block_size, max_blocks_per_seq, arena_kv_dirty);
                !st.ok()) {
                return abort_with(st);
            }
            if (tiered_kv_.active) {
                std::memcpy(s.meta_host_ptr(s.meta_layout.block_table_off),
                            tiered_kv_.append_block_table.data(), bt_b);
            } else {
                std::memcpy(s.meta_host_ptr(s.meta_layout.block_table_off), block_table, bt_b);
            }
            if (!s.replaying_body) {
                cudaMemcpyAsync(s.d_meta + s.meta_layout.positions_off,
                                s.meta_host_ptr(s.meta_layout.positions_off), pos_b,
                                cudaMemcpyHostToDevice, s.ctx.compute_stream);
                cudaMemcpyAsync(s.d_meta + s.meta_layout.positions_t_off,
                                s.meta_host_ptr(s.meta_layout.positions_t_off), pos_b,
                                cudaMemcpyHostToDevice, s.ctx.compute_stream);
                cudaMemcpyAsync(s.d_meta + s.meta_layout.positions_h_off,
                                s.meta_host_ptr(s.meta_layout.positions_h_off), pos_b,
                                cudaMemcpyHostToDevice, s.ctx.compute_stream);
                cudaMemcpyAsync(s.d_meta + s.meta_layout.positions_w_off,
                                s.meta_host_ptr(s.meta_layout.positions_w_off), pos_b,
                                cudaMemcpyHostToDevice, s.ctx.compute_stream);
                cudaMemcpyAsync(s.d_meta + s.meta_layout.token_seq_slots_off,
                                s.meta_host_ptr(s.meta_layout.token_seq_slots_off), pos_b,
                                cudaMemcpyHostToDevice, s.ctx.compute_stream);
                cudaMemcpyAsync(s.d_meta + s.meta_layout.block_table_off,
                                s.meta_host_ptr(s.meta_layout.block_table_off), bt_b,
                                cudaMemcpyHostToDevice, s.ctx.compute_stream);
                if (arena_kv_dirty || s.capturing_body) {
                    cudaMemcpyAsync(s.d_meta + s.meta_layout.arena_kv_off256_off,
                                    s.meta_host_ptr(s.meta_layout.arena_kv_off256_off),
                                    s.arena_kv_handles.size() * sizeof(std::uint32_t),
                                    cudaMemcpyHostToDevice, s.ctx.compute_stream);
                }
            }
            kv_max_seq_slots_this_step_ = max_slot + 1U;
            s.kv_meta_copied_this_step = true;
        }
        if (s.replaying_body) return core::Status::Ok();
        flush_pending_fuse(s);
        std::size_t q_off = 0, k_off = 0, v_off = 0;
        if (!s.resolve_scratch_offset(q_buf_ptr, host_scratch_base_, q_off) ||
            !s.resolve_scratch_offset(k_buf_ptr, host_scratch_base_, k_off) ||
            !s.resolve_scratch_offset(v_buf_ptr, host_scratch_base_, v_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds q/k/v scratch ptr"));
        }
        std::size_t kv_k_off = 0, kv_v_off = 0;
        if (!resolve_kv_offsets(kv_cache_k_ptr, kv_cache_v_ptr, kv_k_off, kv_v_off)) {
            return abort_with(core::Status::InvalidArgument("KV cache offset exceeds CUDA pool"));
        }
        const std::size_t local_layer =
            cur_layer_idx_ >= s.layer_start ? (cur_layer_idx_ - s.layer_start) : 0U;
        const auto* layer_kv_off256 =
            reinterpret_cast<const std::uint32_t*>(s.d_meta + s.meta_layout.arena_kv_off256_off) +
            local_layer * s.arena_kv_slots_per_layer;
        if (opts_.kv_quant == core::KvCacheQuant::Q4_0) {
            cuda_kernels::launch_qk_norm_rope_and_append_kv_q4(
                s.d_scratch + q_off, s.d_scratch + k_off, s.d_scratch + v_off,
                static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
                s.d_arena,
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.block_table_off),
                num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps,
                s.ctx.compute_stream,
                layer_kv_off256, static_cast<std::uint32_t>(kv_plan_.k_block_bytes),
                static_cast<std::uint32_t>(kv_plan_.v_block_bytes),
                upload_rope_inv_freq(s, rope_inv_freq, head_dim),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_t_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_h_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_w_off),
                mrope_s0, mrope_s1);
            return core::Status::Ok();
        }
        if (opts_.kv_quant == core::KvCacheQuant::K8V4) {
            cuda_kernels::launch_qk_norm_rope_and_append_kv_k8v4(
                s.d_scratch + q_off, s.d_scratch + k_off, s.d_scratch + v_off,
                static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
                s.d_arena,
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.block_table_off),
                num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps,
                s.ctx.compute_stream,
                layer_kv_off256, static_cast<std::uint32_t>(kv_plan_.k_block_bytes),
                static_cast<std::uint32_t>(kv_plan_.v_block_bytes),
                static_cast<std::uint32_t>(
                    core::kv_q8_scale_region_bytes(block_size, num_kv_heads)),
                upload_rope_inv_freq(s, rope_inv_freq, head_dim),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_t_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_h_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_w_off),
                mrope_s0, mrope_s1);
            return core::Status::Ok();
        }
        if (opts_.kv_quant == core::KvCacheQuant::Q8_0) {
            cuda_kernels::launch_qk_norm_rope_and_append_kv_q8(
                s.d_scratch + q_off, s.d_scratch + k_off, s.d_scratch + v_off,
                static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
                s.d_arena,
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.block_table_off),
                num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps,
                s.ctx.compute_stream,
                layer_kv_off256, static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes),
                static_cast<std::uint32_t>(
                    core::kv_q8_scale_region_bytes(block_size, num_kv_heads)),
                upload_rope_inv_freq(s, rope_inv_freq, head_dim),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_t_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_h_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_w_off),
                mrope_s0, mrope_s1);
            return core::Status::Ok();
        }
        const std::uint32_t v_half_elems =
            static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes >> 1);
        cuda_kernels::launch_qk_norm_rope_and_append_kv_mrope_f16(
            s.d_scratch + q_off, s.d_scratch + k_off, s.d_scratch + v_off,
            static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
            s.d_arena, s.d_arena,
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.block_table_off),
            num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
            q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps,
            s.ctx.compute_stream,
            layer_kv_off256, v_half_elems, upload_rope_inv_freq(s, rope_inv_freq, head_dim),
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_t_off),
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_h_off),
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_w_off),
            mrope_s0, mrope_s1);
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
        if (hybrid_active_ && hybrid_cpu_phase_) {
            if (hybrid_cur_layer_ < hybrid_gpu_layers_) {
                return abort_with(core::Status::InvalidArgument(
                    "Hybrid CPU attention layer index out of range"));
            }
            if (auto st = hybrid_->cpu_paged_attention(
                    block_table, seq_lens, positions, token_seq_slots, num_tokens,
                    num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                    hybrid_cur_layer_ - hybrid_gpu_layers_);
                !st.ok()) {
                return abort_with(st);
            }
            return core::Status::Ok();
        }
        if (!step_active_) {
            return core::Status::NotSupported("Standalone paged_attention outside step");
        }
        if (head_dim > 256U) {
            return abort_with(core::Status::NotSupported("CUDA paged attention supports head_dim <= 256"));
        }
        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (cur_layer_idx_ == s.layer_start) {
            const std::size_t sl_rows =
                s.capturing_body ? kv_plan_.max_seqs : kv_max_seq_slots_this_step_;
            const std::size_t sl_b = sl_rows * sizeof(std::int32_t);
            std::memcpy(s.meta_host_ptr(s.meta_layout.seq_lens_off), seq_lens, sl_b);
            if (!s.replaying_body) {
                cudaMemcpyAsync(s.d_meta + s.meta_layout.seq_lens_off,
                                s.meta_host_ptr(s.meta_layout.seq_lens_off), sl_b,
                                cudaMemcpyHostToDevice, s.ctx.compute_stream);
            }
        }
        if (s.replaying_body) {
            ++cur_layer_idx_;
            return core::Status::Ok();
        }
        flush_pending_fuse(s);

        std::size_t q_off = 0, out_off = 0, kv_k_off = 0, kv_v_off = 0;
        if (!s.resolve_scratch_offset(q_buf_ptr, host_scratch_base_, q_off) ||
            !s.resolve_scratch_offset(attn_out_ptr, host_scratch_base_, out_off) ||
            !resolve_kv_offsets(kv_cache_k_ptr, kv_cache_v_ptr, kv_k_off, kv_v_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds paged_attention ptr"));
        }

        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const std::size_t local_layer =
            cur_layer_idx_ >= s.layer_start ? (cur_layer_idx_ - s.layer_start) : 0U;
        const auto* layer_kv_off256 =
            reinterpret_cast<const std::uint32_t*>(s.d_meta + s.meta_layout.arena_kv_off256_off) +
            local_layer * s.arena_kv_slots_per_layer;
        const std::uint32_t v_half_elems =
            static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes >> 1);

        const std::int32_t* d_attn_bt =
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.block_table_off);
        const std::int32_t* d_attn_seq_lens =
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.seq_lens_off);
        std::uint32_t attn_bt_stride = max_blocks_per_seq;
        const std::int32_t* d_true_seq_lens = nullptr;

        if (stages_.size() == 1U && tiered_kv_.active && !hiradix_active_ &&
            tiered_kv_.has_offloaded_blocks()) {
            const std::uint32_t seq_slot = static_cast<std::uint32_t>(
                reinterpret_cast<const std::int32_t*>(
                    s.meta_host_ptr(s.meta_layout.token_seq_slots_off))[0]);
            const std::uint32_t pos_last = static_cast<std::uint32_t>(
                reinterpret_cast<const std::int32_t*>(
                    s.meta_host_ptr(s.meta_layout.positions_off))[num_tokens - 1U]);
            const std::uint32_t true_seq_len = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(seq_lens[seq_slot]), pos_last + 1U);
            const std::uint32_t total_blks = (true_seq_len + block_size - 1U) / block_size;
            const std::size_t half_b = kv_plan_.k_block_bytes;
            const std::size_t pair_b = kv_plan_.kv_pair_block_bytes();
            const std::uint32_t bank = cur_layer_idx_ & 1U;
            const std::size_t bank_base =
                static_cast<std::size_t>(bank) * tiered_kv_.stage_cap_per_bank;

            if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8) {
                const std::uint32_t end_lb =
                    std::min(total_blks, tiered_kv_.cfg.max_blocks_per_seq);
                const std::uint32_t q_rows = num_tokens <= 8U ? num_tokens : 1U;
                const std::uint32_t q_elems = q_rows * num_q_heads * head_dim;
                const std::size_t q_rep_off = q_rows > 1U ? q_off :
                    q_off + static_cast<std::size_t>(num_tokens - 1U) * num_q_heads * head_dim *
                                sizeof(std::uint16_t);
                const float* ext_scores = nullptr;
                if (q_rows == 1U && s.d_page_meta && s.d_meta_scores && s.h_meta_scores_pinned &&
                    end_lb <= s.h_meta_scores_cap_floats && end_lb > 0U) {
                    const auto t_sc0 = std::chrono::steady_clock::now();
                    const std::size_t seq_meta_off =
                        (static_cast<std::size_t>(cur_layer_idx_) * s.d_page_meta_total_uids +
                         static_cast<std::size_t>(seq_slot) *
                             tiered_kv_.cfg.max_blocks_per_seq) *
                        s.d_page_meta_stride;
                    cuda_kernels::launch_score_mode_b_metadata_f16(
                        s.d_scratch + q_rep_off, s.d_page_meta + seq_meta_off, s.d_meta_scores,
                        end_lb, num_q_heads, num_kv_heads, head_dim, s.d_page_meta_stride,
                        s.ctx.compute_stream);
                    cudaMemcpyAsync(s.h_meta_scores_pinned, s.d_meta_scores,
                                    static_cast<std::size_t>(end_lb) * sizeof(float),
                                    cudaMemcpyDeviceToHost, s.ctx.compute_stream);
                    if (cudaStreamSynchronize(s.ctx.compute_stream) != cudaSuccess) {
                        return abort_with(
                            core::Status::InternalError("CUDA Mode B GPU score sync failed"));
                    }
                    tiered_kv_.mgr.record_external_score_ns(static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t_sc0)
                            .count()));
                    ext_scores = s.h_meta_scores_pinned;
                } else {
                    const auto t_q0 = std::chrono::steady_clock::now();
                    auto* h_q16 = reinterpret_cast<std::uint16_t*>(
                        static_cast<std::uint8_t*>(s.h_kv_bounce_pinned) + s.h_q_readback_offset);
                    cudaMemcpyAsync(h_q16, s.d_scratch + q_rep_off,
                                    q_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost,
                                    s.ctx.compute_stream);
                    if (cudaStreamSynchronize(s.ctx.compute_stream) != cudaSuccess) {
                        return abort_with(
                            core::Status::InternalError("CUDA Mode B q_buf D2H failed"));
                    }
                    for (std::uint32_t i = 0; i < q_elems; ++i) {
                        tiered_kv_.q_f32_tmp[i] = fp16_to_f32(h_q16[i]);
                    }
                    tiered_kv_.prof_q_sync_ns += static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t_q0)
                            .count());
                }

                auto* h_kv_pin = static_cast<std::uint8_t*>(s.h_kv_bounce_pinned);
                for (std::uint32_t st_i = 0; st_i < tiered_kv_.stage_slots_total; ++st_i) {
                    tiered_kv_.stage_k_ptrs_tmp[st_i] =
                        h_kv_pin + static_cast<std::size_t>(st_i) * pair_b;
                    tiered_kv_.stage_v_ptrs_tmp[st_i] =
                        h_kv_pin + static_cast<std::size_t>(st_i) * pair_b + half_b;
                }
                std::uint32_t topk_cnt = 0;
                std::uint32_t dirty_cnt = 0;
                if (auto st = tiered_kv_.mgr.resolve_mode_b_layer_cached(
                        seq_slot, cur_layer_idx_, total_blks, tiered_kv_.q_f32_tmp.data(),
                        num_q_heads, tiered_kv_.stage_k_ptrs_tmp.data(),
                        tiered_kv_.stage_v_ptrs_tmp.data(), tiered_kv_.selected_lbs_tmp.data(),
                        topk_cnt, tiered_kv_.dirty_stage_slots_tmp.data(), dirty_cnt, ext_scores, q_rows);
                    !st.ok()) {
                    return abort_with(st);
                }

                const auto t_h2d0 = std::chrono::steady_clock::now();
                for (std::uint32_t d = 0; d < dirty_cnt; ++d) {
                    const std::uint32_t st_i = tiered_kv_.dirty_stage_slots_tmp[d];
                    const std::int32_t stage_phys = tiered_kv_.stage_phys_slots[st_i];
                    const std::size_t h_idx =
                        static_cast<std::size_t>(cur_layer_idx_) * s.arena_kv_slots_per_layer +
                        static_cast<std::uint32_t>(stage_phys);
                    const std::uint64_t arena_off = s.arena.kv_block_offset_bytes(
                        static_cast<std::uint32_t>(s.arena_kv_handles[h_idx]));
                    cudaMemcpyAsync(s.d_arena + arena_off,
                                    h_kv_pin + static_cast<std::size_t>(st_i) * pair_b, pair_b,
                                    cudaMemcpyHostToDevice, s.ctx.compute_stream);
                }
                tiered_kv_.prof_h2d_ns += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t_h2d0)
                        .count());

                const std::size_t row_c =
                    static_cast<std::size_t>(seq_slot) * tiered_kv_.compact_max_blocks;
                const std::uint32_t out_n = tiered_kv_.build_mode_b_compact_table_from_slots(
                    seq_slot, true_seq_len, block_size, tiered_kv_.selected_lbs_tmp.data(),
                    topk_cnt);

                const std::size_t layer_cbt_off =
                    s.meta_layout.compact_block_table_off +
                    static_cast<std::size_t>(cur_layer_idx_) * tiered_kv_.cfg.max_seqs *
                        tiered_kv_.compact_max_blocks * sizeof(std::int32_t);
                const std::size_t layer_csl_off =
                    s.meta_layout.compact_seq_lens_off +
                    static_cast<std::size_t>(cur_layer_idx_) * tiered_kv_.cfg.max_seqs *
                        sizeof(std::int32_t);
                const std::size_t c_bt_b = static_cast<std::size_t>(out_n) * sizeof(std::int32_t);
                auto* h_cbt = reinterpret_cast<std::int32_t*>(s.meta_host_ptr(layer_cbt_off));
                std::memcpy(h_cbt + row_c, tiered_kv_.compact_block_table.data() + row_c, c_bt_b);
                cudaMemcpyAsync(s.d_meta + layer_cbt_off + row_c * sizeof(std::int32_t),
                                h_cbt + row_c, c_bt_b, cudaMemcpyHostToDevice,
                                s.ctx.compute_stream);

                auto* h_csl = reinterpret_cast<std::int32_t*>(s.meta_host_ptr(layer_csl_off));
                h_csl[seq_slot] = tiered_kv_.compact_seq_lens[seq_slot];
                cudaMemcpyAsync(s.d_meta + layer_csl_off, h_csl,
                                static_cast<std::size_t>(seq_slot + 1U) * sizeof(std::int32_t),
                                cudaMemcpyHostToDevice, s.ctx.compute_stream);

                d_attn_bt = reinterpret_cast<const std::int32_t*>(s.d_meta + layer_cbt_off);
                d_attn_seq_lens = reinterpret_cast<const std::int32_t*>(s.d_meta + layer_csl_off);
                attn_bt_stride = tiered_kv_.compact_max_blocks;
                d_true_seq_lens =
                    reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.seq_lens_off);
            } else {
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
                if (!tiered_kv_.restore_lbs_tmp.empty()) {
                    if (cur_layer_idx_ + 1U < kv_layers()) {
                        if (auto st = tiered_kv_.mgr.submit_layer_restore_prefetch(
                                seq_slot, cur_layer_idx_ + 1U, tiered_kv_.restore_lbs_tmp.data(),
                                tiered_kv_.restore_lbs_tmp.size(), (cur_layer_idx_ + 1U) & 1U);
                            !st.ok()) {
                            return abort_with(st);
                        }
                    }
                    if (cur_layer_idx_ > 0U) {
                        cudaStreamSynchronize(s.ctx.compute_stream);
                    }
                    auto* h_kv_pin = static_cast<std::uint8_t*>(s.h_kv_bounce_pinned);
                    for (std::size_t i = 0; i < tiered_kv_.restore_lbs_tmp.size(); ++i) {
                        tiered_kv_.stage_k_ptrs_tmp[i] = h_kv_pin + i * pair_b;
                        tiered_kv_.stage_v_ptrs_tmp[i] = h_kv_pin + i * pair_b + half_b;
                    }
                    if (auto st = tiered_kv_.mgr.wait_and_materialize_layer_restore(
                            seq_slot, cur_layer_idx_, tiered_kv_.restore_lbs_tmp.data(),
                            tiered_kv_.restore_lbs_tmp.size(), tiered_kv_.stage_k_ptrs_tmp.data(),
                            tiered_kv_.stage_v_ptrs_tmp.data(), bank);
                        !st.ok()) {
                        return abort_with(st);
                    }
                    for (std::size_t i = 0; i < tiered_kv_.restore_lbs_tmp.size(); ++i) {
                        const std::int32_t stage_phys = tiered_kv_.stage_phys_slots[bank_base + i];
                        const std::size_t h_idx =
                            static_cast<std::size_t>(cur_layer_idx_) * s.arena_kv_slots_per_layer +
                            static_cast<std::uint32_t>(stage_phys);
                        const std::uint64_t arena_off = s.arena.kv_block_offset_bytes(
                            static_cast<std::uint32_t>(s.arena_kv_handles[h_idx]));
                        cudaMemcpyAsync(s.d_arena + arena_off, h_kv_pin + i * pair_b, pair_b,
                                        cudaMemcpyHostToDevice, s.ctx.compute_stream);
                    }
                }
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
                const std::size_t layer_cbt_off =
                    s.meta_layout.compact_block_table_off +
                    static_cast<std::size_t>(cur_layer_idx_) * tiered_kv_.cfg.max_seqs *
                        tiered_kv_.compact_max_blocks * sizeof(std::int32_t);
                const std::size_t c_bt_b =
                    static_cast<std::size_t>(total_blks) * sizeof(std::int32_t);
                auto* h_cbt = reinterpret_cast<std::int32_t*>(s.meta_host_ptr(layer_cbt_off));
                std::memcpy(h_cbt + row_c, tiered_kv_.compact_block_table.data() + row_c, c_bt_b);
                cudaMemcpyAsync(s.d_meta + layer_cbt_off + row_c * sizeof(std::int32_t),
                                h_cbt + row_c, c_bt_b, cudaMemcpyHostToDevice,
                                s.ctx.compute_stream);

                d_attn_bt = reinterpret_cast<const std::int32_t*>(s.d_meta + layer_cbt_off);
                attn_bt_stride = tiered_kv_.compact_max_blocks;
            }
        }

        bool single_seq_batch = false;
        if ((!tiered_kv_.active || hiradix_active_) && num_tokens > 8U && positions &&
            token_seq_slots && d_true_seq_lens == nullptr) {
            single_seq_batch = true;
            const std::int32_t slot0 = token_seq_slots[0];
            for (std::uint32_t tt = 1U; tt < num_tokens; ++tt) {
                if (token_seq_slots[tt] != slot0) { single_seq_batch = false; break; }
            }
        }
        if (opts_.kv_quant == core::KvCacheQuant::Q4_0) {
            cuda_kernels::launch_paged_attention_q4(
                s.d_scratch + q_off, s.d_arena, d_attn_bt, d_attn_seq_lens,
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
                s.d_scratch + out_off, num_tokens, num_q_heads, num_kv_heads, head_dim, block_size,
                attn_bt_stride, inv_sqrt_d, s.ctx.compute_stream, layer_kv_off256,
                static_cast<std::uint32_t>(kv_plan_.k_block_bytes),
                static_cast<std::uint32_t>(kv_plan_.v_block_bytes));
            ++cur_layer_idx_;
            return core::Status::Ok();
        }
        if (opts_.kv_quant == core::KvCacheQuant::K8V4) {
            cuda_kernels::launch_paged_attention_k8v4(
                s.d_scratch + q_off, s.d_arena, d_attn_bt, d_attn_seq_lens,
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
                s.d_scratch + out_off, num_tokens, num_q_heads, num_kv_heads, head_dim, block_size,
                attn_bt_stride, inv_sqrt_d, s.ctx.compute_stream, layer_kv_off256,
                static_cast<std::uint32_t>(kv_plan_.k_block_bytes),
                static_cast<std::uint32_t>(kv_plan_.v_block_bytes),
                static_cast<std::uint32_t>(
                    core::kv_q8_scale_region_bytes(block_size, num_kv_heads)),
                s.d_attn_partial, 0U, single_seq_batch);
            ++cur_layer_idx_;
            return core::Status::Ok();
        }
        if (opts_.kv_quant == core::KvCacheQuant::Q8_0) {
            const std::uint32_t q8_split_count =
                (s.d_attn_partial != nullptr && num_tokens <= 16U) ? 8U : 0U;
            cuda_kernels::launch_paged_attention_q8(
                s.d_scratch + q_off, s.d_arena, d_attn_bt, d_attn_seq_lens,
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
                s.d_scratch + out_off, num_tokens, num_q_heads, num_kv_heads, head_dim, block_size,
                attn_bt_stride, inv_sqrt_d, s.ctx.compute_stream, layer_kv_off256,
                static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes),
                static_cast<std::uint32_t>(
                    core::kv_q8_scale_region_bytes(block_size, num_kv_heads)),
                s.d_attn_partial, q8_split_count, single_seq_batch);
            ++cur_layer_idx_;
            return core::Status::Ok();
        }
        const bool use_split = !tiered_kv_.active && s.d_attn_partial != nullptr &&
                               num_tokens <= 16U && d_true_seq_lens == nullptr &&
                               num_q_heads <= cfg_.num_attention_heads &&
                               s.d_attn_partial_bytes >=
                                   16ULL * num_q_heads * 8ULL * (head_dim + 2ULL) * sizeof(float);
        cuda_kernels::launch_paged_attention_f16(
            s.d_scratch + q_off, s.d_arena, s.d_arena, d_attn_bt, d_attn_seq_lens,
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
            s.d_scratch + out_off, num_tokens, num_q_heads, num_kv_heads, head_dim, block_size,
            attn_bt_stride, inv_sqrt_d, s.ctx.compute_stream, layer_kv_off256, v_half_elems,
            d_true_seq_lens, use_split ? s.d_attn_partial : nullptr, use_split ? 8U : 0U,
            single_seq_batch);
        ++cur_layer_idx_;
        return core::Status::Ok();
    }

    core::Status swiglu(const void* gate_ptr,
                        const void* up_ptr,
                        void* out_ptr,
                        std::uint32_t rows,
                        std::uint32_t inter_dim) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone swiglu outside step");
        }
        if (hybrid_active_ && hybrid_cpu_phase_) {
            (void)gate_ptr;
            (void)up_ptr;
            (void)out_ptr;
            if (auto st = hybrid_->cpu_swiglu(rows, inter_dim); !st.ok()) {
                return abort_with(st);
            }
            return core::Status::Ok();
        }
        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (s.replaying_body || s.replaying_head) {
            return core::Status::Ok();
        }
        s.xq_valid = false;
        flush_pending_fuse(s);

        std::size_t g_off = 0, u_off = 0, o_off = 0;
        if (!s.resolve_scratch_offset(gate_ptr, host_scratch_base_, g_off) ||
            !s.resolve_scratch_offset(up_ptr, host_scratch_base_, u_off) ||
            !s.resolve_scratch_offset(out_ptr, host_scratch_base_, o_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds swiglu ptr"));
        }
        cuda_kernels::launch_swiglu_f16(
            s.d_scratch + g_off, s.d_scratch + u_off, s.d_scratch + o_off, rows * inter_dim,
            s.ctx.compute_stream);
        return core::Status::Ok();
    }

    core::Status add_residual(const void* addend_ptr,
                              void* accum_io_ptr,
                              std::uint32_t count) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone add_residual outside step");
        }
        if (hybrid_active_ && hybrid_cpu_phase_) {
            (void)addend_ptr;
            (void)accum_io_ptr;
            if (auto st = hybrid_->cpu_add_residual(count); !st.ok()) {
                return abort_with(st);
            }
            ++hybrid_cur_layer_;
            return core::Status::Ok();
        }
        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (s.replaying_body || s.replaying_head) {
            return core::Status::Ok();
        }
        flush_pending_fuse(s);

        std::size_t add_off = 0, acc_off = 0;
        if (!s.resolve_scratch_offset(addend_ptr, host_scratch_base_, add_off) ||
            !s.resolve_scratch_offset(accum_io_ptr, host_scratch_base_, acc_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds add_residual ptr"));
        }
        cuda_kernels::launch_add_residual_f16(
            s.d_scratch + add_off, s.d_scratch + acc_off, count, s.ctx.compute_stream);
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
        if (!step_active_) {
            return core::Status::NotSupported("Standalone moe_router_topk outside step");
        }
        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (s.replaying_body) {
            return core::Status::Ok();
        }
        flush_pending_fuse(s);

        if (num_experts > 256U) {
            return abort_with(core::Status::NotSupported("CUDA MoE router supports <= 256 experts"));
        }
        std::size_t h_off = 0, ids_off = 0, w_off = 0;
        if (!router_w.ptr || !s.resolve_scratch_offset(hidden_ptr, host_scratch_base_, h_off) ||
            !s.resolve_scratch_offset(topk_ids_out, host_scratch_base_, ids_off) ||
            !s.resolve_scratch_offset(topk_weights_out, host_scratch_base_, w_off)) {
            return abort_with(core::Status::InvalidArgument("Invalid moe_router_topk buffers"));
        }
        float* router_scratch =
            (s.d_moe_pair_w != nullptr &&
             static_cast<std::uint64_t>(num_tokens) * num_experts <= s.moe_max_pairs)
                ? s.d_moe_pair_w
                : nullptr;
        cuda_kernels::launch_moe_router_topk_f32(
            s.d_scratch + h_off, static_cast<const float*>(router_w.ptr),
            reinterpret_cast<std::int32_t*>(s.d_scratch + ids_off),
            reinterpret_cast<float*>(s.d_scratch + w_off), num_tokens, hidden_size, num_experts,
            top_k, norm_topk_prob, s.ctx.compute_stream, router_scratch);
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
        void* out_accum,
        std::uint32_t num_tokens,
        std::uint32_t hidden_size,
        std::uint32_t moe_inter_size,
        std::uint32_t top_k) override {
        if (!step_active_ || experts.empty()) {
            return abort_with(core::Status::InvalidArgument("Invalid MoE grouped forward state"));
        }
        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (s.replaying_body) {
            return core::Status::Ok();
        }
        flush_pending_fuse(s);

        std::size_t h_off = 0, ids_off = 0, tw_off = 0, eg_off = 0, eu_off = 0, eo_off = 0,
                    acc_off = 0;
        if (!s.resolve_scratch_offset(hidden_ptr, host_scratch_base_, h_off) ||
            !s.resolve_scratch_offset(topk_ids, host_scratch_base_, ids_off) ||
            !s.resolve_scratch_offset(topk_weights, host_scratch_base_, tw_off) ||
            !s.resolve_scratch_offset(expert_gate_scratch, host_scratch_base_, eg_off) ||
            !s.resolve_scratch_offset(expert_up_scratch, host_scratch_base_, eu_off) ||
            !s.resolve_scratch_offset(expert_out_scratch, host_scratch_base_, eo_off) ||
            !s.resolve_scratch_offset(out_accum, host_scratch_base_, acc_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds MoE scratch ptr"));
        }

        const std::uint32_t total_slots = num_tokens * top_k;

        if (experts[0].gate_proj.layout == core::QuantLinearLayout::GgufBlocks) {
            return moe_grouped_forward_gguf(s, experts, num_tokens, hidden_size, moe_inter_size,
                                            top_k, h_off, ids_off, tw_off, acc_off);
        }

        if (!s.hetero_offload_active) {
            const auto* gw0 = static_cast<const CudaQuantLinearWeight*>(experts[0].gate_proj.impl);
            const auto* uw0 = static_cast<const CudaQuantLinearWeight*>(experts[0].up_proj.impl);
            const auto* dw0 = static_cast<const CudaQuantLinearWeight*>(experts[0].down_proj.impl);
            if (!gw0 || !uw0 || !dw0) {
                return abort_with(core::Status::InvalidArgument("Null MoE expert CUDA handle"));
            }

            auto encode_moe_proj = [&](const CudaQuantLinearWeight* cw, std::size_t x_off,
                                       std::size_t y_off, std::uint32_t x_per_slot) {
                cuda_kernels::CudaMoeQuantLinearParams mp{
                    cw->in_features,
                    cw->out_features,
                    cw->group_size,
                    cw->in_features / cw->group_size,
                    total_slots,
                    top_k,
                    (cw->zero_mode == core::QuantZeroMode::AsymmetricPerGroup) ? 1U : 0U,
                    cw->has_bias ? 1U : 0U,
                    cw->in_features / 8U,
                    x_per_slot,
                    cw->w_stride_words,
                    cw->sz_stride_elems,
                };
                cuda_kernels::launch_moe_linear_indirect_w4a16(
                    cw->d_w_u32, cw->d_scales_f16, cw->d_qzeros_u8, cw->d_bias_f32,
                    s.d_scratch + x_off, reinterpret_cast<const std::int32_t*>(s.d_scratch + ids_off),
                    s.d_scratch + y_off, mp, s.ctx.compute_stream);
            };

            encode_moe_proj(gw0, h_off, eg_off, 0U);
            encode_moe_proj(uw0, h_off, eu_off, 0U);
            cuda_kernels::launch_swiglu_f16(
                s.d_scratch + eg_off, s.d_scratch + eu_off, s.d_scratch + eg_off,
                total_slots * moe_inter_size, s.ctx.compute_stream);
            encode_moe_proj(dw0, eg_off, eo_off, 1U);
            cuda_kernels::launch_moe_weighted_reduce_f16(
                s.d_scratch + eo_off, reinterpret_cast<const float*>(s.d_scratch + tw_off),
                s.d_scratch + acc_off, num_tokens, hidden_size, top_k, s.ctx.compute_stream);
            return core::Status::Ok();
        }

        // Hetero Dual-Track execution path (RFC-003 §3.1 strict race-free ordering).
        const std::size_t x_bytes =
            static_cast<std::size_t>(num_tokens) * hidden_size * sizeof(std::uint16_t);
        const std::size_t ids_bytes = static_cast<std::size_t>(total_slots) * sizeof(std::int32_t);
        const std::size_t tw_bytes = static_cast<std::size_t>(total_slots) * sizeof(float);

        cudaEventRecord(s.ev_router_ready, s.ctx.compute_stream);
        cudaStreamWaitEvent(s.stream_xfer, s.ev_router_ready, 0);

        auto* h_base = static_cast<std::uint8_t*>(s.h_pinned_hetero_swap);
        auto* h_topk_ids = reinterpret_cast<std::int32_t*>(h_base + s.swap_layout.h_topk_ids_off);
        auto* h_topk_w = reinterpret_cast<float*>(h_base + s.swap_layout.h_topk_w_off);
        auto* h_x_norm = reinterpret_cast<std::uint16_t*>(h_base + s.swap_layout.h_x_off);
        auto* h_hot_off256 =
            reinterpret_cast<std::uint32_t*>(h_base + s.swap_layout.h_hot_off256_off);
        auto* h_cold_accum =
            reinterpret_cast<std::uint16_t*>(h_base + s.swap_layout.h_cold_accum_off);
        auto* h_gather_toks =
            reinterpret_cast<std::int32_t*>(h_base + s.swap_layout.h_gather_toks_off);
        auto* h_gather_w = reinterpret_cast<float*>(h_base + s.swap_layout.h_gather_w_off);

        cudaMemcpyAsync(h_topk_ids, s.d_scratch + ids_off, ids_bytes, cudaMemcpyDeviceToHost,
                        s.stream_xfer);
        cudaMemcpyAsync(h_topk_w, s.d_scratch + tw_off, tw_bytes, cudaMemcpyDeviceToHost,
                        s.stream_xfer);
        const bool may_run_track_a =
            (s.hetero_plan.effective_policy == core::HeteroModePolicy::CpuCold) ||
            (s.hetero_plan.effective_policy == core::HeteroModePolicy::Auto &&
             num_tokens < s.hetero_plan.crossover_batch_size) ||
            (s.d_trackb_buf[0] == nullptr);
        if (may_run_track_a) {
            cudaMemcpyAsync(h_x_norm, s.d_scratch + h_off, x_bytes, cudaMemcpyDeviceToHost,
                            s.stream_xfer);
        }
        if (cudaStreamSynchronize(s.stream_xfer) != cudaSuccess) {
            return abort_with(core::Status::InternalError("CUDA hetero D2H sync failed"));
        }

        s.cold_slots.clear();
        bool all_hit = true;
        bool has_any_hot = false;
        for (std::uint32_t slot = 0; slot < total_slots; ++slot) {
            const std::int32_t exp_id = h_topk_ids[slot];
            if (exp_id < 0 || static_cast<std::size_t>(exp_id) >= experts.size()) {
                h_hot_off256[slot] = 0xFFFFFFFFU;
                continue;
            }
            const auto* gw =
                static_cast<const CudaQuantLinearWeight*>(experts[exp_id].gate_proj.impl);
            const std::int32_t exp_key = gw ? gw->expert_key : -1;
            const std::int32_t existing = (exp_key >= 0) ? s.arena.find_expert_page(exp_key) : -1;
            if (existing >= 0) {
                bool hit = false;
                (void)s.arena.acquire_expert_slot(exp_key, hetero_step_id_, hit);
                const std::uint32_t pid = static_cast<std::uint32_t>(existing);
                s.arena.pin_page(pid);
                s.pinned_arena_pages_this_step.push_back(pid);
                h_hot_off256[slot] = static_cast<std::uint32_t>(s.arena.page_offset_bytes(pid) >> 8);
                has_any_hot = true;
                ++hetero_hot_hits_;
            } else {
                all_hit = false;
                h_hot_off256[slot] = 0xFFFFFFFFU;
                ++hetero_hot_misses_;
                if (exp_key >= 0 &&
                    static_cast<std::size_t>(exp_key) < s.hetero_miss_counts.size()) {
                    ++s.hetero_miss_counts[static_cast<std::size_t>(exp_key)];
                }
                s.cold_slots.push_back(ColdSlotItem{slot / top_k, h_topk_w[slot], exp_id, exp_key});
            }
        }

        const bool asym = (cfg_.quant_zero_mode == core::QuantZeroMode::AsymmetricPerGroup);
        auto* d_hot_off256 =
            reinterpret_cast<std::uint32_t*>(s.d_hetero_swap + s.swap_layout.hot_off256_off);
        auto run_hot_on_compute = [&]() {
            cudaMemcpyAsync(d_hot_off256, h_hot_off256, total_slots * sizeof(std::uint32_t),
                            cudaMemcpyHostToDevice, s.ctx.compute_stream);
            cuda_kernels::CudaMoeQuantLinearParams mp_gu{
                hidden_size,
                moe_inter_size,
                cfg_.group_size,
                hidden_size / cfg_.group_size,
                total_slots,
                top_k,
                asym ? 1U : 0U,
                0U,
                hidden_size / 8U,
                0U,
                0U,
                0U,
            };
            cuda_kernels::launch_moe_arena_linear_w4a16(
                s.d_arena, d_hot_off256, expert_blob_layout_.gate_w_off,
                expert_blob_layout_.gate_s_off, expert_blob_layout_.gate_qz_off,
                s.d_scratch + h_off, s.d_scratch + eg_off, mp_gu, s.ctx.compute_stream);
            cuda_kernels::launch_moe_arena_linear_w4a16(
                s.d_arena, d_hot_off256, expert_blob_layout_.up_w_off,
                expert_blob_layout_.up_s_off, expert_blob_layout_.up_qz_off,
                s.d_scratch + h_off, s.d_scratch + eu_off, mp_gu, s.ctx.compute_stream);
            cuda_kernels::launch_swiglu_f16(
                s.d_scratch + eg_off, s.d_scratch + eu_off, s.d_scratch + eg_off,
                total_slots * moe_inter_size, s.ctx.compute_stream);
            cuda_kernels::CudaMoeQuantLinearParams mp_dn{
                moe_inter_size,
                hidden_size,
                cfg_.group_size,
                moe_inter_size / cfg_.group_size,
                total_slots,
                top_k,
                asym ? 1U : 0U,
                0U,
                moe_inter_size / 8U,
                1U,
                0U,
                0U,
            };
            cuda_kernels::launch_moe_arena_linear_w4a16(
                s.d_arena, d_hot_off256, expert_blob_layout_.down_w_off,
                expert_blob_layout_.down_s_off, expert_blob_layout_.down_qz_off,
                s.d_scratch + eg_off, s.d_scratch + eo_off, mp_dn, s.ctx.compute_stream);
            cuda_kernels::launch_moe_weighted_reduce_f16(
                s.d_scratch + eo_off, reinterpret_cast<const float*>(s.d_scratch + tw_off),
                s.d_scratch + acc_off, num_tokens, hidden_size, top_k, s.ctx.compute_stream,
                d_hot_off256);
        };

        core::HeteroStepTrack track = s.hetero_plan.select_step_track(num_tokens, all_hit);
        if (track == core::HeteroStepTrack::TrackB_DoubleBufDma && s.d_trackb_buf[0] == nullptr) {
            track = core::HeteroStepTrack::TrackA_CpuInPlace;
        }

        if (track == core::HeteroStepTrack::FullGpuResident) {
            if (has_any_hot) {
                run_hot_on_compute();
            } else {
                cudaMemsetAsync(s.d_scratch + acc_off, 0, x_bytes, s.ctx.compute_stream);
            }
            return core::Status::Ok();
        }

        if (track == core::HeteroStepTrack::TrackA_CpuInPlace) {
            if (has_any_hot) {
                run_hot_on_compute();
            }

            cpu_cold_specs_.clear();
            for (const auto& cs : s.cold_slots) {
                if (cs.exp_key < 0) {
                    continue;
                }
                cpu_cold_specs_.push_back(CpuColdSlotSpec{
                    cs.tok_idx,
                    cs.weight,
                    host_cold_base_ + static_cast<std::size_t>(cs.exp_key) *
                                           expert_blob_layout_.total_bytes,
                });
            }
            if (!cpu_cold_specs_.empty()) {
                cpu_cold_runner_.evaluate_cold_experts_f16(
                    h_x_norm, num_tokens, cpu_cold_specs_.data(),
                    static_cast<std::uint32_t>(cpu_cold_specs_.size()), expert_blob_layout_,
                    h_cold_accum);
                hetero_cpu_cold_evals_ += cpu_cold_specs_.size();

                void* h2d_dst =
                    has_any_hot ? static_cast<void*>(s.d_hetero_swap + s.swap_layout.cold_accum_off)
                                : static_cast<void*>(s.d_scratch + acc_off);
                cudaMemcpyAsync(h2d_dst, h_cold_accum, x_bytes, cudaMemcpyHostToDevice,
                                s.stream_xfer);
                cudaEventRecord(s.ev_cpu_done, s.stream_xfer);
                cudaStreamWaitEvent(s.ctx.compute_stream, s.ev_cpu_done, 0);
                if (has_any_hot) {
                    cuda_kernels::launch_add_residual_f16(
                        s.d_hetero_swap + s.swap_layout.cold_accum_off, s.d_scratch + acc_off,
                        num_tokens * hidden_size, s.ctx.compute_stream);
                }
            } else if (!has_any_hot) {
                cudaMemsetAsync(s.d_scratch + acc_off, 0, x_bytes, s.ctx.compute_stream);
            }
            return core::Status::Ok();
        }

        if (has_any_hot) {
            run_hot_on_compute();
        } else {
            cudaMemsetAsync(s.d_scratch + acc_off, 0, x_bytes, s.ctx.compute_stream);
        }

        if (s.cold_slots.empty()) {
            return core::Status::Ok();
        }

        std::sort(s.cold_slots.begin(), s.cold_slots.end(),
                  [](const ColdSlotItem& a, const ColdSlotItem& b) {
                      if (a.exp_key != b.exp_key) {
                          return a.exp_key < b.exp_key;
                      }
                      return a.tok_idx < b.tok_idx;
                  });

        const std::uint32_t cold_n = static_cast<std::uint32_t>(s.cold_slots.size());
        for (std::uint32_t i = 0; i < cold_n; ++i) {
            h_gather_toks[i] = static_cast<std::int32_t>(s.cold_slots[i].tok_idx);
            h_gather_w[i] = s.cold_slots[i].weight;
        }
        auto* d_gather_toks =
            reinterpret_cast<std::int32_t*>(s.d_hetero_swap + s.swap_layout.gather_toks_off);
        auto* d_gather_w = reinterpret_cast<float*>(s.d_hetero_swap + s.swap_layout.gather_w_off);
        void* d_gather_x = s.d_hetero_swap + s.swap_layout.gather_x_off;
        cudaMemcpyAsync(d_gather_toks, h_gather_toks, cold_n * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice, s.ctx.compute_stream);
        cudaMemcpyAsync(d_gather_w, h_gather_w, cold_n * sizeof(float), cudaMemcpyHostToDevice,
                        s.ctx.compute_stream);

        s.cold_groups.clear();
        std::uint32_t g_start = 0;
        while (g_start < cold_n) {
            const std::int32_t ek = s.cold_slots[g_start].exp_key;
            std::uint32_t g_end = g_start + 1U;
            while (g_end < cold_n && s.cold_slots[g_end].exp_key == ek) {
                ++g_end;
            }
            if (ek >= 0) {
                s.cold_groups.push_back(ColdGroupSpan{ek, g_start, g_end - g_start});
            }
            g_start = g_end;
        }
        if (s.cold_groups.empty()) {
            return core::Status::Ok();
        }

        auto stage_group_async = [&](std::size_t gi) {
            const std::uint32_t p = static_cast<std::uint32_t>(gi & 1U);
            if (s.trackb_compute_armed[p]) {
                cudaEventSynchronize(s.ev_trackb_compute_done[p]);
                s.trackb_compute_armed[p] = false;
            }
            const std::int32_t ek = s.cold_groups[gi].exp_key;
            const std::uint8_t* src_blob =
                host_cold_base_ + static_cast<std::size_t>(ek) * expert_blob_layout_.total_bytes;
            std::memcpy(s.h_pinned_trackb[p], src_blob, expert_blob_layout_.total_bytes);
            cudaMemcpyAsync(s.d_trackb_buf[p], s.h_pinned_trackb[p],
                            expert_blob_layout_.total_bytes, cudaMemcpyHostToDevice,
                            s.stream_xfer);
            cudaEventRecord(s.ev_trackb_ready[p], s.stream_xfer);
            hetero_pcie_cold_h2d_bytes_ += expert_blob_layout_.total_bytes;
        };

        stage_group_async(0);
        const std::uint32_t asym_u = asym ? 1U : 0U;
        const std::uint32_t gs = cfg_.group_size;

        for (std::size_t gi = 0; gi < s.cold_groups.size(); ++gi) {
            if (gi + 1U < s.cold_groups.size()) {
                stage_group_async(gi + 1U);
            }
            const std::uint32_t p = static_cast<std::uint32_t>(gi & 1U);
            cudaStreamWaitEvent(s.ctx.compute_stream, s.ev_trackb_ready[p], 0);

            const auto& grp = s.cold_groups[gi];
            const std::uint32_t M = grp.count;
            const std::uint8_t* exp_dev = s.d_trackb_buf[p];

            cuda_kernels::launch_gather_rows_f16(s.d_scratch + h_off, d_gather_toks + grp.start,
                                                 d_gather_x, M, hidden_size, s.ctx.compute_stream);

            cuda_kernels::CudaQuantLinearParams gp{hidden_size, moe_inter_size, gs,
                                                    hidden_size / gs, M, asym_u, 0U,
                                                    hidden_size / 8U};
            cuda_kernels::launch_linear_w4a16(
                reinterpret_cast<const std::uint32_t*>(exp_dev + expert_blob_layout_.gate_w_off),
                exp_dev + expert_blob_layout_.gate_s_off,
                asym ? (exp_dev + expert_blob_layout_.gate_qz_off) : nullptr, nullptr, d_gather_x,
                s.d_scratch + eg_off, gp, s.ctx.compute_stream);
            cuda_kernels::launch_linear_w4a16(
                reinterpret_cast<const std::uint32_t*>(exp_dev + expert_blob_layout_.up_w_off),
                exp_dev + expert_blob_layout_.up_s_off,
                asym ? (exp_dev + expert_blob_layout_.up_qz_off) : nullptr, nullptr, d_gather_x,
                s.d_scratch + eu_off, gp, s.ctx.compute_stream);
            cuda_kernels::launch_swiglu_f16(s.d_scratch + eg_off, s.d_scratch + eu_off,
                                            s.d_scratch + eg_off, M * moe_inter_size,
                                            s.ctx.compute_stream);

            cuda_kernels::CudaQuantLinearParams dp{moe_inter_size, hidden_size, gs,
                                                    moe_inter_size / gs, M, asym_u, 0U,
                                                    moe_inter_size / 8U};
            cuda_kernels::launch_linear_w4a16(
                reinterpret_cast<const std::uint32_t*>(exp_dev + expert_blob_layout_.down_w_off),
                exp_dev + expert_blob_layout_.down_s_off,
                asym ? (exp_dev + expert_blob_layout_.down_qz_off) : nullptr, nullptr,
                s.d_scratch + eg_off, s.d_scratch + eo_off, dp, s.ctx.compute_stream);
            cuda_kernels::launch_moe_scatter_weighted_add_f16(
                s.d_scratch + eo_off, d_gather_w + grp.start, d_gather_toks + grp.start,
                s.d_scratch + acc_off, M, hidden_size, s.ctx.compute_stream);

            if (s.hetero_plan.effective_policy == core::HeteroModePolicy::Auto &&
                s.hetero_plan.hot_expert_slots > 0 && grp.exp_key >= 0 &&
                static_cast<std::size_t>(grp.exp_key) < s.hetero_miss_counts.size() &&
                s.hetero_miss_counts[static_cast<std::size_t>(grp.exp_key)] >= 2U) {
                bool already_hit = false;
                auto prom_res =
                    s.arena.acquire_expert_slot(grp.exp_key, hetero_step_id_, already_hit);
                if (prom_res.ok()) {
                    const std::uint32_t pid = prom_res.value();
                    s.arena.pin_page(pid);
                    s.pinned_arena_pages_this_step.push_back(pid);
                    if (!already_hit) {
                        cudaMemcpyAsync(s.d_arena + s.arena.page_offset_bytes(pid), exp_dev,
                                        expert_blob_layout_.total_bytes, cudaMemcpyDeviceToDevice,
                                        s.ctx.compute_stream);
                    }
                    s.arena.set_promoting(pid, false);
                }
            }

            cudaEventRecord(s.ev_trackb_compute_done[p], s.ctx.compute_stream);
            s.trackb_compute_armed[p] = true;
        }
        return core::Status::Ok();
    }

    core::Status moe_shared_expert_add(const void* hidden_ptr,
                                       const core::ExpertWeightsHandles& shared_expert,
                                       const core::DeviceSlice& shared_expert_gate_w,
                                       void* shared_gate_scratch,
                                       void* shared_up_scratch,
                                       void* shared_out_scratch,
                                       void* accum_io_ptr,
                                       std::uint32_t num_tokens,
                                       std::uint32_t hidden_size,
                                       std::uint32_t shared_inter_size) override {
        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (s.replaying_body) {
            return core::Status::Ok();
        }
        if (auto st = linear_quant(
                hidden_ptr, shared_expert.gate_proj, shared_gate_scratch, num_tokens);
            !st.ok()) {
            return st;
        }
        if (auto st = linear_quant(
                hidden_ptr, shared_expert.up_proj, shared_up_scratch, num_tokens);
            !st.ok()) {
            return st;
        }
        if (auto st = swiglu(shared_gate_scratch, shared_up_scratch, shared_gate_scratch,
                             num_tokens, shared_inter_size);
            !st.ok()) {
            return st;
        }
        if (auto st = linear_quant(
                shared_gate_scratch, shared_expert.down_proj, shared_out_scratch, num_tokens);
            !st.ok()) {
            return st;
        }

        std::size_t h_off = 0, so_off = 0, acc_off = 0;
        if (!s.resolve_scratch_offset(hidden_ptr, host_scratch_base_, h_off) ||
            !s.resolve_scratch_offset(shared_out_scratch, host_scratch_base_, so_off) ||
            !s.resolve_scratch_offset(accum_io_ptr, host_scratch_base_, acc_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds shared_expert ptr"));
        }
        cuda_kernels::launch_moe_shared_gate_combine_f16(
            s.d_scratch + h_off, static_cast<const float*>(shared_expert_gate_w.ptr),
            s.d_scratch + so_off, s.d_scratch + acc_off, num_tokens, hidden_size,
            shared_expert_gate_w.ptr != nullptr, s.ctx.compute_stream);
        return core::Status::Ok();
    }

    core::Status gather_rows(const void* src_ptr,
                             const std::int32_t* row_indices,
                             void* dst_ptr,
                             std::uint32_t num_rows,
                             std::uint32_t row_elems) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone gather_rows outside step");
        }
        if (hybrid_active_ && hybrid_cpu_phase_) {
            (void)src_ptr;
            (void)dst_ptr;
            if (auto st = hybrid_->cpu_gather_rows(row_indices, num_rows, row_elems);
                !st.ok()) {
                return abort_with(st);
            }
            hybrid_final_stage_ = true;
            gather_done_this_step_ = true;
            return core::Status::Ok();
        }
        if (num_rows == 0 || num_rows > std::max<std::uint32_t>(8U, opts_.max_seqs)) {
            return abort_with(core::Status::InvalidArgument("gather_rows num_rows out of bounds"));
        }
        gather_done_this_step_ = true;
        pending_embed_residual_mirror_ = false;

        auto& s = active_stage();
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        flush_pending_fuse(s);

        const bool will_capture_head =
            !lm_head_returns_to_stage0_ && (head_stage_idx_ == active_stage_idx_) &&
            step_decode_shape_ && stage_graph_eligible(step_num_tokens_) && num_rows <= 8U;

        if (auto st = finish_or_replay_stage_body_graph(s, will_capture_head); !st.ok()) {
            return st;
        }

        const std::size_t idx_b = static_cast<std::size_t>(num_rows) * sizeof(std::int32_t);
        std::memcpy(s.meta_host_ptr(s.meta_layout.last_token_indices_off), row_indices, idx_b);

        if (graph_debug_enabled()) {
            std::fprintf(stderr,
                         "[gdbg] gather stage=%d step_tok=%u rows=%u dec=%d\n",
                         s.stage_idx, step_num_tokens_, num_rows,
                         static_cast<int>(step_decode_shape_));
        }
        if (will_capture_head) {
            s.head_seqs = num_rows;
            if (s.graph_head[step_num_tokens_][num_rows] != nullptr) {
                s.replaying_head = true;
                return core::Status::Ok();
            }
            const cudaError_t hb =
                cudaStreamBeginCapture(s.ctx.compute_stream, cudaStreamCaptureModeThreadLocal);
            if (hb == cudaSuccess) {
                s.capturing_head = true;
            } else {
                std::fprintf(stderr, "[weft] head BeginCapture failed: %s\n", cudaGetErrorString(hb));
                (void)cudaGetLastError();
            }
        }

        std::size_t src_off = 0, dst_off = 0;
        if (!s.resolve_scratch_offset(src_ptr, host_scratch_base_, src_off) ||
            !s.resolve_scratch_offset(dst_ptr, host_scratch_base_, dst_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds gather_rows ptr"));
        }
        cudaMemcpyAsync(s.d_meta + s.meta_layout.last_token_indices_off,
                        s.meta_host_ptr(s.meta_layout.last_token_indices_off), idx_b,
                        cudaMemcpyHostToDevice, s.ctx.compute_stream);
        cuda_kernels::launch_gather_rows_f16(
            s.d_scratch + src_off,
            reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.last_token_indices_off),
            s.d_scratch + dst_off, num_rows, row_elems, s.ctx.compute_stream);

        if (lm_head_returns_to_stage0_ && active_stage_idx_ != 0U) {
            if (!tied_return_link_) {
                return abort_with(core::Status::InternalError(
                    "Missing CrossDeviceLink for tied lm_head return"));
            }
            const std::size_t compact_bytes =
                static_cast<std::size_t>(num_rows) * row_elems * sizeof(std::uint16_t);
            auto& s0 = *stages_[0];
            if (auto st = tied_return_link_->transfer_async(
                    s.d_scratch + dst_off, s0.d_scratch + dst_off, compact_bytes,
                    cuda::CrossDeviceActivationDtype::Fp16);
                !st.ok()) {
                return abort_with(st);
            }
            active_stage_idx_ = 0U;
        }
        return core::Status::Ok();
    }

    core::Status lm_head_logits(const void* hidden_ptr,
                                const core::DeviceSlice& lm_head_w,
                                float* logits_out,
                                std::uint32_t num_seqs,
                                std::uint32_t hidden_size,
                                std::uint32_t vocab_size) override {
        if (hybrid_active_ && !hybrid_gpu_head_phase_) {
            (void)hidden_ptr;
            (void)lm_head_w;
            if (!hybrid_cpu_phase_) {
                return abort_with(core::Status::InvalidArgument(
                    "Hybrid LM head invoked before CPU suffix"));
            }
            if (auto st = hybrid_->cpu_lm_head(logits_out, num_seqs, hidden_size, vocab_size);
                !st.ok()) {
                return abort_with(st);
            }
            hybrid_last_logits_host_ = logits_out;
            hybrid_last_logits_floats_ =
                static_cast<std::size_t>(num_seqs) * vocab_size;
            last_lm_logits_floats_ = hybrid_last_logits_floats_;
            return core::Status::Ok();
        }
        if (!lm_head_w.ptr) {
            return abort_with(core::Status::InvalidArgument("Null lm_head DeviceSlice"));
        }
        auto& hs = head_stage();
        cuda::ScopedCudaDevice dev_guard(hs.device_id);
        if (hs.gguf_lm_head && lm_head_w.ptr == hs.gguf_lm_head->d_w) {
            const CudaGgufLinearWeight& gw = *hs.gguf_lm_head;
            cuda_kernels::CudaGgufLmHeadParams p{gw.out_features, gw.in_features, num_seqs,
                static_cast<std::uint32_t>(gw.type),
                static_cast<std::uint32_t>(gw.row_stride_bytes), gw.block_elems,
                gw.block_bytes, 0};
            if (!step_active_) {
                const std::size_t in_b =
                    static_cast<std::size_t>(num_seqs) * hidden_size * sizeof(std::uint16_t);
                const std::size_t out_b =
                    static_cast<std::size_t>(num_seqs) * vocab_size * sizeof(float);
                void* d_h = nullptr;
                float* d_l = nullptr;
                if (cudaMalloc(&d_h, in_b) != cudaSuccess ||
                    cudaMalloc(&d_l, out_b) != cudaSuccess) {
                    cudaFree(d_h);
                    cudaFree(d_l);
                    return core::Status::InternalError("GGUF lm_head CUDA alloc failed");
                }
                cudaMemcpyAsync(d_h, hidden_ptr, in_b, cudaMemcpyHostToDevice,
                                hs.ctx.compute_stream);
                const bool q8_ok =
                    cuda_kernels::gguf_mmvq_supported(p.type) &&
                    (gw.block_elems == 256U || gw.block_elems == 32U) &&
                    (hidden_size % 32U) == 0U;
                cudaError_t synced = cudaSuccess;
                if (q8_ok) {
                    const std::size_t xq_b = static_cast<std::size_t>(num_seqs) *
                                             static_cast<std::size_t>(hidden_size / 32U) *
                                             sizeof(cuda_kernels::CudaQ8Block);
                    cuda_kernels::CudaQ8Block* d_xq = nullptr;
                    if (cudaMalloc(&d_xq, xq_b) == cudaSuccess) {
                        cuda_kernels::launch_quantize_x_q8(
                            d_h, d_xq, num_seqs, hidden_size, hs.ctx.compute_stream);
                        cuda_kernels::launch_lm_head_gguf_q8(
                            gw.d_w, d_xq, d_l, p, hs.ctx.compute_stream);
                        cudaMemcpyAsync(logits_out, d_l, out_b, cudaMemcpyDeviceToHost,
                                        hs.ctx.compute_stream);
                        synced = cudaStreamSynchronize(hs.ctx.compute_stream);
                        cudaFree(d_xq);
                    } else {
                        cuda_kernels::launch_lm_head_gguf(
                            gw.d_w, d_h, d_l, p, hs.ctx.compute_stream);
                        cudaMemcpyAsync(logits_out, d_l, out_b, cudaMemcpyDeviceToHost,
                                        hs.ctx.compute_stream);
                        synced = cudaStreamSynchronize(hs.ctx.compute_stream);
                    }
                } else {
                    cuda_kernels::launch_lm_head_gguf(
                        gw.d_w, d_h, d_l, p, hs.ctx.compute_stream);
                    cudaMemcpyAsync(logits_out, d_l, out_b, cudaMemcpyDeviceToHost,
                                    hs.ctx.compute_stream);
                    synced = cudaStreamSynchronize(hs.ctx.compute_stream);
                }
                cudaFree(d_h);
                cudaFree(d_l);
                if (synced != cudaSuccess)
                    return core::Status::InternalError("GGUF lm_head failed");
                return core::Status::Ok();
            }
            std::size_t h_off = 0, out_off = 0;
            if (!hs.resolve_scratch_offset(hidden_ptr, host_scratch_base_, h_off) ||
                !hs.resolve_scratch_offset(logits_out, host_scratch_base_, out_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds GGUF lm_head ptr"));
            }
            last_lm_logits_off_ = out_off;
            last_lm_logits_floats_ = static_cast<std::size_t>(num_seqs) * vocab_size;
            if (hs.replaying_head) {
                hs.replaying_head = false;
                const cudaError_t gl = cudaGraphLaunch(
                    hs.graph_head[step_num_tokens_][hs.head_seqs], hs.ctx.compute_stream);
                if (gl != cudaSuccess)
                    return abort_with(core::Status::InternalError(
                        std::string("CUDA GGUF head graph replay failed: ") + cudaGetErrorString(gl)));
                ++hs.head_graph_replays;
                return core::Status::Ok();
            }
            const bool q8_ok =
                hs.d_xq != nullptr && hs.d_xq_bytes > 0U &&
                cuda_kernels::gguf_mmvq_supported(p.type) &&
                (gw.block_elems == 256U || gw.block_elems == 32U) &&
                (hidden_size % 32U) == 0U &&
                static_cast<std::size_t>(num_seqs) *
                        static_cast<std::size_t>(hidden_size / 32U) *
                        sizeof(cuda_kernels::CudaQ8Block) <= hs.d_xq_bytes;
            if (q8_ok) {
                cuda_kernels::launch_quantize_x_q8(
                    hs.d_scratch + h_off, hs.d_xq, num_seqs, hidden_size, hs.ctx.compute_stream);
                cuda_kernels::launch_lm_head_gguf_q8(
                    gw.d_w, hs.d_xq, reinterpret_cast<float*>(hs.d_scratch + out_off), p,
                    hs.ctx.compute_stream);
            } else {
                cuda_kernels::launch_lm_head_gguf(gw.d_w, hs.d_scratch + h_off,
                    reinterpret_cast<float*>(hs.d_scratch + out_off), p, hs.ctx.compute_stream);
            }
            if (hs.capturing_head) {
                cudaGraph_t raw_graph = nullptr;
                const cudaError_t head_end =
                    cudaStreamEndCapture(hs.ctx.compute_stream, &raw_graph);
                hs.capturing_head = false;
                if (head_end != cudaSuccess) {
                    (void)cudaGetLastError();
                } else if (raw_graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    const cudaError_t inst =
                        cudaGraphInstantiate(&exec, raw_graph, nullptr, nullptr, 0);
                    if (inst == cudaSuccess) {
                        hs.graph_head[step_num_tokens_][hs.head_seqs] = exec;
                        const cudaError_t gl = cudaGraphLaunch(exec, hs.ctx.compute_stream);
                        if (gl != cudaSuccess) {
                            cudaGraphDestroy(raw_graph);
                            return abort_with(core::Status::InternalError(
                                std::string("CUDA GGUF head graph launch failed: ") +
                                cudaGetErrorString(gl)));
                        }
                    }
                    cudaGraphDestroy(raw_graph);
                }
            }
            return core::Status::Ok();
        }
        if (step_active_) {
            std::size_t h_off = 0, out_off = 0;
            if (!hs.resolve_scratch_offset(hidden_ptr, host_scratch_base_, h_off) ||
                !hs.resolve_scratch_offset(logits_out, host_scratch_base_, out_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds lm_head ptr"));
            }
            last_lm_logits_off_ = out_off;
            last_lm_logits_floats_ = static_cast<std::size_t>(num_seqs) * vocab_size;
            if (graph_debug_enabled()) {
                std::fprintf(stderr, "[gdbg] lmhead caphead=%d replayhead=%d row0=%zu\n",
                             static_cast<int>(hs.capturing_head), static_cast<int>(hs.replaying_head),
                             h_off);
            }
            if (hs.replaying_head) {
                hs.replaying_head = false;
                const cudaError_t gl = cudaGraphLaunch(
                    hs.graph_head[step_num_tokens_][hs.head_seqs], hs.ctx.compute_stream);
                if (gl != cudaSuccess)
                    return abort_with(core::Status::InternalError(
                        std::string("CUDA head graph replay failed: ") + cudaGetErrorString(gl)));
                ++hs.head_graph_replays;
                return core::Status::Ok();
            }
            cuda_kernels::launch_lm_head_fp16(
                lm_head_w.ptr, hs.d_scratch + h_off,
                reinterpret_cast<float*>(hs.d_scratch + out_off), vocab_size, hidden_size,
                num_seqs, hs.ctx.compute_stream);
            if (hs.capturing_head) {
                cudaGraph_t raw_graph = nullptr;
                const cudaError_t head_end =
                    cudaStreamEndCapture(hs.ctx.compute_stream, &raw_graph);
                hs.capturing_head = false;
                if (head_end != cudaSuccess) {
                    if (graph_debug_enabled())
                        std::fprintf(stderr, "[gdbg] head EndCapture failed: %s\n",
                                     cudaGetErrorString(head_end));
                    (void)cudaGetLastError();
                } else if (raw_graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    const cudaError_t inst =
                        cudaGraphInstantiate(&exec, raw_graph, nullptr, nullptr, 0);
                    if (graph_debug_enabled())
                        std::fprintf(stderr, "[gdbg] head instantiate %s tok=%u seqs=%u\n",
                                     inst == cudaSuccess ? "ok" : cudaGetErrorString(inst),
                                     step_num_tokens_, hs.head_seqs);
                    if (inst == cudaSuccess) {
                        hs.graph_head[step_num_tokens_][hs.head_seqs] = exec;
                        const cudaError_t gl = cudaGraphLaunch(exec, hs.ctx.compute_stream);
                        if (gl != cudaSuccess) {
                            cudaGraphDestroy(raw_graph);
                            return abort_with(core::Status::InternalError(
                                std::string("CUDA head graph launch failed: ") +
                                cudaGetErrorString(gl)));
                        }
                    }
                    cudaGraphDestroy(raw_graph);
                }
            }
            return core::Status::Ok();
        }

        const std::size_t in_b =
            static_cast<std::size_t>(num_seqs) * hidden_size * sizeof(std::uint16_t);
        const std::size_t out_b = static_cast<std::size_t>(num_seqs) * vocab_size * sizeof(float);
        void* d_h = nullptr;
        float* d_l = nullptr;
        if (cudaMalloc(&d_h, in_b) != cudaSuccess || cudaMalloc(&d_l, out_b) != cudaSuccess) {
            cudaFree(d_h);
            cudaFree(d_l);
            return core::Status::InternalError("Standalone CUDA lm_head alloc failed");
        }
        cudaMemcpyAsync(d_h, hidden_ptr, in_b, cudaMemcpyHostToDevice, hs.ctx.compute_stream);
        cuda_kernels::launch_lm_head_fp16(
            lm_head_w.ptr, d_h, d_l, vocab_size, hidden_size, num_seqs, hs.ctx.compute_stream);
        cudaMemcpyAsync(logits_out, d_l, out_b, cudaMemcpyDeviceToHost, hs.ctx.compute_stream);
        cudaStreamSynchronize(hs.ctx.compute_stream);
        cudaFree(d_l);
        cudaFree(d_h);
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
        if (!step_active_) {
            return core::Status::NotSupported("Standalone sample_batch outside step");
        }
        if (hybrid_active_ && !hybrid_gpu_head_phase_) {
            if (auto st = hybrid_->cpu_sample_batch(logits, num_seqs, vocab_size,
                                                    history_ptrs, history_lens, params,
                                                    rng_states, sampled_ids_out);
                !st.ok()) {
                return abort_with(st);
            }
            unpin_step_pages();
            step_active_ = false;
            return core::Status::Ok();
        }
        auto& hs = head_stage();
        cuda::ScopedCudaDevice dev_guard(hs.device_id);
        std::size_t logits_off = 0;
        if (!hs.resolve_scratch_offset(logits, host_scratch_base_, logits_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds logits ptr"));
        }

        if (params.vocab_limit != 0U) {
            if (!num_seqs || num_seqs > std::max<std::uint32_t>(8U, opts_.max_seqs) ||
                !rng_states || !sampled_ids_out)
                return core::Status::InvalidArgument("Invalid capped CUDA sampling batch");
            if (params.temperature <= 0.0f) {
                if (vocab_size != cfg_.vocab_size || !vocab_size)
                    return core::Status::InvalidArgument("Invalid capped CUDA vocabulary stride");
                if (auto st = finish_speculative_head(); !st.ok()) return st;
                auto* lengths = reinterpret_cast<std::uint32_t*>(
                    hs.meta_host_ptr(hs.meta_layout.rep_history_lens_off));
                auto* histories = reinterpret_cast<std::int32_t*>(
                    hs.meta_host_ptr(hs.meta_layout.rep_history_off));
                bool has_history = false;
                for (std::uint32_t row = 0; row < num_seqs; ++row) {
                    const auto* history = history_ptrs ? history_ptrs[row] : nullptr;
                    const std::uint32_t length = history && history_lens && params.repetition_penalty != 1.0f
                        ? history_lens[row] : 0U;
                    if (length > hs.meta_layout.rep_history_cap_ints)
                        return core::Status::InvalidArgument("CUDA greedy history exceeds capacity");
                    lengths[row] = length;
                    if (length) {
                        has_history = true;
                        std::memcpy(histories + static_cast<std::size_t>(row) * hs.meta_layout.rep_history_cap_ints,
                                    history, static_cast<std::size_t>(length) * sizeof(std::int32_t));
                    }
                }
                cudaMemcpyAsync(hs.d_meta + hs.meta_layout.rep_history_lens_off, lengths,
                    static_cast<std::size_t>(num_seqs) * sizeof(std::uint32_t),
                    cudaMemcpyHostToDevice, hs.ctx.compute_stream);
                if (has_history)
                    cudaMemcpyAsync(hs.d_meta + hs.meta_layout.rep_history_off, histories,
                        static_cast<std::size_t>(num_seqs) * hs.meta_layout.rep_history_cap_ints * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice, hs.ctx.compute_stream);
                auto* device_ids = reinterpret_cast<std::int32_t*>(hs.d_meta + hs.meta_layout.out_tokens_off);
                auto* host_ids = reinterpret_cast<std::int32_t*>(hs.meta_host_ptr(hs.meta_layout.out_tokens_off));
                cuda_kernels::launch_sample_greedy(reinterpret_cast<const float*>(hs.d_scratch + logits_off),
                    num_seqs, std::min(params.vocab_limit, vocab_size), vocab_size,
                    reinterpret_cast<const std::int32_t*>(hs.d_meta + hs.meta_layout.rep_history_off),
                    reinterpret_cast<const std::uint32_t*>(hs.d_meta + hs.meta_layout.rep_history_lens_off),
                    hs.meta_layout.rep_history_cap_ints, params.repetition_penalty, hs.d_spec_workspace,
                    device_ids, hs.ctx.compute_stream);
                const std::size_t bytes = static_cast<std::size_t>(num_seqs) * sizeof(std::int32_t);
                const cudaError_t copied = cudaMemcpyAsync(host_ids, device_ids, bytes,
                                                           cudaMemcpyDeviceToHost, hs.ctx.compute_stream);
                const cudaError_t synced = cudaStreamSynchronize(hs.ctx.compute_stream);
                unpin_step_pages();
                step_active_ = false;
                if (copied != cudaSuccess || synced != cudaSuccess)
                    return core::Status::InternalError("CUDA capped greedy sampling failed");
                std::memcpy(sampled_ids_out, host_ids, bytes);
                return core::Status::Ok();
            }
            for (std::uint32_t row = 0; row < num_seqs; ++row) {
                core::DeviceSlice distribution{};
                float confidence = 0.0f;
                const auto* history = history_ptrs ? history_ptrs[row] : nullptr;
                const std::uint32_t length = history && history_lens ? history_lens[row] : 0U;
                if (auto st = snapshot_distribution(logits, row, vocab_size, history, length,
                        params, 0U, distribution, confidence, sampled_ids_out[row], rng_states[row]); !st.ok())
                    return st;
            }
            return core::Status::Ok();
        }
        const std::size_t rng_b = static_cast<std::size_t>(num_seqs) * sizeof(std::uint64_t);
        std::memcpy(hs.meta_host_ptr(hs.meta_layout.rng_states_off), rng_states, rng_b);

        const std::uint32_t k_eff = std::min<std::uint32_t>(
            vocab_size, (params.top_k == 0 || params.top_k > 128U) ? 128U : params.top_k);
        const std::uint32_t stages = std::clamp<std::uint32_t>(
            (vocab_size + 255U) / 256U, 1U, CudaGpuStage::kMaxSampleStages);

        cuda_kernels::CudaSampleDynamicMeta dyn{};
        dyn.is_greedy = (params.temperature <= 0.0f) ? 1U : 0U;
        dyn.top_k = k_eff;
        dyn.num_stages = stages;
        dyn.vocab_size = vocab_size;
        dyn.inv_temp = (params.temperature > 0.0f) ? (1.0f / params.temperature) : 0.0f;
        dyn.top_p = params.top_p;
        dyn.rep_penalty = params.repetition_penalty;
        std::memcpy(hs.meta_host_ptr(hs.meta_layout.sample_dyn_off), &dyn, sizeof(dyn));

        auto* h_rep_lens =
            reinterpret_cast<std::uint32_t*>(hs.meta_host_ptr(hs.meta_layout.rep_history_lens_off));
        auto* h_rep_hist =
            reinterpret_cast<std::int32_t*>(hs.meta_host_ptr(hs.meta_layout.rep_history_off));
        std::uint32_t max_hlen = 0;
        for (std::uint32_t s_i = 0; s_i < num_seqs; ++s_i) {
            std::uint32_t hlen = 0;
            if (params.repetition_penalty != 1.0f && history_ptrs && history_ptrs[s_i] &&
                history_lens && history_lens[s_i] > 0) {
                hlen = std::min<std::uint32_t>(history_lens[s_i], hs.meta_layout.rep_history_cap_ints);
                std::memcpy(
                    h_rep_hist + static_cast<std::size_t>(s_i) * hs.meta_layout.rep_history_cap_ints,
                    history_ptrs[s_i], static_cast<std::size_t>(hlen) * sizeof(std::int32_t));
            }
            h_rep_lens[s_i] = hlen;
            max_hlen = std::max(max_hlen, hlen);
        }

        cudaMemcpyAsync(hs.d_meta + hs.meta_layout.rng_states_off,
                        hs.meta_host_ptr(hs.meta_layout.rng_states_off), rng_b,
                        cudaMemcpyHostToDevice, hs.ctx.compute_stream);
        cudaMemcpyAsync(hs.d_meta + hs.meta_layout.sample_dyn_off,
                        hs.meta_host_ptr(hs.meta_layout.sample_dyn_off), sizeof(dyn),
                        cudaMemcpyHostToDevice, hs.ctx.compute_stream);
        cudaMemcpyAsync(hs.d_meta + hs.meta_layout.rep_history_lens_off,
                        hs.meta_host_ptr(hs.meta_layout.rep_history_lens_off),
                        static_cast<std::size_t>(num_seqs) * sizeof(std::uint32_t),
                        cudaMemcpyHostToDevice, hs.ctx.compute_stream);
        if (max_hlen > 0) {
            const std::size_t hist_bytes =
                static_cast<std::size_t>(num_seqs) * hs.meta_layout.rep_history_cap_ints *
                sizeof(std::int32_t);
            cudaMemcpyAsync(hs.d_meta + hs.meta_layout.rep_history_off,
                            hs.meta_host_ptr(hs.meta_layout.rep_history_off), hist_bytes,
                            cudaMemcpyHostToDevice, hs.ctx.compute_stream);
        }

        float* sampling_logits = hs.d_spec_probabilities + static_cast<std::size_t>(6U) * vocab_size;
        cudaMemcpyAsync(sampling_logits, hs.d_scratch + logits_off,
                        static_cast<std::size_t>(num_seqs) * vocab_size * sizeof(float),
                        cudaMemcpyDeviceToDevice, hs.ctx.compute_stream);
        cuda_kernels::launch_sample_unified_f32(
            sampling_logits,
            reinterpret_cast<const cuda_kernels::CudaSampleDynamicMeta*>(
                hs.d_meta + hs.meta_layout.sample_dyn_off),
            reinterpret_cast<const std::int32_t*>(hs.d_meta + hs.meta_layout.rep_history_off),
            reinterpret_cast<const std::uint32_t*>(
                hs.d_meta + hs.meta_layout.rep_history_lens_off),
            hs.meta_layout.rep_history_cap_ints, hs.d_sample_partials,
            reinterpret_cast<std::int32_t*>(hs.d_meta + hs.meta_layout.out_tokens_off),
            reinterpret_cast<std::uint64_t*>(hs.d_meta + hs.meta_layout.rng_states_off), num_seqs,
            vocab_size, CudaGpuStage::kMaxSampleStages, hs.ctx.compute_stream);

        const std::size_t out_b = static_cast<std::size_t>(num_seqs) * sizeof(std::int32_t);
        cudaMemcpyAsync(hs.meta_host_ptr(hs.meta_layout.out_tokens_off),
                        hs.d_meta + hs.meta_layout.out_tokens_off, out_b,
                        cudaMemcpyDeviceToHost, hs.ctx.compute_stream);
        cudaMemcpyAsync(hs.meta_host_ptr(hs.meta_layout.rng_states_off),
                        hs.d_meta + hs.meta_layout.rng_states_off, rng_b,
                        cudaMemcpyDeviceToHost, hs.ctx.compute_stream);
        const cudaError_t sync_err = cudaStreamSynchronize(hs.ctx.compute_stream);
        unpin_step_pages();
        if (hs.hetero_offload_active && (hetero_step_id_ % 8ULL) == 0ULL) {
            hs.arena.decay_frequencies();
        }
        step_active_ = false;
        if (sync_err != cudaSuccess) {
            return core::Status::InternalError(
                std::string("CUDA step execution failed: ") + cudaGetErrorString(sync_err));
        }

        std::memcpy(sampled_ids_out, hs.meta_host_ptr(hs.meta_layout.out_tokens_off), out_b);
        std::memcpy(rng_states, hs.meta_host_ptr(hs.meta_layout.rng_states_off), rng_b);
        return core::Status::Ok();
    }

    core::Status snapshot_distribution(const float* logits, std::uint32_t row,
                                       std::uint32_t vocab, const std::int32_t* history,
                                       std::uint32_t history_len, const core::SamplingParams& params,
                                       std::uint32_t snapshot_slot, core::DeviceSlice& out,
                                       float& sampled_probability, std::int32_t& sampled_id,
                                       std::uint64_t& rng) override {
        if (hybrid_active_) {
            return core::Status::NotSupported(
                "Distribution snapshots are not supported with hybrid GGUF offload");
        }
        auto& hs = head_stage();
        cuda::ScopedCudaDevice dev_guard(hs.device_id);
        const std::uint32_t active_vocab = params.vocab_limit ? std::min(params.vocab_limit, vocab) : vocab;
        std::size_t offset = 0;
        if (snapshot_slot >= hs.spec_snapshots.size() || vocab != cfg_.vocab_size || !vocab ||
            !hs.resolve_scratch_offset(logits, host_scratch_base_, offset) ||
            offset + (static_cast<std::size_t>(row) + 1U) * vocab * sizeof(float) > scratch_plan_.total_bytes ||
            history_len > hs.meta_layout.rep_history_cap_ints || (history_len && !history)) {
            return core::Status::InvalidArgument("Invalid CUDA distribution snapshot arguments");
        }
        if (auto st = finish_speculative_head(); !st.ok()) return st;
        if (history_len) {
            std::memcpy(hs.meta_host_ptr(hs.meta_layout.rep_history_off), history,
                        static_cast<std::size_t>(history_len) * sizeof(std::int32_t));
            cudaMemcpyAsync(hs.d_meta + hs.meta_layout.rep_history_off,
                hs.meta_host_ptr(hs.meta_layout.rep_history_off),
                static_cast<std::size_t>(history_len) * sizeof(std::int32_t),
                cudaMemcpyHostToDevice, hs.ctx.compute_stream);
        }
        hs.spec_snapshots[snapshot_slot].vocab = active_vocab;
        auto* probabilities = static_cast<float*>(hs.spec_snapshots[snapshot_slot].probabilities);
        const float* row_logits = reinterpret_cast<const float*>(hs.d_scratch + offset) +
            static_cast<std::size_t>(row) * vocab;
        if (params.temperature <= 0.0f) {
            cuda_kernels::launch_spec_greedy_distribution(
                row_logits, probabilities, active_vocab,
                reinterpret_cast<const std::int32_t*>(hs.d_meta + hs.meta_layout.rep_history_off),
                history_len, params.repetition_penalty, hs.d_spec_workspace, hs.d_spec_result,
                hs.ctx.compute_stream);
        } else {
            cuda_kernels::launch_spec_distribution(
                row_logits, probabilities, active_vocab,
                reinterpret_cast<const std::int32_t*>(hs.d_meta + hs.meta_layout.rep_history_off),
                history_len, params.temperature, params.top_k, params.top_p,
                params.repetition_penalty, hs.d_spec_workspace, hs.ctx.compute_stream);
            cuda_kernels::launch_spec_sample(probabilities, hs.d_spec_workspace.keys_in,
                                             active_vocab, false, rng, hs.d_spec_result,
                                             hs.ctx.compute_stream);
        }
        cuda_kernels::CudaSpecResult result{};
        if (auto st = read_speculative_result(result); !st.ok()) return st;
        sampled_id = result.token;
        sampled_probability = result.probability;
        if (params.temperature <= 0.0f) result.rng = rng;
        rng = result.rng;
        out = {&hs.spec_snapshots[snapshot_slot], sizeof(SpeculativeDistribution)};
        return core::Status::Ok();
    }

    core::Status verify_speculative(const float* target_logits, std::uint32_t rows,
                                    std::uint32_t vocab, const core::DeviceSlice* draft_distributions,
                                    const std::int32_t* draft_ids, std::uint32_t draft_count,
                                    const std::int32_t* history, std::uint32_t history_len,
                                    const core::SamplingParams& params, std::uint64_t& rng,
                                    std::uint32_t& accepted, std::int32_t& correction) override {
        if (hybrid_active_ && !hybrid_gpu_head_) {
            return core::Status::NotSupported(
                "Speculative verification is not supported with pure-CPU hybrid GGUF offload");
        }
        auto& hs = head_stage();
        cuda::ScopedCudaDevice dev_guard(hs.device_id);
        const std::uint32_t active_vocab = params.vocab_limit ? std::min(params.vocab_limit, vocab) : vocab;
        std::size_t offset = 0;
        if (!vocab || vocab != cfg_.vocab_size || draft_count > 6U || rows != draft_count + 1U ||
            !hs.resolve_scratch_offset(target_logits, host_scratch_base_, offset) ||
            offset + static_cast<std::size_t>(rows) * vocab * sizeof(float) > scratch_plan_.total_bytes ||
            history_len + static_cast<std::uint64_t>(draft_count) > hs.meta_layout.rep_history_cap_ints ||
            (history_len && !history) || (draft_count && (!draft_ids ||
                (params.temperature > 0.0f && !draft_distributions)))) {
            return core::Status::InvalidArgument("Invalid CUDA speculative verification arguments");
        }
        std::array<const float*, 6> draft_pointers{};
        for (std::uint32_t i = 0; i < draft_count; ++i) {
            if (draft_ids[i] < 0 || static_cast<std::uint32_t>(draft_ids[i]) >= active_vocab)
                return core::Status::InvalidArgument("Invalid CUDA draft token ID");
            if (params.temperature <= 0.0f) continue;
            const auto& slice = draft_distributions[i];
            if (!slice.ptr || slice.byte_size != sizeof(SpeculativeDistribution))
                return core::Status::InvalidArgument("Invalid CUDA draft distribution descriptor");
            const auto& d = *static_cast<const SpeculativeDistribution*>(slice.ptr);
            if (d.magic != SpeculativeDistribution::kMagic || d.backend != SpeculativeDistribution::Cuda ||
                d.vocab != active_vocab || !d.probabilities ||
                d.device != reinterpret_cast<void*>(static_cast<std::uintptr_t>(hs.device_id) + 1U) ||
                draft_ids[i] < 0 || static_cast<std::uint32_t>(draft_ids[i]) >= active_vocab) {
                return core::Status::InvalidArgument("CUDA draft distribution backend/device mismatch");
            }
            draft_pointers[i] = static_cast<const float*>(d.probabilities);
        }
        if (auto st = finish_speculative_head(); !st.ok()) return st;
        auto* h_history = reinterpret_cast<std::int32_t*>(hs.meta_host_ptr(hs.meta_layout.rep_history_off));
        if (history_len) std::memcpy(h_history, history, static_cast<std::size_t>(history_len) * sizeof(std::int32_t));
        if (draft_count) std::memcpy(h_history + history_len, draft_ids, draft_count * sizeof(std::int32_t));
        if (history_len + draft_count)
            cudaMemcpyAsync(hs.d_meta + hs.meta_layout.rep_history_off, h_history,
                static_cast<std::size_t>(history_len + draft_count) * sizeof(std::int32_t),
                cudaMemcpyHostToDevice, hs.ctx.compute_stream);
        if (params.temperature <= 0.0f) {
            auto* device_ids = reinterpret_cast<std::int32_t*>(hs.d_meta + hs.meta_layout.out_tokens_off);
            auto* host_ids = reinterpret_cast<std::int32_t*>(hs.meta_host_ptr(hs.meta_layout.out_tokens_off));
            cuda_kernels::launch_spec_verify_greedy(reinterpret_cast<const float*>(hs.d_scratch + offset),
                rows, active_vocab, vocab,
                reinterpret_cast<const std::int32_t*>(hs.d_meta + hs.meta_layout.rep_history_off),
                history_len, params.repetition_penalty, hs.d_spec_workspace, device_ids,
                hs.ctx.compute_stream);
            const cudaError_t copied = cudaMemcpyAsync(host_ids, device_ids,
                static_cast<std::size_t>(rows) * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                hs.ctx.compute_stream);
            const cudaError_t synced = cudaStreamSynchronize(hs.ctx.compute_stream);
            unpin_step_pages();
            step_active_ = false;
            if (copied != cudaSuccess || synced != cudaSuccess)
                return core::Status::InternalError("CUDA batched greedy verification failed");
            accepted = 0U;
            while (accepted < draft_count && host_ids[accepted] == draft_ids[accepted]) ++accepted;
            correction = host_ids[accepted];
            return core::Status::Ok();
        }
        if (draft_count) {
            cudaMemcpyAsync(hs.d_spec_drafts, draft_pointers.data(), draft_count * sizeof(float*),
                            cudaMemcpyHostToDevice, hs.ctx.compute_stream);
            cudaMemcpyAsync(hs.d_spec_ids, draft_ids, draft_count * sizeof(std::int32_t),
                            cudaMemcpyHostToDevice, hs.ctx.compute_stream);
        }
        float* target = hs.d_spec_probabilities + static_cast<std::size_t>(6U) * vocab;
        for (std::uint32_t row = 0; row < rows; ++row) {
            cuda_kernels::launch_spec_distribution(reinterpret_cast<const float*>(hs.d_scratch + offset) +
                static_cast<std::size_t>(row) * vocab, target + static_cast<std::size_t>(row) * vocab,
                active_vocab, reinterpret_cast<const std::int32_t*>(hs.d_meta + hs.meta_layout.rep_history_off),
                history_len + row, params.temperature, params.top_k, params.top_p,
                params.repetition_penalty, hs.d_spec_workspace, hs.ctx.compute_stream);
        }
        cuda_kernels::launch_spec_verify(target, hs.d_spec_drafts, hs.d_spec_ids, draft_count,
            active_vocab, vocab, params.temperature <= 0.0f, rng, hs.d_spec_result,
            hs.ctx.compute_stream);
        cuda_kernels::CudaSpecResult result{};
        if (auto st = read_speculative_result(result); !st.ok()) return st;
        accepted = result.accepted;
        correction = result.token;
        rng = result.rng;
        return core::Status::Ok();
    }

private:
    core::Status finish_speculative_head() {
        auto& hs = head_stage();
        cuda::ScopedCudaDevice dev_guard(hs.device_id);
        if (!dev_guard.ok())
            return core::Status::InternalError("CUDA speculative device selection failed");
        if (hs.capturing_head || hs.replaying_head) {
            return core::Status::InternalError("CUDA speculative head graph left pending");
        }
        return core::Status::Ok();
    }
    core::Status read_speculative_result(cuda_kernels::CudaSpecResult& result) {
        auto& hs = head_stage();
        cuda::ScopedCudaDevice dev_guard(hs.device_id);
        const cudaError_t copied = cudaMemcpyAsync(&result, hs.d_spec_result, sizeof(result),
                                                   cudaMemcpyDeviceToHost, hs.ctx.compute_stream);
        const cudaError_t synced = cudaStreamSynchronize(hs.ctx.compute_stream);
        unpin_step_pages();
        step_active_ = false;
        if (copied != cudaSuccess || synced != cudaSuccess)
            return core::Status::InternalError("CUDA speculative sampling execution failed");
        return core::Status::Ok();
    }

    bool gguf_gemm_supported(core::GgmlType type) const noexcept {
        switch (type) {
            case core::GgmlType::F32:
            case core::GgmlType::F16:
            case core::GgmlType::BF16:
            case core::GgmlType::Q4_0:
            case core::GgmlType::Q5_0:
            case core::GgmlType::Q8_0:
            case core::GgmlType::Q2_K:
            case core::GgmlType::Q3_K:
            case core::GgmlType::Q4_K:
            case core::GgmlType::Q5_K:
            case core::GgmlType::Q6_K:
            case core::GgmlType::IQ4_XS:
                return true;
            default:
                return false;
        }
    }

    void allocate_gemm_staging(CudaGpuStage& s, const core::ModelConfig& cfg) noexcept {
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok()) {
            return;
        }
        if (!s.ctx.cublas) {
            if (cublasCreate(&s.ctx.cublas) != CUBLAS_STATUS_SUCCESS) {
                s.ctx.cublas = nullptr;
                return;
            }
            (void)cublasSetStream(s.ctx.cublas, s.ctx.compute_stream);
        }
        const std::uint64_t hidden = cfg.hidden_size;
        const std::uint64_t q_dim =
            static_cast<std::uint64_t>(cfg.num_attention_heads) * cfg.head_dim;
        std::uint64_t max_elems = 0;
        auto consider = [&](std::uint64_t out_f, std::uint64_t in_f) {
            if (out_f * in_f > max_elems) max_elems = out_f * in_f;
        };
        consider(q_dim, hidden);
        consider(hidden, q_dim);
        consider(cfg.intermediate_size, hidden);
        consider(hidden, cfg.intermediate_size);
        if (cfg.arch == core::ModelArchKind::SparseMoE) {
            consider(cfg.moe_intermediate_size, hidden);
            consider(hidden, cfg.moe_intermediate_size);
            consider(cfg.shared_expert_intermediate_size, hidden);
            consider(hidden, cfg.shared_expert_intermediate_size);
        }
        const std::size_t bytes =
            static_cast<std::size_t>(max_elems * sizeof(std::uint16_t));
        if (bytes == 0U) return;
        void* p = s.alloc_device_bytes(bytes);
        if (p) {
            s.d_gemm_weight_f16 = p;
            s.gemm_staging_bytes = align_up(bytes, 256ULL);
        }
    }

    core::Status run_gguf_gemm(CudaGpuStage& s, const CudaGgufLinearWeight& gw, const void* d_x,
                               void* d_y, std::uint32_t batch_rows) {
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok() || !s.ctx.cublas || !s.d_gemm_weight_f16) {
            return core::Status::NotSupported("cuBLAS GGUF GEMM staging unavailable");
        }
        const void* w_ptr = nullptr;
        const std::size_t row_f16_bytes =
            static_cast<std::size_t>(gw.in_features) * sizeof(std::uint16_t);
        if (gw.type == core::GgmlType::F16 && gw.row_stride_bytes == row_f16_bytes) {
            w_ptr = gw.d_w;
        } else {
            const std::size_t need =
                static_cast<std::size_t>(gw.out_features) * gw.in_features *
                sizeof(std::uint16_t);
            if (need > s.gemm_staging_bytes) {
                return core::Status::NotSupported("GGUF GEMM staging too small");
            }
            cuda_kernels::CudaGgufLinearParams dp{
                gw.in_features, gw.out_features, 1U,
                static_cast<std::uint32_t>(gw.type), 0U,
                static_cast<std::uint32_t>(gw.row_stride_bytes), gw.block_elems,
                gw.block_bytes};
            cuda_kernels::launch_dequant_gguf_f16(gw.d_w, s.d_gemm_weight_f16, dp,
                                                  s.ctx.compute_stream);
            w_ptr = s.d_gemm_weight_f16;
        }
        if (cublasSetStream(s.ctx.cublas, s.ctx.compute_stream) != CUBLAS_STATUS_SUCCESS) {
            return core::Status::InternalError("cuBLASSetStream failed");
        }
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const cublasStatus_t st = cublasGemmEx(
            s.ctx.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(gw.out_features), static_cast<int>(batch_rows),
            static_cast<int>(gw.in_features),
            &alpha, w_ptr, CUDA_R_16F, static_cast<int>(gw.in_features),
            d_x, CUDA_R_16F, static_cast<int>(gw.in_features),
            &beta, d_y, CUDA_R_16F, static_cast<int>(gw.out_features),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            return core::Status::InternalError(
                "cuBLAS GGUF GEMM failed (status " + std::to_string(static_cast<int>(st)) +
                ")");
        }
        if (gw.has_bias && gw.d_bias) {
            cuda_kernels::launch_bias_add_f16(d_y, gw.d_bias, batch_rows, gw.out_features,
                                              s.ctx.compute_stream);
        }
        return core::Status::Ok();
    }

    void launch_single_linear(const CudaQuantLinearWeight* cw,
                              const void* d_x,
                              void* d_y,
                              std::uint32_t batch_rows,
                              cudaStream_t stream) {
        cuda_kernels::CudaQuantLinearParams p{
            cw->in_features,
            cw->out_features,
            cw->group_size,
            cw->in_features / cw->group_size,
            batch_rows,
            (cw->zero_mode == core::QuantZeroMode::AsymmetricPerGroup) ? 1U : 0U,
            cw->has_bias ? 1U : 0U,
            cw->in_features / 8U,
        };
        cuda_kernels::launch_linear_w4a16(
            cw->d_w_u32, cw->d_scales_f16, cw->d_qzeros_u8, cw->d_bias_f32, d_x, d_y, p, stream);
    }

    // A verification window (2..8 query rows) shares one weight read and one
    // activation fetch per four output rows. Rows == 1 keeps the AR decode path.
    void launch_fused_multi_w4a16(CudaGpuStage& s,
                                  const CudaQuantLinearWeight* h,
                                  const void* d_x,
                                  void* y0,
                                  void* y1,
                                  void* y2,
                                  std::uint32_t batch_rows) {
        cuda_kernels::CudaFusedMultiLinearParams mp{
            h->in_features,
            h->fused_total_out,
            h->out_features,
            h->fused_p1->out_features,
            h->group_size,
            h->in_features / h->group_size,
            batch_rows,
            (h->zero_mode == core::QuantZeroMode::AsymmetricPerGroup) ? 1U : 0U,
            h->has_bias ? 1U : 0U,
            h->in_features / 8U,
        };
        cuda_kernels::launch_linear_w4a16_fused_multi(
            h->d_w_u32, h->d_scales_f16, h->d_qzeros_u8, h->d_bias_f32, d_x, y0, y1, y2, mp,
            s.ctx.compute_stream);
    }

    bool tc_eligible(const CudaQuantLinearWeight* cw) const noexcept {
        return cw && cw->in_features % 16U == 0U && cw->in_features % 8U == 0U &&
               cw->group_size >= 16U && cw->group_size % 16U == 0U &&
               cw->in_features % cw->group_size == 0U && cw->out_features > 0U;
    }

    // Pick a K-split that keeps small-N projections (Down / O) busy without
    // changing the summation order between runs.
    static std::uint32_t tc_split_for(std::uint32_t n, std::uint32_t k) noexcept {
        const std::uint32_t blocks_n = (n + 63U) / 64U;
        if (k % 512U != 0U) return 1U;
        if (blocks_n < 160U) return 8U;
        if (blocks_n < 320U && k >= 2048U) return 4U;
        return 1U;
    }

    bool launch_tc_linear(CudaGpuStage& s,
                          const CudaQuantLinearWeight* cw,
                          const void* d_x,
                          void* d_y,
                          std::uint32_t rows) {
        const std::uint32_t split_k = tc_split_for(cw->out_features, cw->in_features);
        cuda_kernels::CudaTcLinearParams p{
            cw->in_features / 8U,
            cw->in_features / cw->group_size,
            cw->group_size,
            cw->out_features,
            rows,
            (cw->zero_mode == core::QuantZeroMode::AsymmetricPerGroup) ? 1U : 0U,
            cw->has_bias ? 1U : 0U,
            cw->in_features,
            split_k,
        };
        float* scratch = nullptr;
        if (split_k > 1U) {
            scratch = s.ensure_tc_partial(static_cast<std::size_t>(split_k) * rows * p.n);
            if (!scratch) return false;  // caller falls back to the scalar path
        }
        cuda_kernels::launch_linear_w4a16_tc(cw->d_w_u32, cw->d_scales_f16, cw->d_qzeros_u8,
                                             cw->d_bias_f32, d_x, d_y, scratch, p,
                                             s.ctx.compute_stream);
        return true;
    }

    void flush_pending_fuse(CudaGpuStage& s) {
        if (!s.pending_fuse.active) {
            return;
        }
        if (s.pending_fuse.count >= 1 && s.pending_fuse.head) {
            launch_single_linear(s.pending_fuse.head, s.d_scratch + s.pending_fuse.x_off,
                                 s.d_scratch + s.pending_fuse.y0_off, s.pending_fuse.batch_rows,
                                 s.ctx.compute_stream);
        }
        if (s.pending_fuse.count >= 2 && s.pending_fuse.w1) {
            launch_single_linear(s.pending_fuse.w1, s.d_scratch + s.pending_fuse.x_off,
                                 s.d_scratch + s.pending_fuse.y1_off, s.pending_fuse.batch_rows,
                                 s.ctx.compute_stream);
        }
        s.pending_fuse.reset();
    }

    core::Status load_f32_slice(CudaGpuStage& s, const std::string& name,
                                core::DeviceSlice& out_slice) {
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok()) {
            return core::Status::InternalError("ScopedCudaDevice failed in load_f32_slice");
        }
        core::LogicalTensorDescriptor desc;
        auto view_res = active_loader_->tensor_view(name, &desc);
        if (!view_res.ok()) {
            return view_res.status();
        }
        std::size_t elems = 1;
        for (auto d : desc.shape) elems *= static_cast<std::size_t>(d);
        const std::size_t bytes = elems * sizeof(float);
        void* d_buf = s.alloc_device_bytes(bytes);
        if (!d_buf) {
            return core::Status::NotSupported("CUDA VRAM budget exceeded loading: " + name);
        }

        const std::uint8_t* raw = view_res.value();
        if (desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
            if (auto st = s.staging_ring.upload_host_span_chunked(d_buf, raw, bytes); !st.ok()) {
                return st;
            }
        } else if (desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
            tmp_f32_.resize(elems);
            const auto* s16 = reinterpret_cast<const std::uint16_t*>(raw);
            for (std::size_t i = 0; i < elems; ++i) tmp_f32_[i] = fp16_to_f32(s16[i]);
            if (auto st = s.staging_ring.upload_host_span_chunked(d_buf, tmp_f32_.data(), bytes);
                !st.ok()) {
                return st;
            }
        } else if (desc.source_format == core::SourceQuantFormat::SafetensorsBf16) {
            tmp_f32_.resize(elems);
            const auto* s16 = reinterpret_cast<const std::uint16_t*>(raw);
            for (std::size_t i = 0; i < elems; ++i) tmp_f32_[i] = bf16_to_f32(s16[i]);
            if (auto st = s.staging_ring.upload_host_span_chunked(d_buf, tmp_f32_.data(), bytes);
                !st.ok()) {
                return st;
            }
        } else {
            return core::Status::InvalidArgument("Unsupported float dtype for " + name);
        }
        active_loader_->release_shard_pages(desc.shard_index, desc.byte_offset, desc.byte_size);

        out_slice.ptr = d_buf;
        out_slice.byte_size = bytes;
        stats_.total_resident_weight_bytes += bytes;
        return core::Status::Ok();
    }

    core::Status load_fp16_slice(CudaGpuStage& s,
                                 const core::SafetensorsWeightLoader& loader,
                                 const std::string& name,
                                 core::DeviceSlice& out_slice) {
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok()) {
            return core::Status::InternalError("ScopedCudaDevice failed in load_fp16_slice");
        }
        core::LogicalTensorDescriptor desc;
        auto view_res = loader.tensor_view(name, &desc);
        if (!view_res.ok()) {
            return view_res.status();
        }
        std::size_t elems = 1;
        for (auto d : desc.shape) elems *= static_cast<std::size_t>(d);
        const std::size_t bytes = elems * sizeof(std::uint16_t);
        void* d_buf = s.alloc_device_bytes(bytes);
        if (!d_buf) {
            return core::Status::NotSupported("CUDA VRAM budget exceeded loading: " + name);
        }

        const std::uint8_t* raw = view_res.value();
        if (desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
            if (auto st = s.staging_ring.upload_host_span_chunked(d_buf, raw, bytes); !st.ok()) {
                return st;
            }
        } else if (desc.source_format == core::SourceQuantFormat::SafetensorsBf16 ||
                   desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
            // Stream row/chunk conversions through the 64 MiB pinned ring cleanly.
            constexpr std::size_t kChunkElems = PinnedStagingRing::kSlotBytes / sizeof(std::uint16_t);
            std::size_t off_e = 0;
            while (off_e < elems) {
                const std::size_t n = std::min(kChunkElems, elems - off_e);
                std::uint8_t* slot = s.staging_ring.acquire_slot(n * sizeof(std::uint16_t));
                auto* dst16 = reinterpret_cast<std::uint16_t*>(slot);
                if (desc.source_format == core::SourceQuantFormat::SafetensorsBf16) {
                    const auto* s16 = reinterpret_cast<const std::uint16_t*>(raw) + off_e;
                    for (std::size_t i = 0; i < n; ++i) dst16[i] = f32_to_fp16(bf16_to_f32(s16[i]));
                } else {
                    const auto* s32 = reinterpret_cast<const float*>(raw) + off_e;
                    for (std::size_t i = 0; i < n; ++i) dst16[i] = f32_to_fp16(s32[i]);
                }
                if (auto st = s.staging_ring.submit_slot_async(
                        static_cast<std::uint16_t*>(d_buf) + off_e, n * sizeof(std::uint16_t));
                    !st.ok()) {
                    return st;
                }
                off_e += n;
            }
        } else {
            return core::Status::InvalidArgument("Unsupported FP16 slice dtype for " + name);
        }
        loader.release_shard_pages(desc.shard_index, desc.byte_offset, desc.byte_size);

        out_slice.ptr = d_buf;
        out_slice.byte_size = bytes;
        stats_.total_resident_weight_bytes += bytes;
        return core::Status::Ok();
    }

    core::Status unpack_quant_into_host(const core::SafetensorsWeightLoader& loader,
                                        const std::string& prefix,
                                        std::uint32_t in_f,
                                        std::uint32_t out_f,
                                        std::uint32_t group_size,
                                        bool opt_bias,
                                        std::uint8_t* dst_w,
                                        std::uint16_t* dst_scales,
                                        std::uint8_t* dst_qzeros,
                                        float* dst_bias,
                                        core::QuantZeroMode& out_mode,
                                        bool& out_has_bias) {
        core::LogicalTensorDescriptor qw_desc, sc_desc;
        auto qw_res = loader.tensor_view(prefix + ".qweight", &qw_desc);
        if (!qw_res.ok()) return qw_res.status();
        auto sc_res = loader.tensor_view(prefix + ".scales", &sc_desc);
        if (!sc_res.ok()) return sc_res.status();

        const std::uint32_t num_groups = in_f / group_size;
        const std::size_t w_stride = in_f / 2U;
        out_mode = qw_desc.zero_mode;

        const auto* qw_i32 = reinterpret_cast<const std::int32_t*>(qw_res.value());
        if (qw_desc.source_format == core::SourceQuantFormat::SafetensorsAwqInt4G128) {
            if (auto st = core::unpack_awq_int32_to_rowmajor_int4(
                    qw_i32, in_f, out_f, dst_w, w_stride);
                !st.ok()) {
                return st;
            }
        } else if (qw_desc.source_format == core::SourceQuantFormat::SafetensorsGptqInt4G128) {
            if (auto st = core::unpack_gptq_int32_to_rowmajor_int4(
                    qw_i32, in_f, out_f, dst_w, w_stride);
                !st.ok()) {
                return st;
            }
        } else {
            return core::Status::InvalidArgument("Unsupported qweight format for " + prefix);
        }

        if (sc_desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
            const auto* sc_f16 = reinterpret_cast<const std::uint16_t*>(sc_res.value());
            if (auto st = core::transpose_scales_f16_to_rowmajor(
                    sc_f16, num_groups, out_f, dst_scales, num_groups);
                !st.ok()) {
                return st;
            }
        } else if (sc_desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
            const auto* sc_f32 = reinterpret_cast<const float*>(sc_res.value());
            tmp_f16_.resize(static_cast<std::size_t>(num_groups) * out_f);
            for (std::size_t i = 0; i < tmp_f16_.size(); ++i) tmp_f16_[i] = f32_to_fp16(sc_f32[i]);
            if (auto st = core::transpose_scales_f16_to_rowmajor(
                    tmp_f16_.data(), num_groups, out_f, dst_scales, num_groups);
                !st.ok()) {
                return st;
            }
        } else {
            return core::Status::InvalidArgument("Unsupported scales format for " + prefix);
        }

        if (out_mode == core::QuantZeroMode::AsymmetricPerGroup && dst_qzeros) {
            core::LogicalTensorDescriptor qz_desc;
            auto qz_res = loader.tensor_view(prefix + ".qzeros", &qz_desc);
            if (!qz_res.ok()) return qz_res.status();
            const auto* qz_i32 = reinterpret_cast<const std::int32_t*>(qz_res.value());
            if (qw_desc.source_format == core::SourceQuantFormat::SafetensorsAwqInt4G128) {
                if (auto st = core::unpack_awq_qzeros_to_rowmajor(
                        qz_i32, num_groups, out_f, dst_qzeros, num_groups);
                    !st.ok()) {
                    return st;
                }
            } else {
                if (auto st = unpack_gptq_qzeros_to_rowmajor(
                        qz_i32, num_groups, out_f, dst_qzeros, num_groups);
                    !st.ok()) {
                    return st;
                }
            }
        }

        out_has_bias = false;
        if (opt_bias && dst_bias && loader.find_tensor(prefix + ".bias") != nullptr) {
            core::LogicalTensorDescriptor b_desc;
            auto b_res = loader.tensor_view(prefix + ".bias", &b_desc);
            if (!b_res.ok()) return b_res.status();
            const std::uint8_t* raw = b_res.value();
            if (b_desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
                std::memcpy(dst_bias, raw, static_cast<std::size_t>(out_f) * sizeof(float));
            } else if (b_desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
                const auto* b16 = reinterpret_cast<const std::uint16_t*>(raw);
                for (std::uint32_t i = 0; i < out_f; ++i) dst_bias[i] = fp16_to_f32(b16[i]);
            } else if (b_desc.source_format == core::SourceQuantFormat::SafetensorsBf16) {
                const auto* b16 = reinterpret_cast<const std::uint16_t*>(raw);
                for (std::uint32_t i = 0; i < out_f; ++i) dst_bias[i] = bf16_to_f32(b16[i]);
            }
            out_has_bias = true;
        }

        if (loader.find_tensor(prefix + ".g_idx") != nullptr) {
            auto gidx_res = loader.tensor_view(prefix + ".g_idx");
            if (!gidx_res.ok()) return gidx_res.status();
            const auto* gidx = reinterpret_cast<const std::int32_t*>(gidx_res.value());
            for (std::uint32_t k = 0; k < in_f; ++k) {
                if (gidx[k] != static_cast<std::int32_t>(k / group_size)) {
                    return core::Status::NotSupported(
                        "Non-identity GPTQ g_idx (desc_act=true) unsupported: " + prefix);
                }
            }
        }

        loader.release_shard_pages(qw_desc.shard_index, qw_desc.byte_offset, qw_desc.byte_size);
        return core::Status::Ok();
    }

    core::Status upload_quant_linear_into_device(CudaGpuStage& s,
                                                 const std::string& prefix,
                                                 std::uint32_t in_f,
                                                 std::uint32_t out_f,
                                                 bool opt_bias,
                                                 std::uint32_t* d_w_dst,
                                                 std::uint16_t* d_sc_dst,
                                                 std::uint8_t* d_qz_dst,
                                                 float* d_b_dst,
                                                 core::QuantZeroMode& out_mode,
                                                 bool& out_has_bias) {
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok()) {
            return core::Status::InternalError(
                "ScopedCudaDevice failed in upload_quant_linear_into_device");
        }
        const std::uint32_t num_groups = in_f / cfg_.group_size;
        const std::size_t w_bytes = static_cast<std::size_t>(out_f) * (in_f / 2U);
        const std::size_t sc_bytes =
            static_cast<std::size_t>(out_f) * num_groups * sizeof(std::uint16_t);
        const std::size_t qz_bytes = static_cast<std::size_t>(out_f) * num_groups;
        const std::size_t b_bytes = static_cast<std::size_t>(out_f) * sizeof(float);

        tmp_u8_.resize(w_bytes);
        tmp_f16_.resize(static_cast<std::size_t>(out_f) * num_groups);
        if (d_qz_dst) {
            tmp_qz_u8_.resize(qz_bytes);
        }
        if (opt_bias && d_b_dst) {
            tmp_f32_.assign(out_f, 0.0f);
        }

        if (auto st = unpack_quant_into_host(
                *active_loader_, prefix, in_f, out_f, cfg_.group_size, opt_bias, tmp_u8_.data(),
                tmp_f16_.data(), d_qz_dst ? tmp_qz_u8_.data() : nullptr,
                (opt_bias && d_b_dst) ? tmp_f32_.data() : nullptr, out_mode, out_has_bias);
            !st.ok()) {
            return st;
        }

        if (auto st = s.staging_ring.upload_host_span_chunked(d_w_dst, tmp_u8_.data(), w_bytes);
            !st.ok()) {
            return st;
        }
        if (auto st = s.staging_ring.upload_host_span_chunked(d_sc_dst, tmp_f16_.data(), sc_bytes);
            !st.ok()) {
            return st;
        }
        if (d_qz_dst && out_mode == core::QuantZeroMode::AsymmetricPerGroup) {
            if (auto st =
                    s.staging_ring.upload_host_span_chunked(d_qz_dst, tmp_qz_u8_.data(), qz_bytes);
                !st.ok()) {
                return st;
            }
        }
        if (opt_bias && d_b_dst) {
            if (auto st = s.staging_ring.upload_host_span_chunked(d_b_dst, tmp_f32_.data(), b_bytes);
                !st.ok()) {
                return st;
            }
        }
        return core::Status::Ok();
    }

    core::Status load_quant_linear(CudaGpuStage& s,
                                   const std::string& prefix,
                                   std::uint32_t in_f,
                                   std::uint32_t out_f,
                                   bool opt_bias,
                                   core::QuantLinearHandle& out_handle,
                                   std::uint64_t& out_bytes) {
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok()) {
            return core::Status::InternalError("ScopedCudaDevice failed in load_quant_linear");
        }
        const std::uint32_t num_groups = in_f / cfg_.group_size;
        const std::size_t w_bytes = static_cast<std::size_t>(out_f) * (in_f / 2U);
        const std::size_t sc_bytes =
            static_cast<std::size_t>(out_f) * num_groups * sizeof(std::uint16_t);
        const bool asym = (cfg_.quant_zero_mode == core::QuantZeroMode::AsymmetricPerGroup);
        const std::size_t qz_bytes = asym ? static_cast<std::size_t>(out_f) * num_groups : 0U;
        const bool bias_present = opt_bias && (active_loader_->find_tensor(prefix + ".bias") != nullptr);

        auto cw = std::make_unique<CudaQuantLinearWeight>();
        cw->in_features = in_f;
        cw->out_features = out_f;
        cw->group_size = cfg_.group_size;
        cw->d_w_u32 = static_cast<std::uint32_t*>(s.alloc_device_bytes(w_bytes));
        cw->d_scales_f16 = static_cast<std::uint16_t*>(s.alloc_device_bytes(sc_bytes));
        if (!cw->d_w_u32 || !cw->d_scales_f16) {
            return core::Status::NotSupported("Quant linear exceeds CUDA VRAM budget: " + prefix);
        }
        if (asym) {
            cw->d_qzeros_u8 = static_cast<std::uint8_t*>(s.alloc_device_bytes(qz_bytes));
            if (!cw->d_qzeros_u8) {
                return core::Status::NotSupported("Quant qzeros exceeds CUDA VRAM budget");
            }
        }
        if (bias_present) {
            cw->d_bias_f32 = static_cast<float*>(
                s.alloc_device_bytes(static_cast<std::size_t>(out_f) * sizeof(float)));
            if (!cw->d_bias_f32) {
                return core::Status::NotSupported("Quant bias exceeds CUDA VRAM budget");
            }
        }

        if (auto st = upload_quant_linear_into_device(
                s, prefix, in_f, out_f, bias_present, cw->d_w_u32, cw->d_scales_f16, cw->d_qzeros_u8,
                cw->d_bias_f32, cw->zero_mode, cw->has_bias);
            !st.ok()) {
            return st;
        }

        out_bytes = w_bytes + sc_bytes + (asym ? qz_bytes : 0U) +
                    (cw->has_bias ? static_cast<std::uint64_t>(out_f) * sizeof(float) : 0U);
        stats_.total_resident_weight_bytes += out_bytes;

        out_handle.impl = cw.get();
        out_handle.in_features = in_f;
        out_handle.out_features = out_f;
        out_handle.has_bias = cw->has_bias;
        quant_weights_.push_back(std::move(cw));
        return core::Status::Ok();
    }

    core::Status load_row_fused_group(CudaGpuStage& s,
                                      const std::vector<std::string>& prefixes,
                                      const std::vector<std::uint32_t>& out_dims,
                                      std::uint32_t in_f,
                                      bool opt_bias,
                                      std::vector<core::QuantLinearHandle*>& out_handles,
                                      std::uint64_t& out_bytes) {
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok()) {
            return core::Status::InternalError("ScopedCudaDevice failed in load_row_fused_group");
        }
        const std::size_t n_parts = prefixes.size();
        if (!opts_.fuse_qkv_gate_up || n_parts < 2 || n_parts > 3) {
            out_bytes = 0;
            for (std::size_t i = 0; i < n_parts; ++i) {
                std::uint64_t b = 0;
                if (auto st = load_quant_linear(
                        s, prefixes[i], in_f, out_dims[i], opt_bias, *out_handles[i], b);
                    !st.ok()) {
                    return st;
                }
                out_bytes += b;
            }
            return core::Status::Ok();
        }

        std::uint32_t total_out = 0;
        for (auto d : out_dims) total_out += d;
        const std::uint32_t num_groups = in_f / cfg_.group_size;
        const std::uint32_t k_packs = in_f / 8U;
        const bool asym = (cfg_.quant_zero_mode == core::QuantZeroMode::AsymmetricPerGroup);

        bool any_bias = false;
        if (opt_bias) {
            for (const auto& pfx : prefixes) {
                if (active_loader_->find_tensor(pfx + ".bias") != nullptr) {
                    any_bias = true;
                    break;
                }
            }
        }

        const std::size_t w_bytes = static_cast<std::size_t>(total_out) * (in_f / 2U);
        const std::size_t sc_bytes =
            static_cast<std::size_t>(total_out) * num_groups * sizeof(std::uint16_t);
        const std::size_t qz_bytes = asym ? static_cast<std::size_t>(total_out) * num_groups : 0U;
        const std::size_t b_bytes = any_bias ? static_cast<std::size_t>(total_out) * sizeof(float) : 0U;

        auto* d_w = static_cast<std::uint32_t*>(s.alloc_device_bytes(w_bytes));
        auto* d_sc = static_cast<std::uint16_t*>(s.alloc_device_bytes(sc_bytes));
        auto* d_qz = asym ? static_cast<std::uint8_t*>(s.alloc_device_bytes(qz_bytes)) : nullptr;
        auto* d_b = any_bias ? static_cast<float*>(s.alloc_device_bytes(b_bytes)) : nullptr;
        if (!d_w || !d_sc || (asym && !d_qz) || (any_bias && !d_b)) {
            return core::Status::NotSupported("Row-fused weights exceed CUDA VRAM budget");
        }

        std::vector<std::unique_ptr<CudaQuantLinearWeight>> parts;
        parts.reserve(n_parts);
        std::uint32_t row_off = 0;
        core::QuantZeroMode common_mode = cfg_.quant_zero_mode;
        bool common_bias = false;

        for (std::size_t i = 0; i < n_parts; ++i) {
            const std::uint32_t od = out_dims[i];
            auto cw = std::make_unique<CudaQuantLinearWeight>();
            cw->in_features = in_f;
            cw->out_features = od;
            cw->group_size = cfg_.group_size;
            cw->d_w_u32 = d_w + static_cast<std::size_t>(row_off) * k_packs;
            cw->d_scales_f16 = d_sc + static_cast<std::size_t>(row_off) * num_groups;
            cw->d_qzeros_u8 = d_qz ? (d_qz + static_cast<std::size_t>(row_off) * num_groups) : nullptr;
            cw->d_bias_f32 = d_b ? (d_b + row_off) : nullptr;

            bool part_bias = false;
            if (auto st = upload_quant_linear_into_device(
                    s, prefixes[i], in_f, od, any_bias, cw->d_w_u32, cw->d_scales_f16,
                    cw->d_qzeros_u8, cw->d_bias_f32, cw->zero_mode, part_bias);
                !st.ok()) {
                return st;
            }
            if (i == 0) {
                common_mode = cw->zero_mode;
                common_bias = any_bias;
            }
            cw->has_bias = any_bias;
            row_off += od;
            parts.push_back(std::move(cw));
        }

        // Only link fusion if all components share the exact same QuantZeroMode.
        bool can_link = true;
        for (const auto& p : parts) {
            if (p->zero_mode != common_mode) {
                can_link = false;
                break;
            }
        }
        if (can_link) {
            parts[0]->fused_p1 = parts[1].get();
            parts[0]->fused_p2 = (n_parts == 3) ? parts[2].get() : nullptr;
            parts[0]->fused_total_out = total_out;
        }
        (void)common_bias;

        for (std::size_t i = 0; i < n_parts; ++i) {
            out_handles[i]->impl = parts[i].get();
            out_handles[i]->in_features = in_f;
            out_handles[i]->out_features = out_dims[i];
            out_handles[i]->has_bias = parts[i]->has_bias;
            quant_weights_.push_back(std::move(parts[i]));
        }

        out_bytes = w_bytes + sc_bytes + qz_bytes + b_bytes;
        stats_.total_resident_weight_bytes += out_bytes;
        return core::Status::Ok();
    }

    core::Status load_qkv_projections(CudaGpuStage& s,
                                      const std::string& layer_prefix,
                                      std::uint32_t hidden_size,
                                      std::uint32_t q_dim,
                                      std::uint32_t kv_dim,
                                      bool opt_bias,
                                      core::QuantLinearHandle& q_out,
                                      core::QuantLinearHandle& k_out,
                                      core::QuantLinearHandle& v_out,
                                      std::uint64_t& out_bytes) {
        std::vector<std::string> pfx = {
            layer_prefix + ".self_attn.q_proj",
            layer_prefix + ".self_attn.k_proj",
            layer_prefix + ".self_attn.v_proj",
        };
        std::vector<std::uint32_t> dims = {q_dim, kv_dim, kv_dim};
        std::vector<core::QuantLinearHandle*> hs = {&q_out, &k_out, &v_out};
        return load_row_fused_group(s, pfx, dims, hidden_size, opt_bias, hs, out_bytes);
    }

    core::Status load_gate_up_projections(CudaGpuStage& s,
                                          const std::string& mlp_prefix,
                                          std::uint32_t hidden_size,
                                          std::uint32_t inter_size,
                                          core::QuantLinearHandle& gate_out,
                                          core::QuantLinearHandle& up_out,
                                          std::uint64_t& out_bytes) {
        std::vector<std::string> pfx = {
            mlp_prefix + ".gate_proj",
            mlp_prefix + ".up_proj",
        };
        std::vector<std::uint32_t> dims = {inter_size, inter_size};
        std::vector<core::QuantLinearHandle*> hs = {&gate_out, &up_out};
        return load_row_fused_group(s, pfx, dims, hidden_size, false, hs, out_bytes);
    }

    core::Status load_moe_experts_layer(const std::string& layer_prefix,
                                        std::uint32_t /*layer_idx*/,
                                        std::vector<core::ExpertWeightsHandles>& out_experts,
                                        std::uint64_t& out_per_expert_bytes) {
        if (active_loader_ == nullptr || stages_.empty()) {
            return core::Status::NotSupported(
                "CUDA MoE expert loading requires a 4-bit AWQ/GPTQ safetensors checkpoint");
        }
        auto& s = *stages_[0];
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok()) {
            return core::Status::InternalError("ScopedCudaDevice failed in load_moe_experts_layer");
        }
        const std::uint32_t E = cfg_.num_experts;
        const std::uint32_t H = cfg_.hidden_size;
        const std::uint32_t I = cfg_.moe_intermediate_size;
        const std::uint32_t G = cfg_.group_size;
        const bool asym = (cfg_.quant_zero_mode == core::QuantZeroMode::AsymmetricPerGroup);
        out_experts.resize(E);

        auto build_expert_proj_array = [&](const std::string& proj_name, std::uint32_t in_f,
                                           std::uint32_t out_f,
                                           std::uint32_t* w_stride_words_out,
                                           std::uint32_t* sz_stride_elems_out,
                                           std::uint64_t& per_exp_b,
                                           std::vector<CudaQuantLinearWeight*>& created_handles)
            -> core::Status {
            const std::uint32_t num_groups = in_f / G;
            const std::uint32_t k_packs = in_f / 8U;
            const std::size_t one_w_b = static_cast<std::size_t>(out_f) * (in_f / 2U);
            const std::size_t one_sc_b =
                static_cast<std::size_t>(out_f) * num_groups * sizeof(std::uint16_t);
            const std::size_t one_qz_b = asym ? static_cast<std::size_t>(out_f) * num_groups : 0U;

            auto* d_w = static_cast<std::uint32_t*>(s.alloc_device_bytes(E * one_w_b));
            auto* d_sc = static_cast<std::uint16_t*>(s.alloc_device_bytes(E * one_sc_b));
            auto* d_qz =
                asym ? static_cast<std::uint8_t*>(s.alloc_device_bytes(E * one_qz_b)) : nullptr;
            if (!d_w || !d_sc || (asym && !d_qz)) {
                return core::Status::NotSupported("CUDA MoE expert array exceeds VRAM budget");
            }

            const std::uint32_t w_stride = out_f * k_packs;
            const std::uint32_t sz_stride = out_f * num_groups;
            *w_stride_words_out = w_stride;
            *sz_stride_elems_out = sz_stride;

            core::QuantZeroMode zm = cfg_.quant_zero_mode;
            tmp_u8_.resize(one_w_b);
            tmp_f16_.resize(static_cast<std::size_t>(out_f) * num_groups);
            if (d_qz) tmp_qz_u8_.resize(one_qz_b);

            for (std::uint32_t e = 0; e < E; ++e) {
                const std::string ep = layer_prefix + ".mlp.experts." + std::to_string(e) + "." + proj_name;
                bool has_b = false;
                if (auto st = unpack_quant_into_host(
                        *active_loader_, ep, in_f, out_f, G, false, tmp_u8_.data(), tmp_f16_.data(),
                        d_qz ? tmp_qz_u8_.data() : nullptr, nullptr, zm, has_b);
                    !st.ok()) {
                    return st;
                }
                if (auto st = s.staging_ring.upload_host_span_chunked(
                        d_w + static_cast<std::size_t>(e) * w_stride, tmp_u8_.data(), one_w_b);
                    !st.ok()) {
                    return st;
                }
                if (auto st = s.staging_ring.upload_host_span_chunked(
                        d_sc + static_cast<std::size_t>(e) * sz_stride, tmp_f16_.data(), one_sc_b);
                    !st.ok()) {
                    return st;
                }
                if (d_qz && zm == core::QuantZeroMode::AsymmetricPerGroup) {
                    if (auto st = s.staging_ring.upload_host_span_chunked(
                            d_qz + static_cast<std::size_t>(e) * sz_stride, tmp_qz_u8_.data(),
                            one_qz_b);
                        !st.ok()) {
                        return st;
                    }
                }
            }

            created_handles.resize(E);
            for (std::uint32_t e = 0; e < E; ++e) {
                auto cw = std::make_unique<CudaQuantLinearWeight>();
                cw->in_features = in_f;
                cw->out_features = out_f;
                cw->group_size = G;
                cw->zero_mode = zm;
                cw->d_w_u32 = d_w; // Shared base for device-indirect fixed-grid indexing!
                cw->d_scales_f16 = d_sc;
                cw->d_qzeros_u8 = d_qz;
                cw->w_stride_words = w_stride;
                cw->sz_stride_elems = sz_stride;
                created_handles[e] = cw.get();
                quant_weights_.push_back(std::move(cw));
            }
            per_exp_b = one_w_b + one_sc_b + one_qz_b;
            stats_.total_resident_weight_bytes += static_cast<std::uint64_t>(E) * per_exp_b;
            return core::Status::Ok();
        };

        std::uint32_t gw_s = 0, gsz_s = 0, uw_s = 0, usz_s = 0, dw_s = 0, dsz_s = 0;
        std::uint64_t gb = 0, ub = 0, db = 0;
        std::vector<CudaQuantLinearWeight*> gs, us, ds;
        if (auto st = build_expert_proj_array("gate_proj", H, I, &gw_s, &gsz_s, gb, gs); !st.ok())
            return st;
        if (auto st = build_expert_proj_array("up_proj", H, I, &uw_s, &usz_s, ub, us); !st.ok())
            return st;
        if (auto st = build_expert_proj_array("down_proj", I, H, &dw_s, &dsz_s, db, ds); !st.ok())
            return st;

        for (std::uint32_t e = 0; e < E; ++e) {
            out_experts[e].gate_proj = {gs[e], H, I, false};
            out_experts[e].up_proj = {us[e], H, I, false};
            out_experts[e].down_proj = {ds[e], I, H, false};
        }
        out_per_expert_bytes = gb + ub + db;
        return core::Status::Ok();
    }

    core::Status setup_hetero_moe_resources(std::uint32_t max_batch_tokens,
                                            const CudaHeteroSwapLayout& swap_layout) {
        if (active_loader_ == nullptr || stages_.empty()) {
            return core::Status::NotSupported(
                "CUDA hetero MoE requires a 4-bit AWQ/GPTQ safetensors checkpoint");
        }
        auto& s = *stages_[0];
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok()) {
            return core::Status::InternalError(
                "ScopedCudaDevice failed in setup_hetero_moe_resources");
        }
        s.swap_layout = swap_layout;
        s.d_hetero_swap =
            static_cast<std::uint8_t*>(s.alloc_device_bytes(s.swap_layout.dev_total_bytes));
        if (!s.d_hetero_swap) {
            return core::Status::NotSupported(
                "CUDA hetero swap allocation exceeds VRAM budget");
        }
        cudaMemsetAsync(s.d_hetero_swap, 0, s.swap_layout.dev_total_bytes, s.ctx.compute_stream);

        if (cudaHostAlloc(&s.h_pinned_hetero_swap, s.swap_layout.host_total_bytes,
                          cudaHostAllocDefault) != cudaSuccess) {
            return core::Status::InternalError("Failed to allocate CUDA pinned hetero swap");
        }
        std::memset(s.h_pinned_hetero_swap, 0, s.swap_layout.host_total_bytes);

        if (cudaStreamCreateWithFlags(&s.stream_xfer, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.ev_router_ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.ev_cpu_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.ev_trackb_ready[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.ev_trackb_ready[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.ev_trackb_compute_done[0], cudaEventDisableTiming) !=
                cudaSuccess ||
            cudaEventCreateWithFlags(&s.ev_trackb_compute_done[1], cudaEventDisableTiming) !=
                cudaSuccess) {
            return core::Status::InternalError("Failed to create CUDA hetero stream/events");
        }

        if (s.hetero_plan.trackb_staging_pages > 0) {
            for (int p = 0; p < 2; ++p) {
                s.d_trackb_buf[p] =
                    static_cast<std::uint8_t*>(s.alloc_device_bytes(s.hetero_plan.arena_page_bytes));
                if (!s.d_trackb_buf[p]) {
                    return core::Status::NotSupported(
                        "CUDA Track B double-buffer exceeds VRAM budget");
                }
                if (cudaHostAlloc(&s.h_pinned_trackb[p], expert_blob_layout_.total_bytes,
                                  cudaHostAllocDefault) != cudaSuccess) {
                    return core::Status::InternalError(
                        "Failed to allocate CUDA Track B pinned buffer");
                }
            }
        }

        const std::uint32_t L = cfg_.num_hidden_layers;
        const std::uint32_t E = cfg_.num_experts;
        const std::uint32_t H = cfg_.hidden_size;
        const std::uint32_t I = cfg_.moe_intermediate_size;
        const std::uint32_t G = cfg_.group_size;
        const std::size_t total_exp = static_cast<std::size_t>(L) * E;

        // Allocate ONE contiguous regular Host RAM blob for all experts (NO full-model cudaHostAlloc).
        host_cold_blobs_.assign(total_exp * expert_blob_layout_.total_bytes + 256ULL, 0U);
        host_cold_base_ = reinterpret_cast<std::uint8_t*>(
            align_up(reinterpret_cast<std::uintptr_t>(host_cold_blobs_.data()), 256ULL));

        const std::uint64_t raw_one_expert_bytes =
            expert_blob_layout_.gate_w_bytes + expert_blob_layout_.up_w_bytes +
            expert_blob_layout_.down_w_bytes + expert_blob_layout_.gate_s_bytes +
            expert_blob_layout_.up_s_bytes + expert_blob_layout_.down_s_bytes +
            expert_blob_layout_.gate_qz_bytes + expert_blob_layout_.up_qz_bytes +
            expert_blob_layout_.down_qz_bytes;
        const bool asym = (cfg_.quant_zero_mode == core::QuantZeroMode::AsymmetricPerGroup);

        for (std::uint32_t l = 0; l < L; ++l) {
            const std::string lp = "model.layers." + std::to_string(l);
            auto& experts = handles_.layers[l].experts;
            experts.resize(E);
            for (std::uint32_t e = 0; e < E; ++e) {
                const std::uint32_t exp_key = l * E + e;
                std::uint8_t* dst =
                    host_cold_base_ + static_cast<std::size_t>(exp_key) *
                                          expert_blob_layout_.total_bytes;
                const std::string ep = lp + ".mlp.experts." + std::to_string(e);
                core::QuantZeroMode zm = cfg_.quant_zero_mode;
                bool has_b = false;

                if (auto st = unpack_quant_into_host(
                        *active_loader_, ep + ".gate_proj", H, I, G, false,
                        dst + expert_blob_layout_.gate_w_off,
                        reinterpret_cast<std::uint16_t*>(dst + expert_blob_layout_.gate_s_off),
                        asym ? (dst + expert_blob_layout_.gate_qz_off) : nullptr, nullptr, zm,
                        has_b);
                    !st.ok()) {
                    return st;
                }
                if (auto st = unpack_quant_into_host(
                        *active_loader_, ep + ".up_proj", H, I, G, false,
                        dst + expert_blob_layout_.up_w_off,
                        reinterpret_cast<std::uint16_t*>(dst + expert_blob_layout_.up_s_off),
                        asym ? (dst + expert_blob_layout_.up_qz_off) : nullptr, nullptr, zm, has_b);
                    !st.ok()) {
                    return st;
                }
                if (auto st = unpack_quant_into_host(
                        *active_loader_, ep + ".down_proj", I, H, G, false,
                        dst + expert_blob_layout_.down_w_off,
                        reinterpret_cast<std::uint16_t*>(dst + expert_blob_layout_.down_s_off),
                        asym ? (dst + expert_blob_layout_.down_qz_off) : nullptr, nullptr, zm,
                        has_b);
                    !st.ok()) {
                    return st;
                }

                auto cw_g = std::make_unique<CudaQuantLinearWeight>();
                cw_g->in_features = H;
                cw_g->out_features = I;
                cw_g->group_size = G;
                cw_g->zero_mode = zm;
                cw_g->expert_key = static_cast<std::int32_t>(exp_key);

                auto cw_u = std::make_unique<CudaQuantLinearWeight>();
                cw_u->in_features = H;
                cw_u->out_features = I;
                cw_u->group_size = G;
                cw_u->zero_mode = zm;
                cw_u->expert_key = static_cast<std::int32_t>(exp_key);

                auto cw_d = std::make_unique<CudaQuantLinearWeight>();
                cw_d->in_features = I;
                cw_d->out_features = H;
                cw_d->group_size = G;
                cw_d->zero_mode = zm;
                cw_d->expert_key = static_cast<std::int32_t>(exp_key);

                experts[e].gate_proj = {cw_g.get(), H, I, false};
                experts[e].up_proj = {cw_u.get(), H, I, false};
                experts[e].down_proj = {cw_d.get(), I, H, false};

                quant_weights_.push_back(std::move(cw_g));
                quant_weights_.push_back(std::move(cw_u));
                quant_weights_.push_back(std::move(cw_d));
            }
            stats_.active_decode_weight_bytes +=
                static_cast<std::uint64_t>(cfg_.num_experts_per_tok) * raw_one_expert_bytes;
        }

        if (auto st = cpu_cold_runner_.initialize(
                max_batch_tokens, H, I, cfg_.num_experts_per_tok, G, opts_.profile_path,
                opts_.cpu_threads_override);
            !st.ok()) {
            return st;
        }

        const std::size_t max_slots =
            static_cast<std::size_t>(max_batch_tokens) * cfg_.num_experts_per_tok;
        cold_slots_.reserve(max_slots);
        cold_groups_.reserve(max_slots);
        cpu_cold_specs_.reserve(max_slots);
        s.pinned_arena_pages_this_step.reserve(static_cast<std::size_t>(L) * max_slots * 2ULL);
        s.hetero_miss_counts.assign(total_exp, 0U);
        return core::Status::Ok();
    }

    // -------------------------------------------------------------------------
    // HiRadix: global physical block IDs -> Tier-0 arena slots with Tier-1 RAM /
    // Tier-2 NVMe demotion and promotion. Active sequence block-table entries are
    // pinned; unreferenced radix-cached blocks are evicted LRU to RAM/NVMe.
    // -------------------------------------------------------------------------
    core::Status hiradix_demote_victims_batch(std::uint32_t max_victims,
                                              std::uint64_t step) {
        if (max_victims == 0U || stages_.empty()) return core::Status::Ok();
        constexpr std::size_t kBatch = core::KvTierManager::kGlobalOffloadBatchBlocks;
        const std::uint32_t want =
            std::min<std::uint32_t>(max_victims, static_cast<std::uint32_t>(kBatch));
        const std::size_t pair_b = kv_plan_.kv_pair_block_bytes();
        std::uint32_t victim_slots[kBatch];
        std::uint32_t victim_phys[kBatch];
        std::uint64_t victim_steps[kBatch];
        std::size_t cnt = 0;
        for (std::uint32_t slot = 0; slot < tiered_kv_.tier0_pool_slots; ++slot) {
            const std::int32_t p = slot_to_phys_[slot];
            if (p < 0) continue;
            const std::uint32_t phys = static_cast<std::uint32_t>(p);
            if (phys >= hiradix_pinned_tmp_.size() ||
                hiradix_pinned_tmp_[static_cast<std::size_t>(phys)] != 0U) {
                continue;
            }
            const std::uint64_t st = phys_last_step_[static_cast<std::size_t>(phys)];
            if (cnt < want) {
                victim_slots[cnt] = slot;
                victim_phys[cnt] = phys;
                victim_steps[cnt] = st;
                ++cnt;
                continue;
            }
            std::size_t worst = 0;
            for (std::size_t i = 1; i < cnt; ++i) {
                if (victim_steps[i] > victim_steps[worst]) worst = i;
            }
            if (st < victim_steps[worst]) {
                victim_slots[worst] = slot;
                victim_phys[worst] = phys;
                victim_steps[worst] = st;
            }
        }
        if (cnt == 0U) {
            return core::Status::NotSupported(
                "Tier-0 VRAM KV full with no evictable HiRadix block");
        }
        for (auto& sp : stages_) {
            auto& stg = *sp;
            const std::uint32_t nl = stg.layer_count();
            if (nl == 0U) continue;
            cuda::ScopedCudaDevice dev_guard(stg.device_id);
            if (!dev_guard.ok()) {
                return core::Status::InternalError(
                    "ScopedCudaDevice failed in hiradix_demote_victims_batch");
            }
            if (auto st = sync_compute_to_dma(stg); !st.ok()) {
                return st;
            }
            auto* h_kv_pin = static_cast<std::uint8_t*>(stg.h_kv_bounce_pinned);
            for (std::size_t i = 0; i < cnt; ++i) {
                const std::uint32_t slot = victim_slots[i];
                for (std::uint32_t ll = 0; ll < nl; ++ll) {
                    const std::size_t idx =
                        static_cast<std::size_t>(ll) * stg.arena_kv_slots_per_layer + slot;
                    const std::int32_t h = stg.arena_kv_handles[idx];
                    if (h < 0) {
                        return core::Status::InternalError(
                            "Missing Arena KV handle during HiRadix demote");
                    }
                    const std::uint64_t arena_off =
                        stg.arena.kv_block_offset_bytes(static_cast<std::uint32_t>(h));
                    cudaMemcpyAsync(
                        h_kv_pin + (i * static_cast<std::size_t>(nl) + ll) * pair_b,
                        stg.d_arena + arena_off, pair_b, cudaMemcpyDeviceToHost,
                        stg.ctx.dma_stream);
                }
            }
            if (cudaStreamSynchronize(stg.ctx.dma_stream) != cudaSuccess) {
                return core::Status::InternalError("CUDA HiRadix demote D2H sync failed");
            }
            for (std::size_t i = 0; i < cnt; ++i) {
                for (std::uint32_t ll = 0; ll < nl; ++ll) {
                    const std::uint32_t gl = stg.layer_start + ll;
                    std::uint8_t* dst = tiered_kv_.mgr.offload_global_stage_ptr(
                        static_cast<std::uint32_t>(i), gl);
                    if (!dst) {
                        return core::Status::InternalError(
                            "Missing batched offload staging layer during HiRadix demote");
                    }
                    std::memcpy(dst,
                                h_kv_pin + (i * static_cast<std::size_t>(nl) + ll) * pair_b,
                                pair_b);
                }
            }
        }
        std::uint32_t uids[kBatch];
        for (std::size_t i = 0; i < cnt; ++i) uids[i] = victim_phys[i];
        if (auto st = tiered_kv_.mgr.offload_blocks_global_batch(uids, cnt, step);
            !st.ok()) {
            return st;
        }
        for (std::size_t i = 0; i < cnt; ++i) {
            const std::uint32_t slot = victim_slots[i];
            const std::uint32_t phys = victim_phys[i];
            free_slot_all_stages(static_cast<std::int32_t>(slot));
            phys_to_slot_[phys] = -1;
            slot_to_phys_[slot] = -1;
            tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] =
                static_cast<std::int32_t>(slot);
        }
        return core::Status::Ok();
    }

    core::Status hiradix_restore_pending(std::uint64_t step) {
        if (stages_.empty()) return core::Status::Ok();
        const std::size_t pair_b = kv_plan_.kv_pair_block_bytes();
        constexpr std::size_t kBatch = core::KvTierManager::kGlobalRestoreBatchBlocks;
        const std::size_t total = hiradix_pending_phys_.size();
        auto rollback_from = [this](std::size_t first) {
            for (std::size_t i = first; i < hiradix_pending_phys_.size(); ++i) {
                const std::uint32_t phys = hiradix_pending_phys_[i];
                const std::uint32_t slot = hiradix_pending_slot_[i];
                free_slot_all_stages(static_cast<std::int32_t>(slot));
                if (phys_to_slot_[phys] == static_cast<std::int32_t>(slot)) {
                    phys_to_slot_[phys] = -1;
                }
                if (slot_to_phys_[slot] == static_cast<std::int32_t>(phys)) {
                    slot_to_phys_[slot] = -1;
                }
                tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] =
                    static_cast<std::int32_t>(slot);
            }
            hiradix_pending_phys_.clear();
            hiradix_pending_slot_.clear();
            hiradix_pending_copy_.clear();
        };
        for (std::size_t base = 0; base < total; base += kBatch) {
            const std::size_t cnt = std::min(kBatch, total - base);
            std::uint32_t uids[kBatch];
            for (std::size_t i = 0; i < cnt; ++i) {
                uids[i] = hiradix_pending_phys_[base + i];
            }
            if (auto st = tiered_kv_.mgr.restore_blocks_global_batch(uids, cnt); !st.ok()) {
                rollback_from(base);
                return st;
            }
            bool any_copied = false;
            for (std::size_t i = 0; i < cnt; ++i) {
                if (hiradix_pending_copy_[base + i] != 0U) {
                    any_copied = true;
                    break;
                }
            }
            if (any_copied) {
                for (auto& sp : stages_) {
                    auto& stg = *sp;
                    const std::uint32_t nl = stg.layer_count();
                    if (nl == 0U) continue;
                    cuda::ScopedCudaDevice dev_guard(stg.device_id);
                    if (!dev_guard.ok()) {
                        rollback_from(base);
                        return core::Status::InternalError(
                            "ScopedCudaDevice failed in hiradix_restore_pending");
                    }
                    auto* h_kv_pin = static_cast<std::uint8_t*>(stg.h_kv_bounce_pinned);
                    for (std::size_t i = 0; i < cnt; ++i) {
                        if (hiradix_pending_copy_[base + i] == 0U) continue;
                        for (std::uint32_t ll = 0; ll < nl; ++ll) {
                            const std::uint32_t gl = stg.layer_start + ll;
                            const std::uint8_t* src = tiered_kv_.mgr.restored_global_layer_ptr(
                                static_cast<std::uint32_t>(i), gl);
                            if (!src) {
                                rollback_from(base);
                                return core::Status::InternalError(
                                    "Missing batched restore staging layer during HiRadix promote");
                            }
                            std::memcpy(h_kv_pin +
                                            (i * static_cast<std::size_t>(nl) + ll) * pair_b,
                                        src, pair_b);
                        }
                    }
                    for (std::size_t i = 0; i < cnt; ++i) {
                        if (hiradix_pending_copy_[base + i] == 0U) continue;
                        const std::uint32_t slot = hiradix_pending_slot_[base + i];
                        for (std::uint32_t ll = 0; ll < nl; ++ll) {
                            const std::size_t idx =
                                static_cast<std::size_t>(ll) * stg.arena_kv_slots_per_layer + slot;
                            const std::int32_t h = stg.arena_kv_handles[idx];
                            if (h < 0) {
                                rollback_from(base);
                                return core::Status::InternalError(
                                    "Missing Arena KV handle during HiRadix promote");
                            }
                            const std::uint64_t arena_off =
                                stg.arena.kv_block_offset_bytes(static_cast<std::uint32_t>(h));
                            cudaMemcpyAsync(
                                stg.d_arena + arena_off,
                                h_kv_pin + (i * static_cast<std::size_t>(nl) + ll) * pair_b,
                                pair_b, cudaMemcpyHostToDevice, stg.ctx.dma_stream);
                        }
                    }
                    if (!sync_dma_to_compute(stg).ok() ||
                        cudaStreamSynchronize(stg.ctx.dma_stream) != cudaSuccess) {
                        rollback_from(base);
                        return core::Status::InternalError("CUDA HiRadix promote H2D sync failed");
                    }
                }
            }
            for (std::size_t i = 0; i < cnt; ++i) {
                tiered_kv_.mgr.register_tier0_block_global(
                    hiradix_pending_phys_[base + i],
                    static_cast<std::int32_t>(hiradix_pending_slot_[base + i]), step);
            }
        }
        hiradix_pending_phys_.clear();
        hiradix_pending_slot_.clear();
        hiradix_pending_copy_.clear();
        return core::Status::Ok();
    }

    void hiradix_free_phys(std::uint32_t phys) noexcept {
        if (!hiradix_active_ || phys >= phys_to_slot_.size() || stages_.empty()) {
            return;
        }
        const std::int32_t slot = phys_to_slot_[phys];
        if (slot >= 0) {
            free_slot_all_stages(slot);
            phys_to_slot_[phys] = -1;
            slot_to_phys_[static_cast<std::size_t>(slot)] = -1;
            tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] = slot;
        }
        tiered_kv_.mgr.release_block_global(phys);
    }

    core::Status hiradix_ensure_step(const std::int32_t* block_table,
                                     const std::int32_t* positions,
                                     const std::int32_t* token_seq_slots,
                                     std::uint32_t num_tokens,
                                     std::uint32_t block_size,
                                     std::uint32_t max_blocks_per_seq,
                                     bool& out_dirty) {
        out_dirty = false;
        if (stages_.empty() || !block_table || !positions || !token_seq_slots ||
            block_size == 0U || max_blocks_per_seq > kv_plan_.max_blocks_per_seq) {
            return core::Status::InvalidArgument("Invalid HiRadix block table");
        }
        const std::uint32_t num_phys = kv_plan_.num_blocks;
        const std::uint32_t rows = tiered_kv_.cfg.max_seqs;
        std::fill(hiradix_pinned_tmp_.begin(), hiradix_pinned_tmp_.end(), 0U);
        for (std::uint32_t seq = 0; seq < rows; ++seq) {
            const std::int32_t* row =
                block_table + static_cast<std::size_t>(seq) * max_blocks_per_seq;
            for (std::uint32_t lb = 0; lb < max_blocks_per_seq; ++lb) {
                const std::int32_t p = row[lb];
                if (p >= 0 && static_cast<std::uint32_t>(p) < num_phys) {
                    hiradix_pinned_tmp_[static_cast<std::size_t>(p)] = 1U;
                }
            }
        }
        std::fill(hiradix_max_lb_tmp_.begin(), hiradix_max_lb_tmp_.end(), -1);
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            const std::uint32_t seq = static_cast<std::uint32_t>(token_seq_slots[t]);
            if (seq >= rows || positions[t] < 0) continue;
            const std::int32_t lb = positions[t] / static_cast<std::int32_t>(block_size);
            if (lb > hiradix_max_lb_tmp_[seq]) hiradix_max_lb_tmp_[seq] = lb;
        }
        const std::uint64_t step = tiered_kv_.step_id;
        hiradix_pending_phys_.clear();
        hiradix_pending_slot_.clear();
        hiradix_pending_copy_.clear();
        // Collect missing blocks across active sequences first (dedup via -2 sentinel).
        for (std::uint32_t seq = 0; seq < rows; ++seq) {
            const std::int32_t max_lb = hiradix_max_lb_tmp_[seq];
            if (max_lb < 0) continue;
            const std::int32_t* row =
                block_table + static_cast<std::size_t>(seq) * max_blocks_per_seq;
            for (std::int32_t lb = 0;
                 lb <= max_lb && lb < static_cast<std::int32_t>(max_blocks_per_seq); ++lb) {
                const std::int32_t p = row[lb];
                if (p < 0) continue;
                const std::uint32_t phys = static_cast<std::uint32_t>(p);
                if (phys >= num_phys) {
                    return core::Status::InvalidArgument("HiRadix physical block out of range");
                }
                if (phys_to_slot_[phys] < 0 && phys_to_slot_[phys] != -2) {
                    phys_to_slot_[phys] = -2;
                    hiradix_pending_phys_.push_back(phys);
                }
                phys_last_step_[phys] = step;
            }
        }
        const std::size_t missing_total = hiradix_pending_phys_.size();
        hiradix_pending_slot_.reserve(missing_total);
        hiradix_pending_copy_.reserve(missing_total);
        auto rollback_assigned = [&](std::size_t assigned) {
            for (std::size_t i = 0; i < assigned; ++i) {
                const std::uint32_t phys = hiradix_pending_phys_[i];
                const std::uint32_t slot = hiradix_pending_slot_[i];
                free_slot_all_stages(static_cast<std::int32_t>(slot));
                if (phys_to_slot_[phys] == static_cast<std::int32_t>(slot)) {
                    phys_to_slot_[phys] = -1;
                }
                if (slot_to_phys_[slot] == static_cast<std::int32_t>(phys)) {
                    slot_to_phys_[slot] = -1;
                }
                tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] =
                    static_cast<std::int32_t>(slot);
            }
            for (std::size_t i = assigned; i < missing_total; ++i) {
                const std::uint32_t phys = hiradix_pending_phys_[i];
                if (phys_to_slot_[phys] == -2) phys_to_slot_[phys] = -1;
            }
            hiradix_pending_phys_.clear();
            hiradix_pending_slot_.clear();
            hiradix_pending_copy_.clear();
        };
        for (std::size_t idx = 0; idx < missing_total; ++idx) {
            if (tiered_kv_.free_phys_top == 0U) {
                const std::uint32_t rem =
                    static_cast<std::uint32_t>(missing_total - idx);
                if (auto st = hiradix_demote_victims_batch(
                        std::min<std::uint32_t>(
                            rem, core::KvTierManager::kGlobalOffloadBatchBlocks),
                        step);
                    !st.ok()) {
                    rollback_assigned(idx);
                    return st;
                }
            }
            if (tiered_kv_.free_phys_top == 0U) {
                rollback_assigned(idx);
                return core::Status::NotSupported(
                    "Tier-0 VRAM KV full with no evictable HiRadix block");
            }
            const std::uint32_t slot = static_cast<std::uint32_t>(
                tiered_kv_.free_phys_stack[--tiered_kv_.free_phys_top]);
            if (auto st = alloc_slot_all_stages(static_cast<std::int32_t>(slot)); !st.ok()) {
                tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] =
                    static_cast<std::int32_t>(slot);
                rollback_assigned(idx);
                return st;
            }
            const std::uint32_t phys = hiradix_pending_phys_[idx];
            const core::KvResidencyTier tier = tiered_kv_.mgr.block_tier_global(phys);
            const bool needs_copy = tier == core::KvResidencyTier::Tier1_Ram ||
                                    tier == core::KvResidencyTier::Tier2_Disk;
            phys_to_slot_[phys] = static_cast<std::int32_t>(slot);
            slot_to_phys_[slot] = static_cast<std::int32_t>(phys);
            hiradix_pending_slot_.push_back(slot);
            hiradix_pending_copy_.push_back(needs_copy ? 1U : 0U);
            out_dirty = true;
        }
        if (auto st = hiradix_restore_pending(step); !st.ok()) return st;
        const std::size_t table_elems =
            static_cast<std::size_t>(rows) * max_blocks_per_seq;
        for (std::size_t i = 0; i < table_elems; ++i) {
            const std::int32_t p = block_table[i];
            std::int32_t slot = -1;
            if (p >= 0 && static_cast<std::uint32_t>(p) < num_phys) {
                slot = phys_to_slot_[static_cast<std::size_t>(p)];
            }
            tiered_kv_.append_block_table[i] = slot;
        }
        return core::Status::Ok();
    }

    core::Status offload_phys_block_to_kv_tier(std::uint32_t seq_slot,
                                               std::uint32_t lb,
                                               std::int32_t phys_slot) {
        if (stages_.empty()) {
            return core::Status::InternalError("No stage available for KV tier offload");
        }
        const std::size_t half_b = kv_plan_.k_block_bytes;
        const std::size_t pair_b = kv_plan_.kv_pair_block_bytes();
        for (auto& sp : stages_) {
            auto& stg = *sp;
            const std::uint32_t nl = stg.layer_count();
            if (nl == 0U) continue;
            cuda::ScopedCudaDevice dev_guard(stg.device_id);
            if (!dev_guard.ok()) {
                return core::Status::InternalError(
                    "ScopedCudaDevice failed in offload_phys_block_to_kv_tier");
            }
            if (auto st = sync_compute_to_dma(stg); !st.ok()) {
                return st;
            }
            auto* h_kv_pin = static_cast<std::uint8_t*>(stg.h_kv_bounce_pinned);
            for (std::uint32_t ll = 0; ll < nl; ++ll) {
                const std::size_t idx =
                    static_cast<std::size_t>(ll) * stg.arena_kv_slots_per_layer +
                    static_cast<std::uint32_t>(phys_slot);
                const std::int32_t h = stg.arena_kv_handles[idx];
                if (h < 0) {
                    return core::Status::InternalError("Missing Arena KV handle during offload");
                }
                const std::uint64_t arena_off =
                    stg.arena.kv_block_offset_bytes(static_cast<std::uint32_t>(h));
                cudaMemcpyAsync(h_kv_pin + static_cast<std::size_t>(ll) * pair_b,
                                stg.d_arena + arena_off, pair_b, cudaMemcpyDeviceToHost,
                                stg.ctx.dma_stream);
                const std::uint32_t gl = stg.layer_start + ll;
                tiered_kv_.k_ptrs_tmp[gl] = h_kv_pin + static_cast<std::size_t>(ll) * pair_b;
                tiered_kv_.v_ptrs_tmp[gl] =
                    h_kv_pin + static_cast<std::size_t>(ll) * pair_b + half_b;
            }
            if (cudaStreamSynchronize(stg.ctx.dma_stream) != cudaSuccess) {
                return core::Status::InternalError("CUDA KV D2H offload sync failed");
            }
        }
        auto st = tiered_kv_.mgr.offload_block_from_tier0(
            seq_slot, lb, tiered_kv_.k_ptrs_tmp.data(), tiered_kv_.v_ptrs_tmp.data(),
            tiered_kv_.step_id);
        if (!st.ok()) {
            return st;
        }
        auto& stg0 = *stages_[0];
        if (stages_.size() == 1U && stg0.d_page_meta &&
            tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8) {
            cuda::ScopedCudaDevice dev_guard(stg0.device_id);
            const std::size_t mb = stg0.d_page_meta_stride;
            const std::size_t uid =
                static_cast<std::size_t>(seq_slot) * tiered_kv_.cfg.max_blocks_per_seq + lb;
            auto* h_meta_stg =
                static_cast<std::uint8_t*>(stg0.h_kv_bounce_pinned) + stg0.h_meta_offload_offset;
            for (std::uint32_t l = 0; l < kv_layers(); ++l) {
                const std::uint8_t* src_m =
                    tiered_kv_.mgr.layer_page_meta_ptr(l) + uid * mb;
                std::memcpy(h_meta_stg + static_cast<std::size_t>(l) * mb, src_m, mb);
                const std::size_t dst_off =
                    (static_cast<std::size_t>(l) * stg0.d_page_meta_total_uids + uid) * mb;
                cudaMemcpyAsync(stg0.d_page_meta + dst_off,
                                h_meta_stg + static_cast<std::size_t>(l) * mb, mb,
                                cudaMemcpyHostToDevice, stg0.ctx.compute_stream);
            }
        }
        return core::Status::Ok();
    }

    void arena_reset_stage_kv(CudaGpuStage& s) noexcept {
        const std::uint32_t clear_limit =
            tiered_kv_.active
                ? std::min(tiered_kv_.tier0_pool_slots, s.arena_kv_slots_per_layer)
                : s.arena_kv_slots_per_layer;
        auto* off_ptr = s.h_meta_pinned
                            ? reinterpret_cast<std::uint32_t*>(
                                  s.meta_host_ptr(s.meta_layout.arena_kv_off256_off))
                            : nullptr;
        const std::uint32_t nlayers = s.layer_count();
        for (std::uint32_t l = 0; l < nlayers; ++l) {
            for (std::uint32_t b = 0; b < clear_limit; ++b) {
                const std::size_t idx =
                    static_cast<std::size_t>(l) * s.arena_kv_slots_per_layer + b;
                if (idx < s.arena_kv_handles.size() && s.arena_kv_handles[idx] >= 0) {
                    s.arena.free_kv_block(static_cast<std::uint32_t>(s.arena_kv_handles[idx]));
                    s.arena_kv_handles[idx] = -1;
                    if (off_ptr) {
                        off_ptr[idx] = 0U;
                    }
                }
            }
        }
        std::fill(s.phys_blk_refcnt.begin(), s.phys_blk_refcnt.end(), 0);
        std::fill(s.slot_bound_highwater.begin(), s.slot_bound_highwater.end(), 0U);
        std::fill(s.slot_bound_blocks.begin(), s.slot_bound_blocks.end(), -1);
        s.host_kv_k_base = nullptr;
        s.host_kv_v_base = nullptr;
        s.host_kv_latched = false;
        s.kv_meta_copied_this_step = false;
    }

    void arena_reset_all_kv() noexcept {
        for (auto& sp : stages_) {
            arena_reset_stage_kv(*sp);
        }
        if (tiered_kv_.active) {
            tiered_kv_.reset_all_sequences();
        }
        if (hiradix_active_) {
            std::fill(phys_to_slot_.begin(), phys_to_slot_.end(), -1);
            std::fill(slot_to_phys_.begin(), slot_to_phys_.end(), -1);
            std::fill(phys_last_step_.begin(), phys_last_step_.end(), 0ULL);
        }
    }

    void retain_kv_blocks(const std::int32_t* phys_blocks, std::uint32_t count) noexcept override {
        if (!phys_blocks || tiered_kv_.active) {
            return;
        }
        for (auto& sp : stages_) {
            auto& s = *sp;
            for (std::uint32_t i = 0; i < count; ++i) {
                const std::int32_t blk = phys_blocks[i];
                if (blk >= 0 && static_cast<std::size_t>(blk) < s.phys_blk_refcnt.size()) {
                    ++s.phys_blk_refcnt[static_cast<std::size_t>(blk)];
                }
            }
        }
    }

    void release_kv_blocks(const std::int32_t* phys_blocks, std::uint32_t count) noexcept override {
        if (!phys_blocks) {
            return;
        }
        if (hiradix_active_) {
            for (std::uint32_t i = 0; i < count; ++i) {
                if (phys_blocks[i] >= 0) {
                    hiradix_free_phys(static_cast<std::uint32_t>(phys_blocks[i]));
                }
            }
            return;
        }
        if (tiered_kv_.active) {
            return;
        }
        for (auto& sp : stages_) {
            auto& s = *sp;
            for (std::uint32_t i = 0; i < count; ++i) {
                const std::int32_t blk = phys_blocks[i];
                if (blk >= 0 && static_cast<std::size_t>(blk) < s.phys_blk_refcnt.size()) {
                    auto& rc = s.phys_blk_refcnt[static_cast<std::size_t>(blk)];
                    if (rc > 0) {
                        --rc;
                    }
                    if (rc == 0) {
                        s.free_phys_block_arena_handles(blk);
                    }
                }
            }
        }
    }

    void rollback_kv_sequence(std::uint32_t seq_slot, std::uint32_t total_tokens) noexcept override {
        if (seq_slot >= kv_plan_.max_seqs) return;
        for (auto& sp : stages_) {
            auto& s = *sp;
            cuda::ScopedCudaDevice dev_guard(s.device_id);
            if (!dev_guard.ok()) continue;
            // All tentative attention writes finish before arena handles can be recycled.
            if (s.ctx.compute_stream &&
                cudaStreamSynchronize(s.ctx.compute_stream) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            unpin_step_pages(s);
            if (hiradix_active_) {
                // Engine kv_allocator already released zero-ref blocks through release_kv_blocks.
            } else if (stages_.size() == 1U && tiered_kv_.active) {
                tiered_kv_.rollback_sequence(seq_slot, total_tokens, [&s](std::int32_t phys) {
                    s.free_phys_block_arena_handles(phys);
                });
            } else if (!s.slot_bound_blocks.empty()) {
                const std::uint32_t keep = static_cast<std::uint32_t>(
                    (static_cast<std::uint64_t>(total_tokens) + kv_plan_.block_size - 1U) /
                    kv_plan_.block_size);
                const std::size_t row =
                    static_cast<std::size_t>(seq_slot) * kv_plan_.max_blocks_per_seq;
                const std::uint32_t end = s.slot_bound_highwater[seq_slot];
                for (std::uint32_t lb = keep; lb < end; ++lb) {
                    const std::int32_t phys = s.slot_bound_blocks[row + lb];
                    if (phys < 0) continue;
                    s.slot_bound_blocks[row + lb] = -1;
                    if (static_cast<std::size_t>(phys) < s.phys_blk_refcnt.size()) {
                        auto& rc = s.phys_blk_refcnt[static_cast<std::size_t>(phys)];
                        if (rc > 0) --rc;
                        if (rc == 0) {
                            s.free_phys_block_arena_handles(phys);
                        }
                    } else {
                        s.free_phys_block_arena_handles(phys);
                    }
                }
                s.slot_bound_highwater[seq_slot] = std::min(keep, end);
            }
            if (s.h_meta_pinned) {
                auto* seq_lens =
                    reinterpret_cast<std::int32_t*>(s.meta_host_ptr(s.meta_layout.seq_lens_off));
                seq_lens[seq_slot] = static_cast<std::int32_t>(total_tokens);
            }
            s.kv_meta_copied_this_step = false;
        }
    }

    void unbind_kv_sequence_slot(std::uint32_t seq_slot) noexcept override {
        if (hiradix_active_) {
            return; // Radix-shared payloads remain tracked by physical block ID.
        }
        if (seq_slot < kv_plan_.max_seqs) {
            if (stages_.size() == 1U && tiered_kv_.active) {
                auto& s0 = *stages_[0];
                tiered_kv_.free_sequence(seq_slot, [&s0](std::int32_t phys) {
                    s0.free_phys_block_arena_handles(phys);
                });
                return;
            }
            for (auto& sp : stages_) {
                arena_free_slot_kv(*sp, seq_slot);
            }
        }
    }

    void drop_kv_block_phys(std::int32_t phys_blk) noexcept override {
        if (hiradix_active_ && phys_blk >= 0) {
            hiradix_free_phys(static_cast<std::uint32_t>(phys_blk));
        }
    }

    void rebind_kv_block(std::uint32_t seq_slot,
                         std::uint32_t lb,
                         std::int32_t new_phys_blk) noexcept override {
        if (tiered_kv_.active || seq_slot >= kv_plan_.max_seqs ||
            lb >= kv_plan_.max_blocks_per_seq) {
            return;
        }
        const std::size_t slot_idx =
            static_cast<std::size_t>(seq_slot) * kv_plan_.max_blocks_per_seq + lb;
        for (auto& sp : stages_) {
            auto& s = *sp;
            if (slot_idx >= s.slot_bound_blocks.size()) continue;
            const std::int32_t old_blk = s.slot_bound_blocks[slot_idx];
            if (old_blk == new_phys_blk) {
                continue;
            }
            if (old_blk >= 0 && static_cast<std::size_t>(old_blk) < s.phys_blk_refcnt.size()) {
                auto& rc = s.phys_blk_refcnt[static_cast<std::size_t>(old_blk)];
                if (rc > 0) {
                    --rc;
                }
                if (rc == 0) {
                    s.free_phys_block_arena_handles(old_blk);
                }
            }
            if (new_phys_blk >= 0 &&
                static_cast<std::size_t>(new_phys_blk) < s.phys_blk_refcnt.size()) {
                ++s.phys_blk_refcnt[static_cast<std::size_t>(new_phys_blk)];
            }
            s.slot_bound_blocks[slot_idx] = new_phys_blk;
            if (new_phys_blk >= 0) {
                s.slot_bound_highwater[seq_slot] =
                    std::max(s.slot_bound_highwater[seq_slot], lb + 1U);
            }
        }
    }

    void arena_free_slot_kv(CudaGpuStage& s, std::uint32_t slot) noexcept {
        if (hiradix_active_) {
            return;
        }
        if (stages_.size() == 1U && tiered_kv_.active) {
            tiered_kv_.free_sequence(slot, [&s](std::int32_t phys) {
                s.free_phys_block_arena_handles(phys);
            });
            return;
        }
        if (s.slot_bound_blocks.empty()) {
            return;
        }
        const std::size_t row_off = static_cast<std::size_t>(slot) * kv_plan_.max_blocks_per_seq;
        for (std::uint32_t lb = 0; lb < kv_plan_.max_blocks_per_seq; ++lb) {
            const std::int32_t blk = s.slot_bound_blocks[row_off + lb];
            if (blk >= 0) {
                s.slot_bound_blocks[row_off + lb] = -1;
                if (static_cast<std::size_t>(blk) < s.phys_blk_refcnt.size()) {
                    auto& rc = s.phys_blk_refcnt[static_cast<std::size_t>(blk)];
                    if (rc > 0) {
                        --rc;
                    }
                    if (rc == 0) {
                        s.free_phys_block_arena_handles(blk);
                    }
                } else {
                    s.free_phys_block_arena_handles(blk);
                }
            }
        }
        s.slot_bound_highwater[slot] = 0U;
    }

    core::Status ensure_arena_kv_for_step(CudaGpuStage& s,
                                          const void* kv_cache_k_ptr,
                                          const void* kv_cache_v_ptr,
                                          const std::int32_t* positions,
                                          const std::int32_t* token_seq_slots,
                                          const std::int32_t* block_table,
                                          std::uint32_t num_tokens,
                                          std::uint32_t block_size,
                                          std::uint32_t max_blocks_per_seq,
                                          bool& out_dirty) {
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok()) {
            return core::Status::InternalError(
                "ScopedCudaDevice failed in ensure_arena_kv_for_step");
        }
        out_dirty = false;
        if (s.stage_idx == 0) {
            if (!s.host_kv_latched || kv_cache_k_ptr != s.host_kv_k_base ||
                kv_cache_v_ptr != s.host_kv_v_base) {
                if (stages_.size() == 1U || hiradix_active_) {
                    arena_reset_all_kv();
                } else {
                    arena_reset_stage_kv(s);
                }
                s.host_kv_k_base = static_cast<const std::uint8_t*>(kv_cache_k_ptr);
                s.host_kv_v_base = static_cast<const std::uint8_t*>(kv_cache_v_ptr);
                s.host_kv_latched = true;
                out_dirty = true;
            }
        } else {
            if (!s.host_kv_latched || kv_cache_k_ptr != s.host_kv_k_base ||
                kv_cache_v_ptr != s.host_kv_v_base) {
                if (!hiradix_active_) {
                    arena_reset_stage_kv(s);
                }
                s.host_kv_k_base = static_cast<const std::uint8_t*>(kv_cache_k_ptr);
                s.host_kv_v_base = static_cast<const std::uint8_t*>(kv_cache_v_ptr);
                s.host_kv_latched = true;
                out_dirty = true;
            }
        }
        if (hiradix_active_) {
            if (s.stage_idx == 0) {
                hiradix_dirty_this_step_ = false;
                auto st = hiradix_ensure_step(block_table, positions, token_seq_slots, num_tokens,
                                              block_size, max_blocks_per_seq,
                                              hiradix_dirty_this_step_);
                if (hiradix_dirty_this_step_) out_dirty = true;
                return st;
            }
            if (hiradix_dirty_this_step_) out_dirty = true;
            return core::Status::Ok();
        }
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            if (positions[t] == 0) {
                arena_free_slot_kv(s, static_cast<std::uint32_t>(token_seq_slots[t]));
                out_dirty = true;
            }
        }
        if (stages_.size() == 1U && tiered_kv_.active) {
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
                const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
                const std::uint32_t lb = pos / block_size;
                if (lb >= tiered_kv_.cfg.max_blocks_per_seq) {
                    return core::Status::InvalidArgument("Logical KV block exceeds max_blocks_per_seq");
                }
                const std::size_t row =
                    static_cast<std::size_t>(slot) * tiered_kv_.cfg.max_blocks_per_seq;
                std::int32_t phys = tiered_kv_.logical_to_phys[row + lb];
                if (phys < 0) {
                    bool need_evict = (tiered_kv_.free_phys_top == 0);
                    if (!need_evict) {
                        phys = tiered_kv_.free_phys_stack[--tiered_kv_.free_phys_top];
                        if (!s.alloc_phys_block_arena_handles(phys).ok()) {
                            tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] = phys;
                            phys = -1;
                            need_evict = true;
                        }
                    }
                    if (need_evict) {
                        const std::int32_t victim_lb =
                            tiered_kv_.mgr.select_eviction_victim_block(slot, lb + 1U);
                        if (victim_lb < 0) {
                            return core::Status::NotSupported(
                                "Tier-0 VRAM KV full with no unpinned eviction victim");
                        }
                        const std::int32_t vphys = tiered_kv_.logical_to_phys[row + victim_lb];
                        if (auto st = offload_phys_block_to_kv_tier(
                                slot, static_cast<std::uint32_t>(victim_lb), vphys);
                            !st.ok()) {
                            return st;
                        }
                        tiered_kv_.logical_to_phys[row + victim_lb] = -1;
                        tiered_kv_.append_block_table[row + victim_lb] = -1;
                        phys = vphys;
                    }
                    tiered_kv_.logical_to_phys[row + lb] = phys;
                    tiered_kv_.append_block_table[row + lb] = phys;
                    tiered_kv_.register_tier0_block(slot, lb, phys, tiered_kv_.step_id);
                    out_dirty = true;
                } else {
                    tiered_kv_.register_tier0_block(slot, lb, phys, tiered_kv_.step_id);
                }
            }
            if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8 &&
                tiered_kv_.has_offloaded_blocks() && num_tokens == 1U) {
                (void)tiered_kv_.mgr.submit_mode_b_speculative_prefetch(
                    static_cast<std::uint32_t>(token_seq_slots[0]), 0U);
            }
            return core::Status::Ok();
        }

        if (s.layer_count() == 0U || s.arena_kv_handles.empty()) {
            return core::Status::Ok();
        }

        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
            const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
            const std::uint32_t lb = pos / block_size;
            const std::int32_t logical_blk =
                block_table[static_cast<std::size_t>(slot) * max_blocks_per_seq + lb];
            if (logical_blk < 0 ||
                static_cast<std::uint32_t>(logical_blk) >= s.arena_kv_slots_per_layer) {
                return core::Status::InvalidArgument("Logical KV block index out of Arena bounds");
            }
            const std::size_t slot_idx =
                static_cast<std::size_t>(slot) * kv_plan_.max_blocks_per_seq + lb;
            const std::int32_t old_blk = s.slot_bound_blocks[slot_idx];
            if (old_blk != logical_blk) {
                if (old_blk >= 0 && static_cast<std::size_t>(old_blk) < s.phys_blk_refcnt.size()) {
                    auto& old_rc = s.phys_blk_refcnt[static_cast<std::size_t>(old_blk)];
                    if (old_rc > 0) {
                        --old_rc;
                    }
                    if (old_rc == 0) {
                        s.free_phys_block_arena_handles(old_blk);
                    }
                }
                if (s.arena_kv_handles[static_cast<std::uint32_t>(logical_blk)] < 0) {
                    if (auto st = s.alloc_phys_block_arena_handles(logical_blk); !st.ok()) {
                        return st;
                    }
                }
                ++s.phys_blk_refcnt[static_cast<std::size_t>(logical_blk)];
                s.slot_bound_blocks[slot_idx] = logical_blk;
                s.slot_bound_highwater[slot] = std::max(s.slot_bound_highwater[slot], lb + 1U);
                out_dirty = true;
            }
        }
        return core::Status::Ok();
    }

    bool resolve_kv_offsets(const void* k_ptr,
                            const void* v_ptr,
                            std::size_t& out_k_off,
                            std::size_t& out_v_off) const noexcept {
        if (stages_.empty()) {
            return false;
        }
        const auto& s = active_stage();
        if (!s.host_kv_latched || !s.d_arena) {
            return false;
        }
        const auto* ku8 = static_cast<const std::uint8_t*>(k_ptr);
        const auto* vu8 = static_cast<const std::uint8_t*>(v_ptr);
        if (ku8 < s.host_kv_k_base || vu8 < s.host_kv_v_base) {
            return false;
        }
        const std::size_t ko = static_cast<std::size_t>(ku8 - s.host_kv_k_base);
        const std::size_t vo = static_cast<std::size_t>(vu8 - s.host_kv_v_base);
        const std::size_t max_sentinel = std::max<std::size_t>(
            static_cast<std::size_t>(cfg_.num_hidden_layers) * 64ULL, kv_plan_.total_kv_bytes / 2ULL);
        if (ko >= max_sentinel || vo >= max_sentinel) {
            return false;
        }
        out_k_off = ko;
        out_v_off = vo;
        return true;
    }

    void destroy_graphs() noexcept {
        for (auto& sp : stages_) {
            sp->destroy_graphs();
        }
    }

    void unpin_step_pages(CudaGpuStage& s) noexcept {
        for (std::uint32_t pid : s.pinned_arena_pages_this_step) {
            s.arena.unpin_page(pid);
        }
        s.pinned_arena_pages_this_step.clear();
    }

    void unpin_step_pages() noexcept {
        for (auto& sp : stages_) {
            unpin_step_pages(*sp);
        }
    }

    // ---------------------------------------------------------------------
    // Sprint 6J: GGUF MoE heterogeneous hot-expert slots + CPU integer SIMD cold path
    // ---------------------------------------------------------------------
    core::Status prepare_gguf_moe(const core::ModelConfig& cfg,
                                  const core::GgufModelLoader& loader,
                                  int* out_failed_stage = nullptr) {
        if (out_failed_stage) {
            *out_failed_stage = -1;
        }
        const std::uint32_t L = cfg.num_hidden_layers;
        const std::uint32_t E = cfg.num_experts;
        auto fill_proj = [&](const std::string& lname, const char* proj_name,
                             std::uint32_t in_f, std::uint32_t out_f,
                             GgufMoeProjMeta& out) -> core::Status {
            const std::string name =
                "model.layers." + lname + ".mlp.experts." + proj_name + ".weight";
            core::GgufTensorInfo info;
            auto res = loader.tensor_view(name, &info);
            if (!res.ok()) return res.status();
            if (info.n_dims != 3 || info.dims[0] != in_f || info.dims[1] != out_f ||
                info.dims[2] != E) {
                return core::Status::InvalidArgument("GGUF MoE tensor shape mismatch: " + name);
            }
            const std::size_t row_bytes = core::gguf_row_bytes(info.type, in_f);
            if (row_bytes == 0) {
                return core::Status::NotSupported(std::string("Unsupported GGUF MoE type ") +
                                                  core::ggml_type_name(info.type));
            }
            const std::uint32_t be = core::ggml_type_block_elems(info.type);
            const std::uint32_t bb = core::ggml_type_block_bytes(info.type);
            if (be == 0 || bb == 0) {
                return core::Status::NotSupported("Invalid GGUF MoE block layout");
            }
            out.type = info.type;
            out.in_features = in_f;
            out.out_features = out_f;
            out.block_elems = be;
            out.block_bytes = bb;
            out.row_stride_bytes = row_bytes;
            out.slice_bytes = row_bytes * static_cast<std::size_t>(out_f);
            out.host_base = res.value();
            if (static_cast<std::uint64_t>(info.byte_size) <
                static_cast<std::uint64_t>(out.slice_bytes) * E) {
                return core::Status::InvalidArgument("GGUF MoE packed tensor too small: " + name);
            }
            return core::Status::Ok();
        };

        for (std::size_t si = 0; si < stages_.size(); ++si) {
            auto& s = *stages_[si];
            const std::uint32_t nl = s.layer_count();
            if (nl == 0U) continue;
            cuda::ScopedCudaDevice dev_guard(s.device_id);
            if (!dev_guard.ok()) {
                return core::Status::InternalError(
                    "ScopedCudaDevice failed in prepare_gguf_moe");
            }
            auto fail_stage = [&](const core::Status& st) {
                if (out_failed_stage) {
                    *out_failed_stage = static_cast<int>(si);
                }
                return st;
            };

            s.gguf_moe_total_experts = nl * E;
            s.gguf_moe_layers.clear();
            s.gguf_moe_layers.resize(nl);
            s.gguf_moe_host_bytes = 0;
            std::size_t gate_max = 0, up_max = 0, down_max = 0;
            for (std::uint32_t l = s.layer_start; l < s.layer_end; ++l) {
                auto meta = std::make_unique<GgufMoeLayerMeta>();
                meta->layer = l;
                const std::string ls = std::to_string(l);
                if (auto st = fill_proj(ls, "gate_proj", cfg.hidden_size,
                                        cfg.moe_intermediate_size, meta->gate);
                    !st.ok()) {
                    return st;
                }
                if (auto st = fill_proj(ls, "up_proj", cfg.hidden_size,
                                        cfg.moe_intermediate_size, meta->up);
                    !st.ok()) {
                    return st;
                }
                if (auto st = fill_proj(ls, "down_proj", cfg.moe_intermediate_size,
                                        cfg.hidden_size, meta->down);
                    !st.ok()) {
                    return st;
                }
                gate_max = std::max(gate_max, meta->gate.slice_bytes);
                up_max = std::max(up_max, meta->up.slice_bytes);
                down_max = std::max(down_max, meta->down.slice_bytes);
                s.gguf_moe_host_bytes +=
                    static_cast<std::uint64_t>(meta->gate.slice_bytes + meta->up.slice_bytes +
                                               meta->down.slice_bytes) *
                    E;
                s.gguf_moe_layers[l - s.layer_start] = std::move(meta);
            }
            s.gguf_moe_gate_cap = align_up(gate_max, 256ULL);
            s.gguf_moe_up_cap = align_up(up_max, 256ULL);
            s.gguf_moe_down_cap = align_up(down_max, 256ULL);
            s.gguf_moe_gate_off = 0;
            s.gguf_moe_up_off = s.gguf_moe_gate_cap;
            s.gguf_moe_down_off = s.gguf_moe_up_off + s.gguf_moe_up_cap;
            s.gguf_moe_slot_stride = s.gguf_moe_down_off + s.gguf_moe_down_cap;

            s.moe_max_tokens = std::max<std::uint32_t>(8U, scratch_plan_.max_tokens);
            s.moe_fused_cap_k = std::max<std::uint32_t>(1U, cfg.num_experts_per_tok);
            const std::uint32_t scratch_rows = std::max(s.moe_max_tokens, s.moe_fused_cap_k);
            s.moe_max_pairs = s.moe_max_tokens * E;
            const std::size_t max_in_elems =
                static_cast<std::size_t>(scratch_rows) * cfg.hidden_size;
            const std::size_t max_inter_elems =
                static_cast<std::size_t>(scratch_rows) * cfg.moe_intermediate_size;
            const std::size_t xq_chunks =
                static_cast<std::size_t>(scratch_rows) *
                (std::max(cfg.hidden_size, cfg.moe_intermediate_size) / 32U);
            s.d_moe_gather_x = static_cast<std::uint8_t*>(
                s.alloc_device_bytes(max_in_elems * sizeof(std::uint16_t)));
            s.d_moe_xq = static_cast<cuda_kernels::CudaQ8Block*>(
                s.alloc_device_bytes(xq_chunks * sizeof(cuda_kernels::CudaQ8Block)));
            s.d_moe_gate = s.alloc_device_bytes(max_inter_elems * sizeof(std::uint16_t));
            s.d_moe_up = s.alloc_device_bytes(max_inter_elems * sizeof(std::uint16_t));
            s.d_moe_out = s.alloc_device_bytes(max_in_elems * sizeof(std::uint16_t));
            s.d_moe_pair_toks = static_cast<std::int32_t*>(
                s.alloc_device_bytes(static_cast<std::size_t>(s.moe_max_pairs) * sizeof(std::int32_t)));
            s.d_moe_pair_w = static_cast<float*>(
                s.alloc_device_bytes(static_cast<std::size_t>(s.moe_max_pairs) * sizeof(float)));
            if (!s.d_moe_gather_x || !s.d_moe_xq || !s.d_moe_gate || !s.d_moe_up || !s.d_moe_out ||
                !s.d_moe_pair_toks || !s.d_moe_pair_w) {
                return fail_stage(
                    core::Status::NotSupported("GGUF MoE scratch buffers exceed VRAM budget"));
            }
            if (!gguf_moe_hybrid_) continue;

            if (stages_.size() == 1U) {
                const std::uint32_t target_hot =
                    opts_.hot_expert_slots > 0U ? opts_.hot_expert_slots : s.hot_expert_slots;
                s.gguf_moe_hot_slots =
                    std::min<std::uint32_t>(target_hot, s.gguf_moe_total_experts);
            } else if (opts_.hot_expert_slots > 0U) {
                const std::uint32_t scaled =
                    std::max<std::uint32_t>(1U, (opts_.hot_expert_slots * nl + L - 1U) / L);
                s.gguf_moe_hot_slots =
                    (s.hot_expert_slots > 0U)
                        ? std::min<std::uint32_t>(std::min(scaled, s.hot_expert_slots),
                                                  s.gguf_moe_total_experts)
                        : std::min<std::uint32_t>(scaled, s.gguf_moe_total_experts);
            } else {
                s.gguf_moe_hot_slots =
                    std::min<std::uint32_t>(s.hot_expert_slots, s.gguf_moe_total_experts);
            }
            if (s.gguf_moe_hot_slots > 0U) {
                const std::size_t bytes =
                    static_cast<std::size_t>(s.gguf_moe_hot_slots) * s.gguf_moe_slot_stride;
                s.d_moe_hot = static_cast<std::uint8_t*>(s.alloc_device_bytes(bytes));
                if (!s.d_moe_hot) {
                    return fail_stage(core::Status::NotSupported(
                        "GGUF MoE hot-expert arena exceeds --vram-budget / safe_working_set_bytes"));
                }
                s.moe_slots.assign(s.gguf_moe_hot_slots, GgufMoeHotSlot{});
                for (auto& slot : s.moe_slots) {
                    if (cudaEventCreateWithFlags(&slot.ev, cudaEventDisableTiming) != cudaSuccess) {
                        return core::Status::InternalError(
                            "CUDA MoE hot-slot event create failed");
                    }
                }
            }
            s.moe_expert_slot.assign(s.gguf_moe_total_experts, -1);
            s.moe_promoting.assign(s.gguf_moe_total_experts, 0U);
            s.moe_heat.assign(s.gguf_moe_total_experts, 0.0f);
            s.moe_last_hit_step.assign(s.gguf_moe_total_experts, 0ULL);
            // Step 2B: Load-time hot-slot warmup (evenly across stage layers) so initial Prefill
            // immediately hits GPU resident experts instead of running 100% on CPU.
            if (s.gguf_moe_hot_slots > 0U && s.d_moe_hot != nullptr && nl > 0U) {
                std::uint32_t next_slot = 0U;
                const std::uint32_t per_layer_base = s.gguf_moe_hot_slots / nl;
                const std::uint32_t per_layer_rem = s.gguf_moe_hot_slots % nl;
                for (std::uint32_t ll = 0U; ll < nl && next_slot < s.gguf_moe_hot_slots; ++ll) {
                    const std::uint32_t quota = std::min<std::uint32_t>(
                        E, per_layer_base + (ll < per_layer_rem ? 1U : 0U));
                    const auto& meta = *s.gguf_moe_layers[ll];
                    for (std::uint32_t e = 0U; e < quota && next_slot < s.gguf_moe_hot_slots; ++e) {
                        const std::size_t key = static_cast<std::size_t>(ll) * E + e;
                        std::uint8_t* dst =
                            s.d_moe_hot + static_cast<std::size_t>(next_slot) * s.gguf_moe_slot_stride;
                        const std::uint8_t* gsrc =
                            meta.gate.host_base + static_cast<std::size_t>(e) * meta.gate.slice_bytes;
                        const std::uint8_t* usrc =
                            meta.up.host_base + static_cast<std::size_t>(e) * meta.up.slice_bytes;
                        const std::uint8_t* dsrc =
                            meta.down.host_base + static_cast<std::size_t>(e) * meta.down.slice_bytes;
                        if (cudaMemcpy(dst + s.gguf_moe_gate_off, gsrc, meta.gate.slice_bytes,
                                       cudaMemcpyHostToDevice) != cudaSuccess ||
                            cudaMemcpy(dst + s.gguf_moe_up_off, usrc, meta.up.slice_bytes,
                                       cudaMemcpyHostToDevice) != cudaSuccess ||
                            cudaMemcpy(dst + s.gguf_moe_down_off, dsrc, meta.down.slice_bytes,
                                       cudaMemcpyHostToDevice) != cudaSuccess) {
                            break;
                        }
                        auto& slot = s.moe_slots[next_slot];
                        slot.exp_key = static_cast<std::int32_t>(key);
                        slot.pending = false;
                        slot.ready = true;
                        slot.last_used_step = 0ULL;
                        slot.pin_step = 0ULL;
                        s.moe_expert_slot[key] = static_cast<std::int32_t>(next_slot);
                        s.moe_heat[key] = 1.0f;
                        ++next_slot;
                    }
                }
            }
            const std::size_t hptr_bytes =
                static_cast<std::size_t>(s.moe_fused_cap_k) * sizeof(const void*);
            s.d_moe_hot_gate_ptrs = static_cast<const void**>(s.alloc_device_bytes(hptr_bytes));
            s.d_moe_hot_up_ptrs = static_cast<const void**>(s.alloc_device_bytes(hptr_bytes));
            s.d_moe_hot_down_ptrs = static_cast<const void**>(s.alloc_device_bytes(hptr_bytes));
            s.h_moe_hot_gate_ptrs.reserve(s.moe_fused_cap_k);
            s.h_moe_hot_up_ptrs.reserve(s.moe_fused_cap_k);
            s.h_moe_hot_down_ptrs.reserve(s.moe_fused_cap_k);
            s.h_moe_hot_ids.reserve(s.moe_fused_cap_k);
            s.h_moe_hot_w.reserve(s.moe_fused_cap_k);
            if (cudaStreamCreateWithFlags(&s.moe_migrate_stream, cudaStreamNonBlocking) !=
                cudaSuccess) {
                return core::Status::InternalError("CUDA MoE migration stream create failed");
            }
            s.d_moe_cold_f16 = s.alloc_device_bytes(max_in_elems * sizeof(std::uint16_t));
            if (!s.d_moe_cold_f16) {
                return fail_stage(
                    core::Status::NotSupported("GGUF MoE cold staging exceeds VRAM budget"));
            }
            const std::size_t hidden_bytes =
                align_up(max_in_elems * sizeof(std::uint16_t), 256ULL);
            const std::size_t cold_f16_bytes = hidden_bytes;
            const std::size_t cold_acc_bytes = align_up(max_in_elems * sizeof(float), 256ULL);
            const std::size_t pinned_total = hidden_bytes + cold_f16_bytes + cold_acc_bytes;
            if (cudaHostAlloc(&s.h_moe_pinned_base, pinned_total, cudaHostAllocDefault) !=
                cudaSuccess) {
                return core::Status::InternalError("CUDA MoE pinned host staging failed");
            }
            auto* base = static_cast<std::uint8_t*>(s.h_moe_pinned_base);
            s.h_moe_hidden_pinned = base;
            s.h_moe_cold_f16_pinned = reinterpret_cast<std::uint16_t*>(base + hidden_bytes);
            s.h_moe_cold_accum = reinterpret_cast<float*>(base + hidden_bytes + cold_f16_bytes);
            s.moe_cpu_x.assign(static_cast<std::size_t>(8U) * cfg.hidden_size, 0.0f);
            s.moe_cpu_gate.assign(static_cast<std::size_t>(8U) * cfg.moe_intermediate_size, 0.0f);
            s.moe_cpu_up.assign(static_cast<std::size_t>(8U) * cfg.moe_intermediate_size, 0.0f);
            s.moe_cpu_out.assign(static_cast<std::size_t>(8U) * cfg.hidden_size, 0.0f);
        }

        if (!gguf_moe_hybrid_) return core::Status::Ok();

        moe_cpu_threads_ = opts_.cpu_threads_override;
        auto sys = pal::create_sys_probe();
        if (moe_cpu_threads_ == 0U && sys) {
            if (auto topo = sys->probe_cpu_topology(); topo.ok()) {
                const auto& t = topo.value();
                if (t.performance_cores > 0U && t.performance_cores <= t.physical_cores) {
                    moe_cpu_threads_ = t.performance_cores;
                } else if (t.physical_cores > 0U) {
                    moe_cpu_threads_ = t.physical_cores;
                } else {
                    moe_cpu_threads_ = std::max<std::uint32_t>(1U, t.logical_cores);
                }
            }
        }
        if (moe_cpu_threads_ == 0U) moe_cpu_threads_ = 1U;
        // Step 2B/2C: Default cap avoids 128-thread barrier storms across NUMA sockets.
        if (opts_.cpu_threads_override == 0U) {
            if (const char* env_t = std::getenv("WEFT_MOE_CPU_THREADS")) {
                const int parsed = std::atoi(env_t);
                if (parsed > 0 && parsed <= 256) {
                    moe_cpu_threads_ = static_cast<std::uint32_t>(parsed);
                }
            } else if (moe_cpu_threads_ > 16U) {
                moe_cpu_threads_ = 16U;
            }
        }
        if (!moe_cpu_team_) {
            moe_cpu_team_ =
                std::make_unique<detail::PersistentTeam>(moe_cpu_threads_, sys.get(), false);
        }
        return core::Status::Ok();
    }

    void poll_gguf_moe_migrations(CudaGpuStage& s) noexcept {
        if (!gguf_moe_hybrid_) return;
        for (std::uint32_t i = 0; i < s.moe_slots.size(); ++i) {
            auto& slot = s.moe_slots[i];
            if (!slot.pending || !slot.ev) continue;
            if (cudaEventQuery(slot.ev) == cudaSuccess) {
                slot.pending = false;
                slot.ready = true;
                if (slot.exp_key >= 0) {
                    s.moe_expert_slot[static_cast<std::size_t>(slot.exp_key)] =
                        static_cast<std::int32_t>(i);
                    s.moe_promoting[static_cast<std::size_t>(slot.exp_key)] = 0U;
                    ++s.moe_migrations;
                }
            }
        }
    }

    void maybe_promote_gguf_moe(CudaGpuStage& s,
                                const GgufMoeLayerMeta& meta,
                                std::uint32_t expert,
                                std::uint32_t& migrations_this_call) {
        if (!gguf_moe_hybrid_ || s.moe_slots.empty() || migrations_this_call >= 1U) return;
        if (s.moe_mig_budget_step != hetero_step_id_) {
            s.moe_mig_budget_step = hetero_step_id_;
            s.moe_mig_budget_used = 0U;
        }
        // Step 2B: Global per-step migration budget (<= 4 experts/token across stage)
        // prevents the 44-migrations/token stall seen during profiling.
        if (s.moe_mig_budget_used >= 4U) return;
        if (meta.layer < s.layer_start) return;
        const std::uint32_t local_layer = meta.layer - s.layer_start;
        const std::size_t key =
            static_cast<std::size_t>(local_layer) * cfg_.num_experts + expert;
        if (key >= s.moe_expert_slot.size()) return;
        if (s.moe_expert_slot[key] >= 0 || s.moe_promoting[key] != 0U) return;
        if (s.moe_heat[key] < 3.0f) return;
        std::int32_t best = -1;
        float best_heat = 1.0e30f;
        for (std::uint32_t i = 0; i < s.moe_slots.size(); ++i) {
            auto& slot = s.moe_slots[i];
            if (slot.pending) continue;
            if (slot.exp_key < 0) {
                best = static_cast<std::int32_t>(i);
                best_heat = -1.0f;
                break;
            }
            if (!slot.ready) continue;
            if (slot.last_used_step >= hetero_step_id_ || slot.pin_step >= hetero_step_id_) {
                continue;
            }
            const float vh = s.moe_heat[static_cast<std::size_t>(slot.exp_key)];
            if (vh < best_heat && vh < s.moe_heat[key] * 0.85f) {
                best_heat = vh;
                best = static_cast<std::int32_t>(i);
            }
        }
        if (best < 0) return;
        auto& slot = s.moe_slots[static_cast<std::size_t>(best)];
        if (slot.exp_key >= 0) {
            const std::size_t old_key = static_cast<std::size_t>(slot.exp_key);
            if (old_key < s.moe_expert_slot.size()) {
                s.moe_expert_slot[old_key] = -1;
                s.moe_heat[old_key] *= 0.5f;
            }
        }
        slot.exp_key = static_cast<std::int32_t>(key);
        slot.pending = true;
        slot.ready = false;
        slot.last_used_step = hetero_step_id_;
        slot.pin_step = hetero_step_id_;
        s.moe_promoting[key] = 1U;
        std::uint8_t* dst =
            s.d_moe_hot + static_cast<std::size_t>(best) * s.gguf_moe_slot_stride;
        const std::uint8_t* gsrc = meta.gate.host_base +
                                   static_cast<std::size_t>(expert) * meta.gate.slice_bytes;
        const std::uint8_t* usrc = meta.up.host_base +
                                   static_cast<std::size_t>(expert) * meta.up.slice_bytes;
        const std::uint8_t* dsrc = meta.down.host_base +
                                   static_cast<std::size_t>(expert) * meta.down.slice_bytes;
        cudaMemcpyAsync(dst + s.gguf_moe_gate_off, gsrc, meta.gate.slice_bytes,
                        cudaMemcpyHostToDevice, s.moe_migrate_stream);
        cudaMemcpyAsync(dst + s.gguf_moe_up_off, usrc, meta.up.slice_bytes,
                        cudaMemcpyHostToDevice, s.moe_migrate_stream);
        cudaMemcpyAsync(dst + s.gguf_moe_down_off, dsrc, meta.down.slice_bytes,
                        cudaMemcpyHostToDevice, s.moe_migrate_stream);
        cudaEventRecord(slot.ev, s.moe_migrate_stream);
        ++migrations_this_call;
        ++s.moe_mig_budget_used;
    }

    void cpu_moe_run_rows(const CpuGgufLinearWeight& w, const CpuQ8ActivationBuffer& qact,
                          float* out) {
        if (moe_cpu_team_ && moe_cpu_threads_ > 1U && w.out_features > 64U) {
            moe_cpu_team_->parallel_for(w.out_features, [&](std::size_t r0, std::size_t r1) {
                (void)cpu_gguf_linear_gemv_q8(w, qact, out, static_cast<std::uint32_t>(r0),
                                              static_cast<std::uint32_t>(r1));
            });
        } else {
            (void)cpu_gguf_linear_gemv_q8(w, qact, out, 0U, w.out_features);
        }
    }

    void cpu_moe_expert_eval_batch(CudaGpuStage& s,
                                   const GgufMoeLayerMeta& meta,
                                   const float* hidden_f32,
                                   const std::vector<GgufMoePair>& pairs,
                                   std::uint32_t start,
                                   std::uint32_t count,
                                   float* accum,
                                   std::uint32_t hidden_size,
                                   std::uint32_t moe_inter_size) {
        if (count == 0U) return;
        const std::uint32_t expert = pairs[start].expert;
        auto make_weight = [&](const GgufMoeProjMeta& p) {
            CpuGgufLinearWeight w;
            w.layout = core::QuantLinearLayout::GgufBlocks;
            w.type = p.type;
            w.in_features = p.in_features;
            w.out_features = p.out_features;
            w.row_stride_bytes = p.row_stride_bytes;
            w.data = p.host_base + static_cast<std::size_t>(expert) * p.slice_bytes;
            return w;
        };
        const CpuGgufLinearWeight gw = make_weight(meta.gate);
        const CpuGgufLinearWeight uw = make_weight(meta.up);
        const CpuGgufLinearWeight dw = make_weight(meta.down);
        for (std::uint32_t off = 0; off < count; off += 8U) {
            const std::uint32_t n = std::min<std::uint32_t>(8U, count - off);
            for (std::uint32_t i = 0; i < n; ++i) {
                const auto& pr = pairs[start + off + i];
                std::memcpy(s.moe_cpu_x.data() + static_cast<std::size_t>(i) * hidden_size,
                            hidden_f32 + static_cast<std::size_t>(pr.token) * hidden_size,
                            static_cast<std::size_t>(hidden_size) * sizeof(float));
            }
            prepare_cpu_q8_activation(s.moe_cpu_x.data(), n, hidden_size, moe_cpu_qact_);
            cpu_moe_run_rows(gw, moe_cpu_qact_, s.moe_cpu_gate.data());
            cpu_moe_run_rows(uw, moe_cpu_qact_, s.moe_cpu_up.data());
            const std::uint32_t inter_elems = n * moe_inter_size;
            for (std::uint32_t i = 0; i < inter_elems; ++i) {
                const float g = s.moe_cpu_gate[i];
                s.moe_cpu_gate[i] = (g / (1.0f + std::exp(-g))) * s.moe_cpu_up[i];
            }
            prepare_cpu_q8_activation(s.moe_cpu_gate.data(), n, moe_inter_size, moe_cpu_qact_);
            cpu_moe_run_rows(dw, moe_cpu_qact_, s.moe_cpu_out.data());
            for (std::uint32_t i = 0; i < n; ++i) {
                const auto& pr = pairs[start + off + i];
                float* dst = accum + static_cast<std::size_t>(pr.token) * hidden_size;
                const float* outrow = s.moe_cpu_out.data() +
                                      static_cast<std::size_t>(i) * hidden_size;
                for (std::uint32_t j = 0; j < hidden_size; ++j) {
                    dst[j] += pr.weight * outrow[j];
                }
            }
        }
    }

    core::Status moe_grouped_forward_gguf(
        CudaGpuStage& s,
        const std::vector<core::ExpertWeightsHandles>& experts,
        std::uint32_t num_tokens, std::uint32_t hidden_size, std::uint32_t moe_inter_size,
        std::uint32_t top_k, std::size_t h_off, std::size_t ids_off, std::size_t tw_off,
        std::size_t acc_off) {
        cuda::ScopedCudaDevice dev_guard(s.device_id);
        if (!dev_guard.ok()) {
            return abort_with(
                core::Status::InternalError("ScopedCudaDevice failed in moe_grouped_forward_gguf"));
        }
        const std::uint32_t total_slots = num_tokens * top_k;
        if (total_slots > s.moe_max_pairs || num_tokens > s.moe_max_tokens) {
            return abort_with(core::Status::InvalidArgument("GGUF MoE batch exceeds scratch capacity"));
        }
        const std::size_t x_bytes =
            static_cast<std::size_t>(num_tokens) * hidden_size * sizeof(std::uint16_t);
        auto& _mp = weft_moe_prof();
        const bool _pf = _mp.enabled;
        const bool _is_pre = (num_tokens > 1U);
        if (_pf) {
            _mp.cpu_threads = moe_cpu_threads_;
            _mp.is_hybrid = gguf_moe_hybrid_;
            _mp.total_layers_hint = std::max<std::uint64_t>(1ULL, cfg_.num_hidden_layers);
        }

        // Step 2A: Zero-sync full-VRAM Fused Grouped MoE Decode fast path (5 kernels/layer,
        // ZERO D2H sync, ZERO CPU sort, ZERO H2D upload, 100% deterministic, CUDA Graph safe).
        if (!gguf_moe_hybrid_ && num_tokens == 1U && top_k <= s.moe_fused_cap_k) {
            const GgufMoeLayerMeta* fmeta = nullptr;
            for (const auto& lm : s.gguf_moe_layers) {
                if (lm && lm->fused_decode_ready) {
                    const auto* e0 = static_cast<const CudaGgufLinearWeight*>(
                        experts[0].gate_proj.impl);
                    const auto* l0 = (lm->layer < handles_.layers.size() &&
                                      !handles_.layers[lm->layer].experts.empty())
                                         ? static_cast<const CudaGgufLinearWeight*>(
                                               handles_.layers[lm->layer].experts[0].gate_proj.impl)
                                         : nullptr;
                    if (e0 && l0 && e0->d_w == l0->d_w) {
                        fmeta = lm.get();
                        break;
                    }
                }
            }
            if (fmeta && fmeta->fused_decode_ready) {
                const double _t0 = _pf ? weft_now_ms() : 0.0;
                cuda_kernels::launch_quantize_x_q8(
                    s.d_scratch + h_off, s.d_moe_xq, 1U, hidden_size, s.ctx.compute_stream);
                cuda_kernels::CudaGgufMoeParams p_gu{};
                p_gu.in_features = hidden_size;
                p_gu.out_features = moe_inter_size;
                p_gu.active_k = top_k;
                p_gu.num_experts = cfg_.num_experts;
                p_gu.type = static_cast<std::uint32_t>(fmeta->gate.type);
                p_gu.row_stride_bytes = static_cast<std::uint32_t>(fmeta->gate.row_stride_bytes);
                p_gu.block_elems = fmeta->gate.block_elems;
                p_gu.block_bytes = fmeta->gate.block_bytes;
                cuda_kernels::launch_moe_fused_gate_up_silu_q8(
                    fmeta->d_gate_ptrs, fmeta->d_up_ptrs,
                    reinterpret_cast<const std::int32_t*>(s.d_scratch + ids_off),
                    s.d_moe_xq, s.d_moe_gate, p_gu, s.ctx.compute_stream);
                cuda_kernels::launch_quantize_x_q8(
                    s.d_moe_gate, s.d_moe_xq, top_k, moe_inter_size, s.ctx.compute_stream);
                cuda_kernels::CudaGgufMoeParams p_dn{};
                p_dn.in_features = moe_inter_size;
                p_dn.out_features = hidden_size;
                p_dn.active_k = top_k;
                p_dn.num_experts = cfg_.num_experts;
                p_dn.type = static_cast<std::uint32_t>(fmeta->down.type);
                p_dn.row_stride_bytes = static_cast<std::uint32_t>(fmeta->down.row_stride_bytes);
                p_dn.block_elems = fmeta->down.block_elems;
                p_dn.block_bytes = fmeta->down.block_bytes;
                cuda_kernels::launch_moe_grouped_down_q8(
                    fmeta->d_down_ptrs,
                    reinterpret_cast<const std::int32_t*>(s.d_scratch + ids_off),
                    s.d_moe_xq, s.d_moe_out, p_dn, s.ctx.compute_stream);
                cuda_kernels::launch_moe_weighted_reduce_deterministic_f16(
                    s.d_moe_out, reinterpret_cast<const float*>(s.d_scratch + tw_off),
                    s.d_scratch + acc_off, top_k, hidden_size, false, s.ctx.compute_stream);
                s.moe_hot_evals += top_k;
                s.moe_total_evals += top_k;
                if (_pf) {
                    _mp.fused_active = true;
                    _mp.decode_calls++;
                    _mp.d_hot_evals += top_k;
                    _mp.d_gpu_kernels += 5ULL;
                    _mp.d_total_ms += (weft_now_ms() - _t0);
                    _mp.d_gpu_ms += (weft_now_ms() - _t0);
                }
                return core::Status::Ok();
            }
        }

        const GgufMoeLayerMeta* hmeta = nullptr;
        if (gguf_moe_hybrid_) {
            hmeta = static_cast<const GgufMoeLayerMeta*>(experts[0].gate_proj.impl);
            if (!hmeta) {
                return abort_with(core::Status::InvalidArgument("Null GGUF MoE layer metadata"));
            }
        }
        const double _t0 = _pf ? weft_now_ms() : 0.0;
        poll_gguf_moe_migrations(s);
        const double _t_mig0 = _pf ? weft_now_ms() : 0.0;
        cudaMemsetAsync(s.d_scratch + acc_off, 0, x_bytes, s.ctx.compute_stream);
        s.moe_h_ids.resize(total_slots);
        s.moe_h_w.resize(total_slots);
        if (cudaMemcpyAsync(s.moe_h_ids.data(), s.d_scratch + ids_off,
                            static_cast<std::size_t>(total_slots) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, s.ctx.compute_stream) != cudaSuccess ||
            cudaMemcpyAsync(s.moe_h_w.data(), s.d_scratch + tw_off,
                            static_cast<std::size_t>(total_slots) * sizeof(float),
                            cudaMemcpyDeviceToHost, s.ctx.compute_stream) != cudaSuccess) {
            return abort_with(core::Status::InternalError("GGUF MoE topk copy failed"));
        }
        if (gguf_moe_hybrid_) {
            if (cudaMemcpyAsync(s.h_moe_hidden_pinned, s.d_scratch + h_off, x_bytes,
                                cudaMemcpyDeviceToHost, s.ctx.compute_stream) != cudaSuccess) {
                return abort_with(core::Status::InternalError("GGUF MoE hidden copy failed"));
            }
        }
        if (cudaStreamSynchronize(s.ctx.compute_stream) != cudaSuccess) {
            return abort_with(core::Status::InternalError("GGUF MoE router sync failed"));
        }
        const double _t_sync = _pf ? weft_now_ms() : 0.0;
        const std::uint32_t num_experts = cfg_.num_experts;
        s.moe_pairs.clear();
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::uint32_t idx = t * top_k + k;
                const std::int32_t e = s.moe_h_ids[idx];
                if (e < 0 || static_cast<std::uint32_t>(e) >= num_experts) {
                    return abort_with(core::Status::InvalidArgument("Invalid MoE expert id"));
                }
                s.moe_pairs.push_back(GgufMoePair{static_cast<std::uint32_t>(e), t, idx,
                                                  s.moe_h_w[idx]});
            }
        }
        std::sort(s.moe_pairs.begin(), s.moe_pairs.end(),
                  [](const GgufMoePair& a, const GgufMoePair& b) {
                      if (a.expert != b.expert) return a.expert < b.expert;
                      return a.ordinal < b.ordinal;
                  });
        s.moe_sorted_toks.resize(total_slots);
        s.moe_sorted_w.resize(total_slots);
        for (std::uint32_t i = 0; i < total_slots; ++i) {
            s.moe_sorted_toks[i] = static_cast<std::int32_t>(s.moe_pairs[i].token);
            s.moe_sorted_w[i] = s.moe_pairs[i].weight;
        }
        if (cudaMemcpyAsync(s.d_moe_pair_toks, s.moe_sorted_toks.data(),
                            static_cast<std::size_t>(total_slots) * sizeof(std::int32_t),
                            cudaMemcpyHostToDevice, s.ctx.compute_stream) != cudaSuccess ||
            cudaMemcpyAsync(s.d_moe_pair_w, s.moe_sorted_w.data(),
                            static_cast<std::size_t>(total_slots) * sizeof(float),
                            cudaMemcpyHostToDevice, s.ctx.compute_stream) != cudaSuccess) {
            return abort_with(core::Status::InternalError("GGUF MoE pair upload failed"));
        }
        if (gguf_moe_hybrid_) {
            const std::size_t elems = static_cast<std::size_t>(num_tokens) * hidden_size;
            s.h_moe_hidden_f32.resize(elems);
            const auto* src = static_cast<const std::uint16_t*>(s.h_moe_hidden_pinned);
            for (std::size_t i = 0; i < elems; ++i) {
                s.h_moe_hidden_f32[i] = core::gguf_fp16_to_f32(src[i]);
            }
            std::fill(s.h_moe_cold_accum, s.h_moe_cold_accum + elems, 0.0f);
        }
        auto make_params = [](std::uint32_t in_f, std::uint32_t out_f, std::uint32_t rows,
                              core::GgmlType type, std::uint32_t block_elems,
                              std::uint32_t block_bytes, std::size_t row_stride) {
            cuda_kernels::CudaGgufLinearParams p{};
            p.in_features = in_f;
            p.out_features = out_f;
            p.batch_rows = rows;
            p.type = static_cast<std::uint32_t>(type);
            p.has_bias = 0U;
            p.row_stride_bytes = static_cast<std::uint32_t>(row_stride);
            p.block_elems = block_elems;
            p.block_bytes = block_bytes;
            return p;
        };
        auto run_gpu_group = [&](std::uint32_t start, std::uint32_t cnt,
                                 std::uint32_t expert, std::uint32_t slot) {
            const void* gate_w = nullptr;
            const void* up_w = nullptr;
            const void* down_w = nullptr;
            cuda_kernels::CudaGgufLinearParams p_gate{};
            cuda_kernels::CudaGgufLinearParams p_up{};
            cuda_kernels::CudaGgufLinearParams p_dn{};
            if (gguf_moe_hybrid_) {
                const std::uint8_t* sb = s.d_moe_hot +
                                         static_cast<std::size_t>(slot) * s.gguf_moe_slot_stride;
                gate_w = sb + s.gguf_moe_gate_off;
                up_w = sb + s.gguf_moe_up_off;
                down_w = sb + s.gguf_moe_down_off;
                p_gate = make_params(hmeta->gate.in_features, hmeta->gate.out_features, cnt,
                                     hmeta->gate.type, hmeta->gate.block_elems,
                                     hmeta->gate.block_bytes, hmeta->gate.row_stride_bytes);
                p_up = make_params(hmeta->up.in_features, hmeta->up.out_features, cnt,
                                   hmeta->up.type, hmeta->up.block_elems,
                                   hmeta->up.block_bytes, hmeta->up.row_stride_bytes);
                p_dn = make_params(hmeta->down.in_features, hmeta->down.out_features, cnt,
                                   hmeta->down.type, hmeta->down.block_elems,
                                   hmeta->down.block_bytes, hmeta->down.row_stride_bytes);
            } else {
                if (expert >= experts.size()) {
                    return core::Status::InvalidArgument("GGUF MoE expert out of range");
                }
                const auto* gw = static_cast<const CudaGgufLinearWeight*>(
                    experts[expert].gate_proj.impl);
                const auto* uw = static_cast<const CudaGgufLinearWeight*>(
                    experts[expert].up_proj.impl);
                const auto* dw = static_cast<const CudaGgufLinearWeight*>(
                    experts[expert].down_proj.impl);
                if (!gw || !uw || !dw) {
                    return core::Status::InvalidArgument("Null GGUF MoE expert handle");
                }
                gate_w = gw->d_w;
                up_w = uw->d_w;
                down_w = dw->d_w;
                p_gate = make_params(gw->in_features, gw->out_features, cnt, gw->type,
                                     gw->block_elems, gw->block_bytes, gw->row_stride_bytes);
                p_up = make_params(uw->in_features, uw->out_features, cnt, uw->type,
                                   uw->block_elems, uw->block_bytes, uw->row_stride_bytes);
                p_dn = make_params(dw->in_features, dw->out_features, cnt, dw->type,
                                   dw->block_elems, dw->block_bytes, dw->row_stride_bytes);
            }
            cuda_kernels::launch_gather_rows_f16(
                s.d_scratch + h_off, s.d_moe_pair_toks + start, s.d_moe_gather_x, cnt,
                hidden_size, s.ctx.compute_stream);
            cuda_kernels::launch_quantize_x_q8(s.d_moe_gather_x, s.d_moe_xq, cnt, hidden_size,
                                               s.ctx.compute_stream);
            cuda_kernels::launch_linear_gguf_q8(gate_w, nullptr, s.d_moe_xq, s.d_moe_gate, p_gate,
                                                s.ctx.compute_stream);
            cuda_kernels::launch_linear_gguf_q8(up_w, nullptr, s.d_moe_xq, s.d_moe_up, p_up,
                                                s.ctx.compute_stream);
            cuda_kernels::launch_swiglu_f16(s.d_moe_gate, s.d_moe_up, s.d_moe_gate,
                                            cnt * moe_inter_size, s.ctx.compute_stream);
            cuda_kernels::launch_quantize_x_q8(s.d_moe_gate, s.d_moe_xq, cnt, moe_inter_size,
                                               s.ctx.compute_stream);
            cuda_kernels::launch_linear_gguf_q8(down_w, nullptr, s.d_moe_xq, s.d_moe_out, p_dn,
                                                s.ctx.compute_stream);
            cuda_kernels::launch_moe_scatter_weighted_add_f16(
                s.d_moe_out, s.d_moe_pair_w + start, s.d_moe_pair_toks + start,
                s.d_scratch + acc_off, cnt, hidden_size, s.ctx.compute_stream);
            return core::Status::Ok();
        };
        const double _t_sort = _pf ? weft_now_ms() : 0.0;
        double _mig_acc = 0.0;
        std::uint64_t _hot_c = 0, _cold_c = 0, _kern_c = 0;
        s.moe_cold_groups.clear();
        const bool can_hybrid_fused =
            gguf_moe_hybrid_ && num_tokens == 1U && top_k <= s.moe_fused_cap_k &&
            hmeta->gate.type == hmeta->up.type &&
            cuda_kernels::gguf_moe_fused_supported(static_cast<std::uint32_t>(hmeta->gate.type)) &&
            cuda_kernels::gguf_moe_fused_supported(static_cast<std::uint32_t>(hmeta->down.type)) &&
            s.d_moe_hot_gate_ptrs && s.d_moe_hot_up_ptrs && s.d_moe_hot_down_ptrs;
        if (can_hybrid_fused) {
            s.h_moe_hot_gate_ptrs.clear();
            s.h_moe_hot_up_ptrs.clear();
            s.h_moe_hot_down_ptrs.clear();
            s.h_moe_hot_ids.clear();
            s.h_moe_hot_w.clear();
        }
        std::uint32_t gstart = 0;
        std::uint32_t migrations_this_call = 0;
        while (gstart < total_slots) {
            const std::uint32_t expert = s.moe_pairs[gstart].expert;
            std::uint32_t gend = gstart + 1U;
            while (gend < total_slots && s.moe_pairs[gend].expert == expert) ++gend;
            const std::uint32_t cnt = gend - gstart;
            bool hot = true;
            std::uint32_t slot = 0U;
            if (gguf_moe_hybrid_) {
                const std::uint32_t local_layer = hmeta->layer - s.layer_start;
                const std::size_t key =
                    static_cast<std::size_t>(local_layer) * num_experts + expert;
                std::uint64_t last = s.moe_last_hit_step[key];
                float& heat = s.moe_heat[key];
                if (last != 0ULL && hetero_step_id_ > last) {
                    const std::uint64_t delta =
                        std::min<std::uint64_t>(hetero_step_id_ - last, 64ULL);
                    heat *= std::pow(0.98f, static_cast<float>(delta));
                }
                heat += static_cast<float>(cnt);
                s.moe_last_hit_step[key] = hetero_step_id_;
                const std::int32_t mapped = s.moe_expert_slot[key];
                hot = mapped >= 0 && static_cast<std::uint32_t>(mapped) < s.moe_slots.size() &&
                      s.moe_slots[static_cast<std::size_t>(mapped)].ready &&
                      !s.moe_slots[static_cast<std::size_t>(mapped)].pending;
                if (hot) {
                    slot = static_cast<std::uint32_t>(mapped);
                    s.moe_slots[slot].last_used_step = hetero_step_id_;
                    s.moe_slots[slot].pin_step = hetero_step_id_;
                    s.moe_hot_evals += cnt;
                    _hot_c += cnt;
                } else {
                    // Step 2B: Disable hot-slot migration during Prefill to prevent thrashing.
                    if (num_tokens == 1U) {
                        const double _tm0 = _pf ? weft_now_ms() : 0.0;
                        maybe_promote_gguf_moe(s, *hmeta, expert, migrations_this_call);
                        if (_pf) _mig_acc += (weft_now_ms() - _tm0);
                    }
                    s.moe_cold_groups.push_back(GgufMoeColdGroup{gstart, cnt, expert});
                    s.moe_cold_evals += cnt;
                    _cold_c += cnt;
                }
            } else {
                s.moe_hot_evals += cnt;
                _hot_c += cnt;
            }
            if (hot) {
                if (can_hybrid_fused) {
                    const std::uint8_t* sb =
                        s.d_moe_hot + static_cast<std::size_t>(slot) * s.gguf_moe_slot_stride;
                    const std::int32_t local_id =
                        static_cast<std::int32_t>(s.h_moe_hot_gate_ptrs.size());
                    s.h_moe_hot_gate_ptrs.push_back(sb + s.gguf_moe_gate_off);
                    s.h_moe_hot_up_ptrs.push_back(sb + s.gguf_moe_up_off);
                    s.h_moe_hot_down_ptrs.push_back(sb + s.gguf_moe_down_off);
                    s.h_moe_hot_ids.push_back(local_id);
                    s.h_moe_hot_w.push_back(s.moe_pairs[gstart].weight);
                } else {
                    _kern_c += 8ULL;
                    if (auto st = run_gpu_group(gstart, cnt, expert, slot); !st.ok()) {
                        return abort_with(st);
                    }
                }
            }
            gstart = gend;
        }
        if (can_hybrid_fused && !s.h_moe_hot_gate_ptrs.empty()) {
            const std::uint32_t hk = static_cast<std::uint32_t>(s.h_moe_hot_gate_ptrs.size());
            const std::size_t pb = static_cast<std::size_t>(hk) * sizeof(const void*);
            const std::size_t ib = static_cast<std::size_t>(hk) * sizeof(std::int32_t);
            const std::size_t wb = static_cast<std::size_t>(hk) * sizeof(float);
            (void)cudaMemcpyAsync(s.d_moe_hot_gate_ptrs, s.h_moe_hot_gate_ptrs.data(), pb,
                                  cudaMemcpyHostToDevice, s.ctx.compute_stream);
            (void)cudaMemcpyAsync(s.d_moe_hot_up_ptrs, s.h_moe_hot_up_ptrs.data(), pb,
                                  cudaMemcpyHostToDevice, s.ctx.compute_stream);
            (void)cudaMemcpyAsync(s.d_moe_hot_down_ptrs, s.h_moe_hot_down_ptrs.data(), pb,
                                  cudaMemcpyHostToDevice, s.ctx.compute_stream);
            (void)cudaMemcpyAsync(s.d_moe_pair_toks, s.h_moe_hot_ids.data(), ib,
                                  cudaMemcpyHostToDevice, s.ctx.compute_stream);
            (void)cudaMemcpyAsync(s.d_moe_pair_w, s.h_moe_hot_w.data(), wb,
                                  cudaMemcpyHostToDevice, s.ctx.compute_stream);
            cuda_kernels::launch_quantize_x_q8(
                s.d_scratch + h_off, s.d_moe_xq, 1U, hidden_size, s.ctx.compute_stream);
            cuda_kernels::CudaGgufMoeParams p_gu{};
            p_gu.in_features = hidden_size;
            p_gu.out_features = moe_inter_size;
            p_gu.active_k = hk;
            p_gu.num_experts = hk;
            p_gu.type = static_cast<std::uint32_t>(hmeta->gate.type);
            p_gu.row_stride_bytes = static_cast<std::uint32_t>(hmeta->gate.row_stride_bytes);
            p_gu.block_elems = hmeta->gate.block_elems;
            p_gu.block_bytes = hmeta->gate.block_bytes;
            cuda_kernels::launch_moe_fused_gate_up_silu_q8(
                s.d_moe_hot_gate_ptrs, s.d_moe_hot_up_ptrs, s.d_moe_pair_toks,
                s.d_moe_xq, s.d_moe_gate, p_gu, s.ctx.compute_stream);
            cuda_kernels::launch_quantize_x_q8(
                s.d_moe_gate, s.d_moe_xq, hk, moe_inter_size, s.ctx.compute_stream);
            cuda_kernels::CudaGgufMoeParams p_dn{};
            p_dn.in_features = moe_inter_size;
            p_dn.out_features = hidden_size;
            p_dn.active_k = hk;
            p_dn.num_experts = hk;
            p_dn.type = static_cast<std::uint32_t>(hmeta->down.type);
            p_dn.row_stride_bytes = static_cast<std::uint32_t>(hmeta->down.row_stride_bytes);
            p_dn.block_elems = hmeta->down.block_elems;
            p_dn.block_bytes = hmeta->down.block_bytes;
            cuda_kernels::launch_moe_grouped_down_q8(
                s.d_moe_hot_down_ptrs, s.d_moe_pair_toks,
                s.d_moe_xq, s.d_moe_out, p_dn, s.ctx.compute_stream);
            cuda_kernels::launch_moe_weighted_reduce_deterministic_f16(
                s.d_moe_out, s.d_moe_pair_w, s.d_scratch + acc_off, hk, hidden_size,
                false, s.ctx.compute_stream);
            _kern_c += 5ULL;
        }
        const double _t_gpu_launch = _pf ? weft_now_ms() : 0.0;
        s.moe_total_evals += total_slots;
        if (gguf_moe_hybrid_ && !s.moe_cold_groups.empty()) {
            const std::size_t elems = static_cast<std::size_t>(num_tokens) * hidden_size;
            // Step 2C: Flattened 2-barrier cold expert pool for Decode (num_tokens == 1U).
            if (num_tokens == 1U && moe_cpu_team_ && moe_cpu_threads_ > 1U) {
                const std::uint32_t C = static_cast<std::uint32_t>(s.moe_cold_groups.size());
                if (s.moe_cpu_gate.size() < static_cast<std::size_t>(C) * moe_inter_size) {
                    s.moe_cpu_gate.resize(static_cast<std::size_t>(C) * moe_inter_size);
                }
                if (s.moe_cpu_up.size() < static_cast<std::size_t>(C) * moe_inter_size) {
                    s.moe_cpu_up.resize(static_cast<std::size_t>(C) * moe_inter_size);
                }
                if (s.moe_cpu_out.size() < static_cast<std::size_t>(C) * hidden_size) {
                    s.moe_cpu_out.resize(static_cast<std::size_t>(C) * hidden_size);
                }
                auto make_w = [](const GgufMoeProjMeta& p, std::uint32_t expert) {
                    CpuGgufLinearWeight w;
                    w.layout = core::QuantLinearLayout::GgufBlocks;
                    w.type = p.type;
                    w.in_features = p.in_features;
                    w.out_features = p.out_features;
                    w.row_stride_bytes = p.row_stride_bytes;
                    w.data = p.host_base + static_cast<std::size_t>(expert) * p.slice_bytes;
                    return w;
                };
                prepare_cpu_q8_activation(s.h_moe_hidden_f32.data(), 1U, hidden_size,
                                          moe_cpu_qact_);
                // Stage A: 1 single parallel_for across all (cold_idx, row_tile) for gate+up+SiLU.
                const std::uint32_t kRowTile = 32U;
                const std::uint32_t gu_tiles = (moe_inter_size + kRowTile - 1U) / kRowTile;
                moe_cpu_team_->parallel_for(
                    static_cast<std::size_t>(C) * gu_tiles, [&](std::size_t t0, std::size_t t1) {
                        for (std::size_t t = t0; t < t1; ++t) {
                            const std::uint32_t c = static_cast<std::uint32_t>(t / gu_tiles);
                            const std::uint32_t r0 =
                                static_cast<std::uint32_t>(t % gu_tiles) * kRowTile;
                            const std::uint32_t r1 = std::min(r0 + kRowTile, moe_inter_size);
                            const std::uint32_t exp = s.moe_cold_groups[c].expert;
                            float* gp = s.moe_cpu_gate.data() +
                                        static_cast<std::size_t>(c) * moe_inter_size;
                            float* up = s.moe_cpu_up.data() +
                                        static_cast<std::size_t>(c) * moe_inter_size;
                            (void)cpu_gguf_linear_gemv_q8(make_w(hmeta->gate, exp), moe_cpu_qact_,
                                                          gp, r0, r1);
                            (void)cpu_gguf_linear_gemv_q8(make_w(hmeta->up, exp), moe_cpu_qact_,
                                                          up, r0, r1);
                            for (std::uint32_t r = r0; r < r1; ++r) {
                                const float g = gp[r];
                                gp[r] = (g / (1.0f + std::exp(-g))) * up[r];
                            }
                        }
                    });
                // Quantize all C intermediate vectors into per-expert buffers (zero alloc in Stage B).
                prepare_cpu_q8_activation(s.moe_cpu_gate.data(), C, moe_inter_size, moe_cpu_qact_);
                const std::uint32_t nblk = moe_inter_size / 32U;
                std::vector<CpuQ8ActivationBuffer> down_qacts(C);
                for (std::uint32_t c = 0; c < C; ++c) {
                    const std::size_t qoff = static_cast<std::size_t>(c) * moe_inter_size;
                    const std::size_t soff = static_cast<std::size_t>(c) * nblk;
                    down_qacts[c].rows = 1U;
                    down_qacts[c].cols = moe_inter_size;
                    down_qacts[c].qs.assign(moe_cpu_qact_.qs.begin() + qoff,
                                            moe_cpu_qact_.qs.begin() + qoff + moe_inter_size);
                    down_qacts[c].scales.assign(moe_cpu_qact_.scales.begin() + soff,
                                                moe_cpu_qact_.scales.begin() + soff + nblk);
                    down_qacts[c].sums.assign(moe_cpu_qact_.sums.begin() + soff,
                                              moe_cpu_qact_.sums.begin() + soff + nblk);
                }
                // Stage B: 1 single parallel_for across all (cold_idx, hidden_tile) for down.
                const std::uint32_t dn_tiles = (hidden_size + kRowTile - 1U) / kRowTile;
                moe_cpu_team_->parallel_for(
                    static_cast<std::size_t>(C) * dn_tiles, [&](std::size_t t0, std::size_t t1) {
                        for (std::size_t t = t0; t < t1; ++t) {
                            const std::uint32_t c = static_cast<std::uint32_t>(t / dn_tiles);
                            const std::uint32_t r0 =
                                static_cast<std::uint32_t>(t % dn_tiles) * kRowTile;
                            const std::uint32_t r1 = std::min(r0 + kRowTile, hidden_size);
                            const std::uint32_t exp = s.moe_cold_groups[c].expert;
                            float* op = s.moe_cpu_out.data() +
                                        static_cast<std::size_t>(c) * hidden_size;
                            (void)cpu_gguf_linear_gemv_q8(make_w(hmeta->down, exp), down_qacts[c],
                                                          op, r0, r1);
                        }
                    });
                for (std::uint32_t c = 0; c < C; ++c) {
                    const float w = s.moe_pairs[s.moe_cold_groups[c].start].weight;
                    const float* op = s.moe_cpu_out.data() +
                                      static_cast<std::size_t>(c) * hidden_size;
                    for (std::uint32_t j = 0; j < hidden_size; ++j) {
                        s.h_moe_cold_accum[j] += w * op[j];
                    }
                }
            } else {
                for (const auto& cg : s.moe_cold_groups) {
                    cpu_moe_expert_eval_batch(s, *hmeta, s.h_moe_hidden_f32.data(), s.moe_pairs,
                                              cg.start, cg.count, s.h_moe_cold_accum,
                                              hidden_size, moe_inter_size);
                }
            }
            auto* dst16 = static_cast<std::uint16_t*>(s.h_moe_cold_f16_pinned);
            for (std::size_t i = 0; i < elems; ++i) {
                dst16[i] = core::gguf_f32_to_fp16(s.h_moe_cold_accum[i]);
            }
            if (cudaMemcpyAsync(s.d_moe_cold_f16, s.h_moe_cold_f16_pinned, x_bytes,
                                cudaMemcpyHostToDevice, s.ctx.compute_stream) != cudaSuccess) {
                return abort_with(core::Status::InternalError("GGUF MoE cold upload failed"));
            }
            cuda_kernels::launch_add_residual_f16(s.d_moe_cold_f16, s.d_scratch + acc_off,
                                                  num_tokens * hidden_size, s.ctx.compute_stream);
        }
        if (_pf) {
            const double _t_cpu_done = weft_now_ms();
            cudaStreamSynchronize(s.ctx.compute_stream);
            const double _t_end = weft_now_ms();
            const double mig_ms = (_t_mig0 - _t0) + _mig_acc;
            const double sync_ms = (_t_sync - _t_mig0);
            const double sort_ms = (_t_sort - _t_sync);
            const double gpu_ms = (_t_end - _t_cpu_done) + (_t_gpu_launch - _t_sort) - _mig_acc;
            const double cpu_ms = gguf_moe_hybrid_ ? (_t_cpu_done - _t_gpu_launch) : 0.0;
            const double tot_ms = (_t_end - _t0);
            _mp.fused_active = can_hybrid_fused;
            if (_is_pre) {
                _mp.prefill_calls++;
                _mp.p_mig_ms += mig_ms; _mp.p_sync_ms += sync_ms; _mp.p_sort_ms += sort_ms;
                _mp.p_gpu_ms += gpu_ms; _mp.p_cpu_ms += cpu_ms; _mp.p_total_ms += tot_ms;
                _mp.p_hot_evals += _hot_c; _mp.p_cold_evals += _cold_c;
                _mp.p_migs += migrations_this_call; _mp.p_gpu_kernels += _kern_c;
            } else {
                _mp.decode_calls++;
                _mp.d_mig_ms += mig_ms; _mp.d_sync_ms += sync_ms; _mp.d_sort_ms += sort_ms;
                _mp.d_gpu_ms += gpu_ms; _mp.d_cpu_ms += cpu_ms; _mp.d_total_ms += tot_ms;
                _mp.d_hot_evals += _hot_c; _mp.d_cold_evals += _cold_c;
                _mp.d_migs += migrations_this_call; _mp.d_gpu_kernels += _kern_c;
            }
        }
        return core::Status::Ok();
    }

    void cleanup_gguf_moe_resources() noexcept {
        for (auto& sp : stages_) {
            sp->cleanup_gguf_moe_resources();
        }
        moe_cpu_team_.reset();
        moe_cpu_threads_ = 1;
        gguf_moe_ = false;
        gguf_moe_hybrid_ = false;
    }

    void reset_device_resources_only() noexcept {
        abort_active_step();
        forward_links_.clear();
        tied_return_link_.reset();
        cleanup_gguf_moe_resources();
        destroy_graphs();
        quant_weights_.clear();
        for (auto& sp : stages_) {
            sp->reset_device_resources_only();
        }
        if (h_hybrid_bridge_) {
            if (cudaFreeHost(h_hybrid_bridge_) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            h_hybrid_bridge_ = nullptr;
        }
        h_hybrid_bridge_bytes_ = 0;
        hybrid_.reset();
        hybrid_active_ = false;
        hybrid_gpu_head_ = false;
        hybrid_gpu_head_phase_ = false;
        hybrid_cpu_phase_ = false;
        hybrid_final_stage_ = false;
        hybrid_gpu_layers_ = 0;
        hybrid_cur_layer_ = 0;
        hybrid_last_logits_host_ = nullptr;
        hybrid_last_logits_floats_ = 0;
        offload_info_ = OffloadTelemetry{};
        tiered_kv_.reset();
        hiradix_active_ = false;
        phys_to_slot_.clear();
        slot_to_phys_.clear();
        phys_last_step_.clear();
        hiradix_pinned_tmp_.clear();
        hiradix_block_tmp_.clear();
        hiradix_max_lb_tmp_.clear();
        hiradix_pending_phys_.clear();
        hiradix_pending_slot_.clear();
        hiradix_pending_copy_.clear();
        hetero_plan_ = core::HeteroPlan{};
        expert_blob_layout_ = core::ExpertBlobLayout{};
        hetero_offload_active_ = false;
        host_cold_blobs_.clear();
        host_cold_blobs_.shrink_to_fit();
        host_cold_base_ = nullptr;
        cold_slots_.clear();
        cold_groups_.clear();
        cpu_cold_specs_.clear();
        hetero_step_id_ = 0;
        hetero_hot_hits_ = 0;
        hetero_hot_misses_ = 0;
        hetero_cpu_cold_evals_ = 0;
        hetero_pcie_cold_h2d_bytes_ = 0;
        stats_ = WeightMemoryStats{};
        handles_ = core::ModelWeightHandles{};
        last_lm_logits_off_ = 0;
        last_lm_logits_floats_ = 0;
        active_multi_plan_ = core::MultiGpuLoadPlan{};
        lm_head_returns_to_stage0_ = false;
        link_mode_str_.clear();
        active_stage_idx_ = 0U;
        head_stage_idx_ = 0U;
        gather_done_this_step_ = false;
    }

    void reset_allocations() noexcept {
        reset_device_resources_only();
        for (auto& sp : stages_) {
            sp->destroy_all();
        }
        stages_.clear();
        device_pool_.reset();
        planner_devices_.clear();
    }

    void abort_active_step() noexcept {
        unpin_step_pages();
        for (auto& sp : stages_) {
            auto& s = *sp;
            if ((s.capturing_body || s.capturing_head) && s.ctx.compute_stream) {
                cuda::ScopedCudaDevice dev_guard(s.device_id);
                if (dev_guard.ok()) {
                    cudaGraph_t raw = nullptr;
                    cudaStreamEndCapture(s.ctx.compute_stream, &raw);
                    if (raw) {
                        cudaGraphDestroy(raw);
                    }
                }
            }
            s.capturing_body = false;
            s.capturing_head = false;
            s.replaying_body = false;
            s.replaying_head = false;
            s.pending_fuse.reset();
        }
        step_decode_shape_ = false;
        step_active_ = false;
        pending_embed_residual_mirror_ = false;
        gather_done_this_step_ = false;
        hybrid_cpu_phase_ = false;
        hybrid_final_stage_ = false;
        hybrid_gpu_head_phase_ = false;
        hybrid_cur_layer_ = 0;
    }

    core::Status abort_with(const core::Status& st) noexcept {
        if (graph_debug_enabled())
            std::fprintf(stderr, "[gdbg] abort_with: %s\n", st.message().c_str());
        abort_active_step();
        return st;
    }

    CudaGpuStage& active_stage() noexcept { return *stages_[active_stage_idx_]; }
    const CudaGpuStage& active_stage() const noexcept { return *stages_[active_stage_idx_]; }
    CudaGpuStage& head_stage() noexcept { return *stages_[head_stage_idx_]; }
    const CudaGpuStage& head_stage() const noexcept { return *stages_[head_stage_idx_]; }

    CudaSessionOptions opts_;
    bool device_ready_ = false;
    std::string init_error_;
    std::function<void(int)> progress_cb_;
    std::uint32_t crossover_batch_size_ = 4;

    std::unique_ptr<cuda::CudaDevicePool> device_pool_;
    std::vector<core::GpuDeviceInfo> planner_devices_;
    core::MultiGpuPolicy planner_policy_;
    core::MultiGpuLoadPlan active_multi_plan_;
    std::vector<std::unique_ptr<CudaGpuStage>> stages_;
    std::vector<std::unique_ptr<cuda::CrossDeviceLink>> forward_links_;
    std::unique_ptr<cuda::CrossDeviceLink> tied_return_link_;
    bool multi_stage_requested_ = false;
    bool virtual_multi_stage_ = false;
    bool lm_head_returns_to_stage0_ = false;
    std::string link_mode_str_;
    std::size_t active_stage_idx_ = 0U;
    std::size_t head_stage_idx_ = 0U;
    bool gather_done_this_step_ = false;

    core::ModelConfig cfg_;
    core::ModelWeightHandles handles_;
    WeightMemoryStats stats_;
    core::ActivationScratchpadPlan scratch_plan_;
    core::PagedKvPoolPlan kv_plan_;
    const core::SafetensorsWeightLoader* active_loader_ = nullptr;
    const core::GgufModelLoader* active_gguf_loader_ = nullptr;

    std::vector<std::unique_ptr<CudaQuantLinearWeight>> quant_weights_;

    std::unique_ptr<CudaGgufHybridWorker> hybrid_;
    bool hybrid_active_ = false;
    bool gguf_moe_ = false;
    bool gguf_moe_hybrid_ = false;
    std::unique_ptr<detail::PersistentTeam> moe_cpu_team_;
    std::uint32_t moe_cpu_threads_ = 1;
    CpuQ8ActivationBuffer moe_cpu_qact_;
    bool hybrid_gpu_head_ = false;
    bool hybrid_gpu_head_phase_ = false;
    bool hybrid_cpu_phase_ = false;
    bool hybrid_final_stage_ = false;
    std::uint32_t hybrid_gpu_layers_ = 0;
    std::uint32_t hybrid_cur_layer_ = 0;
    void* h_hybrid_bridge_ = nullptr;
    std::size_t h_hybrid_bridge_bytes_ = 0;
    OffloadTelemetry offload_info_{};
    const float* hybrid_last_logits_host_ = nullptr;
    std::size_t hybrid_last_logits_floats_ = 0;

    core::HeteroPlan hetero_plan_;
    core::ExpertBlobLayout expert_blob_layout_;
    bool hetero_offload_active_ = false;
    std::vector<std::uint8_t> host_cold_blobs_;
    std::uint8_t* host_cold_base_ = nullptr;
    CpuColdExpertRunner cpu_cold_runner_;
    std::vector<ColdSlotItem> cold_slots_;
    std::vector<ColdGroupSpan> cold_groups_;
    std::vector<CpuColdSlotSpec> cpu_cold_specs_;
    std::uint64_t hetero_step_id_ = 0;
    std::uint64_t hetero_hot_hits_ = 0;
    std::uint64_t hetero_hot_misses_ = 0;
    std::uint64_t hetero_cpu_cold_evals_ = 0;
    std::uint64_t hetero_pcie_cold_h2d_bytes_ = 0;

    TieredKvRuntime tiered_kv_;
    bool hiradix_active_ = false;
    bool hiradix_dirty_this_step_ = false;
    const core::MultiGpuLoadPlan* pending_multi_plan_ = nullptr;
    std::vector<std::int32_t> phys_to_slot_;
    std::vector<std::int32_t> slot_to_phys_;
    std::vector<std::uint64_t> phys_last_step_;
    std::vector<std::uint8_t> hiradix_pinned_tmp_;
    std::vector<std::uint32_t> hiradix_block_tmp_;
    std::vector<std::int32_t> hiradix_max_lb_tmp_;
    std::vector<std::uint32_t> hiradix_pending_phys_;
    std::vector<std::uint32_t> hiradix_pending_slot_;
    std::vector<std::uint8_t> hiradix_pending_copy_;

    // Ephemeral load buffers freed immediately after upload drain.
    std::vector<std::uint8_t> tmp_u8_;
    std::vector<std::uint8_t> tmp_qz_u8_;
    std::vector<std::uint16_t> tmp_f16_;
    std::vector<float> tmp_f32_;

    // Per-step execution state.
    const std::uint8_t* host_scratch_base_ = nullptr;
    bool step_active_ = false;
    bool pending_embed_residual_mirror_ = false;
    bool partial_stage_ = false;
    bool step_decode_shape_ = false;
    std::uint32_t decode_hint_tokens_ = 0;
    std::uint32_t step_num_tokens_ = 0;
    std::uint32_t cur_layer_idx_ = 0;
    std::uint32_t kv_max_seq_slots_this_step_ = 0;
    std::size_t last_lm_logits_off_ = 0;
    std::size_t last_lm_logits_floats_ = 0;
};

bool is_cuda_device_available() noexcept {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0);
}

std::unique_ptr<IExecutionSession> create_cuda_execution_session(const CudaSessionOptions& opts) {
    if (!is_cuda_device_available()) {
        return nullptr;
    }
    return std::make_unique<CudaExecutionSession>(opts);
}

} // namespace udf::backends
