#pragma once

// Internal shared state and executor declarations for `CudaExecutionSession`.
// Strictly private to `backends/src/cuda/` (no public API changes, zero virtual dispatch overhead).

#include "cuda_kernels.cuh"
#include "cuda_gdn_kernels.cuh"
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
#include "udf/core/execution_spec.hpp"
#include "udf/core/hetero_planner.hpp"
#include "udf/core/multi_gpu_planner.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/gguf_quant.hpp"
#include "udf/core/paged_kv_layout.hpp"
#include "udf/core/recurrent_state.hpp"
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


namespace cuda_detail {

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

inline WeftMoeProfStats& weft_moe_prof() {
    static WeftMoeProfStats st;
    st.init();
    return st;
}

inline double weft_now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace cuda_detail


namespace cuda_detail {

constexpr std::size_t align_up(std::size_t val, std::size_t align) noexcept {
    return (val + align - 1ULL) & ~(align - 1ULL);
}

inline std::uint16_t f32_to_fp16(float f) noexcept {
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

inline float fp16_to_f32(std::uint16_t h) noexcept {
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

inline float bf16_to_f32(std::uint16_t b) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline core::Status unpack_gptq_qzeros_to_rowmajor(const std::int32_t* qzeros,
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

inline std::string read_profile_text(const std::string& explicit_path) {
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

inline std::uint32_t extract_cuda_crossover_from_profile(const std::string& json_text) {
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

inline bool is_decode_bucket(std::uint32_t tokens) noexcept {
    return tokens >= 1U && tokens <= 8U;
}

inline bool graph_debug_enabled() noexcept {
    static const bool enabled = std::getenv("WEFT_GRAPH_DEBUG") != nullptr;
    return enabled;
}





} // namespace cuda_detail


class CudaExecutionSession final : public IExecutionSession {
public:
    explicit CudaExecutionSession(const CudaSessionOptions& opts);

    ~CudaExecutionSession() override;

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
    ArenaTelemetry arena_telemetry() const noexcept override;
    OffloadTelemetry offload_telemetry() const noexcept override;
    MultiGpuTelemetry multi_gpu_telemetry() const override;
    std::string multi_gpu_plan_summary() const override;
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
    core::Status synchronize() override;
    void hint_decode_step(std::uint32_t num_tokens) noexcept override {
        if (cuda_detail::graph_debug_enabled())
            std::fprintf(stderr, "[gdbg] hint tok=%u\n", num_tokens);
        decode_hint_tokens_ = num_tokens;
    }
    std::size_t activation_elem_bytes() const noexcept override { return sizeof(std::uint16_t); }
    bool manages_own_kv_pool() const noexcept override { return true; }

    /// Stages the scaled RoPE table on the device the first time this host pointer
    /// is seen; the engine reuses one table for the whole run.
    const float* upload_rope_inv_freq(CudaGpuStage& s, const float* host, std::uint32_t head_dim);

    /// Opens a step for a tail stage, which never calls embedding_lookup.
    core::Status begin_step(std::uint32_t num_tokens, const void* host_scratch) override;

    void bind_host_scratch(const void* base) noexcept override {
        if (base) host_scratch_base_ = static_cast<const std::uint8_t*>(base);
    }

    core::Status swap_out_kv_blocks(std::uint32_t seq_slot,
                                    std::uint32_t start_block,
                                    std::uint32_t end_block) override;

    std::size_t recurrent_state_bytes_per_seq() const noexcept override;
    void reset_recurrent_slot(std::int32_t slot_id) noexcept override;
    core::Status export_recurrent_state(std::int32_t slot_id,
                                        void* dst_host,
                                        std::size_t size) const override;
    core::Status import_recurrent_state(std::int32_t slot_id,
                                        const void* src_host,
                                        std::size_t size) override;

    core::Status gated_deltanet_layer(const void* norm_out,
                                      void* out_proj,
                                      const core::LayerWeightHandles& lw,
                                      const core::LayerSpec& ls,
                                      const std::int32_t* token_seq_slots,
                                      std::uint32_t num_tokens,
                                      std::uint32_t hidden_size,
                                      float rms_eps) override;

    core::Status linear_q_gate_deinterleave(const void* norm_out,
                                            const core::QuantLinearHandle& q_full_proj,
                                            void* q_full_scratch,
                                            void* q_out,
                                            void* gate_out,
                                            std::uint32_t num_tokens,
                                            std::uint32_t num_q_heads,
                                            std::uint32_t head_dim) override;

    core::Status apply_attn_output_gate(void* attn_out,
                                          const void* gate,
                                          std::uint32_t count) override;

    core::Status qk_norm_rope_and_append_kv_partial(
        void* q_buf, void* k_buf, const void* v_buf,
        const core::DeviceSlice& q_norm_w, const core::DeviceSlice& k_norm_w,
        void* kv_cache_k, void* kv_cache_v,
        const std::int32_t* block_table, const std::int32_t* positions,
        const std::int32_t* token_seq_slots, std::uint32_t num_tokens,
        std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
        std::uint32_t rotary_dim, bool rope_is_imrope,
        std::uint32_t block_size, std::uint32_t max_blocks_per_seq,
        float rope_theta, float rms_eps, const float* rope_inv_freq = nullptr) override;

    [[nodiscard]] std::uint32_t kv_layers() const noexcept;

    void set_single_stage_full_range(const core::ModelConfig& cfg) noexcept;

    core::Status prepare_stage_runtime(CudaGpuStage& s,
                                       const core::ModelConfig& cfg,
                                       std::uint32_t max_batch_tokens,
                                       std::uint32_t head_capacity,
                                       std::uint32_t max_seqs,
                                       std::uint32_t max_seq_len,
                                       bool allocate_head);

    core::Status prepare_runtime(const core::ModelConfig& cfg, std::uint32_t max_batch_tokens);

    core::Status alloc_slot_all_stages(std::int32_t slot) noexcept;

    void free_slot_all_stages(std::int32_t slot) noexcept;

    static core::Status sync_compute_to_dma(CudaGpuStage& stg) noexcept;

    static core::Status sync_dma_to_compute(CudaGpuStage& stg) noexcept;

    KvTierOptions clamp_moe_kv_tier_opts(std::uint32_t total_gpu_layers,
                                         std::uint64_t kv_block_bytes,
                                         bool& io_enable_kv_tier) const;

    void init_hiradix_tracking(std::uint32_t max_seqs);

    core::Status finalize_stage_runtime(CudaGpuStage& s,
                                        const core::ModelConfig& cfg,
                                        std::uint32_t max_seqs,
                                        std::uint32_t max_batch_tokens,
                                        bool allow_kv_tier,
                                        const KvTierOptions* preclamped_tier_opts = nullptr);

    core::Status finalize_runtime(const core::ModelConfig& cfg,
                                  std::uint32_t max_seqs,
                                  std::uint32_t max_batch_tokens,
                                  int* out_failed_stage = nullptr);

    core::Status create_cross_device_links();

    CudaGpuStage& stage_for_layer(std::uint32_t layer_idx) noexcept;

    static std::uint64_t query_host_avail_ram_bytes() noexcept;

    void refresh_planner_devices_from_stages();

    static std::uint64_t safetensors_quant_linear_bytes(const core::SafetensorsWeightLoader& loader,
                                                        const std::string& prefix,
                                                        std::uint32_t in_f,
                                                        std::uint32_t out_f,
                                                        std::uint32_t group_size,
                                                        core::QuantZeroMode zmode);

    static std::uint64_t safetensors_dense_elems_bytes(const core::SafetensorsWeightLoader& loader,
                                                       const std::string& name,
                                                       std::size_t elem_size);

    core::ModelLayoutSpec build_safetensors_layout_spec(const core::ModelConfig& cfg,
                                                        const core::SafetensorsWeightLoader& loader,
                                                        std::uint32_t max_batch_tokens) const;

    core::ModelLayoutSpec build_gguf_layout_spec(const core::ModelConfig& cfg,
                                                 const core::GgufModelLoader& loader,
                                                 std::uint32_t max_batch_tokens) const;

    core::PlanRequest build_plan_request(std::uint32_t max_batch_tokens,
                                         core::MultiGpuRunMode mode) const;

    void apply_multi_gpu_plan_to_stages(const core::MultiGpuLoadPlan& plan);

    core::Status load_from_safetensors(const core::ModelConfig& cfg,
                                       const core::SafetensorsWeightLoader& loader,
                                       std::uint32_t max_batch_tokens) override;

    core::Status load_safetensors_attempt(const core::ModelConfig& cfg,
                                          const core::SafetensorsWeightLoader& loader,
                                          std::uint32_t max_batch_tokens,
                                          int* out_failed_stage);

    core::Status load_from_gguf(const core::ModelConfig& cfg,
                                const core::GgufModelLoader& loader,
                                std::uint32_t max_batch_tokens) override;

    core::Status load_gguf_attempt(const core::ModelConfig& cfg,
                                   const core::GgufModelLoader& loader,
                                   std::uint32_t max_batch_tokens,
                                   const core::MultiGpuLoadPlan* multi_plan,
                                   int* out_failed_stage);

    const core::ModelWeightHandles& model_weights() const noexcept override { return handles_; }
    WeightMemoryStats weight_stats() const noexcept override { return stats_; }

    [[nodiscard]] bool all_stages_full_gpu_resident() const noexcept;

    [[nodiscard]] bool all_stages_moe_fused_ready() const noexcept;

    [[nodiscard]] bool stage_graph_eligible(std::uint32_t num_tokens) const noexcept;

    core::Status finish_or_replay_stage_body_graph(CudaGpuStage& s, bool sync_after_capture);

    void begin_or_arm_stage_body_graph(CudaGpuStage& s, std::uint32_t num_tokens, bool graph_bucket);

    core::Status copy_last_step_logits(float* dst, std::size_t num_floats) const override;

    // -------------------------------------------------------------------------
    // IKernelExecutor Step Pipeline (Pinned Metadata + Fused Linear + Bucketed CUDA Graph)
    // -------------------------------------------------------------------------
    core::Status embedding_lookup(const core::DeviceSlice& embed_table,
                                  const std::int32_t* token_ids,
                                  void* out_hidden,
                                  std::uint32_t num_tokens,
                                  std::uint32_t hidden_size) override;


    core::Status export_residual_f16(const void* residual_ptr, void* dst_host,
                                     std::uint32_t num_tokens,
                                     std::uint32_t hidden_size) override;

    core::Status import_residual_f16(const void* src_host, void* hidden_ptr, void* residual_ptr,
                                     std::uint32_t num_tokens,
                                     std::uint32_t hidden_size) override;

    bool supports_int8_codec() const noexcept override { return true; }

    void set_partial_stage(bool partial) noexcept override { partial_stage_ = partial; }

    core::Status export_residual_int8(const void* residual_ptr, void* dst_wire,
                                      std::uint32_t num_tokens,
                                      std::uint32_t hidden_size) override;

    core::Status import_residual_int8(const void* src_wire, void* hidden_ptr,
                                      void* residual_ptr, std::uint32_t num_tokens,
                                      std::uint32_t hidden_size) override;

    core::Status rmsnorm_residual(const void* x_ptr,
                                    void* residual_io_ptr,
                                    const core::DeviceSlice& weight,
                                    void* out_ptr,
                                    float eps,
                                    std::uint32_t rows,
                                    std::uint32_t hidden_size) override;

    core::Status linear_quant(const void* x_ptr,
                              const core::QuantLinearHandle& weight,
                              void* out_ptr,
                              std::uint32_t batch_rows) override;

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
                                            const float* rope_inv_freq = nullptr) override;

    core::Status inject_token_embeddings(const float* features,
                                         const std::int32_t* rows,
                                         std::uint32_t num_rows,
                                         void* hidden,
                                         std::uint32_t hidden_size) override;

    core::Status qk_norm_rope_and_append_kv_mrope(
        void* q_buf_ptr, void* k_buf_ptr, const void* v_buf_ptr, const core::DeviceSlice& q_norm_w,
        const core::DeviceSlice& k_norm_w, void* kv_cache_k_ptr, void* kv_cache_v_ptr,
        const std::int32_t* block_table, const std::int32_t* positions,
        const std::int32_t* token_seq_slots, std::uint32_t num_tokens,
        std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
        std::uint32_t block_size, std::uint32_t max_blocks_per_seq, float rope_theta,
        float rms_eps, const float* rope_inv_freq, const std::int32_t* positions_t,
        const std::int32_t* positions_h, const std::int32_t* positions_w,
        std::uint32_t mrope_s0, std::uint32_t mrope_s1) override;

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
                                 std::uint32_t max_blocks_per_seq) override;

    core::Status swiglu(const void* gate_ptr,
                        const void* up_ptr,
                        void* out_ptr,
                        std::uint32_t rows,
                        std::uint32_t inter_dim) override;

    core::Status add_residual(const void* addend_ptr,
                              void* accum_io_ptr,
                              std::uint32_t count) override;

    core::Status moe_router_topk(const void* hidden_ptr,
                                   const core::DeviceSlice& router_w,
                                   std::int32_t* topk_ids_out,
                                   float* topk_weights_out,
                                   std::uint32_t num_tokens,
                                   std::uint32_t hidden_size,
                                   std::uint32_t num_experts,
                                   std::uint32_t top_k,
                                   bool norm_topk_prob) override;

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
        std::uint32_t top_k) override;

    core::Status moe_shared_expert_add(const void* hidden_ptr,
                                       const core::ExpertWeightsHandles& shared_expert,
                                       const core::DeviceSlice& shared_expert_gate_w,
                                       void* shared_gate_scratch,
                                       void* shared_up_scratch,
                                       void* shared_out_scratch,
                                       void* accum_io_ptr,
                                       std::uint32_t num_tokens,
                                       std::uint32_t hidden_size,
                                       std::uint32_t shared_inter_size) override;

    core::Status gather_rows(const void* src_ptr,
                             const std::int32_t* row_indices,
                             void* dst_ptr,
                             std::uint32_t num_rows,
                             std::uint32_t row_elems) override;

    core::Status lm_head_logits(const void* hidden_ptr,
                                const core::DeviceSlice& lm_head_w,
                                float* logits_out,
                                std::uint32_t num_seqs,
                                std::uint32_t hidden_size,
                                std::uint32_t vocab_size) override;

    core::Status sample_batch(const float* logits,
                              std::uint32_t num_seqs,
                              std::uint32_t vocab_size,
                              const std::int32_t* const* history_ptrs,
                              const std::uint32_t* history_lens,
                              const core::SamplingParams& params,
                              std::uint64_t* rng_states,
                              std::int32_t* sampled_ids_out) override;

    core::Status snapshot_distribution(const float* logits, std::uint32_t row,
                                       std::uint32_t vocab, const std::int32_t* history,
                                       std::uint32_t history_len, const core::SamplingParams& params,
                                       std::uint32_t snapshot_slot, core::DeviceSlice& out,
                                       float& sampled_probability, std::int32_t& sampled_id,
                                       std::uint64_t& rng) override;

    core::Status verify_speculative(const float* target_logits, std::uint32_t rows,
                                    std::uint32_t vocab, const core::DeviceSlice* draft_distributions,
                                    const std::int32_t* draft_ids, std::uint32_t draft_count,
                                    const std::int32_t* history, std::uint32_t history_len,
                                    const core::SamplingParams& params, std::uint64_t& rng,
                                    std::uint32_t& accepted, std::int32_t& correction) override;

private:
    core::Status finish_speculative_head();
    core::Status read_speculative_result(cuda_kernels::CudaSpecResult& result);

    bool gguf_gemm_supported(core::GgmlType type) const noexcept;

    void allocate_gemm_staging(CudaGpuStage& s, const core::ModelConfig& cfg) noexcept;

    core::Status run_gguf_gemm(CudaGpuStage& s, const CudaGgufLinearWeight& gw, const void* d_x,
                               void* d_y, std::uint32_t batch_rows);

    void launch_single_linear(const CudaQuantLinearWeight* cw,
                              const void* d_x,
                              void* d_y,
                              std::uint32_t batch_rows,
                              cudaStream_t stream);

    // A verification window (2..8 query rows) shares one weight read and one
    // activation fetch per four output rows. Rows == 1 keeps the AR decode path.
    void launch_fused_multi_w4a16(CudaGpuStage& s,
                                  const CudaQuantLinearWeight* h,
                                  const void* d_x,
                                  void* y0,
                                  void* y1,
                                  void* y2,
                                  std::uint32_t batch_rows);

    bool tc_eligible(const CudaQuantLinearWeight* cw) const noexcept;

    // Pick a K-split that keeps small-N projections (Down / O) busy without
    // changing the summation order between runs.
    static std::uint32_t tc_split_for(std::uint32_t n, std::uint32_t k) noexcept;

    bool launch_tc_linear(CudaGpuStage& s,
                          const CudaQuantLinearWeight* cw,
                          const void* d_x,
                          void* d_y,
                          std::uint32_t rows);

    void flush_pending_fuse(CudaGpuStage& s);

    core::Status load_f32_slice(CudaGpuStage& s, const std::string& name,
                                core::DeviceSlice& out_slice);

    core::Status load_fp16_slice(CudaGpuStage& s,
                                 const core::SafetensorsWeightLoader& loader,
                                 const std::string& name,
                                 core::DeviceSlice& out_slice);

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
                                        bool& out_has_bias);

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
                                                 bool& out_has_bias);

    core::Status load_quant_linear(CudaGpuStage& s,
                                   const std::string& prefix,
                                   std::uint32_t in_f,
                                   std::uint32_t out_f,
                                   bool opt_bias,
                                   core::QuantLinearHandle& out_handle,
                                   std::uint64_t& out_bytes);

    core::Status load_row_fused_group(CudaGpuStage& s,
                                      const std::vector<std::string>& prefixes,
                                      const std::vector<std::uint32_t>& out_dims,
                                      std::uint32_t in_f,
                                      bool opt_bias,
                                      std::vector<core::QuantLinearHandle*>& out_handles,
                                      std::uint64_t& out_bytes);

    core::Status load_qkv_projections(CudaGpuStage& s,
                                      const std::string& layer_prefix,
                                      std::uint32_t hidden_size,
                                      std::uint32_t q_dim,
                                      std::uint32_t kv_dim,
                                      bool opt_bias,
                                      core::QuantLinearHandle& q_out,
                                      core::QuantLinearHandle& k_out,
                                      core::QuantLinearHandle& v_out,
                                      std::uint64_t& out_bytes);

    core::Status load_gate_up_projections(CudaGpuStage& s,
                                          const std::string& mlp_prefix,
                                          std::uint32_t hidden_size,
                                          std::uint32_t inter_size,
                                          core::QuantLinearHandle& gate_out,
                                          core::QuantLinearHandle& up_out,
                                          std::uint64_t& out_bytes);

    core::Status load_moe_experts_layer(const std::string& layer_prefix,
                                        std::uint32_t /*layer_idx*/,
                                        std::vector<core::ExpertWeightsHandles>& out_experts,
                                        std::uint64_t& out_per_expert_bytes);

    core::Status setup_hetero_moe_resources(std::uint32_t max_batch_tokens,
                                            const CudaHeteroSwapLayout& swap_layout);

    // -------------------------------------------------------------------------
    // HiRadix: global physical block IDs -> Tier-0 arena slots with Tier-1 RAM /
    // Tier-2 NVMe demotion and promotion. Active sequence block-table entries are
    // pinned; unreferenced radix-cached blocks are evicted LRU to RAM/NVMe.
    // -------------------------------------------------------------------------
    core::Status hiradix_demote_victims_batch(std::uint32_t max_victims,
                                              std::uint64_t step);

    core::Status hiradix_restore_pending(std::uint64_t step);

    void hiradix_free_phys(std::uint32_t phys) noexcept;

    core::Status hiradix_ensure_step(const std::int32_t* block_table,
                                     const std::int32_t* positions,
                                     const std::int32_t* token_seq_slots,
                                     std::uint32_t num_tokens,
                                     std::uint32_t block_size,
                                     std::uint32_t max_blocks_per_seq,
                                     bool& out_dirty);

    core::Status offload_phys_block_to_kv_tier(std::uint32_t seq_slot,
                                               std::uint32_t lb,
                                               std::int32_t phys_slot);

    void arena_reset_stage_kv(CudaGpuStage& s) noexcept;

    void arena_reset_all_kv() noexcept;

    void retain_kv_blocks(const std::int32_t* phys_blocks, std::uint32_t count) noexcept override;

    void release_kv_blocks(const std::int32_t* phys_blocks, std::uint32_t count) noexcept override;

    void rollback_kv_sequence(std::uint32_t seq_slot, std::uint32_t total_tokens) noexcept override;

    void unbind_kv_sequence_slot(std::uint32_t seq_slot) noexcept override;

    void drop_kv_block_phys(std::int32_t phys_blk) noexcept override;

    void rebind_kv_block(std::uint32_t seq_slot,
                         std::uint32_t lb,
                         std::int32_t new_phys_blk) noexcept override;

    void arena_free_slot_kv(CudaGpuStage& s, std::uint32_t slot) noexcept;

    core::Status ensure_arena_kv_for_step(CudaGpuStage& s,
                                          const void* kv_cache_k_ptr,
                                          const void* kv_cache_v_ptr,
                                          const std::int32_t* positions,
                                          const std::int32_t* token_seq_slots,
                                          const std::int32_t* block_table,
                                          std::uint32_t num_tokens,
                                          std::uint32_t block_size,
                                          std::uint32_t max_blocks_per_seq,
                                          bool& out_dirty);

    bool resolve_kv_offsets(const void* k_ptr,
                            const void* v_ptr,
                            std::size_t& out_k_off,
                            std::size_t& out_v_off) const noexcept;

    void destroy_graphs() noexcept;

    void unpin_step_pages(CudaGpuStage& s) noexcept;

    void unpin_step_pages() noexcept;

    // ---------------------------------------------------------------------
    // Sprint 6J: GGUF MoE heterogeneous hot-expert slots + CPU integer SIMD cold path
    // ---------------------------------------------------------------------
    core::Status prepare_gguf_moe(const core::ModelConfig& cfg,
                                  const core::GgufModelLoader& loader,
                                  int* out_failed_stage = nullptr);

    void poll_gguf_moe_migrations(CudaGpuStage& s) noexcept;

    void maybe_promote_gguf_moe(CudaGpuStage& s,
                                const GgufMoeLayerMeta& meta,
                                std::uint32_t expert,
                                std::uint32_t& migrations_this_call);

    void cpu_moe_run_rows(const CpuGgufLinearWeight& w, const CpuQ8ActivationBuffer& qact,
                          float* out);

    void cpu_moe_expert_eval_batch(CudaGpuStage& s,
                                   const GgufMoeLayerMeta& meta,
                                   const float* hidden_f32,
                                   const std::vector<GgufMoePair>& pairs,
                                   std::uint32_t start,
                                   std::uint32_t count,
                                   float* accum,
                                   std::uint32_t hidden_size,
                                   std::uint32_t moe_inter_size);

    core::Status moe_grouped_forward_gguf(
        CudaGpuStage& s,
        const std::vector<core::ExpertWeightsHandles>& experts,
        std::uint32_t num_tokens, std::uint32_t hidden_size, std::uint32_t moe_inter_size,
        std::uint32_t top_k, std::size_t h_off, std::size_t ids_off, std::size_t tw_off,
        std::size_t acc_off);

    void cleanup_gguf_moe_resources() noexcept;

    void reset_device_resources_only() noexcept;

    void reset_allocations() noexcept;

    void abort_active_step() noexcept;

    core::Status abort_with(const core::Status& st) noexcept;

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
    core::ModelExecutionSpec exec_spec_;
    std::vector<std::uint32_t> kv_layer_map_;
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

} // namespace udf::backends
