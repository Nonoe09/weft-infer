#pragma once

#include "cuda_device_pool.hpp"
#include "cuda_kernels.cuh"
#include "cuda_gguf_kernels.cuh"
#include "udf/backends/speculative_distribution.hpp"
#include "udf/core/gguf_quant.hpp"
#include "udf/core/hetero_planner.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/paged_kv_layout.hpp"
#include "udf/core/recurrent_state.hpp"
#include "udf/core/status.hpp"
#include "udf/core/tensor_layout.hpp"
#include "udf/core/vram_arena.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace udf::backends {

inline constexpr std::size_t kCudaAlignBytes = 256ULL;

constexpr std::size_t cuda_align_up(std::size_t val, std::size_t align) noexcept {
    return (val + align - 1ULL) & ~(align - 1ULL);
}

// -----------------------------------------------------------------------------
// 64 MiB Pinned Staging Ring (4 x 16 MiB) for Asynchronous H2D Weight Uploads
// Bound to a specific CUDA device via ScopedCudaDevice.
// -----------------------------------------------------------------------------
class PinnedStagingRing {
public:
    static constexpr std::size_t kSlotBytes = 16ULL * 1024ULL * 1024ULL;
    static constexpr std::size_t kNumSlots = 4;
    static constexpr std::size_t kTotalBytes = kSlotBytes * kNumSlots; // 64 MiB

    PinnedStagingRing() = default;
    ~PinnedStagingRing() { destroy(); }

    PinnedStagingRing(const PinnedStagingRing&) = delete;
    PinnedStagingRing& operator=(const PinnedStagingRing&) = delete;

    core::Status init(int device_id);
    void destroy() noexcept;

    std::uint8_t* acquire_slot(std::size_t needed_bytes);
    core::Status submit_slot_async(void* d_dst, std::size_t bytes);
    core::Status upload_host_span_chunked(void* d_dst, const void* h_src, std::size_t total_bytes);
    core::Status drain() const;

private:
    int device_id_ = 0;
    void* base_ptr_ = nullptr;
    cudaStream_t upload_stream_ = nullptr;
    std::array<cudaEvent_t, kNumSlots> events_{};
    std::array<bool, kNumSlots> event_armed_{};
    std::size_t next_slot_ = 0;
};

struct CudaQuantLinearWeight {
    std::uint32_t in_features = 0;
    std::uint32_t out_features = 0;
    std::uint32_t group_size = 128;
    core::QuantZeroMode zero_mode = core::QuantZeroMode::Symmetric8;
    bool has_bias = false;

    std::uint32_t* d_w_u32 = nullptr;
    std::uint16_t* d_scales_f16 = nullptr;
    std::uint8_t* d_qzeros_u8 = nullptr;
    float* d_bias_f32 = nullptr;

    // Optional row-concatenation fusion metadata (set on head: q_proj or gate_proj).
    const CudaQuantLinearWeight* fused_p1 = nullptr;
    const CudaQuantLinearWeight* fused_p2 = nullptr;
    std::uint32_t fused_total_out = 0;

    // MoE contiguous expert array strides & global expert index (-1 for dense/non-MoE).
    std::uint32_t w_stride_words = 0;
    std::uint32_t sz_stride_elems = 0;
    std::int32_t expert_key = -1;
};

struct CudaGgufLinearWeight {
    core::GgmlType type = core::GgmlType::F16;
    std::uint32_t in_features = 0;
    std::uint32_t out_features = 0;
    std::uint32_t block_elems = 1;
    std::uint32_t block_bytes = 2;
    std::size_t row_stride_bytes = 0;
    bool has_bias = false;
    void* d_w = nullptr;
    float* d_bias = nullptr;
};

struct CudaGgufTensor {
    core::GgmlType type = core::GgmlType::F16;
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    std::uint32_t block_elems = 1;
    std::uint32_t block_bytes = 2;
    std::size_t row_stride_bytes = 0;
    void* d_data = nullptr;
};

struct GgufMoeProjMeta {
    core::GgmlType type = core::GgmlType::F16;
    std::uint32_t in_features = 0;
    std::uint32_t out_features = 0;
    std::uint32_t block_elems = 1;
    std::uint32_t block_bytes = 2;
    std::size_t row_stride_bytes = 0;
    std::size_t slice_bytes = 0;
    const std::uint8_t* host_base = nullptr;
};

struct GgufMoeLayerMeta {
    std::uint32_t layer = 0; // Global model layer index
    GgufMoeProjMeta gate;
    GgufMoeProjMeta up;
    GgufMoeProjMeta down;
    // Device-side flat pointer tables for zero-sync fused grouped Decode.
    const void** d_gate_ptrs = nullptr;
    const void** d_up_ptrs = nullptr;
    const void** d_down_ptrs = nullptr;
    bool fused_decode_ready = false;
};

struct GgufMoeHotSlot {
    std::int32_t exp_key = -1; // Stage-local expert key: (layer - layer_start) * num_experts + e
    std::uint64_t last_used_step = 0;
    std::uint64_t pin_step = ~0ULL;
    bool pending = false;
    bool ready = false;
    cudaEvent_t ev = nullptr;
};

struct GgufMoePair {
    std::uint32_t expert = 0;
    std::uint32_t token = 0;
    std::uint32_t ordinal = 0;
    float weight = 0.0f;
};

struct GgufMoeColdGroup {
    std::uint32_t start = 0;
    std::uint32_t count = 0;
    std::uint32_t expert = 0;
};

struct CudaHeteroSwapLayout {
    std::size_t x_bytes = 0;
    std::size_t topk_ids_bytes = 0;
    std::size_t topk_w_bytes = 0;

    std::size_t cold_accum_off = 0;
    std::size_t hot_off256_off = 0;
    std::size_t gather_toks_off = 0;
    std::size_t gather_w_off = 0;
    std::size_t gather_x_off = 0;
    std::size_t dev_total_bytes = 0;

    std::size_t h_x_off = 0;
    std::size_t h_topk_ids_off = 0;
    std::size_t h_topk_w_off = 0;
    std::size_t h_cold_accum_off = 0;
    std::size_t h_hot_off256_off = 0;
    std::size_t h_gather_toks_off = 0;
    std::size_t h_gather_w_off = 0;
    std::size_t host_total_bytes = 0;
};

struct ColdSlotItem {
    std::uint32_t tok_idx = 0;
    float weight = 0.0f;
    std::int32_t exp_id = -1;
    std::int32_t exp_key = -1;
};

struct ColdGroupSpan {
    std::int32_t exp_key = -1;
    std::uint32_t start = 0;
    std::uint32_t count = 0;
};

struct CudaMetaLayout {
    std::size_t token_ids_off = 0;
    std::size_t positions_off = 0;
    std::size_t positions_t_off = 0;
    std::size_t positions_h_off = 0;
    std::size_t positions_w_off = 0;
    std::size_t token_seq_slots_off = 0;
    std::size_t last_token_indices_off = 0;
    std::size_t block_table_off = 0;
    std::size_t seq_lens_off = 0;
    std::size_t out_tokens_off = 0;
    std::size_t rng_states_off = 0;
    std::size_t sample_dyn_off = 0;
    std::size_t rep_history_lens_off = 0;
    std::size_t rep_history_off = 0;
    std::uint32_t rep_history_cap_ints = 0;
    std::size_t arena_kv_off256_off = 0;
    std::size_t compact_block_table_off = 0;
    std::size_t compact_seq_lens_off = 0;
    std::size_t total_bytes = 0;
};

struct PendingFuse {
    bool active = false;
    const CudaQuantLinearWeight* head = nullptr;
    const CudaQuantLinearWeight* w1 = nullptr;
    std::size_t x_off = 0;
    std::size_t y0_off = 0;
    std::size_t y1_off = 0;
    std::uint32_t batch_rows = 0;
    std::uint32_t count = 0;

    void reset() noexcept {
        active = false;
        head = nullptr;
        w1 = nullptr;
        x_off = 0;
        y0_off = 0;
        y1_off = 0;
        batch_rows = 0;
        count = 0;
    }
};

/// Isolated per-GPU / per-Stage runtime state owning its own streams, cuBLAS handle,
/// capability flags (`tc_ok`), weights, arena/KV pool, MoE hot cache, and CUDA Graphs.
struct CudaGpuStage {
    static constexpr std::uint32_t kMaxSampleStages = 256U;

    CudaGpuStage() = default;
    ~CudaGpuStage() noexcept;

    CudaGpuStage(const CudaGpuStage&) = delete;
    CudaGpuStage& operator=(const CudaGpuStage&) = delete;

    core::Status init_device_context(const core::GpuDeviceInfo& info,
                                     std::uint64_t active_p2p_mask);
    void destroy_graphs() noexcept;
    void cleanup_gguf_moe_resources() noexcept;
    void reset_device_resources_only() noexcept;
    void destroy_all() noexcept;

    void* alloc_device_bytes(std::size_t bytes);
    float* ensure_tc_partial(std::size_t floats);
    const float* upload_rope_inv_freq(const float* host, std::uint32_t head_dim);

    [[nodiscard]] std::uint32_t layer_count() const noexcept {
        return layer_end >= layer_start ? (layer_end - layer_start) : 0U;
    }

    [[nodiscard]] std::uint8_t* meta_host_ptr(std::size_t off) noexcept {
        return static_cast<std::uint8_t*>(h_meta_pinned) + off;
    }

    [[nodiscard]] bool resolve_scratch_offset(const void* ptr,
                                              const std::uint8_t* host_scratch_base,
                                              std::size_t& out_off) const noexcept;

    core::Status alloc_phys_block_arena_handles(std::int32_t phys_slot) noexcept;
    void free_phys_block_arena_handles(std::int32_t phys_slot) noexcept;

    int stage_idx = 0;
    int device_id = 0;
    cuda::CudaDeviceContext ctx{};
    bool device_ready = false;
    bool tc_ok = false;

    std::uint32_t layer_start = 0;
    std::uint32_t layer_end = 0;
    bool has_embd = false;
    bool has_final_norm = false;
    bool has_lm_head = false;

    std::uint64_t vram_budget_bytes = 0;
    std::uint64_t allocated_vram_bytes = 0;
    std::uint64_t hot_expert_budget_bytes = 0;
    std::uint32_t hot_expert_slots = 0;

    PinnedStagingRing staging_ring;
    std::vector<cuda::OwnedDeviceBuffer> owned_buffers;

    // Weights owned by this stage.
    std::vector<std::unique_ptr<CudaQuantLinearWeight>> quant_weights;
    std::vector<std::unique_ptr<CudaGgufLinearWeight>> gguf_linear_weights;
    std::unique_ptr<CudaGgufTensor> gguf_embed;
    std::unique_ptr<CudaGgufLinearWeight> gguf_lm_head;

    // Scratchpad & compute staging.
    std::uint8_t* d_scratch = nullptr;
    std::size_t d_scratch_bytes = 0;
    cuda_kernels::CudaQ8Block* d_xq = nullptr;
    std::size_t d_xq_bytes = 0;
    std::size_t xq_cached_x_off = SIZE_MAX;
    std::uint32_t xq_cached_rows = 0;
    std::uint32_t xq_cached_in = 0;
    bool xq_valid = false;
    float* d_attn_partial = nullptr;
    std::size_t d_attn_partial_bytes = 0;
    void* d_gemm_weight_f16 = nullptr;
    std::size_t gemm_staging_bytes = 0;
    float* d_tc_partial = nullptr;
    std::size_t d_tc_partial_floats = 0;
    std::uint8_t* d_int8_wire = nullptr;
    float* d_rope_inv_freq = nullptr;
    const float* cached_rope_inv_host = nullptr;
    std::size_t cached_rope_inv_floats = 0;

    // Step metadata & Unified VRAM Arena (KV + Safetensors Hot Experts).
    CudaMetaLayout meta_layout{};
    std::uint8_t* d_meta = nullptr;
    void* h_meta_pinned = nullptr;
    std::uint8_t* d_arena = nullptr;
    core::UnifiedVramArena arena;
    core::HeteroPlan hetero_plan{};
    bool hetero_offload_active = false;
    std::uint32_t arena_kv_slots_per_layer = 0;
    std::vector<std::int32_t> arena_kv_handles;
    std::vector<std::int32_t> phys_blk_refcnt;
    std::vector<std::int32_t> slot_bound_blocks;
    std::vector<std::uint32_t> slot_bound_highwater;

    // Safetensors MoE hetero swap & streams.
    cudaStream_t stream_xfer = nullptr;
    cudaEvent_t ev_router_ready = nullptr;
    cudaEvent_t ev_cpu_done = nullptr;
    cudaEvent_t ev_trackb_ready[2] = {nullptr, nullptr};
    cudaEvent_t ev_trackb_compute_done[2] = {nullptr, nullptr};
    bool trackb_compute_armed[2] = {false, false};
    std::uint8_t* d_hetero_swap = nullptr;
    void* h_pinned_hetero_swap = nullptr;
    std::uint8_t* d_trackb_buf[2] = {nullptr, nullptr};
    void* h_pinned_trackb[2] = {nullptr, nullptr};
    CudaHeteroSwapLayout swap_layout{};
    std::vector<ColdSlotItem> cold_slots;
    std::vector<ColdGroupSpan> cold_groups;
    std::vector<std::uint32_t> pinned_arena_pages_this_step;
    std::vector<std::uint32_t> hetero_miss_counts;

    // Tiered KV device buffers (used in single-GPU mode).
    void* h_kv_bounce_pinned = nullptr;
    std::size_t h_kv_bounce_bytes = 0;
    std::size_t h_q_readback_offset = 0;
    std::size_t h_meta_offload_offset = 0;
    std::uint8_t* d_page_meta = nullptr;
    std::size_t d_page_meta_bytes = 0;
    std::uint32_t d_page_meta_total_uids = 0;
    std::size_t d_page_meta_stride = 0;
    float* d_meta_scores = nullptr;
    float* h_meta_scores_pinned = nullptr;
    std::size_t h_meta_scores_cap_floats = 0;
    cudaEvent_t kv_dma_sync_event = nullptr;

    // GGUF MoE per-stage buffers & hot-slot cache.
    std::uint32_t gguf_moe_hot_slots = 0;
    std::uint32_t gguf_moe_total_experts = 0;
    std::vector<std::unique_ptr<GgufMoeLayerMeta>> gguf_moe_layers;
    std::uint64_t gguf_moe_host_bytes = 0;
    std::size_t gguf_moe_gate_cap = 0;
    std::size_t gguf_moe_up_cap = 0;
    std::size_t gguf_moe_down_cap = 0;
    std::size_t gguf_moe_slot_stride = 0;
    std::size_t gguf_moe_gate_off = 0;
    std::size_t gguf_moe_up_off = 0;
    std::size_t gguf_moe_down_off = 0;
    std::uint8_t* d_moe_hot = nullptr;
    std::vector<GgufMoeHotSlot> moe_slots;
    std::vector<std::int32_t> moe_expert_slot;
    std::vector<std::uint8_t> moe_promoting;
    std::vector<float> moe_heat;
    std::vector<std::uint64_t> moe_last_hit_step;
    cudaStream_t moe_migrate_stream = nullptr;
    std::uint64_t moe_migrations = 0;
    std::uint64_t moe_total_evals = 0;
    std::uint64_t moe_hot_evals = 0;
    std::uint64_t moe_cold_evals = 0;
    std::uint32_t moe_max_tokens = 0;
    std::uint32_t moe_max_pairs = 0;
    std::uint8_t* d_moe_gather_x = nullptr;
    cuda_kernels::CudaQ8Block* d_moe_xq = nullptr;
    void* d_moe_gate = nullptr;
    void* d_moe_up = nullptr;
    void* d_moe_out = nullptr;
    std::int32_t* d_moe_pair_toks = nullptr;
    float* d_moe_pair_w = nullptr;
    std::uint32_t moe_fused_cap_k = 0;
    bool moe_fused_all_layers_ready = false;
    std::uint64_t moe_mig_budget_step = 0;
    std::uint32_t moe_mig_budget_used = 0;
    const void** d_moe_hot_gate_ptrs = nullptr;
    const void** d_moe_hot_up_ptrs = nullptr;
    const void** d_moe_hot_down_ptrs = nullptr;
    std::vector<const void*> h_moe_hot_gate_ptrs;
    std::vector<const void*> h_moe_hot_up_ptrs;
    std::vector<const void*> h_moe_hot_down_ptrs;
    std::vector<std::int32_t> h_moe_hot_ids;
    std::vector<float> h_moe_hot_w;
    void* d_moe_cold_f16 = nullptr;
    void* h_moe_pinned_base = nullptr;
    void* h_moe_hidden_pinned = nullptr;
    std::uint16_t* h_moe_cold_f16_pinned = nullptr;
    float* h_moe_cold_accum = nullptr;
    std::vector<GgufMoePair> moe_pairs;
    std::vector<std::int32_t> moe_sorted_toks;
    std::vector<float> moe_sorted_w;
    std::vector<std::int32_t> moe_h_ids;
    std::vector<float> moe_h_w;
    std::vector<float> h_moe_hidden_f32;
    std::vector<GgufMoeColdGroup> moe_cold_groups;
    std::vector<float> moe_cpu_x;
    std::vector<float> moe_cpu_gate;
    std::vector<float> moe_cpu_up;
    std::vector<float> moe_cpu_out;

    // Speculative & sampling buffers (allocated on head_stage_idx).
    cuda_kernels::CudaSampleCandidate* d_sample_partials = nullptr;
    float* d_spec_probabilities = nullptr;
    cuda_kernels::CudaSpecWorkspace d_spec_workspace{};
    const float** d_spec_drafts = nullptr;
    std::int32_t* d_spec_ids = nullptr;
    cuda_kernels::CudaSpecResult* d_spec_result = nullptr;
    std::array<SpeculativeDistribution, 6> spec_snapshots{};

    // Per-stage CUDA Graphs (keyed by Decode bucket B in {1,2,4,8} and num_seqs in {1..8}).
    std::array<cudaGraphExec_t, 9> graph_body{};
    std::array<std::array<cudaGraphExec_t, 9>, 9> graph_head{};
    std::uint64_t body_graph_replays = 0;
    std::uint64_t head_graph_replays = 0;

    // Fixed-address FP32 RecurrentStatePool & Gated DeltaNet scratch (allocated via alloc_device_bytes).
    core::RecurrentStateLayout recurrent_layout;
    float* d_recurrent_state_pool = nullptr;
    std::size_t recurrent_state_seq_stride_floats = 0;
    std::size_t recurrent_state_total_bytes = 0;
    std::uint32_t recurrent_max_concurrency = 0;
    std::uint32_t gdn_max_tokens = 0;
    void* d_gdn_qkv = nullptr;
    float* d_gdn_qkv_conv = nullptr;
    void* d_gdn_z = nullptr;
    void* d_gdn_alpha = nullptr;
    void* d_gdn_beta = nullptr;
    float* d_gdn_attn_out = nullptr;
    void* d_gdn_gated_out = nullptr;
    void* d_attn_q_full = nullptr;
    void* d_attn_gate = nullptr;

    // Per-step stage state.
    const std::uint8_t* host_kv_k_base = nullptr;
    const std::uint8_t* host_kv_v_base = nullptr;
    bool host_kv_latched = false;
    bool kv_meta_copied_this_step = false;
    bool seq_lens_copied_this_step = false;
    bool capturing_body = false;
    bool replaying_body = false;
    std::uint32_t body_bucket = 0;
    bool capturing_head = false;
    bool replaying_head = false;
    std::uint32_t head_seqs = 0;
    PendingFuse pending_fuse;
};

} // namespace udf::backends
