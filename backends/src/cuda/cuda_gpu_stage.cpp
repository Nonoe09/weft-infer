#include "cuda_gpu_stage.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace udf::backends {

core::Status PinnedStagingRing::init(int device_id) {
    if (base_ptr_) {
        return core::Status::Ok();
    }
    device_id_ = device_id;
    cuda::ScopedCudaDevice guard(device_id_);
    if (!guard.ok()) {
        return core::Status::InternalError("ScopedCudaDevice failed in PinnedStagingRing::init");
    }
    if (cudaStreamCreateWithFlags(&upload_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        (void)cudaGetLastError();
        return core::Status::InternalError("Failed to create CUDA upload stream");
    }
    if (cudaHostAlloc(&base_ptr_, kTotalBytes, cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError();
        destroy();
        return core::Status::InternalError("Failed to allocate 64 MiB CUDA pinned staging ring");
    }
    for (std::size_t i = 0; i < kNumSlots; ++i) {
        if (cudaEventCreateWithFlags(&events_[i], cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            destroy();
            return core::Status::InternalError("Failed to create CUDA staging event");
        }
        event_armed_[i] = false;
    }
    next_slot_ = 0;
    return core::Status::Ok();
}

void PinnedStagingRing::destroy() noexcept {
    cuda::ScopedCudaDevice guard(device_id_);
    if (upload_stream_ && guard.ok()) {
        if (cudaStreamSynchronize(upload_stream_) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    for (std::size_t i = 0; i < kNumSlots; ++i) {
        if (events_[i]) {
            if (guard.ok() && cudaEventDestroy(events_[i]) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            events_[i] = nullptr;
        }
        event_armed_[i] = false;
    }
    if (base_ptr_) {
        if (cudaFreeHost(base_ptr_) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        base_ptr_ = nullptr;
    }
    if (upload_stream_) {
        if (guard.ok() && cudaStreamDestroy(upload_stream_) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        upload_stream_ = nullptr;
    }
}

std::uint8_t* PinnedStagingRing::acquire_slot(std::size_t needed_bytes) {
    if (needed_bytes > kSlotBytes || !base_ptr_) {
        return nullptr;
    }
    cuda::ScopedCudaDevice guard(device_id_);
    if (!guard.ok()) {
        return nullptr;
    }
    if (event_armed_[next_slot_]) {
        if (cudaEventSynchronize(events_[next_slot_]) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        event_armed_[next_slot_] = false;
    }
    return static_cast<std::uint8_t*>(base_ptr_) + next_slot_ * kSlotBytes;
}

core::Status PinnedStagingRing::submit_slot_async(void* d_dst, std::size_t bytes) {
    if (bytes == 0) {
        return core::Status::Ok();
    }
    if (bytes > kSlotBytes || !base_ptr_ || !upload_stream_) {
        return core::Status::InvalidArgument("Invalid staging slot upload size");
    }
    cuda::ScopedCudaDevice guard(device_id_);
    if (!guard.ok()) {
        return core::Status::InternalError("ScopedCudaDevice failed in submit_slot_async");
    }
    const std::uint8_t* src =
        static_cast<const std::uint8_t*>(base_ptr_) + next_slot_ * kSlotBytes;
    if (cudaMemcpyAsync(d_dst, src, bytes, cudaMemcpyHostToDevice, upload_stream_) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return core::Status::InternalError("cudaMemcpyAsync H2D failed during weight upload");
    }
    if (cudaEventRecord(events_[next_slot_], upload_stream_) != cudaSuccess) {
        (void)cudaGetLastError();
        return core::Status::InternalError("cudaEventRecord failed in staging ring");
    }
    event_armed_[next_slot_] = true;
    next_slot_ = (next_slot_ + 1) % kNumSlots;
    return core::Status::Ok();
}

core::Status PinnedStagingRing::upload_host_span_chunked(void* d_dst,
                                                         const void* h_src,
                                                         std::size_t total_bytes) {
    const auto* src_u8 = static_cast<const std::uint8_t*>(h_src);
    auto* dst_u8 = static_cast<std::uint8_t*>(d_dst);
    std::size_t off = 0;
    while (off < total_bytes) {
        const std::size_t chunk = std::min(kSlotBytes, total_bytes - off);
        std::uint8_t* slot = acquire_slot(chunk);
        if (!slot) {
            return core::Status::InternalError("Failed to acquire staging slot");
        }
        std::memcpy(slot, src_u8 + off, chunk);
        if (auto st = submit_slot_async(dst_u8 + off, chunk); !st.ok()) {
            return st;
        }
        off += chunk;
    }
    return core::Status::Ok();
}

core::Status PinnedStagingRing::drain() const {
    if (!upload_stream_) {
        return core::Status::Ok();
    }
    cuda::ScopedCudaDevice guard(device_id_);
    if (!guard.ok()) {
        return core::Status::InternalError("ScopedCudaDevice failed in PinnedStagingRing::drain");
    }
    if (cudaStreamSynchronize(upload_stream_) != cudaSuccess) {
        (void)cudaGetLastError();
        return core::Status::InternalError("CUDA upload stream sync failed");
    }
    return core::Status::Ok();
}

CudaGpuStage::~CudaGpuStage() noexcept {
    destroy_all();
}

core::Status CudaGpuStage::init_device_context(const core::GpuDeviceInfo& info,
                                               std::uint64_t active_p2p_mask) {
    destroy_all();
    device_id = info.device_id;
    ctx.info = info;
    ctx.active_p2p_peer_mask = active_p2p_mask;
    tc_ok = (info.sm_major >= 8) && (std::getenv("WEFT_TC_VERIFY") != nullptr);

    cuda::ScopedCudaDevice guard(device_id);
    if (!guard.ok()) {
        return core::Status::InternalError(
            "Failed to select CUDA device " + std::to_string(device_id));
    }
    if (cudaStreamCreateWithFlags(&ctx.compute_stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void)cudaGetLastError();
        return core::Status::InternalError(
            "Failed to create compute_stream on CUDA device " + std::to_string(device_id));
    }
    if (cudaStreamCreateWithFlags(&ctx.dma_stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void)cudaGetLastError();
        ctx.destroy();
        return core::Status::InternalError(
            "Failed to create dma_stream on CUDA device " + std::to_string(device_id));
    }
    if (cublasCreate(&ctx.cublas) != CUBLAS_STATUS_SUCCESS) {
        ctx.destroy();
        return core::Status::InternalError(
            "Failed to create cublasHandle_t on CUDA device " + std::to_string(device_id));
    }
    if (cublasSetStream(ctx.cublas, ctx.compute_stream) != CUBLAS_STATUS_SUCCESS) {
        ctx.destroy();
        return core::Status::InternalError(
            "Failed to bind cublasHandle_t to compute_stream on CUDA device " +
            std::to_string(device_id));
    }
    device_ready = true;
    return core::Status::Ok();
}

void CudaGpuStage::destroy_graphs() noexcept {
    cuda::ScopedCudaDevice guard(device_id);
    for (auto& g : graph_body) {
        if (g) {
            if (guard.ok()) {
                (void)cudaGraphExecDestroy(g);
            }
            g = nullptr;
        }
    }
    for (auto& row : graph_head) {
        for (auto& g : row) {
            if (g) {
                if (guard.ok()) {
                    (void)cudaGraphExecDestroy(g);
                }
                g = nullptr;
            }
        }
    }
    capturing_body = false;
    replaying_body = false;
    capturing_head = false;
    replaying_head = false;
    body_bucket = 0;
    head_seqs = 0;
}

void CudaGpuStage::cleanup_gguf_moe_resources() noexcept {
    cuda::ScopedCudaDevice guard(device_id);
    if (moe_migrate_stream) {
        if (guard.ok()) {
            if (cudaStreamSynchronize(moe_migrate_stream) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            if (cudaStreamDestroy(moe_migrate_stream) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
        moe_migrate_stream = nullptr;
    }
    for (auto& s : moe_slots) {
        if (s.ev) {
            if (guard.ok() && cudaEventDestroy(s.ev) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            s.ev = nullptr;
        }
    }
    moe_slots.clear();
    if (h_moe_pinned_base) {
        if (cudaFreeHost(h_moe_pinned_base) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        h_moe_pinned_base = nullptr;
    }
    h_moe_hidden_pinned = nullptr;
    h_moe_cold_f16_pinned = nullptr;
    h_moe_cold_accum = nullptr;
    gguf_moe_hot_slots = 0;
    gguf_moe_total_experts = 0;
    gguf_moe_layers.clear();
    gguf_moe_host_bytes = 0;
    gguf_moe_gate_cap = gguf_moe_up_cap = gguf_moe_down_cap = 0;
    gguf_moe_slot_stride = 0;
    gguf_moe_gate_off = gguf_moe_up_off = gguf_moe_down_off = 0;
    d_moe_hot = nullptr;
    moe_expert_slot.clear();
    moe_promoting.clear();
    moe_heat.clear();
    moe_last_hit_step.clear();
    moe_migrations = 0;
    moe_total_evals = 0;
    moe_hot_evals = 0;
    moe_cold_evals = 0;
    d_moe_gather_x = nullptr;
    d_moe_xq = nullptr;
    d_moe_gate = nullptr;
    d_moe_up = nullptr;
    d_moe_out = nullptr;
    d_moe_pair_toks = nullptr;
    d_moe_pair_w = nullptr;
    d_moe_cold_f16 = nullptr;
    moe_max_tokens = 0;
    moe_max_pairs = 0;
    moe_pairs.clear();
    moe_sorted_toks.clear();
    moe_sorted_w.clear();
    moe_h_ids.clear();
    moe_h_w.clear();
    h_moe_hidden_f32.clear();
    moe_cold_groups.clear();
    moe_cpu_x.clear();
    moe_cpu_gate.clear();
    moe_cpu_up.clear();
    moe_cpu_out.clear();
}

void CudaGpuStage::reset_device_resources_only() noexcept {
    cuda::ScopedCudaDevice guard(device_id);
    cleanup_gguf_moe_resources();
    if (ctx.compute_stream && guard.ok()) {
        if (cudaStreamSynchronize(ctx.compute_stream) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    if (ctx.dma_stream && guard.ok()) {
        if (cudaStreamSynchronize(ctx.dma_stream) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    if (stream_xfer && guard.ok()) {
        if (cudaStreamSynchronize(stream_xfer) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    destroy_graphs();
    quant_weights.clear();
    gguf_linear_weights.clear();
    gguf_embed.reset();
    gguf_lm_head.reset();

    for (std::size_t i = owned_buffers.size(); i > 0U; --i) {
        owned_buffers[i - 1U].reset();
    }
    owned_buffers.clear();

    if (h_meta_pinned) {
        (void)cudaFreeHost(h_meta_pinned);
        h_meta_pinned = nullptr;
    }
    if (h_pinned_hetero_swap) {
        (void)cudaFreeHost(h_pinned_hetero_swap);
        h_pinned_hetero_swap = nullptr;
    }
    if (h_kv_bounce_pinned) {
        (void)cudaFreeHost(h_kv_bounce_pinned);
        h_kv_bounce_pinned = nullptr;
    }
    if (kv_dma_sync_event) {
        if (guard.ok()) {
            (void)cudaEventDestroy(kv_dma_sync_event);
        }
        kv_dma_sync_event = nullptr;
    }
    if (h_meta_scores_pinned) {
        (void)cudaFreeHost(h_meta_scores_pinned);
        h_meta_scores_pinned = nullptr;
    }
    for (int p = 0; p < 2; ++p) {
        if (h_pinned_trackb[p]) {
            (void)cudaFreeHost(h_pinned_trackb[p]);
            h_pinned_trackb[p] = nullptr;
        }
        d_trackb_buf[p] = nullptr;
        if (ev_trackb_ready[p]) {
            if (guard.ok()) {
                (void)cudaEventDestroy(ev_trackb_ready[p]);
            }
            ev_trackb_ready[p] = nullptr;
        }
        if (ev_trackb_compute_done[p]) {
            if (guard.ok()) {
                (void)cudaEventDestroy(ev_trackb_compute_done[p]);
            }
            ev_trackb_compute_done[p] = nullptr;
        }
        trackb_compute_armed[p] = false;
    }
    if (ev_router_ready) {
        if (guard.ok()) {
            (void)cudaEventDestroy(ev_router_ready);
        }
        ev_router_ready = nullptr;
    }
    if (ev_cpu_done) {
        if (guard.ok()) {
            (void)cudaEventDestroy(ev_cpu_done);
        }
        ev_cpu_done = nullptr;
    }
    if (stream_xfer) {
        if (guard.ok()) {
            (void)cudaStreamDestroy(stream_xfer);
        }
        stream_xfer = nullptr;
    }

    d_scratch = nullptr;
    d_scratch_bytes = 0;
    d_xq = nullptr;
    d_xq_bytes = 0;
    xq_valid = false;
    xq_cached_x_off = SIZE_MAX;
    xq_cached_rows = 0;
    xq_cached_in = 0;
    d_attn_partial = nullptr;
    d_attn_partial_bytes = 0;
    d_gemm_weight_f16 = nullptr;
    gemm_staging_bytes = 0;
    d_tc_partial = nullptr;
    d_tc_partial_floats = 0;
    d_int8_wire = nullptr;
    d_rope_inv_freq = nullptr;
    cached_rope_inv_host = nullptr;
    cached_rope_inv_floats = 0;

    meta_layout = CudaMetaLayout{};
    d_meta = nullptr;
    d_arena = nullptr;
    arena = core::UnifiedVramArena{};
    hetero_plan = core::HeteroPlan{};
    hetero_offload_active = false;
    arena_kv_slots_per_layer = 0;
    arena_kv_handles.clear();
    phys_blk_refcnt.clear();
    slot_bound_blocks.clear();
    slot_bound_highwater.clear();

    d_hetero_swap = nullptr;
    swap_layout = CudaHeteroSwapLayout{};
    cold_slots.clear();
    cold_groups.clear();
    pinned_arena_pages_this_step.clear();
    hetero_miss_counts.clear();

    h_kv_bounce_bytes = 0;
    h_q_readback_offset = 0;
    h_meta_offload_offset = 0;
    d_page_meta = nullptr;
    d_page_meta_bytes = 0;
    d_page_meta_total_uids = 0;
    d_page_meta_stride = 0;
    d_meta_scores = nullptr;
    h_meta_scores_cap_floats = 0;

    d_sample_partials = nullptr;
    d_spec_probabilities = nullptr;
    d_spec_workspace = {};
    d_spec_drafts = nullptr;
    d_spec_ids = nullptr;
    d_spec_result = nullptr;
    spec_snapshots = {};

    allocated_vram_bytes = 0;
    body_graph_replays = 0;
    head_graph_replays = 0;
    host_kv_k_base = nullptr;
    host_kv_v_base = nullptr;
    host_kv_latched = false;
    kv_meta_copied_this_step = false;
    seq_lens_copied_this_step = false;
    pending_fuse.reset();
}

void CudaGpuStage::destroy_all() noexcept {
    reset_device_resources_only();
    staging_ring.destroy();
    ctx.destroy();
    device_ready = false;
}

void* CudaGpuStage::alloc_device_bytes(std::size_t bytes) {
    const std::size_t alloc_sz = std::max<std::size_t>(kCudaAlignBytes, cuda_align_up(bytes, kCudaAlignBytes));
    if (vram_budget_bytes > 0ULL && allocated_vram_bytes + alloc_sz > vram_budget_bytes) {
        return nullptr;
    }
    auto buf_res = cuda::OwnedDeviceBuffer::allocate(device_id, alloc_sz);
    if (!buf_res.ok() || !buf_res.value()) {
        return nullptr;
    }
    void* ptr = buf_res.value().data();
    allocated_vram_bytes += alloc_sz;
    owned_buffers.push_back(std::move(buf_res.value()));
    return ptr;
}

float* CudaGpuStage::ensure_tc_partial(std::size_t floats) {
    if (floats > d_tc_partial_floats) {
        void* p = alloc_device_bytes(floats * sizeof(float));
        if (!p) {
            return nullptr;
        }
        d_tc_partial = static_cast<float*>(p);
        d_tc_partial_floats = floats;
    }
    return d_tc_partial;
}

const float* CudaGpuStage::upload_rope_inv_freq(const float* host, std::uint32_t head_dim) {
    if (!host || head_dim < 2U) {
        return nullptr;
    }
    const std::size_t floats = head_dim / 2U;
    if (!d_rope_inv_freq) {
        void* p = alloc_device_bytes(64U * sizeof(float));
        if (!p) {
            d_rope_inv_freq = nullptr;
            return nullptr;
        }
        d_rope_inv_freq = static_cast<float*>(p);
        cached_rope_inv_host = nullptr;
    }
    if (cached_rope_inv_host != host || cached_rope_inv_floats != floats) {
        cuda::ScopedCudaDevice guard(device_id);
        if (!guard.ok()) {
            return nullptr;
        }
        if (cudaMemcpyAsync(d_rope_inv_freq, host, floats * sizeof(float),
                            cudaMemcpyHostToDevice, ctx.compute_stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        cached_rope_inv_host = host;
        cached_rope_inv_floats = floats;
    }
    return d_rope_inv_freq;
}

bool CudaGpuStage::resolve_scratch_offset(const void* ptr,
                                          const std::uint8_t* host_scratch_base,
                                          std::size_t& out_off) const noexcept {
    if (!ptr || !host_scratch_base || !d_scratch) {
        return false;
    }
    const auto* p = static_cast<const std::uint8_t*>(ptr);
    if (p < host_scratch_base) {
        return false;
    }
    const std::size_t off = static_cast<std::size_t>(p - host_scratch_base);
    if (off >= d_scratch_bytes || d_scratch_bytes == 0U) {
        return false;
    }
    out_off = off;
    return true;
}

core::Status CudaGpuStage::alloc_phys_block_arena_handles(std::int32_t phys_slot) noexcept {
    if (phys_slot < 0 || !h_meta_pinned) {
        return core::Status::InvalidArgument("Invalid phys_slot for stage arena KV alloc");
    }
    auto* off_ptr = reinterpret_cast<std::uint32_t*>(
        meta_host_ptr(meta_layout.arena_kv_off256_off));
    const std::uint32_t nlayers = layer_count();
    for (std::uint32_t l = 0; l < nlayers; ++l) {
        auto bres = arena.alloc_kv_block();
        if (!bres.ok()) {
            for (std::uint32_t rl = 0; rl < l; ++rl) {
                const std::size_t ridx =
                    static_cast<std::size_t>(rl) * arena_kv_slots_per_layer +
                    static_cast<std::uint32_t>(phys_slot);
                if (arena_kv_handles[ridx] >= 0) {
                    arena.free_kv_block(static_cast<std::uint32_t>(arena_kv_handles[ridx]));
                    arena_kv_handles[ridx] = -1;
                    off_ptr[ridx] = 0U;
                }
            }
            return bres.status();
        }
        const std::uint32_t h = bres.value();
        const std::size_t idx =
            static_cast<std::size_t>(l) * arena_kv_slots_per_layer +
            static_cast<std::uint32_t>(phys_slot);
        arena_kv_handles[idx] = static_cast<std::int32_t>(h);
        off_ptr[idx] = static_cast<std::uint32_t>(arena.kv_block_offset_bytes(h) >> 8);
    }
    return core::Status::Ok();
}

void CudaGpuStage::free_phys_block_arena_handles(std::int32_t phys_slot) noexcept {
    if (phys_slot < 0 || !h_meta_pinned) {
        return;
    }
    auto* off_ptr = reinterpret_cast<std::uint32_t*>(
        meta_host_ptr(meta_layout.arena_kv_off256_off));
    const std::uint32_t nlayers = layer_count();
    for (std::uint32_t l = 0; l < nlayers; ++l) {
        const std::size_t idx =
            static_cast<std::size_t>(l) * arena_kv_slots_per_layer +
            static_cast<std::uint32_t>(phys_slot);
        if (idx < arena_kv_handles.size() && arena_kv_handles[idx] >= 0) {
            arena.free_kv_block(static_cast<std::uint32_t>(arena_kv_handles[idx]));
            arena_kv_handles[idx] = -1;
            off_ptr[idx] = 0U;
        }
    }
}

} // namespace udf::backends
