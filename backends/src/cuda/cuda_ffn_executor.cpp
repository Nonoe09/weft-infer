// CUDA FFN/MoE executor: Dense MLP, 5-kernel Fused Grouped MoE, 2-barrier CPU cold pool, and async migration.
// Part of the zero-behavior-change 5-module split of `cuda_execution_session.cpp`.

#include "cuda_session_state.hpp"

namespace udf::backends {
using namespace cuda_detail;

core::Status CudaExecutionSession::linear_quant(const void* x_ptr,
                          const core::QuantLinearHandle& weight,
                          void* out_ptr,
                          std::uint32_t batch_rows) {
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

core::Status CudaExecutionSession::swiglu(const void* gate_ptr,
                    const void* up_ptr,
                    void* out_ptr,
                    std::uint32_t rows,
                    std::uint32_t inter_dim) {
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

core::Status CudaExecutionSession::moe_router_topk(const void* hidden_ptr,
                               const core::DeviceSlice& router_w,
                               std::int32_t* topk_ids_out,
                               float* topk_weights_out,
                               std::uint32_t num_tokens,
                               std::uint32_t hidden_size,
                               std::uint32_t num_experts,
                               std::uint32_t top_k,
                               bool norm_topk_prob) {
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

core::Status CudaExecutionSession::moe_grouped_forward_and_combine(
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
    std::uint32_t top_k) {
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

core::Status CudaExecutionSession::moe_shared_expert_add(const void* hidden_ptr,
                                   const core::ExpertWeightsHandles& shared_expert,
                                   const core::DeviceSlice& shared_expert_gate_w,
                                   void* shared_gate_scratch,
                                   void* shared_up_scratch,
                                   void* shared_out_scratch,
                                   void* accum_io_ptr,
                                   std::uint32_t num_tokens,
                                   std::uint32_t hidden_size,
                                   std::uint32_t shared_inter_size) {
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

bool CudaExecutionSession::gguf_gemm_supported(core::GgmlType type) const noexcept {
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

void CudaExecutionSession::allocate_gemm_staging(CudaGpuStage& s, const core::ModelConfig& cfg) noexcept {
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

core::Status CudaExecutionSession::run_gguf_gemm(CudaGpuStage& s, const CudaGgufLinearWeight& gw, const void* d_x,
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

void CudaExecutionSession::launch_single_linear(const CudaQuantLinearWeight* cw,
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

void CudaExecutionSession::launch_fused_multi_w4a16(CudaGpuStage& s,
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

bool CudaExecutionSession::tc_eligible(const CudaQuantLinearWeight* cw) const noexcept {
        return cw && cw->in_features % 16U == 0U && cw->in_features % 8U == 0U &&
               cw->group_size >= 16U && cw->group_size % 16U == 0U &&
               cw->in_features % cw->group_size == 0U && cw->out_features > 0U;
    }

std::uint32_t CudaExecutionSession::tc_split_for(std::uint32_t n, std::uint32_t k) noexcept {
        const std::uint32_t blocks_n = (n + 63U) / 64U;
        if (k % 512U != 0U) return 1U;
        if (blocks_n < 160U) return 8U;
        if (blocks_n < 320U && k >= 2048U) return 4U;
        return 1U;
    }

bool CudaExecutionSession::launch_tc_linear(CudaGpuStage& s,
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

void CudaExecutionSession::flush_pending_fuse(CudaGpuStage& s) {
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

void CudaExecutionSession::poll_gguf_moe_migrations(CudaGpuStage& s) noexcept {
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

void CudaExecutionSession::maybe_promote_gguf_moe(CudaGpuStage& s,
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

void CudaExecutionSession::cpu_moe_run_rows(const CpuGgufLinearWeight& w, const CpuQ8ActivationBuffer& qact,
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

void CudaExecutionSession::cpu_moe_expert_eval_batch(CudaGpuStage& s,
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

core::Status CudaExecutionSession::moe_grouped_forward_gguf(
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

        // Step 2A / 4A: Zero-sync full-VRAM Fused Grouped MoE Decode fast path for batch=1..8
        // (5 kernels/layer, ZERO D2H sync, ZERO CPU sort, ZERO H2D upload, 100% deterministic,
        // Per-Stage CUDA Graph safe).
        if (!gguf_moe_hybrid_ && num_tokens >= 1U && num_tokens <= 8U &&
            top_k <= s.moe_fused_cap_k) {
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
                    s.d_scratch + h_off, s.d_moe_xq, num_tokens, hidden_size, s.ctx.compute_stream);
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
                    s.d_moe_xq, s.d_moe_gate, p_gu, s.ctx.compute_stream, num_tokens);
                cuda_kernels::launch_quantize_x_q8(
                    s.d_moe_gate, s.d_moe_xq, total_slots, moe_inter_size, s.ctx.compute_stream);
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
                    s.d_moe_xq, s.d_moe_out, p_dn, s.ctx.compute_stream, num_tokens);
                cuda_kernels::launch_moe_weighted_reduce_deterministic_f16(
                    s.d_moe_out, reinterpret_cast<const float*>(s.d_scratch + tw_off),
                    s.d_scratch + acc_off, top_k, hidden_size, false, s.ctx.compute_stream,
                    num_tokens);
                s.moe_hot_evals += total_slots;
                s.moe_total_evals += total_slots;
                if (_pf) {
                    _mp.fused_active = true;
                    _mp.decode_calls++;
                    _mp.d_hot_evals += total_slots;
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

} // namespace udf::backends
