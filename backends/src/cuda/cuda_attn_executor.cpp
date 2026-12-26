// CUDA attention executor: RMSNorm, QK-Norm/RoPE/KV append (fp16/q8_0/k8v4/q4_0), and PagedAttention.
// Part of the zero-behavior-change 5-module split of `cuda_execution_session.cpp`.

#include "cuda_session_state.hpp"

namespace udf::backends {
using namespace cuda_detail;

core::Status CudaExecutionSession::rmsnorm_residual(const void* x_ptr,
                                void* residual_io_ptr,
                                const core::DeviceSlice& weight,
                                void* out_ptr,
                                float eps,
                                std::uint32_t rows,
                                std::uint32_t hidden_size) {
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

// v0.3.0 extension point: LinearRecurrent (GatedDeltaNet) / SparseAttention (QSA)
core::Status CudaExecutionSession::qk_norm_rope_and_append_kv(void* q_buf_ptr,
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
                                        const float* rope_inv_freq) {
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

core::Status CudaExecutionSession::inject_token_embeddings(const float* features,
                                     const std::int32_t* rows,
                                     std::uint32_t num_rows,
                                     void* hidden,
                                     std::uint32_t hidden_size) {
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

core::Status CudaExecutionSession::qk_norm_rope_and_append_kv_mrope(
    void* q_buf_ptr, void* k_buf_ptr, const void* v_buf_ptr, const core::DeviceSlice& q_norm_w,
    const core::DeviceSlice& k_norm_w, void* kv_cache_k_ptr, void* kv_cache_v_ptr,
    const std::int32_t* block_table, const std::int32_t* positions,
    const std::int32_t* token_seq_slots, std::uint32_t num_tokens,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t block_size, std::uint32_t max_blocks_per_seq, float rope_theta,
    float rms_eps, const float* rope_inv_freq, const std::int32_t* positions_t,
    const std::int32_t* positions_h, const std::int32_t* positions_w,
    std::uint32_t mrope_s0, std::uint32_t mrope_s1) {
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

core::Status CudaExecutionSession::paged_attention(const void* q_buf_ptr,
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
                             std::uint32_t max_blocks_per_seq) {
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
        if (!s.seq_lens_copied_this_step) {
            const std::size_t sl_rows =
                s.capturing_body ? kv_plan_.max_seqs : kv_max_seq_slots_this_step_;
            const std::size_t sl_b = sl_rows * sizeof(std::int32_t);
            std::memcpy(s.meta_host_ptr(s.meta_layout.seq_lens_off), seq_lens, sl_b);
            if (!s.replaying_body) {
                cudaMemcpyAsync(s.d_meta + s.meta_layout.seq_lens_off,
                                s.meta_host_ptr(s.meta_layout.seq_lens_off), sl_b,
                                cudaMemcpyHostToDevice, s.ctx.compute_stream);
            }
            s.seq_lens_copied_this_step = true;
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
        const bool tiered_all_resident =
            !tiered_kv_.active || hiradix_active_ || !tiered_kv_.has_offloaded_blocks();
        const bool split_cap_ok =
            tiered_all_resident && s.d_attn_partial != nullptr && num_tokens <= 16U &&
            d_true_seq_lens == nullptr &&
            s.d_attn_partial_bytes >=
                16ULL * static_cast<std::size_t>(num_q_heads) * 8ULL *
                    (static_cast<std::size_t>(head_dim) + 2ULL) * sizeof(float);
        if (opts_.kv_quant == core::KvCacheQuant::Q4_0) {
            const std::uint32_t q4_split_count = split_cap_ok ? 8U : 0U;
            cuda_kernels::launch_paged_attention_q4(
                s.d_scratch + q_off, s.d_arena, d_attn_bt, d_attn_seq_lens,
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off),
                reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off),
                s.d_scratch + out_off, num_tokens, num_q_heads, num_kv_heads, head_dim, block_size,
                attn_bt_stride, inv_sqrt_d, s.ctx.compute_stream, layer_kv_off256,
                static_cast<std::uint32_t>(kv_plan_.k_block_bytes),
                static_cast<std::uint32_t>(kv_plan_.v_block_bytes),
                split_cap_ok ? s.d_attn_partial : nullptr, q4_split_count, single_seq_batch);
            ++cur_layer_idx_;
            return core::Status::Ok();
        }
        if (opts_.kv_quant == core::KvCacheQuant::K8V4) {
            const std::uint32_t k8v4_split_count = split_cap_ok ? 8U : 0U;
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
                split_cap_ok ? s.d_attn_partial : nullptr, k8v4_split_count, single_seq_batch);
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

core::Status CudaExecutionSession::add_residual(const void* addend_ptr,
                          void* accum_io_ptr,
                          std::uint32_t count) {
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

core::Status CudaExecutionSession::gather_rows(const void* src_ptr,
                         const std::int32_t* row_indices,
                         void* dst_ptr,
                         std::uint32_t num_rows,
                         std::uint32_t row_elems) {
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

core::Status CudaExecutionSession::linear_q_gate_deinterleave(
    const void* norm_out,
    const core::QuantLinearHandle& q_full_proj,
    void* /*q_full_scratch*/,
    void* q_out,
    void* /*gate_out*/,
    std::uint32_t num_tokens,
    std::uint32_t num_q_heads,
    std::uint32_t head_dim) {
    if (!step_active_) {
        return core::Status::NotSupported("Standalone linear_q_gate_deinterleave outside step");
    }
    auto& s = active_stage();
    cuda::ScopedCudaDevice dev_guard(s.device_id);
    if (s.replaying_body || s.replaying_head) {
        return core::Status::Ok();
    }
    s.xq_valid = false;
    flush_pending_fuse(s);

    std::size_t x_off = 0, q_off = 0;
    if (!s.resolve_scratch_offset(norm_out, host_scratch_base_, x_off) ||
        !s.resolve_scratch_offset(q_out, host_scratch_base_, q_off) ||
        !s.d_attn_q_full || !s.d_attn_gate || num_tokens > s.gdn_max_tokens) {
        return abort_with(core::Status::InvalidArgument("Invalid CUDA linear_q_gate_deinterleave args"));
    }
    const auto* gw = static_cast<const CudaGgufLinearWeight*>(q_full_proj.impl);
    if (!gw || !gw->d_w) {
        return abort_with(core::Status::InvalidArgument("Missing CUDA GGUF q_full weight"));
    }
    cuda_kernels::CudaGgufLinearParams p{};
    p.in_features = gw->in_features;
    p.out_features = gw->out_features;
    p.batch_rows = num_tokens;
    p.type = static_cast<std::uint32_t>(gw->type);
    p.has_bias = gw->has_bias ? 1U : 0U;
    p.row_stride_bytes = static_cast<std::uint32_t>(gw->row_stride_bytes);
    p.block_elems = gw->block_elems;
    p.block_bytes = gw->block_bytes;
    if (num_tokens <= 8U && s.d_xq != nullptr &&
        cuda_kernels::gguf_mmvq_supported(p.type)) {
        cuda_kernels::launch_quantize_x_q8(
            s.d_scratch + x_off, s.d_xq, num_tokens, gw->in_features, s.ctx.compute_stream);
        cuda_kernels::launch_linear_gguf_q8(
            gw->d_w, gw->d_bias, s.d_xq, s.d_attn_q_full, p, s.ctx.compute_stream);
    } else {
        cuda_kernels::launch_linear_gguf(
            gw->d_w, gw->d_bias, s.d_scratch + x_off, s.d_attn_q_full, p, s.ctx.compute_stream);
    }
    cuda_kernels::launch_gdn_deinterleave_q_gate_f16(
        s.d_attn_q_full, s.d_scratch + q_off, s.d_attn_gate,
        num_tokens, num_q_heads, head_dim, s.ctx.compute_stream);
    return core::Status::Ok();
}

core::Status CudaExecutionSession::apply_attn_output_gate(void* attn_out,
                                                          const void* /*gate*/,
                                                          std::uint32_t count) {
    if (!step_active_) {
        return core::Status::NotSupported("Standalone apply_attn_output_gate outside step");
    }
    auto& s = active_stage();
    cuda::ScopedCudaDevice dev_guard(s.device_id);
    if (s.replaying_body || s.replaying_head) {
        return core::Status::Ok();
    }
    std::size_t out_off = 0;
    if (!s.resolve_scratch_offset(attn_out, host_scratch_base_, out_off) || !s.d_attn_gate) {
        return abort_with(core::Status::InvalidArgument("Invalid CUDA apply_attn_output_gate args"));
    }
    cuda_kernels::launch_apply_attn_output_gate_f16(
        s.d_scratch + out_off, s.d_attn_gate, count, s.ctx.compute_stream);
    return core::Status::Ok();
}

core::Status CudaExecutionSession::qk_norm_rope_and_append_kv_partial(
    void* q_buf_ptr, void* k_buf_ptr, const void* v_buf_ptr,
    const core::DeviceSlice& q_norm_w, const core::DeviceSlice& k_norm_w,
    void* kv_cache_k_ptr, void* kv_cache_v_ptr,
    const std::int32_t* block_table, const std::int32_t* positions,
    const std::int32_t* token_seq_slots, std::uint32_t num_tokens,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, bool rope_is_imrope,
    std::uint32_t block_size, std::uint32_t max_blocks_per_seq,
    float rope_theta, float rms_eps, const float* rope_inv_freq) {
    (void)rope_is_imrope;
    if (rotary_dim == 0U || rotary_dim >= head_dim) {
        return qk_norm_rope_and_append_kv(
            q_buf_ptr, k_buf_ptr, v_buf_ptr, q_norm_w, k_norm_w, kv_cache_k_ptr,
            kv_cache_v_ptr, block_table, positions, token_seq_slots, num_tokens,
            num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
            rope_theta, rms_eps, rope_inv_freq);
    }
    if (!step_active_) {
        return core::Status::NotSupported("Standalone qk_norm_rope_partial outside step");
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

    const auto* d_pos = reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.positions_off);
    const auto* d_slots =
        reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off);
    const auto* d_bt =
        reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.block_table_off);

    cuda_kernels::launch_qk_norm_partial_imrope_f16(
        s.d_scratch + q_off, s.d_scratch + k_off,
        static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
        d_pos, num_tokens, num_q_heads, num_kv_heads, head_dim, rotary_dim,
        q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps,
        s.ctx.compute_stream);

    const std::size_t local_layer =
        cur_layer_idx_ >= s.layer_start ? (cur_layer_idx_ - s.layer_start) : 0U;
    const auto* layer_kv_off256 =
        reinterpret_cast<const std::uint32_t*>(s.d_meta + s.meta_layout.arena_kv_off256_off) +
        local_layer * s.arena_kv_slots_per_layer;

    if (opts_.kv_quant == core::KvCacheQuant::Q8_0) {
        cuda_kernels::launch_append_kv_q8(
            s.d_scratch + k_off, s.d_scratch + v_off, s.d_arena,
            d_pos, d_slots, d_bt, num_tokens, num_kv_heads, head_dim,
            block_size, max_blocks_per_seq, layer_kv_off256,
            static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes),
            static_cast<std::uint32_t>(core::kv_q8_scale_region_bytes(block_size, num_kv_heads)),
            s.ctx.compute_stream);
        return core::Status::Ok();
    }
    if (opts_.kv_quant == core::KvCacheQuant::K8V4) {
        cuda_kernels::launch_append_kv_k8v4(
            s.d_scratch + k_off, s.d_scratch + v_off, s.d_arena,
            d_pos, d_slots, d_bt, num_tokens, num_kv_heads, head_dim,
            block_size, max_blocks_per_seq, layer_kv_off256,
            static_cast<std::uint32_t>(kv_plan_.k_block_bytes),
            static_cast<std::uint32_t>(kv_plan_.v_block_bytes),
            static_cast<std::uint32_t>(core::kv_q8_scale_region_bytes(block_size, num_kv_heads)),
            s.ctx.compute_stream);
        return core::Status::Ok();
    }
    if (opts_.kv_quant == core::KvCacheQuant::Q4_0) {
        return abort_with(core::Status::NotSupported(
            "Partial IMROPE with Q4_0 KV cache is not yet enabled; use fp16/q8_0/k8v4"));
    }
    const std::uint32_t v_half_elems =
        static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes >> 1);
    cuda_kernels::launch_append_kv_f16(
        s.d_scratch + k_off, s.d_scratch + v_off, s.d_arena, s.d_arena,
        d_pos, d_slots, d_bt, num_tokens, num_kv_heads, head_dim,
        block_size, max_blocks_per_seq, layer_kv_off256, v_half_elems,
        s.ctx.compute_stream);
    return core::Status::Ok();
}

core::Status CudaExecutionSession::gated_deltanet_layer(
    const void* norm_out,
    void* out_proj,
    const core::LayerWeightHandles& lw,
    const core::LayerSpec& ls,
    const std::int32_t* token_seq_slots,
    std::uint32_t num_tokens,
    std::uint32_t /*hidden_size*/,
    float rms_eps) {
    if (!step_active_) {
        return core::Status::NotSupported("Standalone gated_deltanet_layer outside step");
    }
    auto& s = active_stage();
    cuda::ScopedCudaDevice dev_guard(s.device_id);
    if (s.replaying_body || s.replaying_head) {
        ++cur_layer_idx_;
        return core::Status::Ok();
    }
    s.xq_valid = false;
    flush_pending_fuse(s);

    if (!s.d_recurrent_state_pool || num_tokens > s.gdn_max_tokens) {
        return abort_with(core::Status::InvalidArgument("CUDA Gated DeltaNet pool unavailable"));
    }
    std::size_t x_off = 0, out_off = 0;
    if (!s.resolve_scratch_offset(norm_out, host_scratch_base_, x_off) ||
        !s.resolve_scratch_offset(out_proj, host_scratch_base_, out_off)) {
        return abort_with(core::Status::InvalidArgument("Out-of-bounds GDN scratch pointer"));
    }

    // Locate stage-local compact recurrent state slot index for `cur_layer_idx_`.
    std::int32_t local_state_slot = 0;
    for (std::uint32_t l = s.layer_start; l < cur_layer_idx_; ++l) {
        if (exec_spec_.layers[l].attn_kind == core::LayerAttnKind::LinearRecurrent) {
            ++local_state_slot;
        }
    }
    const auto* slot_layout = s.recurrent_layout.find_by_slot(local_state_slot);
    if (!slot_layout) {
        return abort_with(core::Status::InternalError("Missing stage RecurrentStateLayout slot"));
    }

    // Ensure device token_seq_slots is populated without marking kv_meta_copied_this_step.
    if (!s.kv_meta_copied_this_step) {
        const std::size_t pos_b = static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t);
        std::memcpy(s.meta_host_ptr(s.meta_layout.token_seq_slots_off), token_seq_slots, pos_b);
        cudaMemcpyAsync(s.d_meta + s.meta_layout.token_seq_slots_off,
                        s.meta_host_ptr(s.meta_layout.token_seq_slots_off), pos_b,
                        cudaMemcpyHostToDevice, s.ctx.compute_stream);
    }
    const auto* d_slot_ids =
        reinterpret_cast<const std::int32_t*>(s.d_meta + s.meta_layout.token_seq_slots_off);

    auto run_gguf_lin = [&](const void* d_x, const core::QuantLinearHandle& h,
                            void* d_y, bool reuse_xq) -> core::Status {
        const auto* gw = static_cast<const CudaGgufLinearWeight*>(h.impl);
        if (!gw || !gw->d_w) {
            return core::Status::InvalidArgument("Missing CUDA GDN linear weight");
        }
        cuda_kernels::CudaGgufLinearParams p{};
        p.in_features = gw->in_features;
        p.out_features = gw->out_features;
        p.batch_rows = num_tokens;
        p.type = static_cast<std::uint32_t>(gw->type);
        p.has_bias = gw->has_bias ? 1U : 0U;
        p.row_stride_bytes = static_cast<std::uint32_t>(gw->row_stride_bytes);
        p.block_elems = gw->block_elems;
        p.block_bytes = gw->block_bytes;
        if (num_tokens <= 8U && s.d_xq != nullptr &&
            cuda_kernels::gguf_mmvq_supported(p.type)) {
            if (!reuse_xq) {
                cuda_kernels::launch_quantize_x_q8(
                    d_x, s.d_xq, num_tokens, gw->in_features, s.ctx.compute_stream);
            }
            cuda_kernels::launch_linear_gguf_q8(
                gw->d_w, gw->d_bias, s.d_xq, d_y, p, s.ctx.compute_stream);
        } else {
            cuda_kernels::launch_linear_gguf(
                gw->d_w, gw->d_bias, d_x, d_y, p, s.ctx.compute_stream);
        }
        return core::Status::Ok();
    };

    if (auto st = run_gguf_lin(s.d_scratch + x_off, lw.ssm_qkv_proj, s.d_gdn_qkv, false);
        !st.ok()) return abort_with(st);
    if (auto st = run_gguf_lin(s.d_scratch + x_off, lw.ssm_gate_proj, s.d_gdn_z, true);
        !st.ok()) return abort_with(st);
    if (auto st = run_gguf_lin(s.d_scratch + x_off, lw.ssm_alpha_proj, s.d_gdn_alpha, true);
        !st.ok()) return abort_with(st);
    if (auto st = run_gguf_lin(s.d_scratch + x_off, lw.ssm_beta_proj, s.d_gdn_beta, true);
        !st.ok()) return abort_with(st);

    // Uniform-length batch detection: all slots identical => Prefill (1, T); else Decode (B, 1).
    bool same_slot = true;
    for (std::uint32_t t = 1U; t < num_tokens; ++t) {
        if (token_seq_slots[t] != token_seq_slots[0]) {
            same_slot = false;
            break;
        }
    }
    const std::uint32_t num_seqs = same_slot ? 1U : num_tokens;
    const std::uint32_t seq_len = same_slot ? num_tokens : 1U;

    cuda_kernels::launch_gdn_conv1d_silu_f16(
        s.d_gdn_qkv, static_cast<const float*>(lw.ssm_conv1d_w.ptr),
        s.d_recurrent_state_pool, s.recurrent_state_seq_stride_floats,
        static_cast<std::size_t>(slot_layout->conv_offset / sizeof(float)),
        d_slot_ids, s.d_gdn_qkv_conv, num_seqs, seq_len,
        ls.conv_channels, ls.conv_kernel_size, s.ctx.compute_stream);

    cuda_kernels::launch_gdn_recurrence_f16(
        s.d_gdn_qkv_conv, s.d_gdn_alpha, s.d_gdn_beta,
        static_cast<const float*>(lw.ssm_a_w.ptr),
        static_cast<const float*>(lw.ssm_dt_bias_w.ptr),
        s.d_recurrent_state_pool, s.recurrent_state_seq_stride_floats,
        static_cast<std::size_t>(slot_layout->ssm_offset / sizeof(float)),
        d_slot_ids, s.d_gdn_attn_out, num_seqs, seq_len,
        ls.ssm_num_k_heads, ls.ssm_num_v_heads, ls.ssm_k_head_dim, ls.ssm_v_head_dim,
        rms_eps, s.ctx.compute_stream);

    cuda_kernels::launch_gdn_gated_rmsnorm_f16(
        s.d_gdn_attn_out, static_cast<const float*>(lw.ssm_norm_w.ptr),
        s.d_gdn_z, s.d_gdn_gated_out, num_tokens, ls.ssm_num_v_heads, ls.ssm_v_head_dim,
        rms_eps, s.ctx.compute_stream);

    if (auto st = run_gguf_lin(s.d_gdn_gated_out, lw.ssm_out_proj, s.d_scratch + out_off, false);
        !st.ok()) return abort_with(st);

    ++cur_layer_idx_;
    return core::Status::Ok();
}

bool CudaExecutionSession::resolve_kv_offsets(const void* k_ptr,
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

} // namespace udf::backends
