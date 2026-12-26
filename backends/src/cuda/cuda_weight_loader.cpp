// CUDA weight loaders: GGUF / Split-GGUF / Safetensors upload, expert pointer tables, and hot-slot warmup.
// Part of the zero-behavior-change 5-module split of `cuda_execution_session.cpp`.

#include "cuda_session_state.hpp"

namespace udf::backends {
using namespace cuda_detail;

const float* CudaExecutionSession::upload_rope_inv_freq(CudaGpuStage& s, const float* host, std::uint32_t head_dim) {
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

std::uint64_t CudaExecutionSession::safetensors_quant_linear_bytes(const core::SafetensorsWeightLoader& loader,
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

std::uint64_t CudaExecutionSession::safetensors_dense_elems_bytes(const core::SafetensorsWeightLoader& loader,
                                                   const std::string& name,
                                                   std::size_t elem_size) {
        core::LogicalTensorDescriptor desc;
        if (!loader.tensor_view(name, &desc).ok()) return 0ULL;
        std::size_t elems = 1;
        for (auto d : desc.shape) elems *= static_cast<std::size_t>(d);
        return static_cast<std::uint64_t>(elems) * elem_size;
    }

core::ModelLayoutSpec CudaExecutionSession::build_safetensors_layout_spec(const core::ModelConfig& cfg,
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

core::ModelLayoutSpec CudaExecutionSession::build_gguf_layout_spec(const core::ModelConfig& cfg,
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
        spec.execution_spec = core::make_default_execution_spec(cfg);
        spec.layer_total_bytes.assign(cfg.num_hidden_layers, 0ULL);
        spec.layer_expert_bytes.assign(cfg.num_hidden_layers, 0ULL);
        std::uint64_t max_slot_stride = 0ULL;

        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string lp = "model.layers." + std::to_string(l);
            const auto& ls_spec = spec.execution_spec.layers[l];
            std::uint64_t skel = 0ULL;
            skel += f32_bytes(lp + ".input_layernorm.weight");
            if (ls_spec.attn_kind == core::LayerAttnKind::LinearRecurrent) {
                skel += lin_bytes(lp + ".linear_attn.in_proj_qkv");
                skel += lin_bytes(lp + ".linear_attn.in_proj_z");
                skel += lin_bytes(lp + ".linear_attn.in_proj_a");
                skel += lin_bytes(lp + ".linear_attn.in_proj_b");
                skel += f32_bytes(lp + ".linear_attn.conv1d.weight");
                skel += f32_bytes(lp + ".linear_attn.A_log");
                skel += f32_bytes(lp + ".linear_attn.dt_bias");
                skel += f32_bytes(lp + ".linear_attn.norm.weight");
                skel += lin_bytes(lp + ".linear_attn.out_proj");
            } else {
                skel += lin_bytes(lp + ".self_attn.q_proj");
                skel += lin_bytes(lp + ".self_attn.k_proj");
                skel += lin_bytes(lp + ".self_attn.v_proj");
                if (cfg.use_qk_norm) {
                    skel += f32_bytes(lp + ".self_attn.q_norm.weight");
                    skel += f32_bytes(lp + ".self_attn.k_norm.weight");
                }
                skel += lin_bytes(lp + ".self_attn.o_proj");
            }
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

core::Status CudaExecutionSession::load_from_safetensors(const core::ModelConfig& cfg,
                                   const core::SafetensorsWeightLoader& loader,
                                   std::uint32_t max_batch_tokens) {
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

core::Status CudaExecutionSession::load_safetensors_attempt(const core::ModelConfig& cfg,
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

core::Status CudaExecutionSession::load_from_gguf(const core::ModelConfig& cfg,
                            const core::GgufModelLoader& loader,
                            std::uint32_t max_batch_tokens) {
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

core::Status CudaExecutionSession::load_gguf_attempt(const core::ModelConfig& cfg,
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
        exec_spec_ = core::make_default_execution_spec(cfg);
        kv_layer_map_.assign(cfg.num_hidden_layers, UINT32_MAX);
        std::uint32_t next_kv_l = 0U;
        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            if (exec_spec_.layers[l].kv_role == core::KvRole::ProduceAndConsume) {
                kv_layer_map_[l] = next_kv_l++;
            }
        }
        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string lp = "model.layers." + std::to_string(l);
            auto& lw = handles_.layers[l];
            const auto& lspec = exec_spec_.layers[l];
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
            if (lspec.attn_kind == core::LayerAttnKind::LinearRecurrent) {
                const std::uint32_t z_dim = lspec.ssm_num_v_heads * lspec.ssm_v_head_dim;
                std::uint64_t b_qkv = 0, b_z = 0, b_a = 0, b_b = 0, b_out = 0;
                if (auto st = load_linear(ls, lp + ".linear_attn.in_proj_qkv", cfg.hidden_size,
                                          lspec.conv_channels, false, lw.ssm_qkv_proj, b_qkv);
                    !st.ok()) return st;
                if (auto st = load_linear(ls, lp + ".linear_attn.in_proj_z", cfg.hidden_size,
                                          z_dim, false, lw.ssm_gate_proj, b_z);
                    !st.ok()) return st;
                if (auto st = load_linear(ls, lp + ".linear_attn.in_proj_a", cfg.hidden_size,
                                          lspec.ssm_num_v_heads, false, lw.ssm_alpha_proj, b_a);
                    !st.ok()) return st;
                if (auto st = load_linear(ls, lp + ".linear_attn.in_proj_b", cfg.hidden_size,
                                          lspec.ssm_num_v_heads, false, lw.ssm_beta_proj, b_b);
                    !st.ok()) return st;
                if (auto st = load_f32(ls, lp + ".linear_attn.conv1d.weight", lw.ssm_conv1d_w);
                    !st.ok()) return st;
                if (auto st = load_f32(ls, lp + ".linear_attn.A_log", lw.ssm_a_w);
                    !st.ok()) return st;
                if (auto st = load_f32(ls, lp + ".linear_attn.dt_bias", lw.ssm_dt_bias_w);
                    !st.ok()) return st;
                if (auto st = load_f32(ls, lp + ".linear_attn.norm.weight", lw.ssm_norm_w);
                    !st.ok()) return st;
                if (auto st = load_linear(ls, lp + ".linear_attn.out_proj", z_dim,
                                          cfg.hidden_size, false, lw.ssm_out_proj, b_out);
                    !st.ok()) return st;
                stats_.active_decode_weight_bytes +=
                    b_qkv + b_z + b_a + b_b + b_out + lw.ssm_conv1d_w.byte_size +
                    lw.ssm_a_w.byte_size + lw.ssm_dt_bias_w.byte_size + lw.ssm_norm_w.byte_size;
            } else {
                const std::uint32_t q_out_dim = lspec.has_attn_output_gate ? (2U * q_dim) : q_dim;
                if (auto st = load_linear(ls, lp + ".self_attn.q_proj", cfg.hidden_size, q_out_dim,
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
            }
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
        if (exec_spec_.num_linear_recurrent_layers() > 0U || cfg.has_attn_output_gate) {
            const std::uint32_t max_tok = std::max<std::uint32_t>(8U, max_batch_tokens);
            for (auto& sp : stages_) {
                cuda::ScopedCudaDevice dev_guard(sp->device_id);
                if (!dev_guard.ok()) continue;
                sp->gdn_max_tokens = max_tok;
                if (cfg.has_attn_output_gate) {
                    const std::size_t q_bytes =
                        static_cast<std::size_t>(max_tok) * q_dim * sizeof(std::uint16_t);
                    sp->d_attn_q_full = sp->alloc_device_bytes(q_bytes * 2ULL);
                    sp->d_attn_gate = sp->alloc_device_bytes(q_bytes);
                    if (!sp->d_attn_q_full || !sp->d_attn_gate) {
                        return core::Status::ResourceExhausted(
                            "Failed to allocate CUDA gated-Q scratch buffers");
                    }
                }
                if (exec_spec_.num_linear_recurrent_layers() > 0U) {
                    // Build stage-local compact recurrent layout for this GPU stage.
                    core::ModelExecutionSpec stage_spec;
                    std::int32_t local_slot = 0;
                    std::uint32_t max_conv_c = 0U, max_z_dim = 0U, max_v_heads = 0U;
                    for (std::uint32_t l = sp->layer_start; l < sp->layer_end; ++l) {
                        auto ls_copy = exec_spec_.layers[l];
                        if (ls_copy.attn_kind == core::LayerAttnKind::LinearRecurrent) {
                            ls_copy.state_slot_idx = local_slot++;
                            max_conv_c = std::max(max_conv_c, ls_copy.conv_channels);
                            max_z_dim = std::max(max_z_dim, ls_copy.ssm_num_v_heads * ls_copy.ssm_v_head_dim);
                            max_v_heads = std::max(max_v_heads, ls_copy.ssm_num_v_heads);
                            stage_spec.layers.push_back(ls_copy);
                        }
                    }
                    if (!stage_spec.layers.empty()) {
                        auto lay_res = core::RecurrentStateLayout::from_execution_spec(
                            stage_spec, core::RecurrentStateLayout::kDefaultAlignmentBytes);
                        if (!lay_res.ok()) {
                            return lay_res.status();
                        }
                        sp->recurrent_layout = std::move(lay_res.value());
                        sp->recurrent_max_concurrency = max_seqs;
                        sp->recurrent_state_seq_stride_floats =
                            static_cast<std::size_t>(sp->recurrent_layout.total_bytes_per_seq / sizeof(float));
                        sp->recurrent_state_total_bytes =
                            static_cast<std::size_t>(sp->recurrent_layout.total_pool_bytes(max_seqs));
                        sp->d_recurrent_state_pool = static_cast<float*>(
                            sp->alloc_device_bytes(sp->recurrent_state_total_bytes));
                        if (!sp->d_recurrent_state_pool) {
                            return core::Status::ResourceExhausted(
                                "Failed to allocate fixed-address CUDA RecurrentStatePool");
                        }
                        cudaMemset(sp->d_recurrent_state_pool, 0, sp->recurrent_state_total_bytes);
                        sp->d_gdn_qkv = sp->alloc_device_bytes(
                            static_cast<std::size_t>(max_tok) * max_conv_c * sizeof(std::uint16_t));
                        sp->d_gdn_qkv_conv = static_cast<float*>(sp->alloc_device_bytes(
                            static_cast<std::size_t>(max_tok) * max_conv_c * sizeof(float)));
                        sp->d_gdn_z = sp->alloc_device_bytes(
                            static_cast<std::size_t>(max_tok) * max_z_dim * sizeof(std::uint16_t));
                        sp->d_gdn_alpha = sp->alloc_device_bytes(
                            static_cast<std::size_t>(max_tok) * max_v_heads * sizeof(std::uint16_t));
                        sp->d_gdn_beta = sp->alloc_device_bytes(
                            static_cast<std::size_t>(max_tok) * max_v_heads * sizeof(std::uint16_t));
                        sp->d_gdn_attn_out = static_cast<float*>(sp->alloc_device_bytes(
                            static_cast<std::size_t>(max_tok) * max_z_dim * sizeof(float)));
                        sp->d_gdn_gated_out = sp->alloc_device_bytes(
                            static_cast<std::size_t>(max_tok) * max_z_dim * sizeof(std::uint16_t));
                        if (!sp->d_gdn_qkv || !sp->d_gdn_qkv_conv || !sp->d_gdn_z ||
                            !sp->d_gdn_alpha || !sp->d_gdn_beta || !sp->d_gdn_attn_out ||
                            !sp->d_gdn_gated_out) {
                            return core::Status::ResourceExhausted(
                                "Failed to allocate CUDA Gated DeltaNet scratch buffers");
                        }
                    }
                }
            }
        }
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

core::Status CudaExecutionSession::load_f32_slice(CudaGpuStage& s, const std::string& name,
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

core::Status CudaExecutionSession::load_fp16_slice(CudaGpuStage& s,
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

core::Status CudaExecutionSession::unpack_quant_into_host(const core::SafetensorsWeightLoader& loader,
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

core::Status CudaExecutionSession::upload_quant_linear_into_device(CudaGpuStage& s,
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

core::Status CudaExecutionSession::load_quant_linear(CudaGpuStage& s,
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

core::Status CudaExecutionSession::load_row_fused_group(CudaGpuStage& s,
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

core::Status CudaExecutionSession::load_qkv_projections(CudaGpuStage& s,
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

core::Status CudaExecutionSession::load_gate_up_projections(CudaGpuStage& s,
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

core::Status CudaExecutionSession::load_moe_experts_layer(const std::string& layer_prefix,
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

core::Status CudaExecutionSession::prepare_gguf_moe(const core::ModelConfig& cfg,
                              const core::GgufModelLoader& loader,
                              int* out_failed_stage) {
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
            const std::uint32_t scratch_rows = std::max(s.moe_max_tokens, 8U * s.moe_fused_cap_k);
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

} // namespace udf::backends
