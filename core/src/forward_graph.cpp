#include "udf/core/forward_graph.hpp"

#include "udf/core/rope.hpp"

#include <algorithm>
#include <cstring>

namespace udf::core {

Status MvpEngine::initialize(const ModelConfig& cfg,
                             const ModelWeightHandles& weights,
                             IKernelExecutor* executor,
                             std::uint32_t max_batch_tokens,
                             std::uint32_t max_seqs,
                             std::uint32_t max_seq_len,
                             KvCacheQuant kv_quant) {
    if (auto st = validate_model_config(cfg); !st.ok()) {
        return st;
    }
    if (!executor || max_batch_tokens == 0 || max_seqs == 0 ||
        weights.layers.size() != cfg.num_hidden_layers) {
        return Status::InvalidArgument("Executor and layer weight count must match ModelConfig");
    }

    const std::size_t elem_bytes = executor->activation_elem_bytes();
    auto sp_res = ActivationScratchpadPlan::build(cfg, std::max(max_batch_tokens, 8U),
                                                    std::max(max_seqs, 8U), elem_bytes);
    if (!sp_res.ok()) {
        return sp_res.status();
    }
    auto kv_res = PagedKvPoolPlan::build(cfg, max_seq_len, max_seqs, 0, elem_bytes, kv_quant);
    if (!kv_res.ok()) {
        return kv_res.status();
    }

    cfg_ = cfg;
    exec_spec_ = make_default_execution_spec(cfg_);
    weights_ = weights;
    executor_ = executor;
    scratch_plan_ = sp_res.value();
    kv_plan_ = kv_res.value();

    if (auto st = kv_allocator_.initialize(kv_plan_); !st.ok()) {
        return st;
    }

    scratch_storage_.assign(scratch_plan_.total_bytes, 0);
    if (cfg_.has_attn_output_gate) {
        const std::size_t q_dim =
            static_cast<std::size_t>(cfg_.num_attention_heads) * cfg_.head_dim;
        const std::size_t gate_bytes =
            static_cast<std::size_t>(scratch_plan_.max_tokens) * q_dim * elem_bytes;
        hybrid_q_full_buf_.assign(gate_bytes * 2ULL, 0);
        hybrid_gate_buf_.assign(gate_bytes, 0);
    } else {
        hybrid_q_full_buf_.clear();
        hybrid_gate_buf_.clear();
    }
    executor_->bind_host_scratch(scratch_storage_.data());
    if (executor_->manages_own_kv_pool()) {
        // Executor backs KV cache directly inside VRAM Arena / tiered manager; keep tiny per-layer
        // sentinel offsets instead of allocating unused multi-GB host arrays on 64K-128K contexts.
        const std::size_t sentinel_bytes =
            static_cast<std::size_t>(cfg_.num_hidden_layers) * 64ULL;
        kv_cache_k_.assign(sentinel_bytes, 0);
        kv_cache_v_.assign(sentinel_bytes, 0);
    } else {
        const std::size_t kv_half_bytes = kv_plan_.total_kv_bytes / 2;
        kv_cache_k_.assign(kv_half_bytes, 0);
        kv_cache_v_.assign(kv_half_bytes, 0);
    }
    rng_states_.assign(max_seqs, 42);
    if (rope_scaling_active(cfg_)) {
        rope_inv_freq_ = compute_rope_inv_freq(cfg_);
    } else {
        rope_inv_freq_.clear();
    }
    all_row_indices_.resize(scratch_plan_.max_tokens);
    for (std::uint32_t i = 0; i < scratch_plan_.max_tokens; ++i)
        all_row_indices_[i] = static_cast<std::int32_t>(i);

    gen_history_.reserve(max_seq_len + 16);
    gen_positions_.reserve(max_batch_tokens);
    gen_seq_slots_.reserve(max_batch_tokens);
    release_scratch_blocks_.assign(kv_plan_.max_blocks_per_seq, -1);

    initialized_ = true;
    return Status::Ok();
}

Status MvpEngine::step(const StepBatchInput& input,
                       const SamplingParams& sampling,
                       StepBatchOutput& output) {
    if (!initialized_) {
        return Status::InvalidArgument("MvpEngine is not initialized");
    }
    if (input.num_tokens == 0 || input.num_tokens > scratch_plan_.max_tokens ||
        input.num_seqs == 0 || input.num_seqs > scratch_plan_.max_seqs ||
        (!input.token_ids && stage_mode_ != StageMode::Tail) || !input.positions ||
        !input.token_seq_slots ||
        !input.last_token_indices || !input.active_seq_slots ||
        (!input.return_all_logits && stage_mode_ != StageMode::Head &&
         !output.sampled_token_ids)) {
        return Status::InvalidArgument("Invalid StepBatchInput or StepBatchOutput");
    }

    for (std::uint32_t s = 0; s < input.num_seqs; ++s) {
        if (input.active_seq_slots[s] < 0 ||
            static_cast<std::uint32_t>(input.active_seq_slots[s]) >= rng_states_.size() ||
            input.last_token_indices[s] < 0 ||
            static_cast<std::uint32_t>(input.last_token_indices[s]) >= input.num_tokens)
            return Status::InvalidArgument("Invalid active sequence or last-token index");
    }
    ++forward_epoch_;
    output.logits = nullptr;
    output.logits_rows = 0;

    // Update KV block capacity and current sequence lengths without allocating heap memory.
    for (std::uint32_t t = 0; t < input.num_tokens; ++t) {
        if (input.token_seq_slots[t] < 0 || input.positions[t] < 0)
            return Status::InvalidArgument("Negative token sequence or position");
        const std::uint32_t slot = static_cast<std::uint32_t>(input.token_seq_slots[t]);
        const std::uint32_t pos = static_cast<std::uint32_t>(input.positions[t]);
        if (auto st = kv_allocator_.ensure_capacity(slot, pos + 1); !st.ok()) {
            return st;
        }
        if (pos + 1 > kv_allocator_.seq_len(slot)) {
            kv_allocator_.set_seq_len(slot, pos + 1);
        }
    }

    void* hidden = scratch_ptr(scratch_plan_.hidden_state);
    void* residual = scratch_ptr(scratch_plan_.residual);
    void* norm_out = scratch_ptr(scratch_plan_.norm_out);

    // Decode-shaped steps (one query row per active sequence) and speculative
    // verification windows (num_tokens == m + 1) are eligible for bucketed fast
    // paths; chunked prefill is not, even when it happens to be short.
    const bool mrope_active = input.positions_t != nullptr && input.positions_h != nullptr &&
                              input.positions_w != nullptr;
    auto bucket_of = [](std::uint32_t n) -> std::uint32_t {
        if (n <= 1U) return 1U;
        if (n <= 2U) return 2U;
        if (n <= 4U) return 4U;
        if (n <= 8U) return 8U;
        return n;
    };
    const bool padded_decode_shape =
        !input.return_all_logits && input.num_seqs > 1U &&
        input.num_tokens > input.num_seqs && input.num_tokens == bucket_of(input.num_seqs);
    const bool decode_shaped =
        input.num_vision_rows == 0 && !input.return_all_logits &&
        (input.num_tokens == input.num_seqs || padded_decode_shape);
    if (decode_shaped) {
        executor_->hint_decode_step(input.num_tokens);
    }

    if (stage_mode_ == StageMode::Tail) {
        // The head stage already embedded and ran its layers; inject its residual
        // stream into both entry points so layer 0 starts from exactly that state.
        if (!input.stage_activation) {
            return Status::InvalidArgument("Tail stage requires an activation block");
        }
        // Tail stages bypass embedding_lookup, which is where backends that keep
        // per-step state normally open a step.
        if (auto st = executor_->begin_step(input.num_tokens, scratch_storage_.data()); !st.ok()) {
            return st;
        }
        if (stage_codec_ == StageActivationCodec::Int8) {
            if (auto st = executor_->import_residual_int8(input.stage_activation, hidden, residual,
                                                         input.num_tokens, cfg_.hidden_size);
                !st.ok()) {
                return st;
            }
        } else if (auto st = executor_->import_residual_f16(input.stage_activation, hidden,
                                                           residual, input.num_tokens,
                                                           cfg_.hidden_size);
                   !st.ok()) {
            return st;
        }
    } else {
        if (auto st = executor_->embedding_lookup(
                weights_.embed_tokens, input.token_ids, hidden, input.num_tokens, cfg_.hidden_size);
            !st.ok()) {
            return st;
        }
        if (input.num_vision_rows > 0U && input.vision_features && input.vision_token_rows) {
            if (auto st = executor_->inject_token_embeddings(
                    input.vision_features, input.vision_token_rows, input.num_vision_rows, hidden,
                    cfg_.hidden_size);
                !st.ok()) {
                return st;
            }
        }

        const std::size_t elem_b = scratch_plan_.elem_bytes;
        std::memcpy(residual, hidden,
                    static_cast<std::size_t>(input.num_tokens) * cfg_.hidden_size * elem_b);
    }

    void* q_buf = scratch_ptr(scratch_plan_.q_buf);
    void* k_buf = scratch_ptr(scratch_plan_.k_buf);
    void* v_buf = scratch_ptr(scratch_plan_.v_buf);
    void* attn_out = scratch_ptr(scratch_plan_.attn_out);
    void* o_proj_out = scratch_ptr(scratch_plan_.o_proj_out);

    for (std::uint32_t layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
        const auto& lw = weights_.layers[layer];
        const auto& ls = exec_spec_.layers[layer];

        // 1. Input LayerNorm (residual already holds current hidden state).
        if (auto st = executor_->rmsnorm_residual(
                residual, nullptr, lw.input_layernorm_w, norm_out, cfg_.rms_norm_eps,
                input.num_tokens, cfg_.hidden_size);
            !st.ok()) {
            return st;
        }

        if (ls.attn_kind == LayerAttnKind::LinearRecurrent) {
            if (auto st = executor_->gated_deltanet_layer(
                    norm_out, o_proj_out, lw, ls, input.token_seq_slots,
                    input.num_tokens, cfg_.hidden_size, cfg_.rms_norm_eps);
                !st.ok()) {
                return st;
            }
        } else {
            // 2. Q / K / V projections (optional interleaved [Q | gate] when gated).
            const bool gated_q = ls.has_attn_output_gate && !hybrid_q_full_buf_.empty();
            if (gated_q) {
                if (auto st = executor_->linear_quant(
                        norm_out, lw.q_proj, hybrid_q_full_buf_.data(), input.num_tokens);
                    !st.ok()) {
                    return st;
                }
                const std::size_t elem_b = scratch_plan_.elem_bytes;
                const std::size_t head_bytes = static_cast<std::size_t>(cfg_.head_dim) * elem_b;
                const std::size_t total_heads =
                    static_cast<std::size_t>(input.num_tokens) * cfg_.num_attention_heads;
                auto* q_dst = static_cast<std::uint8_t*>(q_buf);
                auto* g_dst = hybrid_gate_buf_.data();
                const auto* qf_src = hybrid_q_full_buf_.data();
                for (std::size_t h = 0; h < total_heads; ++h) {
                    std::memcpy(q_dst + h * head_bytes, qf_src + (2ULL * h) * head_bytes,
                                head_bytes);
                    std::memcpy(g_dst + h * head_bytes, qf_src + (2ULL * h + 1ULL) * head_bytes,
                                head_bytes);
                }
            } else {
                if (auto st = executor_->linear_quant(norm_out, lw.q_proj, q_buf, input.num_tokens);
                    !st.ok()) {
                    return st;
                }
            }
            if (auto st = executor_->linear_quant(norm_out, lw.k_proj, k_buf, input.num_tokens);
                !st.ok()) {
                return st;
            }
            if (auto st = executor_->linear_quant(norm_out, lw.v_proj, v_buf, input.num_tokens);
                !st.ok()) {
                return st;
            }

            const std::size_t kv_layer_stride =
                executor_->manages_own_kv_pool() ? 64ULL : kv_plan_.k_or_v_layer_bytes;
            std::uint8_t* layer_k_cache = kv_cache_k_.data() + layer * kv_layer_stride;
            std::uint8_t* layer_v_cache = kv_cache_v_.data() + layer * kv_layer_stride;

            // 3. Fused QK-Norm (if enabled) + RoPE (Full / Partial IMROPE / M-RoPE) + KV Append.
            const float* rope_freq_ptr = rope_inv_freq_.empty() ? nullptr : rope_inv_freq_.data();
            Status rope_st;
            if (mrope_active) {
                rope_st = executor_->qk_norm_rope_and_append_kv_mrope(
                    q_buf, k_buf, v_buf, lw.q_norm_w, lw.k_norm_w, layer_k_cache, layer_v_cache,
                    kv_allocator_.block_table_data(), input.positions, input.token_seq_slots,
                    input.num_tokens, cfg_.num_attention_heads, cfg_.num_key_value_heads,
                    cfg_.head_dim, kv_plan_.block_size, kv_allocator_.max_blocks_per_seq(),
                    cfg_.rope_theta, cfg_.rms_norm_eps, rope_freq_ptr, input.positions_t,
                    input.positions_h, input.positions_w, cfg_.mrope_s0, cfg_.mrope_s1);
            } else if (ls.rotary_dim > 0U && ls.rotary_dim < cfg_.head_dim) {
                rope_st = executor_->qk_norm_rope_and_append_kv_partial(
                    q_buf, k_buf, v_buf, lw.q_norm_w, lw.k_norm_w, layer_k_cache, layer_v_cache,
                    kv_allocator_.block_table_data(), input.positions, input.token_seq_slots,
                    input.num_tokens, cfg_.num_attention_heads, cfg_.num_key_value_heads,
                    cfg_.head_dim, ls.rotary_dim, ls.rope_is_imrope, kv_plan_.block_size,
                    kv_allocator_.max_blocks_per_seq(), cfg_.rope_theta, cfg_.rms_norm_eps,
                    rope_freq_ptr);
            } else {
                rope_st = executor_->qk_norm_rope_and_append_kv(
                    q_buf, k_buf, v_buf, lw.q_norm_w, lw.k_norm_w, layer_k_cache, layer_v_cache,
                    kv_allocator_.block_table_data(), input.positions, input.token_seq_slots,
                    input.num_tokens, cfg_.num_attention_heads, cfg_.num_key_value_heads,
                    cfg_.head_dim, kv_plan_.block_size, kv_allocator_.max_blocks_per_seq(),
                    cfg_.rope_theta, cfg_.rms_norm_eps, rope_freq_ptr);
            }
            if (!rope_st.ok()) {
                return rope_st;
            }

            // 4. Paged causal Attention + optional sigmoid output gate + O_proj.
            if (auto st = executor_->paged_attention(
                    q_buf, layer_k_cache, layer_v_cache, kv_allocator_.block_table_data(),
                    kv_allocator_.seq_lens_data(), input.positions, input.token_seq_slots, attn_out,
                    input.num_tokens, cfg_.num_attention_heads, cfg_.num_key_value_heads,
                    cfg_.head_dim, kv_plan_.block_size, kv_allocator_.max_blocks_per_seq());
                !st.ok()) {
                return st;
            }
            if (gated_q) {
                const std::uint32_t gate_elems =
                    input.num_tokens * cfg_.num_attention_heads * cfg_.head_dim;
                if (auto st = executor_->apply_attn_output_gate(
                        attn_out, hybrid_gate_buf_.data(), gate_elems);
                    !st.ok()) {
                    return st;
                }
            }
            if (auto st = executor_->linear_quant(attn_out, lw.o_proj, o_proj_out, input.num_tokens);
                !st.ok()) {
                return st;
            }
        }

        // 5. Fused Post-Attention Residual Add + RMSNorm.
        if (auto st = executor_->rmsnorm_residual(
                o_proj_out, residual, lw.post_attn_layernorm_w, norm_out, cfg_.rms_norm_eps,
                input.num_tokens, cfg_.hidden_size);
            !st.ok()) {
            return st;
        }

        // 6. Dense MLP or Sparse MoE (aliases Interval A scratchpad safely).
        if (cfg_.arch == ModelArchKind::Dense) {
            void* gate_buf = scratch_ptr(scratch_plan_.mlp_gate);
            void* up_buf = scratch_ptr(scratch_plan_.mlp_up);
            void* swiglu_buf = scratch_ptr(scratch_plan_.mlp_swiglu);
            void* down_buf = scratch_ptr(scratch_plan_.mlp_down);

            if (auto st = executor_->linear_quant(norm_out, lw.gate_proj, gate_buf, input.num_tokens);
                !st.ok()) {
                return st;
            }
            if (auto st = executor_->linear_quant(norm_out, lw.up_proj, up_buf, input.num_tokens);
                !st.ok()) {
                return st;
            }
            if (auto st = executor_->swiglu(
                    gate_buf, up_buf, swiglu_buf, input.num_tokens, cfg_.intermediate_size);
                !st.ok()) {
                return st;
            }
            if (auto st = executor_->linear_quant(
                    swiglu_buf, lw.down_proj, down_buf, input.num_tokens);
                !st.ok()) {
                return st;
            }
            if (auto st = executor_->add_residual(
                    down_buf, residual, input.num_tokens * cfg_.hidden_size);
                !st.ok()) {
                return st;
            }
        } else {
            auto* router_logits = scratch_ptr<float>(scratch_plan_.moe_router_logits);
            auto* topk_ids = scratch_ptr<std::int32_t>(scratch_plan_.moe_topk_ids);
            auto* topk_weights = scratch_ptr<float>(scratch_plan_.moe_topk_weights);
            void* exp_gate = scratch_ptr(scratch_plan_.moe_expert_gate);
            void* exp_up = scratch_ptr(scratch_plan_.moe_expert_up);
            void* exp_out = scratch_ptr(scratch_plan_.moe_expert_out);
            void* moe_accum = scratch_ptr(scratch_plan_.moe_accum);

            (void)router_logits;
            if (auto st = executor_->moe_router_topk(
                    norm_out, lw.moe_router_w, topk_ids, topk_weights, input.num_tokens,
                    cfg_.hidden_size, cfg_.num_experts, cfg_.num_experts_per_tok,
                    cfg_.norm_topk_prob);
                !st.ok()) {
                return st;
            }
            if (auto st = executor_->moe_grouped_forward_and_combine(
                    norm_out, lw.experts, topk_ids, topk_weights, exp_gate, exp_up, exp_out,
                    moe_accum, input.num_tokens, cfg_.hidden_size, cfg_.moe_intermediate_size,
                    cfg_.num_experts_per_tok);
                !st.ok()) {
                return st;
            }
            if (cfg_.shared_expert_intermediate_size > 0 &&
                lw.shared_expert.gate_proj.impl != nullptr) {
                void* sh_gate = scratch_ptr(scratch_plan_.moe_shared_gate);
                void* sh_up = scratch_ptr(scratch_plan_.moe_shared_up);
                void* sh_out = scratch_ptr(scratch_plan_.moe_shared_out);
                if (auto st = executor_->moe_shared_expert_add(
                        norm_out, lw.shared_expert, lw.shared_expert_gate_w, sh_gate, sh_up,
                        sh_out, moe_accum, input.num_tokens, cfg_.hidden_size,
                        cfg_.shared_expert_intermediate_size);
                    !st.ok()) {
                    return st;
                }
            }
            if (auto st = executor_->add_residual(
                    moe_accum, residual, input.num_tokens * cfg_.hidden_size);
                !st.ok()) {
                return st;
            }
        }
    }

    if (stage_mode_ == StageMode::Head) {
        // Export the residual stream (already includes the last owned layer's MLP
        // add) before gather/norm/head/sampling, which belong to the tail stage.
        const bool int8 = stage_codec_ == StageActivationCodec::Int8;
        const std::size_t bytes =
            int8 ? static_cast<std::size_t>(input.num_tokens) *
                       (cfg_.hidden_size + 2U)
                 : static_cast<std::size_t>(input.num_tokens) * cfg_.hidden_size *
                       sizeof(std::uint16_t);
        if (!output.stage_activation || output.stage_activation_bytes < bytes) {
            return Status::InvalidArgument("Head stage requires a stage_activation buffer");
        }
        if (auto st = int8 ? executor_->export_residual_int8(residual, output.stage_activation,
                                                             input.num_tokens, cfg_.hidden_size)
                           : executor_->export_residual_f16(residual, output.stage_activation,
                                                             input.num_tokens, cfg_.hidden_size);
            !st.ok()) {
            return st;
        }
        output.stage_activation_bytes = bytes;
        output.num_seqs = input.num_seqs;
        return Status::Ok();
    }

    // 7. Gather last token hidden per active sequence -> Final RMSNorm -> LM Head -> Sample.
    const std::uint32_t rows = input.return_all_logits ? input.num_tokens : input.num_seqs;
    void* last_hidden = scratch_ptr(scratch_plan_.last_hidden);
    const auto* row_indices = input.return_all_logits ? all_row_indices_.data() : input.last_token_indices;
    if (auto st = executor_->gather_rows(
            residual, row_indices, last_hidden, rows, cfg_.hidden_size);
        !st.ok()) {
        return st;
    }
    if (auto st = executor_->rmsnorm_residual(
            last_hidden, nullptr, weights_.final_norm_w, last_hidden, cfg_.rms_norm_eps,
            rows, cfg_.hidden_size);
        !st.ok()) {
        return st;
    }

    auto* logits = scratch_ptr<float>(scratch_plan_.lm_logits);
    if (auto st = executor_->lm_head_logits(
            last_hidden, weights_.lm_head_w, logits, rows, cfg_.hidden_size,
            cfg_.vocab_size);
        !st.ok()) {
        return st;
    }

    output.logits = logits;
    output.logits_rows = rows;
    if (input.return_all_logits) {
        output.num_seqs = input.num_seqs;
        return Status::Ok();
    }

    for (std::uint32_t s = 0; s < input.num_seqs; ++s) {
        if (rng_states_[input.active_seq_slots[s]] == 42 && sampling.seed != 42) {
            rng_states_[input.active_seq_slots[s]] = sampling.seed;
        }
    }

    if (auto st = executor_->sample_batch(
            logits, input.num_seqs, cfg_.vocab_size, input.history_ptrs, input.history_lens,
            sampling, rng_states_.data(), output.sampled_token_ids);
        !st.ok()) {
        return st;
    }
    output.num_seqs = input.num_seqs;
    return Status::Ok();
}

Status MvpEngine::rollback_sequence(std::uint32_t slot, std::uint32_t length) {
    if (!initialized_) return Status::InvalidArgument("Engine not initialized");
    std::uint32_t count = 0;
    auto st = kv_allocator_.truncate_sequence(slot, length, release_scratch_blocks_.data(),
        static_cast<std::uint32_t>(release_scratch_blocks_.size()), count);
    if (!st.ok()) return st;
    if (count) executor_->release_kv_blocks(release_scratch_blocks_.data(), count);
    executor_->rollback_kv_sequence(slot, length);
    return Status::Ok();
}

Status MvpEngine::snapshot_distribution(const StepBatchOutput& output, std::uint32_t row,
    const std::int32_t* history, std::uint32_t history_len, const SamplingParams& sampling,
    std::uint32_t snapshot_slot, DeviceSlice& distribution, float& probability,
    std::int32_t& token, std::uint64_t& rng) {
    if (!initialized_ || !output.logits || row >= output.logits_rows || snapshot_slot >= 6)
        return Status::InvalidArgument("Invalid distribution snapshot");
    return executor_->snapshot_distribution(output.logits, row, cfg_.vocab_size, history,
        history_len, sampling, snapshot_slot, distribution, probability, token, rng);
}

Status MvpEngine::verify_tokens(const StepBatchInput& input,
    const DeviceSlice* draft_distributions, const std::int32_t* draft_ids,
    std::uint32_t draft_count, const std::int32_t* history, std::uint32_t history_len,
    const SamplingParams& sampling, std::uint64_t& rng,
    std::uint32_t& accepted, std::int32_t& correction) {
    if (draft_count > 6 || input.num_tokens != draft_count + 1 || input.num_seqs != 1 ||
        (draft_count && (!draft_ids ||
            (!draft_distributions && sampling.temperature > 0.0f))))
        return Status::InvalidArgument("Invalid speculative verification batch");
    auto all = input;
    all.return_all_logits = true;
    StepBatchOutput output;
    if (auto st = step(all, sampling, output); !st.ok()) return st;
    return executor_->verify_speculative(output.logits, output.logits_rows, cfg_.vocab_size,
        draft_distributions, draft_ids, draft_count, history, history_len, sampling, rng,
        accepted, correction);
}

Status MvpEngine::attach_shared_prefix_blocks(std::uint32_t seq_slot,
                                              const std::int32_t* phys_blocks,
                                              std::uint32_t num_blocks,
                                              std::uint32_t cached_seq_len) {
    if (!initialized_) {
        return Status::InvalidArgument("MvpEngine is not initialized");
    }
    for (std::uint32_t lb = 0; lb < num_blocks; ++lb) {
        if (auto st = kv_allocator_.attach_shared_block(seq_slot, lb, phys_blocks[lb]); !st.ok()) {
            return st;
        }
    }
    if (cached_seq_len > 0U) {
        kv_allocator_.set_seq_len(seq_slot, cached_seq_len);
    }
    return Status::Ok();
}

Status MvpEngine::replace_block_with_shared(std::uint32_t seq_slot,
                                            std::uint32_t logical_blk,
                                            std::int32_t shared_phys_blk) {
    if (!initialized_) {
        return Status::InvalidArgument("MvpEngine is not initialized");
    }
    std::int32_t freed_dup = -1;
    if (auto st = kv_allocator_.swap_block_to_shared(
            seq_slot, logical_blk, shared_phys_blk, freed_dup);
        !st.ok()) {
        return st;
    }
    (void)freed_dup;
    if (executor_) {
        executor_->rebind_kv_block(seq_slot, logical_blk, shared_phys_blk);
        if (freed_dup >= 0) {
            executor_->drop_kv_block_phys(freed_dup);
        }
    }
    return Status::Ok();
}

void MvpEngine::retain_cached_kv_block(std::int32_t phys_blk) noexcept {
    kv_allocator_.retain_phys_block(phys_blk);
    if (executor_ && phys_blk >= 0) {
        executor_->retain_kv_blocks(&phys_blk, 1U);
    }
}

void MvpEngine::release_cached_kv_block(std::int32_t phys_blk) noexcept {
    if (phys_blk < 0) {
        return;
    }
    if (kv_allocator_.release_phys_block(phys_blk) && executor_) {
        executor_->release_kv_blocks(&phys_blk, 1U);
    }
}

void MvpEngine::release_sequence(std::uint32_t seq_slot) noexcept {
    ++forward_epoch_;
    if (!initialized_) {
        return;
    }
    std::uint32_t freed_count = 0;
    kv_allocator_.free_sequence_releasing(
        seq_slot, release_scratch_blocks_.data(),
        static_cast<std::uint32_t>(release_scratch_blocks_.size()), freed_count);
    if (executor_) {
        if (freed_count > 0U) {
            executor_->release_kv_blocks(release_scratch_blocks_.data(), freed_count);
        }
        executor_->unbind_kv_sequence_slot(seq_slot);
    }
}

Result<std::vector<std::int32_t>> MvpEngine::generate_tokens(
    const std::vector<std::int32_t>& prompt_tokens,
    std::uint32_t max_new_tokens,
    const SamplingParams& sampling,
    std::int32_t eos_token_id) {
    if (!initialized_ || prompt_tokens.empty()) {
        return Status::InvalidArgument("Engine uninitialized or empty prompt");
    }
    kv_allocator_.free_sequence(0);
    rng_states_[0] = sampling.seed;

    gen_history_ = prompt_tokens;
    std::vector<std::int32_t> generated;
    generated.reserve(max_new_tokens);

    // Prefill phase.
    const std::uint32_t prompt_len = static_cast<std::uint32_t>(prompt_tokens.size());
    if (prompt_len > scratch_plan_.max_tokens) {
        return Status::InvalidArgument("Prompt exceeds max_batch_tokens");
    }
    gen_positions_.resize(prompt_len);
    gen_seq_slots_.assign(prompt_len, 0);
    for (std::uint32_t i = 0; i < prompt_len; ++i) {
        gen_positions_[i] = static_cast<std::int32_t>(i);
    }

    const std::int32_t last_idx = static_cast<std::int32_t>(prompt_len - 1);
    const std::int32_t seq_slot = 0;
    const std::int32_t* hist_ptr = gen_history_.data();
    const std::uint32_t hist_len = prompt_len;
    std::int32_t next_tok = 0;

    StepBatchInput in;
    in.token_ids = prompt_tokens.data();
    in.positions = gen_positions_.data();
    in.token_seq_slots = gen_seq_slots_.data();
    in.num_tokens = prompt_len;
    in.last_token_indices = &last_idx;
    in.active_seq_slots = &seq_slot;
    in.num_seqs = 1;
    in.history_ptrs = &hist_ptr;
    in.history_lens = &hist_len;

    StepBatchOutput out{&next_tok, 1};
    if (auto st = step(in, sampling, out); !st.ok()) {
        return st;
    }

    if (max_new_tokens == 0) {
        return generated;
    }
    generated.push_back(next_tok);
    if (eos_token_id >= 0 && next_tok == eos_token_id) {
        return generated;
    }

    // Autoregressive Decode loop.
    for (std::uint32_t step_i = 1; step_i < max_new_tokens; ++step_i) {
        const std::int32_t pos = static_cast<std::int32_t>(gen_history_.size());
        gen_history_.push_back(next_tok);

        const std::int32_t zero_idx = 0;
        const std::int32_t* h_ptr = gen_history_.data();
        const std::uint32_t h_len = static_cast<std::uint32_t>(gen_history_.size());

        StepBatchInput dec_in;
        dec_in.token_ids = &next_tok;
        dec_in.positions = &pos;
        dec_in.token_seq_slots = &seq_slot;
        dec_in.num_tokens = 1;
        dec_in.last_token_indices = &zero_idx;
        dec_in.active_seq_slots = &seq_slot;
        dec_in.num_seqs = 1;
        dec_in.history_ptrs = &h_ptr;
        dec_in.history_lens = &h_len;

        StepBatchOutput dec_out{&next_tok, 1};
        if (auto st = step(dec_in, sampling, dec_out); !st.ok()) {
            return st;
        }
        generated.push_back(next_tok);
        if (eos_token_id >= 0 && next_tok == eos_token_id) {
            break;
        }
    }
    return generated;
}

} // namespace udf::core
