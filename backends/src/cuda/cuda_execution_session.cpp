// CUDA execution session orchestrator: lifecycle, multi-stage links, CUDA Graphs, lm_head, HiRadix, and telemetry.
// Part of the zero-behavior-change 5-module split of `cuda_execution_session.cpp`.

#include "cuda_session_state.hpp"

namespace udf::backends {
using namespace cuda_detail;

CudaExecutionSession::CudaExecutionSession(const CudaSessionOptions& opts) : opts_(opts) {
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

CudaExecutionSession::~CudaExecutionSession() { reset_allocations(); }

ArenaTelemetry CudaExecutionSession::arena_telemetry() const noexcept {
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

OffloadTelemetry CudaExecutionSession::offload_telemetry() const noexcept {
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

MultiGpuTelemetry CudaExecutionSession::multi_gpu_telemetry() const {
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

std::string CudaExecutionSession::multi_gpu_plan_summary() const {
        if (active_multi_plan_.stages.empty()) return {};
        return active_multi_plan_.format_plan_summary();
    }

core::Status CudaExecutionSession::synchronize() {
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

core::Status CudaExecutionSession::begin_step(std::uint32_t num_tokens, const void* host_scratch) {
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
            s->seq_lens_copied_this_step = false;
            s->pending_fuse.reset();
        }
        return core::Status::Ok();
    }

core::Status CudaExecutionSession::swap_out_kv_blocks(std::uint32_t seq_slot,
                                std::uint32_t start_block,
                                std::uint32_t end_block) {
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

[[nodiscard]] std::uint32_t CudaExecutionSession::kv_layers() const noexcept {
        return hybrid_active_ ? hybrid_gpu_layers_ : cfg_.num_hidden_layers;
    }

void CudaExecutionSession::set_single_stage_full_range(const core::ModelConfig& cfg) noexcept {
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

core::Status CudaExecutionSession::prepare_stage_runtime(CudaGpuStage& s,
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

core::Status CudaExecutionSession::prepare_runtime(const core::ModelConfig& cfg, std::uint32_t max_batch_tokens) {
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

core::Status CudaExecutionSession::alloc_slot_all_stages(std::int32_t slot) noexcept {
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

void CudaExecutionSession::free_slot_all_stages(std::int32_t slot) noexcept {
        for (auto& sp : stages_) {
            if (sp && sp->layer_count() > 0U) {
                sp->free_phys_block_arena_handles(slot);
            }
        }
    }

core::Status CudaExecutionSession::sync_compute_to_dma(CudaGpuStage& stg) noexcept {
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

core::Status CudaExecutionSession::sync_dma_to_compute(CudaGpuStage& stg) noexcept {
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

KvTierOptions CudaExecutionSession::clamp_moe_kv_tier_opts(std::uint32_t total_gpu_layers,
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

void CudaExecutionSession::init_hiradix_tracking(std::uint32_t max_seqs) {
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

core::Status CudaExecutionSession::finalize_stage_runtime(CudaGpuStage& s,
                                    const core::ModelConfig& cfg,
                                    std::uint32_t max_seqs,
                                    std::uint32_t max_batch_tokens,
                                    bool allow_kv_tier,
                                    const KvTierOptions* preclamped_tier_opts) {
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

core::Status CudaExecutionSession::finalize_runtime(const core::ModelConfig& cfg,
                              std::uint32_t max_seqs,
                              std::uint32_t max_batch_tokens,
                              int* out_failed_stage) {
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

core::Status CudaExecutionSession::create_cross_device_links() {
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

CudaGpuStage& CudaExecutionSession::stage_for_layer(std::uint32_t layer_idx) noexcept {
        for (auto& s : stages_) {
            if (layer_idx >= s->layer_start && layer_idx < s->layer_end) {
                return *s;
            }
        }
        return *stages_.front();
    }

std::uint64_t CudaExecutionSession::query_host_avail_ram_bytes() noexcept {
        if (auto sys = pal::create_sys_probe()) {
            if (auto mem = sys->probe_host_memory(); mem.ok()) {
                return mem.value().available_ram_bytes;
            }
        }
        return 16ULL * 1024ULL * 1024ULL * 1024ULL;
    }

void CudaExecutionSession::refresh_planner_devices_from_stages() {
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

core::PlanRequest CudaExecutionSession::build_plan_request(std::uint32_t max_batch_tokens,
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

void CudaExecutionSession::apply_multi_gpu_plan_to_stages(const core::MultiGpuLoadPlan& plan) {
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

[[nodiscard]] bool CudaExecutionSession::all_stages_full_gpu_resident() const noexcept {
        if (stages_.empty()) return false;
        for (const auto& stg : stages_) {
            if (stg->layer_count() > 0U && !stg->hetero_plan.full_gpu_resident) return false;
        }
        return true;
    }

[[nodiscard]] bool CudaExecutionSession::all_stages_moe_fused_ready() const noexcept {
        if (stages_.empty() || gguf_moe_hybrid_) return false;
        for (const auto& stg : stages_) {
            if (stg->layer_count() > 0U && !stg->moe_fused_all_layers_ready) return false;
        }
        return true;
    }

[[nodiscard]] bool CudaExecutionSession::stage_graph_eligible(std::uint32_t num_tokens) const noexcept {
        const bool moe_ok = !gguf_moe_ || (all_stages_moe_fused_ready() && num_tokens == 1U);
        return !tiered_kv_.active && !partial_stage_ && !hybrid_active_ && moe_ok &&
               !virtual_multi_stage_ && all_stages_full_gpu_resident() &&
               opts_.enable_cuda_graphs && is_decode_bucket(num_tokens);
    }

core::Status CudaExecutionSession::finish_or_replay_stage_body_graph(CudaGpuStage& s, bool sync_after_capture) {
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

void CudaExecutionSession::begin_or_arm_stage_body_graph(CudaGpuStage& s, std::uint32_t num_tokens, bool graph_bucket) {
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

core::Status CudaExecutionSession::copy_last_step_logits(float* dst, std::size_t num_floats) const {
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

core::Status CudaExecutionSession::embedding_lookup(const core::DeviceSlice& embed_table,
                              const std::int32_t* token_ids,
                              void* out_hidden,
                              std::uint32_t num_tokens,
                              std::uint32_t hidden_size) {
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
            stg->seq_lens_copied_this_step = false;
                stg->seq_lens_copied_this_step = false;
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
            stg->seq_lens_copied_this_step = false;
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

core::Status CudaExecutionSession::export_residual_f16(const void* residual_ptr, void* dst_host,
                                 std::uint32_t num_tokens,
                                 std::uint32_t hidden_size) {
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

core::Status CudaExecutionSession::import_residual_f16(const void* src_host, void* hidden_ptr, void* residual_ptr,
                                 std::uint32_t num_tokens,
                                 std::uint32_t hidden_size) {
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

core::Status CudaExecutionSession::export_residual_int8(const void* residual_ptr, void* dst_wire,
                                  std::uint32_t num_tokens,
                                  std::uint32_t hidden_size) {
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

core::Status CudaExecutionSession::import_residual_int8(const void* src_wire, void* hidden_ptr,
                                  void* residual_ptr, std::uint32_t num_tokens,
                                  std::uint32_t hidden_size) {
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

core::Status CudaExecutionSession::lm_head_logits(const void* hidden_ptr,
                            const core::DeviceSlice& lm_head_w,
                            float* logits_out,
                            std::uint32_t num_seqs,
                            std::uint32_t hidden_size,
                            std::uint32_t vocab_size) {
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

core::Status CudaExecutionSession::sample_batch(const float* logits,
                          std::uint32_t num_seqs,
                          std::uint32_t vocab_size,
                          const std::int32_t* const* history_ptrs,
                          const std::uint32_t* history_lens,
                          const core::SamplingParams& params,
                          std::uint64_t* rng_states,
                          std::int32_t* sampled_ids_out) {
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

core::Status CudaExecutionSession::snapshot_distribution(const float* logits, std::uint32_t row,
                                   std::uint32_t vocab, const std::int32_t* history,
                                   std::uint32_t history_len, const core::SamplingParams& params,
                                   std::uint32_t snapshot_slot, core::DeviceSlice& out,
                                   float& sampled_probability, std::int32_t& sampled_id,
                                   std::uint64_t& rng) {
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

core::Status CudaExecutionSession::verify_speculative(const float* target_logits, std::uint32_t rows,
                                std::uint32_t vocab, const core::DeviceSlice* draft_distributions,
                                const std::int32_t* draft_ids, std::uint32_t draft_count,
                                const std::int32_t* history, std::uint32_t history_len,
                                const core::SamplingParams& params, std::uint64_t& rng,
                                std::uint32_t& accepted, std::int32_t& correction) {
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

core::Status CudaExecutionSession::finish_speculative_head() {
        auto& hs = head_stage();
        cuda::ScopedCudaDevice dev_guard(hs.device_id);
        if (!dev_guard.ok())
            return core::Status::InternalError("CUDA speculative device selection failed");
        if (hs.capturing_head || hs.replaying_head) {
            return core::Status::InternalError("CUDA speculative head graph left pending");
        }
        return core::Status::Ok();
    }

core::Status CudaExecutionSession::read_speculative_result(cuda_kernels::CudaSpecResult& result) {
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

core::Status CudaExecutionSession::setup_hetero_moe_resources(std::uint32_t max_batch_tokens,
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

core::Status CudaExecutionSession::hiradix_demote_victims_batch(std::uint32_t max_victims,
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

core::Status CudaExecutionSession::hiradix_restore_pending(std::uint64_t step) {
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

void CudaExecutionSession::hiradix_free_phys(std::uint32_t phys) noexcept {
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

core::Status CudaExecutionSession::hiradix_ensure_step(const std::int32_t* block_table,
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

core::Status CudaExecutionSession::offload_phys_block_to_kv_tier(std::uint32_t seq_slot,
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

void CudaExecutionSession::arena_reset_stage_kv(CudaGpuStage& s) noexcept {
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
        s.seq_lens_copied_this_step = false;
    }

void CudaExecutionSession::arena_reset_all_kv() noexcept {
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

void CudaExecutionSession::retain_kv_blocks(const std::int32_t* phys_blocks, std::uint32_t count) noexcept {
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

void CudaExecutionSession::release_kv_blocks(const std::int32_t* phys_blocks, std::uint32_t count) noexcept {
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

void CudaExecutionSession::rollback_kv_sequence(std::uint32_t seq_slot, std::uint32_t total_tokens) noexcept {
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
        s.seq_lens_copied_this_step = false;
        }
    }

void CudaExecutionSession::unbind_kv_sequence_slot(std::uint32_t seq_slot) noexcept {
        reset_recurrent_slot(static_cast<std::int32_t>(seq_slot));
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

std::size_t CudaExecutionSession::recurrent_state_bytes_per_seq() const noexcept {
        std::size_t total = 0U;
        for (const auto& sp : stages_) {
            if (sp && sp->d_recurrent_state_pool) {
                total += static_cast<std::size_t>(sp->recurrent_layout.total_bytes_per_seq);
            }
        }
        return total;
    }

void CudaExecutionSession::reset_recurrent_slot(std::int32_t slot_id) noexcept {
        if (slot_id < 0) return;
        for (auto& sp : stages_) {
            if (!sp || !sp->d_recurrent_state_pool ||
                static_cast<std::uint32_t>(slot_id) >= sp->recurrent_max_concurrency) {
                continue;
            }
            cuda::ScopedCudaDevice dev_guard(sp->device_id);
            const std::size_t bytes =
                static_cast<std::size_t>(sp->recurrent_layout.total_bytes_per_seq);
            float* dst = sp->d_recurrent_state_pool +
                         static_cast<std::size_t>(slot_id) * sp->recurrent_state_seq_stride_floats;
            (void)cudaMemsetAsync(dst, 0, bytes, sp->ctx.compute_stream);
        }
    }

core::Status CudaExecutionSession::export_recurrent_state(std::int32_t slot_id,
                                                          void* dst_host,
                                                          std::size_t size) const {
        const std::size_t total = recurrent_state_bytes_per_seq();
        if (slot_id < 0 || !dst_host || size < total || total == 0U) {
            return core::Status::InvalidArgument("Invalid export_recurrent_state arguments");
        }
        auto* out = static_cast<std::uint8_t*>(dst_host);
        std::size_t off = 0U;
        for (const auto& sp : stages_) {
            if (!sp || !sp->d_recurrent_state_pool) continue;
            if (static_cast<std::uint32_t>(slot_id) >= sp->recurrent_max_concurrency) {
                return core::Status::InvalidArgument("slot_id out of recurrent pool bounds");
            }
            cuda::ScopedCudaDevice dev_guard(sp->device_id);
            const std::size_t bytes =
                static_cast<std::size_t>(sp->recurrent_layout.total_bytes_per_seq);
            const float* src =
                sp->d_recurrent_state_pool +
                static_cast<std::size_t>(slot_id) * sp->recurrent_state_seq_stride_floats;
            if (cudaStreamSynchronize(sp->ctx.compute_stream) != cudaSuccess ||
                cudaMemcpy(out + off, src, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                return core::Status::InternalError("CUDA recurrent state D2H export failed");
            }
            off += bytes;
        }
        return core::Status::Ok();
    }

core::Status CudaExecutionSession::import_recurrent_state(std::int32_t slot_id,
                                                          const void* src_host,
                                                          std::size_t size) {
        const std::size_t total = recurrent_state_bytes_per_seq();
        if (slot_id < 0 || !src_host || size < total || total == 0U) {
            return core::Status::InvalidArgument("Invalid import_recurrent_state arguments");
        }
        const auto* in = static_cast<const std::uint8_t*>(src_host);
        std::size_t off = 0U;
        for (auto& sp : stages_) {
            if (!sp || !sp->d_recurrent_state_pool) continue;
            if (static_cast<std::uint32_t>(slot_id) >= sp->recurrent_max_concurrency) {
                return core::Status::InvalidArgument("slot_id out of recurrent pool bounds");
            }
            cuda::ScopedCudaDevice dev_guard(sp->device_id);
            const std::size_t bytes =
                static_cast<std::size_t>(sp->recurrent_layout.total_bytes_per_seq);
            float* dst =
                sp->d_recurrent_state_pool +
                static_cast<std::size_t>(slot_id) * sp->recurrent_state_seq_stride_floats;
            if (cudaMemcpyAsync(dst, in + off, bytes, cudaMemcpyHostToDevice,
                                sp->ctx.compute_stream) != cudaSuccess ||
                cudaStreamSynchronize(sp->ctx.compute_stream) != cudaSuccess) {
                return core::Status::InternalError("CUDA recurrent state H2D import failed");
            }
            off += bytes;
        }
        return core::Status::Ok();
    }

void CudaExecutionSession::drop_kv_block_phys(std::int32_t phys_blk) noexcept {
        if (hiradix_active_ && phys_blk >= 0) {
            hiradix_free_phys(static_cast<std::uint32_t>(phys_blk));
        }
    }

void CudaExecutionSession::rebind_kv_block(std::uint32_t seq_slot,
                     std::uint32_t lb,
                     std::int32_t new_phys_blk) noexcept {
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

void CudaExecutionSession::arena_free_slot_kv(CudaGpuStage& s, std::uint32_t slot) noexcept {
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

core::Status CudaExecutionSession::ensure_arena_kv_for_step(CudaGpuStage& s,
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

void CudaExecutionSession::destroy_graphs() noexcept {
        for (auto& sp : stages_) {
            sp->destroy_graphs();
        }
    }

void CudaExecutionSession::unpin_step_pages(CudaGpuStage& s) noexcept {
        for (std::uint32_t pid : s.pinned_arena_pages_this_step) {
            s.arena.unpin_page(pid);
        }
        s.pinned_arena_pages_this_step.clear();
    }

void CudaExecutionSession::unpin_step_pages() noexcept {
        for (auto& sp : stages_) {
            unpin_step_pages(*sp);
        }
    }

void CudaExecutionSession::cleanup_gguf_moe_resources() noexcept {
        for (auto& sp : stages_) {
            sp->cleanup_gguf_moe_resources();
        }
        moe_cpu_team_.reset();
        moe_cpu_threads_ = 1;
        gguf_moe_ = false;
        gguf_moe_hybrid_ = false;
    }

void CudaExecutionSession::reset_device_resources_only() noexcept {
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

void CudaExecutionSession::reset_allocations() noexcept {
        reset_device_resources_only();
        for (auto& sp : stages_) {
            sp->destroy_all();
        }
        stages_.clear();
        device_pool_.reset();
        planner_devices_.clear();
    }

void CudaExecutionSession::abort_active_step() noexcept {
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

core::Status CudaExecutionSession::abort_with(const core::Status& st) noexcept {
        if (graph_debug_enabled())
            std::fprintf(stderr, "[gdbg] abort_with: %s\n", st.message().c_str());
        abort_active_step();
        return st;
    }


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
