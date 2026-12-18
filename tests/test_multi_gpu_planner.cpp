#include "udf/core/multi_gpu_planner.hpp"
#include "udf/core/multi_gpu_topology.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

udf::core::GpuDeviceInfo make_gpu(int id,
                                    const char* name,
                                    int sm_major,
                                    int sm_minor,
                                    std::uint64_t total_gib,
                                    std::uint64_t free_gib,
                                    double bw_gbps,
                                    std::uint64_t p2p_mask = 0ULL) {
    udf::core::GpuDeviceInfo d;
    d.device_id = id;
    d.name = name;
    d.sm_major = sm_major;
    d.sm_minor = sm_minor;
    d.total_vram_bytes = total_gib * kGiB;
    d.free_vram_bytes = free_gib * kGiB;
    d.est_bandwidth_gbps = bw_gbps;
    d.caps.has_native_bf16 = (sm_major >= 8);
    d.caps.has_dp4a = (sm_major * 10 + sm_minor) >= 61;
    d.caps.max_shared_mem_bytes = (sm_major >= 8) ? 102400U : 65536U;
    d.p2p_peer_mask = p2p_mask;
    return d;
}

udf::core::ModelLayoutSpec make_dense_spec(std::uint32_t layers,
                                           std::uint32_t hidden,
                                           std::uint32_t inter,
                                           std::uint32_t heads,
                                           std::uint32_t kv_heads,
                                           std::uint64_t per_layer_mb,
                                           bool tied_embeddings) {
    udf::core::ModelLayoutSpec spec;
    spec.config.model_name = "test-dense";
    spec.config.arch = udf::core::ModelArchKind::Dense;
    spec.config.vocab_size = 151936;
    spec.config.hidden_size = hidden;
    spec.config.intermediate_size = inter;
    spec.config.num_hidden_layers = layers;
    spec.config.num_attention_heads = heads;
    spec.config.num_key_value_heads = kv_heads;
    spec.config.head_dim = 128;
    spec.config.tie_word_embeddings = tied_embeddings;

    spec.tied_embeddings = tied_embeddings;
    spec.token_embd_bytes = static_cast<std::uint64_t>(spec.config.vocab_size) * hidden * 2ULL;
    spec.final_norm_bytes = static_cast<std::uint64_t>(hidden) * 4ULL;
    spec.lm_head_bytes = spec.token_embd_bytes;
    spec.layer_total_bytes.assign(layers, per_layer_mb * kMiB);
    return spec;
}

udf::core::ModelLayoutSpec make_moe_spec(std::uint32_t layers,
                                         std::uint32_t hidden,
                                         std::uint32_t heads,
                                         std::uint32_t kv_heads,
                                         std::uint32_t num_experts,
                                         std::uint32_t topk,
                                         std::uint32_t moe_inter,
                                         std::uint64_t skel_per_layer_mb,
                                         std::uint64_t experts_per_layer_mb,
                                         bool tied_embeddings) {
    udf::core::ModelLayoutSpec spec;
    spec.config.model_name = "test-moe";
    spec.config.arch = udf::core::ModelArchKind::SparseMoE;
    spec.config.vocab_size = 151936;
    spec.config.hidden_size = hidden;
    spec.config.num_hidden_layers = layers;
    spec.config.num_attention_heads = heads;
    spec.config.num_key_value_heads = kv_heads;
    spec.config.head_dim = 128;
    spec.config.num_experts = num_experts;
    spec.config.num_experts_per_tok = topk;
    spec.config.moe_intermediate_size = moe_inter;
    spec.config.tie_word_embeddings = tied_embeddings;

    spec.tied_embeddings = tied_embeddings;
    spec.token_embd_bytes = static_cast<std::uint64_t>(spec.config.vocab_size) * hidden * 2ULL;
    spec.final_norm_bytes = static_cast<std::uint64_t>(hidden) * 4ULL;
    spec.lm_head_bytes = spec.token_embd_bytes;

    const std::uint64_t skel_bytes = skel_per_layer_mb * kMiB;
    const std::uint64_t exp_bytes = experts_per_layer_mb * kMiB;
    spec.layer_total_bytes.assign(layers, skel_bytes + exp_bytes);
    spec.layer_expert_bytes.assign(layers, exp_bytes);
    spec.expert_slot_bytes = ((exp_bytes / num_experts) + 255ULL) & ~255ULL;
    return spec;
}

void assert_common_plan_invariants(const udf::core::MultiGpuLoadPlan& plan,
                                   std::uint32_t expected_layers) {
    assert(!plan.stages.empty());
    std::uint32_t cursor = 0;
    for (std::size_t i = 0; i < plan.stages.size(); ++i) {
        const auto& s = plan.stages[i];
        assert(s.stage_index == static_cast<int>(i));
        assert(s.layer_start == cursor);
        assert(s.layer_end >= s.layer_start);
        assert(s.total_allocated_vram_bytes() <= s.usable_vram_bytes);
        assert(s.kv_cache_bytes ==
               static_cast<std::uint64_t>(s.layer_count()) * plan.per_layer_kv_bytes);
        cursor = s.layer_end;
    }
    if (plan.cpu_stage.active && plan.cpu_stage.layer_end > plan.cpu_stage.layer_start) {
        assert(plan.cpu_stage.layer_start == cursor);
        assert(plan.cpu_stage.layer_end == expected_layers);
    } else {
        assert(cursor == expected_layers);
    }
    assert(plan.stages.front().has_token_embd);
}

void test_device_filtering_and_explicit_policy() {
    std::cout << "[test] cross-gen + display-card filtering & Explicit override\n";
    // [2 GiB sm_61, 10 GiB sm_86, 12 GiB sm_89]
    const std::vector<udf::core::GpuDeviceInfo> devs = {
        make_gpu(0, "GTX 1050 Display", 6, 1, 2, 2, 112.0, 0ULL),
        make_gpu(1, "RTX 3080 10G", 8, 6, 10, 10, 760.0, (1ULL << 2)),
        make_gpu(2, "RTX 3060 12G", 8, 6, 12, 12, 360.0, (1ULL << 1)),
    };
    // Make gpu2 sm_89 (e.g. RTX 4070 12G)
    auto devs_mut = devs;
    devs_mut[2].sm_major = 8;
    devs_mut[2].sm_minor = 9;
    devs_mut[2].est_bandwidth_gbps = 504.0;

    udf::core::MultiGpuPolicy auto_pol;
    auto_pol.respect_cuda_visible_devices = false;
    auto sel = udf::core::select_eligible_devices(devs_mut, auto_pol);
    assert(sel.ok());
    assert(sel.value().eligible_devices.size() == 2U);
    assert(sel.value().eligible_devices[0].device_id == 1);
    assert(sel.value().eligible_devices[1].device_id == 2);
    assert(!sel.value().all_devices[0].eligible);
    assert(sel.value().all_devices[0].exclude_reason.find("sm_61") != std::string::npos);

    // CUDA_VISIBLE_DEVICES filtering
    udf::core::MultiGpuPolicy vis_pol;
    vis_pol.cuda_visible_devices_override = "2";
    auto vis_sel = udf::core::select_eligible_devices(devs_mut, vis_pol);
    assert(vis_sel.ok());
    assert(vis_sel.value().eligible_devices.size() == 1U);
    assert(vis_sel.value().eligible_devices[0].device_id == 2);

    // Low-VRAM card (>= sm_75, < 2 GiB free) excluded in Auto
    auto low_vram = devs_mut;
    low_vram[1].free_vram_bytes = 1500ULL * kMiB;
    auto low_sel = udf::core::select_eligible_devices(low_vram, auto_pol);
    assert(low_sel.ok());
    assert(low_sel.value().eligible_devices.size() == 1U);
    assert(!low_sel.value().all_devices[1].eligible);
    assert(low_sel.value().all_devices[1].exclude_reason.find("free VRAM") != std::string::npos);

    // Explicit overrides Auto SM/VRAM thresholds
    udf::core::MultiGpuPolicy exp_pol;
    exp_pol.mode = udf::core::MultiGpuSelectionMode::Explicit;
    exp_pol.explicit_device_ids = {0, 1};
    auto exp_sel = udf::core::select_eligible_devices(devs_mut, exp_pol);
    assert(exp_sel.ok());
    assert(exp_sel.value().eligible_devices.size() == 2U);
    assert(exp_sel.value().eligible_devices[0].device_id == 0);
    assert(exp_sel.value().eligible_devices[1].device_id == 1);

    // All-excluded returns clean error
    udf::core::MultiGpuPolicy all_bad_pol;
    all_bad_pol.respect_cuda_visible_devices = false;
    all_bad_pol.min_sm_version = 99;
    auto fail_sel = udf::core::select_eligible_devices(devs_mut, all_bad_pol);
    assert(!fail_sel.ok());
    assert(fail_sel.status().code() == udf::core::StatusCode::NotFound);
}

void test_asymmetric_10g_12g_dense_and_hybrid() {
    std::cout << "[test] 10G+12G Pure Dense, Dense+CPU Hybrid, Tied vs Untied\n";
    const std::vector<udf::core::GpuDeviceInfo> devs = {
        make_gpu(0, "RTX 3080 10G", 8, 6, 10, 10, 760.0, (1ULL << 1)),
        make_gpu(1, "RTX 4070 12G", 8, 9, 12, 12, 504.0, (1ULL << 0)),
    };

    // Pure Dense ~10 GiB model fits on [10G, 12G]
    const auto dense_8b = make_dense_spec(32, 4096, 14336, 32, 8, 260ULL, false);
    udf::core::MultiGpuPolicy pol;
    pol.respect_cuda_visible_devices = false;
    udf::core::PlanRequest req;
    req.target_context_tokens = 8192;
    req.max_seqs = 2;
    req.kv_quant = udf::core::KvCacheQuant::Q8_0;
    req.mode = udf::core::MultiGpuRunMode::PureGpuDense;

    auto plan_untied = udf::core::MultiGpuContextPlanner::plan(dense_8b, devs, pol, req);
    assert(plan_untied.ok());
    assert(plan_untied.value().effective_mode == udf::core::MultiGpuRunMode::PureGpuDense);
    assert(!plan_untied.value().lm_head_returns_to_stage0);
    assert(plan_untied.value().stages[1].has_lm_head);
    assert(plan_untied.value().stages[1].anchor_bytes >= dense_8b.lm_head_bytes);
    assert(plan_untied.value().link_mode == udf::core::StageLinkKind::P2P);
    assert_common_plan_invariants(plan_untied.value(), 32);

    // Tied Embeddings saves lm_head on tail GPU and marks lm_head_returns_to_stage0
    const auto dense_tied = make_dense_spec(32, 4096, 14336, 32, 8, 260ULL, true);
    auto plan_tied = udf::core::MultiGpuContextPlanner::plan(dense_tied, devs, pol, req);
    assert(plan_tied.ok());
    assert(plan_tied.value().lm_head_returns_to_stage0);
    assert(!plan_tied.value().stages[1].has_lm_head);
    assert(plan_tied.value().stages[1].anchor_bytes == 0ULL);
    assert_common_plan_invariants(plan_tied.value(), 32);

    // Dense + CPU Hybrid: 64-layer 32B-scale Dense (~34 GiB) exceeds 22 GiB combined VRAM
    const auto dense_32b = make_dense_spec(64, 5120, 27648, 40, 8, 520ULL, false);
    udf::core::PlanRequest hybrid_req;
    hybrid_req.target_context_tokens = 8192;
    hybrid_req.max_seqs = 1;
    hybrid_req.kv_quant = udf::core::KvCacheQuant::Fp16;
    hybrid_req.mode = udf::core::MultiGpuRunMode::Auto;
    hybrid_req.host_avail_ram_bytes = 128ULL * kGiB;

    auto plan_hyb = udf::core::MultiGpuContextPlanner::plan(dense_32b, devs, pol, hybrid_req);
    assert(plan_hyb.ok());
    assert(plan_hyb.value().effective_mode == udf::core::MultiGpuRunMode::DenseCpuHybrid);
    assert(plan_hyb.value().cpu_stage.active);
    assert(plan_hyb.value().cpu_stage.layer_end == 64U);
    assert(plan_hyb.value().cpu_stage.layer_start > 0U);
    assert(plan_hyb.value().cpu_stage.layer_start < 64U);
    assert_common_plan_invariants(plan_hyb.value(), 64);

    // Strict PureGpuDense rejects 32B Dense on 10G+12G
    hybrid_req.mode = udf::core::MultiGpuRunMode::PureGpuDense;
    auto pure_fail = udf::core::MultiGpuContextPlanner::plan(dense_32b, devs, pol, hybrid_req);
    assert(!pure_fail.ok());
}

void test_10g_12g_moe_30b_and_235b_plus_448g() {
    std::cout << "[test] 10G+12G + 448G Host RAM: Qwen3-30B-A3B & Qwen3-235B-A22B MoE Hybrid\n";
    // Test with [10 GiB (400 GB/s), 12 GiB (600 GB/s)] so high-BW 12G card is NOT capacity-clamped
    // and demonstrates both anti-starvation on stage 0 and higher hot quota on higher-BW card.
    const std::vector<udf::core::GpuDeviceInfo> devs = {
        make_gpu(0, "RTX 10G", 8, 6, 10, 10, 400.0, (1ULL << 1)),
        make_gpu(1, "RTX 12G", 8, 9, 12, 12, 600.0, (1ULL << 0)),
    };

    // 1. Qwen3-30B-A3B scale: 48 layers, 128 experts, ~40 MiB skeleton/layer, ~280 MiB experts/layer (~15.4 GiB total)
    const auto moe_30b = make_moe_spec(48, 2048, 32, 4, 128, 8, 768, 40ULL, 280ULL, false);
    udf::core::MultiGpuPolicy pol;
    pol.respect_cuda_visible_devices = false;
    udf::core::PlanRequest req_30b;
    req_30b.target_context_tokens = 16384;
    req_30b.max_seqs = 2;
    req_30b.kv_quant = udf::core::KvCacheQuant::Q8_0;
    req_30b.mode = udf::core::MultiGpuRunMode::MoeHybrid;
    req_30b.host_avail_ram_bytes = 448ULL * kGiB;

    auto plan_30b = udf::core::MultiGpuContextPlanner::plan(moe_30b, devs, pol, req_30b);
    assert(plan_30b.ok());
    assert(plan_30b.value().effective_mode == udf::core::MultiGpuRunMode::MoeHybrid);
    assert_common_plan_invariants(plan_30b.value(), 48);
    assert(plan_30b.value().stages[0].hot_expert_budget_bytes > 0ULL);
    assert(plan_30b.value().stages[0].hot_expert_slots > 0U);
    assert(plan_30b.value().stages[1].hot_expert_budget_bytes > 0ULL);
    assert(plan_30b.value().host_cold_expert_bytes +
               plan_30b.value().host_kv_tier_budget_bytes <=
           plan_30b.value().host_safe_ram_budget_bytes);

    // 2. Qwen3-235B-A22B scale: 94 layers, 128 experts, ~48 MiB skeleton/layer (~4.5 GiB),
    //    ~1180 MiB experts/layer (~108 GiB experts total)
    const auto moe_235b = make_moe_spec(94, 4096, 64, 4, 128, 8, 1536, 48ULL, 1180ULL, false);
    udf::core::PlanRequest req_235b;
    req_235b.target_context_tokens = 16384;
    req_235b.max_seqs = 2;
    req_235b.kv_quant = udf::core::KvCacheQuant::Q8_0;
    req_235b.mode = udf::core::MultiGpuRunMode::Auto;
    req_235b.host_avail_ram_bytes = 448ULL * kGiB;

    auto plan_235b = udf::core::MultiGpuContextPlanner::plan(moe_235b, devs, pol, req_235b);
    assert(plan_235b.ok());
    assert(plan_235b.value().effective_mode == udf::core::MultiGpuRunMode::MoeHybrid);
    assert_common_plan_invariants(plan_235b.value(), 94);

    // Anti-starvation: stage 0 must NOT be starved to 0 hot experts
    assert(plan_235b.value().stages[0].hot_expert_budget_bytes > 1ULL * kGiB);
    assert(plan_235b.value().stages[0].hot_expert_slots > 0U);
    // Higher-bandwidth gpu1 (600 GB/s vs 400 GB/s) receives higher hot expert budget
    assert(plan_235b.value().stages[1].hot_expert_budget_bytes >
           plan_235b.value().stages[0].hot_expert_budget_bytes);

    // Host RAM hard partition invariant
    const std::uint64_t expected_safe =
        static_cast<std::uint64_t>(std::floor(static_cast<double>(448ULL * kGiB) * 0.85));
    assert(plan_235b.value().host_safe_ram_budget_bytes == expected_safe);
    assert(plan_235b.value().host_cold_expert_bytes > 50ULL * kGiB);
    assert(plan_235b.value().host_kv_tier_budget_bytes > 100ULL * kGiB);
    assert(plan_235b.value().host_cold_expert_bytes +
               plan_235b.value().host_kv_tier_budget_bytes <=
           plan_235b.value().host_safe_ram_budget_bytes);

    std::cout << plan_235b.value().format_plan_summary() << "\n";
}

void test_heterogeneous_2gpu_and_3gpu_and_tensor_split() {
    std::cout << "[test] [8G, 24G], [8G, 12G, 24G], and manual tensor_split\n";
    const auto moe_model = make_moe_spec(64, 3072, 32, 4, 64, 6, 1024, 48ULL, 640ULL, true);
    udf::core::PlanRequest req;
    req.target_context_tokens = 8192;
    req.max_seqs = 1;
    req.kv_quant = udf::core::KvCacheQuant::Fp16;
    req.host_avail_ram_bytes = 256ULL * kGiB;

    // 2-GPU [8 GiB, 24 GiB]
    {
        const std::vector<udf::core::GpuDeviceInfo> devs = {
            make_gpu(0, "RTX 4060 8G", 8, 9, 8, 8, 272.0, 0ULL),
            make_gpu(1, "RTX 4090 24G", 8, 9, 24, 24, 1008.0, 0ULL),
        };
        udf::core::MultiGpuPolicy pol;
        pol.respect_cuda_visible_devices = false;
        auto res = udf::core::MultiGpuContextPlanner::plan(moe_model, devs, pol, req);
        assert(res.ok());
        assert(res.value().link_mode == udf::core::StageLinkKind::PinnedStaging);
        assert(res.value().lm_head_returns_to_stage0);
        assert(res.value().stages[0].hot_expert_budget_bytes > 0ULL);
        assert(res.value().stages[1].hot_expert_budget_bytes >
               res.value().stages[0].hot_expert_budget_bytes);
        assert_common_plan_invariants(res.value(), 64);
    }

    // 3-GPU [8 GiB, 12 GiB, 24 GiB]
    {
        const std::vector<udf::core::GpuDeviceInfo> devs = {
            make_gpu(0, "RTX 4060 8G", 8, 9, 8, 8, 272.0, (1ULL << 1)),
            make_gpu(1, "RTX 4070 12G", 8, 9, 12, 12, 504.0, (1ULL << 0) | (1ULL << 2)),
            make_gpu(2, "RTX 4090 24G", 8, 9, 24, 24, 1008.0, (1ULL << 1)),
        };
        udf::core::MultiGpuPolicy pol;
        pol.respect_cuda_visible_devices = false;
        auto res = udf::core::MultiGpuContextPlanner::plan(moe_model, devs, pol, req);
        assert(res.ok());
        assert(res.value().stages.size() == 3U);
        assert(res.value().stages[0].hot_expert_budget_bytes > 0ULL);
        assert(res.value().stages[1].hot_expert_budget_bytes > 0ULL);
        assert(res.value().stages[2].hot_expert_budget_bytes > 0ULL);
        assert_common_plan_invariants(res.value(), 64);
    }

    // Manual tensor_split on Dense 2-GPU [12 GiB, 12 GiB]
    {
        const std::vector<udf::core::GpuDeviceInfo> devs = {
            make_gpu(0, "GPU0 12G", 8, 6, 12, 12, 500.0, (1ULL << 1)),
            make_gpu(1, "GPU1 12G", 8, 6, 12, 12, 500.0, (1ULL << 0)),
        };
        const auto dense = make_dense_spec(32, 4096, 11008, 32, 8, 250ULL, true);
        udf::core::MultiGpuPolicy pol;
        pol.respect_cuda_visible_devices = false;
        pol.tensor_split = {1.0, 3.0}; // Stage 1 should carry roughly 3x Stage 0 layers
        udf::core::PlanRequest dense_req;
        dense_req.target_context_tokens = 4096;
        dense_req.mode = udf::core::MultiGpuRunMode::PureGpuDense;

        auto res = udf::core::MultiGpuContextPlanner::plan(dense, devs, pol, dense_req);
        assert(res.ok());
        assert(res.value().stages[1].layer_count() > res.value().stages[0].layer_count() * 2U);
        assert_common_plan_invariants(res.value(), 32);
    }
}

void test_host_ram_tight_and_p2p_disable_and_single_gpu_and_replan() {
    std::cout << "[test] host RAM watermark clamp, P2P disable, single-GPU, and OOM replan\n";
    const std::vector<udf::core::GpuDeviceInfo> devs = {
        make_gpu(0, "RTX 3080 10G", 8, 6, 10, 10, 450.0, (1ULL << 1)),
        make_gpu(1, "RTX 4070 12G", 8, 9, 12, 12, 504.0, (1ULL << 0)),
    };

    // Tight host RAM: cold experts barely fit under 85% watermark -> host_kv_tier_budget_bytes == 0 + diagnostic
    const auto moe_model = make_moe_spec(32, 2048, 32, 4, 64, 6, 1024, 32ULL, 1024ULL, false);
    udf::core::MultiGpuPolicy pol;
    pol.respect_cuda_visible_devices = false;
    pol.disable_p2p = true;

    udf::core::PlanRequest tight_req;
    tight_req.target_context_tokens = 8192;
    tight_req.kv_quant = udf::core::KvCacheQuant::Q8_0;
    tight_req.mode = udf::core::MultiGpuRunMode::MoeHybrid;
    // Total experts = 32 GiB; hot on GPUs ~16 GiB => cold ~16 GiB.
    // With 20 GiB host RAM -> 85% watermark = 17 GiB -> only ~1 GiB spare; make it even tighter (19 GiB)
    // First find exact cold bytes at generous RAM, then set host RAM right above cold_bytes / 0.85.
    tight_req.host_avail_ram_bytes = 128ULL * kGiB;
    auto probe_plan = udf::core::MultiGpuContextPlanner::plan(moe_model, devs, pol, tight_req);
    assert(probe_plan.ok());
    assert(probe_plan.value().link_mode == udf::core::StageLinkKind::PinnedStaging);

    const std::uint64_t cold = probe_plan.value().host_cold_expert_bytes;
    // Set host_avail so 85% watermark equals cold + 128 KiB (< 1 logical KV block)
    tight_req.host_avail_ram_bytes =
        static_cast<std::uint64_t>(std::ceil(static_cast<double>(cold + 128ULL * 1024ULL) / 0.85));
    auto tight_plan = udf::core::MultiGpuContextPlanner::plan(moe_model, devs, pol, tight_req);
    assert(tight_plan.ok());
    assert(tight_plan.value().host_kv_tier_budget_bytes == 0ULL);
    assert(!tight_plan.value().diagnostics.empty());

    // Too little host RAM for cold experts fails cleanly
    tight_req.host_avail_ram_bytes = cold / 2ULL;
    auto ram_fail = udf::core::MultiGpuContextPlanner::plan(moe_model, devs, pol, tight_req);
    assert(!ram_fail.ok());

    // OOM Replan for MoE: Stage 1 actually only has 6 GiB free -> shrinks hot expert budget, keeps 8K context
    tight_req.host_avail_ram_bytes = 128ULL * kGiB;
    auto replan_moe = udf::core::MultiGpuContextPlanner::replan_after_allocation_failure(
        moe_model, devs, pol, tight_req, probe_plan.value(), 1, 6ULL * kGiB);
    assert(replan_moe.ok());
    assert(replan_moe.value().max_context_tokens == tight_req.target_context_tokens);
    assert(replan_moe.value().stages[1].hot_expert_budget_bytes <
           probe_plan.value().stages[1].hot_expert_budget_bytes);
    assert_common_plan_invariants(replan_moe.value(), 32);

    // OOM Replan for Dense: falls back to reduced context or CPU offload when PureGpuDense OOMs
    const auto dense_big = make_dense_spec(32, 4096, 14336, 32, 8, 420ULL, false);
    udf::core::PlanRequest dense_req;
    dense_req.target_context_tokens = 8192;
    dense_req.mode = udf::core::MultiGpuRunMode::PureGpuDense;
    dense_req.host_avail_ram_bytes = 64ULL * kGiB;
    auto dense_ok = udf::core::MultiGpuContextPlanner::plan(dense_big, devs, pol, dense_req);
    assert(dense_ok.ok());
    // Force stage 1 actual free down to 5 GiB -> PureGpuDense cannot fit 16+ GiB -> falls back to DenseCpuHybrid
    auto dense_replan = udf::core::MultiGpuContextPlanner::replan_after_allocation_failure(
        dense_big, devs, pol, dense_req, dense_ok.value(), 1, 5ULL * kGiB);
    assert(dense_replan.ok());
    assert(dense_replan.value().effective_mode == udf::core::MultiGpuRunMode::DenseCpuHybrid);
    assert(dense_replan.value().cpu_stage.active);

    // Single-GPU degenerate consistency
    const std::vector<udf::core::GpuDeviceInfo> single = {
        make_gpu(0, "RTX 4090 24G", 8, 9, 24, 24, 1008.0, 0ULL),
    };
    const auto dense_tied = make_dense_spec(32, 4096, 14336, 32, 8, 300ULL, true);
    auto single_plan = udf::core::MultiGpuContextPlanner::plan(dense_tied, single, pol, dense_req);
    assert(single_plan.ok());
    assert(single_plan.value().stages.size() == 1U);
    assert(single_plan.value().link_mode == udf::core::StageLinkKind::None);
    assert(!single_plan.value().lm_head_returns_to_stage0);
    assert(single_plan.value().stages[0].layer_start == 0U);
    assert(single_plan.value().stages[0].layer_end == 32U);
    assert_common_plan_invariants(single_plan.value(), 32);
}

void test_stage_budgets_and_moe_resource_exhausted() {
    // 1. Aggregate --vram-budget distributes across stages by tensor_split (or live free VRAM)
    const std::vector<udf::core::GpuDeviceInfo> two_24g = {
        make_gpu(0, "RTX 4090 A", 8, 9, 24, 24, 1008.0, (1ULL << 1)),
        make_gpu(1, "RTX 4090 B", 8, 9, 24, 24, 1008.0, (1ULL << 0)),
    };
    const std::uint64_t budget_14g = 14ULL * kGiB;
    const auto b_split =
        udf::core::compute_multi_gpu_stage_budgets(two_24g, budget_14g, {10.0, 12.0});
    assert(b_split.size() == 2U);
    assert(b_split[0] + b_split[1] == budget_14g);
    const double ratio = static_cast<double>(b_split[0]) / static_cast<double>(b_split[1]);
    assert(std::abs(ratio - (10.0 / 12.0)) < 1e-6);

    const std::vector<udf::core::GpuDeviceInfo> asym_10_12 = {
        make_gpu(0, "GPU 10G", 8, 6, 10, 10, 760.0, (1ULL << 1)),
        make_gpu(1, "GPU 12G", 8, 6, 12, 12, 360.0, (1ULL << 0)),
    };
    const auto b_prop =
        udf::core::compute_multi_gpu_stage_budgets(asym_10_12, budget_14g, {});
    assert(b_prop.size() == 2U);
    assert(b_prop[0] + b_prop[1] == budget_14g);
    assert(b_prop[1] > b_prop[0]);

    const auto b_single =
        udf::core::compute_multi_gpu_stage_budgets({two_24g[0]}, budget_14g, {});
    assert(b_single.size() == 1U && b_single[0] == budget_14g);

    // Virtual dual-stage splits one physical GPU cleanly
    const auto b_virt =
        udf::core::compute_multi_gpu_stage_budgets({two_24g[0], two_24g[0]}, budget_14g, {});
    assert(b_virt.size() == 2U && b_virt[0] == b_virt[1] && b_virt[0] == 7ULL * kGiB);

    // 2. SparseMoE with insufficient VRAM for skeleton+KV returns StatusCode::ResourceExhausted
    const auto moe_big = make_moe_spec(48, 2048, 32, 4, 128, 8, 768, 80ULL, 360ULL, false);
    const std::vector<udf::core::GpuDeviceInfo> tiny_gpus = {
        make_gpu(0, "Tiny A", 8, 9, 24, 3, 1008.0, (1ULL << 1)),
        make_gpu(1, "Tiny B", 8, 9, 24, 3, 1008.0, (1ULL << 0)),
    };
    udf::core::MultiGpuPolicy pol;
    pol.mode = udf::core::MultiGpuSelectionMode::Explicit;
    pol.explicit_device_ids = {0, 1};
    udf::core::PlanRequest req;
    req.mode = udf::core::MultiGpuRunMode::MoeHybrid;
    req.target_context_tokens = 8192;
    req.host_avail_ram_bytes = 256ULL * kGiB;
    auto res = udf::core::MultiGpuContextPlanner::plan(moe_big, tiny_gpus, pol, req);
    assert(!res.ok());
    assert(res.status().code() == udf::core::StatusCode::ResourceExhausted);
    assert(res.status().message().find("MoE") != std::string::npos);
}

} // namespace

int main() {
    test_device_filtering_and_explicit_policy();
    test_asymmetric_10g_12g_dense_and_hybrid();
    test_10g_12g_moe_30b_and_235b_plus_448g();
    test_heterogeneous_2gpu_and_3gpu_and_tensor_split();
    test_host_ram_tight_and_p2p_disable_and_single_gpu_and_replan();
    test_stage_budgets_and_moe_resource_exhausted();
    std::cout << "test_multi_gpu_planner PASSED\n";
    return 0;
}
