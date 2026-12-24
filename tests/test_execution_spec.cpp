#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "udf/core/execution_spec.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/multi_gpu_planner.hpp"

using namespace udf::core;

namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

GpuDeviceInfo make_gpu(int id, std::uint64_t free_bytes, double bw_gbps = 1008.0) {
    GpuDeviceInfo g;
    g.device_id = id;
    g.name = "MockGPU-" + std::to_string(id);
    g.sm_major = 8;
    g.sm_minor = 9;
    g.total_vram_bytes = free_bytes;
    g.free_vram_bytes = free_bytes;
    g.est_bandwidth_gbps = bw_gbps;
    return g;
}

ModelConfig make_moe_config(std::uint32_t layers,
                            std::uint32_t hidden,
                            std::uint32_t kv_heads,
                            std::uint32_t head_dim,
                            std::uint32_t num_experts,
                            std::uint32_t top_k) {
    ModelConfig cfg;
    cfg.arch = ModelArchKind::SparseMoE;
    cfg.num_hidden_layers = layers;
    cfg.hidden_size = hidden;
    cfg.num_attention_heads = kv_heads * 4U;
    cfg.num_key_value_heads = kv_heads;
    cfg.head_dim = head_dim;
    cfg.intermediate_size = 768U;
    cfg.moe_intermediate_size = 768U;
    cfg.vocab_size = 151936U;
    cfg.num_experts = num_experts;
    cfg.num_experts_per_tok = top_k;
    return cfg;
}

// Paradigm 1: Standard GQA/MoE must match the legacy default path byte-for-byte.
void test_paradigm_standard_moe_parity() {
    ModelLayoutSpec legacy_spec;
    legacy_spec.config = make_moe_config(48U, 2048U, 4U, 128U, 128U, 8U);
    legacy_spec.token_embd_bytes = 300ULL * kMiB;
    legacy_spec.final_norm_bytes = 1ULL * kMiB;
    legacy_spec.lm_head_bytes = 300ULL * kMiB;
    legacy_spec.layer_total_bytes.assign(48U, 360ULL * kMiB);
    legacy_spec.layer_expert_bytes.assign(48U, 340ULL * kMiB);

    ModelLayoutSpec explicit_spec = legacy_spec;
    explicit_spec.execution_spec = make_default_execution_spec(legacy_spec.config);
    assert(explicit_spec.execution_spec.validate().ok());
    assert(explicit_spec.execution_spec.num_kv_producer_layers() == 48U);
    assert(explicit_spec.execution_spec.num_linear_recurrent_layers() == 0U);
    assert(explicit_spec.execution_spec.total_state_bytes_per_seq() == 0ULL);
    assert(explicit_spec.execution_spec.total_lookup_bytes() == 0ULL);
    assert(!explicit_spec.execution_spec.has_cross_layer_kv_sharing());

    std::vector<GpuDeviceInfo> devs = {
        make_gpu(0, 24ULL * kGiB),
        make_gpu(1, 24ULL * kGiB),
    };
    MultiGpuPolicy policy;
    policy.respect_cuda_visible_devices = false;
    PlanRequest req;
    req.target_context_tokens = 8192U;
    req.max_seqs = 2U;
    req.kv_quant = KvCacheQuant::Q8_0;
    req.host_avail_ram_bytes = 64ULL * kGiB;

    auto r_legacy = MultiGpuContextPlanner::plan(legacy_spec, devs, policy, req);
    auto r_explicit = MultiGpuContextPlanner::plan(explicit_spec, devs, policy, req);
    assert(r_legacy.ok());
    assert(r_explicit.ok());

    const auto& pl = r_legacy.value();
    const auto& pe = r_explicit.value();
    assert(pl.stages.size() == pe.stages.size());
    for (std::size_t i = 0; i < pl.stages.size(); ++i) {
        assert(pl.stages[i].layer_start == pe.stages[i].layer_start);
        assert(pl.stages[i].layer_end == pe.stages[i].layer_end);
        assert(pl.stages[i].kv_cache_bytes == pe.stages[i].kv_cache_bytes);
        assert(pl.stages[i].hot_expert_slots == pe.stages[i].hot_expert_slots);
        assert(pl.stages[i].hot_expert_budget_bytes == pe.stages[i].hot_expert_budget_bytes);
        assert(pe.stages[i].recurrent_state_bytes == 0ULL);
    }
    assert(pe.total_recurrent_state_bytes == 0ULL);
    assert(pe.host_lookup_resident_bytes == 0ULL);
    assert(pe.nvme_lookup_overflow_bytes == 0ULL);
    assert(pl.format_plan_summary() == pe.format_plan_summary());
    std::cout << "[PASS] Paradigm 1: Standard GQA/MoE exact parity\n";
}

// Paradigm 2: Hybrid Linear + Sparse + HostLookup (30 Linear + 10 Sparse, 256E, 20.5 GiB lookup).
void test_paradigm_hybrid_linear_sparse_lookup() {
    ModelLayoutSpec spec;
    spec.config = make_moe_config(40U, 2048U, 4U, 128U, 256U, 8U);
    spec.token_embd_bytes = 300ULL * kMiB;
    spec.final_norm_bytes = 1ULL * kMiB;
    spec.lm_head_bytes = 300ULL * kMiB;
    spec.layer_total_bytes.assign(40U, 500ULL * kMiB);
    spec.layer_expert_bytes.assign(40U, 460ULL * kMiB);

    constexpr std::uint64_t kStateBytesPerLayerPerSeq = 4ULL * kMiB;
    constexpr std::uint64_t kLookupBytes = (20ULL * kGiB) + (512ULL * kMiB); // 20.5 GiB

    ModelExecutionSpec exec;
    std::int32_t next_state = 0;
    std::int32_t next_kv = 0;
    for (std::uint32_t l = 0; l < 40U; ++l) {
        LayerSpec ls;
        if ((l % 4U) == 3U) {
            ls.attn_kind = LayerAttnKind::SparseAttention;
            ls.kv_role = KvRole::ProduceAndConsume;
            ls.kv_group_id = next_kv++;
            ls.sparse_topk_blocks = 64U;
        } else {
            ls.attn_kind = LayerAttnKind::LinearRecurrent;
            ls.kv_role = KvRole::None;
            ls.kv_group_id = -1;
            ls.state_slot_idx = next_state++;
            ls.state_bytes_per_seq = kStateBytesPerLayerPerSeq;
        }
        exec.layers.push_back(ls);
    }
    HostLookupSpec tbl;
    tbl.name = "per_layer_embed";
    tbl.total_bytes = kLookupBytes;
    tbl.num_rows = 262144U;
    tbl.row_bytes = static_cast<std::uint32_t>(kLookupBytes / tbl.num_rows);
    tbl.prefer_host_pinned = true;
    tbl.allow_nvme_backing = true;
    exec.lookup_tables.push_back(tbl);

    assert(exec.validate().ok());
    assert(exec.num_kv_producer_layers() == 10U);
    assert(exec.num_linear_recurrent_layers() == 30U);
    assert(exec.total_state_bytes_per_seq() == 30ULL * kStateBytesPerLayerPerSeq);
    assert(exec.total_lookup_bytes() == kLookupBytes);
    spec.execution_spec = exec;

    std::vector<GpuDeviceInfo> devs = {
        make_gpu(0, 24ULL * kGiB),
        make_gpu(1, 24ULL * kGiB),
    };
    MultiGpuPolicy policy;
    policy.respect_cuda_visible_devices = false;
    PlanRequest req;
    req.target_context_tokens = 16384U;
    req.max_seqs = 4U;
    req.kv_quant = KvCacheQuant::Q8_0;
    req.host_avail_ram_bytes = 96ULL * kGiB;

    auto res = MultiGpuContextPlanner::plan(spec, devs, policy, req);
    assert(res.ok());
    const auto& p = res.value();

    std::uint64_t total_kv_vram = 0ULL;
    std::uint64_t total_state_vram = 0ULL;
    for (const auto& s : p.stages) {
        total_kv_vram += s.kv_cache_bytes;
        total_state_vram += s.recurrent_state_bytes;
    }
    assert(total_kv_vram == 10ULL * p.per_layer_kv_bytes);
    assert(total_state_vram == 30ULL * 4ULL * kStateBytesPerLayerPerSeq);
    assert(p.total_recurrent_state_bytes == total_state_vram);
    assert(p.host_lookup_resident_bytes == kLookupBytes);
    assert(p.nvme_lookup_overflow_bytes == 0ULL);
    const std::uint64_t expected_tier1 =
        p.host_safe_ram_budget_bytes - p.host_cold_expert_bytes - kLookupBytes;
    assert(p.host_kv_tier_budget_bytes == expected_tier1);

    // Constrained host RAM with allow_nvme_backing = true should spill overflow transparently.
    PlanRequest tight_req = req;
    tight_req.host_avail_ram_bytes = 16ULL * kGiB;
    auto res_spill = MultiGpuContextPlanner::plan(spec, devs, policy, tight_req);
    assert(res_spill.ok());
    const auto& ps = res_spill.value();
    assert(ps.host_lookup_resident_bytes + ps.nvme_lookup_overflow_bytes == kLookupBytes);
    assert(ps.nvme_lookup_overflow_bytes > 0ULL);
    assert(ps.host_kv_tier_budget_bytes == 0ULL);
    assert(ps.format_plan_summary().find("lookup_nvme=") != std::string::npos);

    // Constrained host RAM with allow_nvme_backing = false must fail explicitly.
    spec.execution_spec.lookup_tables[0].allow_nvme_backing = false;
    auto res_fail = MultiGpuContextPlanner::plan(spec, devs, policy, tight_req);
    assert(!res_fail.ok());
    std::cout << "[PASS] Paradigm 2: Hybrid Linear + Sparse + HostLookup (+ NVMe overflow)\n";
}

// Paradigm 3: Cross-layer KV sharing (CED shape: lower 20 produce, upper 20 consume).
void test_paradigm_cross_layer_kv_sharing() {
    ModelLayoutSpec spec;
    spec.config.arch = ModelArchKind::Dense;
    spec.config.num_hidden_layers = 40U;
    spec.config.hidden_size = 2048U;
    spec.config.num_attention_heads = 16U;
    spec.config.num_key_value_heads = 4U;
    spec.config.head_dim = 128U;
    spec.config.intermediate_size = 5632U;
    spec.config.vocab_size = 32000U;
    spec.token_embd_bytes = 128ULL * kMiB;
    spec.final_norm_bytes = 1ULL * kMiB;
    spec.lm_head_bytes = 128ULL * kMiB;
    spec.layer_total_bytes.assign(40U, 256ULL * kMiB);

    ModelExecutionSpec ced;
    for (std::uint32_t l = 0; l < 40U; ++l) {
        LayerSpec ls;
        ls.attn_kind = LayerAttnKind::FullAttention;
        if (l < 20U) {
            ls.kv_role = KvRole::ProduceAndConsume;
            ls.kv_group_id = static_cast<std::int32_t>(l);
        } else {
            ls.kv_role = KvRole::ConsumeOnly;
            ls.kv_group_id = static_cast<std::int32_t>(l - 20U);
        }
        ced.layers.push_back(ls);
    }
    assert(ced.validate().ok());
    assert(ced.num_kv_producer_layers() == 20U);
    assert(ced.has_cross_layer_kv_sharing());
    spec.execution_spec = ced;

    // Two GPUs each with 24 GiB: combined holds all 40 layers AND a single GPU holds all 40.
    // Planner MUST keep all 40 layers on a single stage rather than splitting producers/consumers.
    std::vector<GpuDeviceInfo> big_devs = {
        make_gpu(0, 24ULL * kGiB),
        make_gpu(1, 24ULL * kGiB),
    };
    MultiGpuPolicy policy;
    policy.respect_cuda_visible_devices = false;
    PlanRequest req;
    req.mode = MultiGpuRunMode::PureGpuDense;
    req.target_context_tokens = 4096U;
    req.max_seqs = 1U;
    req.kv_quant = KvCacheQuant::Fp16;

    auto r_ok = MultiGpuContextPlanner::plan(spec, big_devs, policy, req);
    assert(r_ok.ok());
    const auto& p = r_ok.value();
    std::uint64_t total_kv = 0ULL;
    std::uint32_t non_empty_stages = 0U;
    for (const auto& s : p.stages) {
        total_kv += s.kv_cache_bytes;
        if (s.layer_count() > 0U) {
            ++non_empty_stages;
            assert(s.layer_start == 0U && s.layer_end == 40U);
        }
    }
    assert(non_empty_stages == 1U);
    assert(total_kv == 20ULL * p.per_layer_kv_bytes);

    // Two GPUs each with 8 GiB: combined 16 GiB > ~11 GiB model, but neither GPU can hold all 40
    // layers individually. Planner MUST refuse to silently split the shared KV group.
    std::vector<GpuDeviceInfo> small_devs = {
        make_gpu(0, 8ULL * kGiB),
        make_gpu(1, 8ULL * kGiB),
    };
    auto r_refuse = MultiGpuContextPlanner::plan(spec, small_devs, policy, req);
    assert(!r_refuse.ok());
    assert(r_refuse.status().message().find("cross-layer KV sharing") != std::string::npos);

    // Pairwise sharing (0,1), (2,3), (4,5), (6,7): dual GPU should split cleanly at boundary 4.
    spec.config.num_hidden_layers = 8U;
    spec.layer_total_bytes.assign(8U, 512ULL * kMiB);
    ModelExecutionSpec paired;
    for (std::uint32_t l = 0; l < 8U; ++l) {
        LayerSpec ls;
        ls.attn_kind = LayerAttnKind::FullAttention;
        ls.kv_group_id = static_cast<std::int32_t>(l / 2U);
        ls.kv_role = ((l % 2U) == 0U) ? KvRole::ProduceAndConsume : KvRole::ConsumeOnly;
        paired.layers.push_back(ls);
    }
    assert(paired.validate().ok());
    spec.execution_spec = paired;
    auto r_paired = MultiGpuContextPlanner::plan(spec, big_devs, policy, req);
    assert(r_paired.ok());
    assert(r_paired.value().stages[0].layer_end % 2U == 0U);
    assert(r_paired.value().stages[0].kv_cache_bytes +
               r_paired.value().stages[1].kv_cache_bytes ==
           4ULL * r_paired.value().per_layer_kv_bytes);
    std::cout << "[PASS] Paradigm 3: Cross-layer KV sharing guard\n";
}

// Negative validation tests (5+ invalid specs).
void test_negative_validation() {
    // 1. LinearRecurrent layer with non-None KV role.
    {
        ModelExecutionSpec s;
        LayerSpec ls;
        ls.attn_kind = LayerAttnKind::LinearRecurrent;
        ls.kv_role = KvRole::ProduceAndConsume;
        ls.kv_group_id = -1;
        ls.state_slot_idx = 0;
        ls.state_bytes_per_seq = 1024ULL;
        s.layers.push_back(ls);
        assert(!s.validate().ok());
    }
    // 2. LinearRecurrent layer with kv_group_id != -1.
    {
        ModelExecutionSpec s;
        LayerSpec ls;
        ls.attn_kind = LayerAttnKind::LinearRecurrent;
        ls.kv_role = KvRole::None;
        ls.kv_group_id = 0;
        ls.state_slot_idx = 0;
        ls.state_bytes_per_seq = 1024ULL;
        s.layers.push_back(ls);
        assert(!s.validate().ok());
    }
    // 3. ConsumeOnly forward-referencing a kv_group_id produced later.
    {
        ModelExecutionSpec s;
        LayerSpec l0;
        l0.attn_kind = LayerAttnKind::FullAttention;
        l0.kv_role = KvRole::ConsumeOnly;
        l0.kv_group_id = 0;
        LayerSpec l1;
        l1.attn_kind = LayerAttnKind::FullAttention;
        l1.kv_role = KvRole::ProduceAndConsume;
        l1.kv_group_id = 0;
        s.layers = {l0, l1};
        assert(!s.validate().ok());
    }
    // 4. Non-contiguous state_slot_idx (0, 2).
    {
        ModelExecutionSpec s;
        LayerSpec l0;
        l0.attn_kind = LayerAttnKind::LinearRecurrent;
        l0.kv_role = KvRole::None;
        l0.kv_group_id = -1;
        l0.state_slot_idx = 0;
        l0.state_bytes_per_seq = 1024ULL;
        LayerSpec l1 = l0;
        l1.state_slot_idx = 2;
        s.layers = {l0, l1};
        assert(!s.validate().ok());
    }
    // 5. Out-of-range lookup_table_idx.
    {
        ModelExecutionSpec s;
        LayerSpec l0;
        l0.attn_kind = LayerAttnKind::FullAttention;
        l0.kv_role = KvRole::ProduceAndConsume;
        l0.kv_group_id = 0;
        l0.lookup_table_idx = 0; // lookup_tables is empty!
        s.layers.push_back(l0);
        assert(!s.validate().ok());
    }
    // 6. FullAttention with negative kv_group_id.
    {
        ModelExecutionSpec s;
        LayerSpec l0;
        l0.attn_kind = LayerAttnKind::FullAttention;
        l0.kv_role = KvRole::ProduceAndConsume;
        l0.kv_group_id = -1;
        s.layers.push_back(l0);
        assert(!s.validate().ok());
    }
    std::cout << "[PASS] Negative validation: 6 invalid specs rejected\n";
}

} // namespace

int main() {
    test_paradigm_standard_moe_parity();
    test_paradigm_hybrid_linear_sparse_lookup();
    test_paradigm_cross_layer_kv_sharing();
    test_negative_validation();
    std::cout << "test_execution_spec PASSED\n";
    return 0;
}
