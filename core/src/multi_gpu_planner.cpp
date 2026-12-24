#include "udf/core/multi_gpu_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>

#include "udf/core/scratchpad.hpp"

namespace udf::core {

namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

std::uint64_t align_up_u64(std::uint64_t v, std::uint64_t align) noexcept {
    if (align == 0ULL) {
        return v;
    }
    const std::uint64_t rem = v % align;
    return (rem == 0ULL) ? v : (v + (align - rem));
}

std::string fmt_mib(std::uint64_t bytes) {
    const double mib = static_cast<double>(bytes) / static_cast<double>(kMiB);
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.1f MiB", mib);
    return buf;
}

std::string fmt_gib(std::uint64_t bytes) {
    const double gib = static_cast<double>(bytes) / static_cast<double>(kGiB);
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.2f GiB", gib);
    return buf;
}

struct UsableDevice {
    GpuDeviceInfo info;
    std::uint64_t runtime_reserve = 0;
    std::uint64_t usable_vram = 0;
    double split_weight = 0.0; // If tensor_split explicitly provided
};

Result<std::uint64_t> compute_scratchpad_bytes(const ModelLayoutSpec& spec,
                                               const PlanRequest& request) {
    if (spec.max_layer_scratchpad_bytes > 0ULL) {
        return spec.max_layer_scratchpad_bytes;
    }
    const std::uint32_t t = std::max<std::uint32_t>(1U, request.max_batch_tokens);
    const std::uint32_t s = std::max<std::uint32_t>(1U, request.max_seqs);
    auto sp = ActivationScratchpadPlan::build(spec.config, t, s, sizeof(std::uint16_t));
    if (!sp.ok()) {
        return sp.status();
    }
    return static_cast<std::uint64_t>(sp.value().total_bytes);
}

Status validate_inputs(const ModelLayoutSpec& spec, const PlanRequest& request) {
    if (auto st = validate_model_config(spec.config); !st.ok()) {
        return st;
    }
    const std::uint32_t L = spec.config.num_hidden_layers;
    if (spec.layer_total_bytes.size() != L) {
        return Status::InvalidArgument(
            "ModelLayoutSpec::layer_total_bytes size must match config.num_hidden_layers");
    }
    if (!spec.layer_expert_bytes.empty() && spec.layer_expert_bytes.size() != L) {
        return Status::InvalidArgument(
            "ModelLayoutSpec::layer_expert_bytes size must match config.num_hidden_layers");
    }
    for (std::uint32_t l = 0; l < L; ++l) {
        if (!spec.layer_expert_bytes.empty() &&
            spec.layer_expert_bytes[l] > spec.layer_total_bytes[l]) {
            return Status::InvalidArgument(
                "layer_expert_bytes exceeds layer_total_bytes at layer " + std::to_string(l));
        }
    }
    if (request.target_context_tokens == 0U) {
        return Status::InvalidArgument("PlanRequest::target_context_tokens must be > 0");
    }
    if (request.max_seqs == 0U) {
        return Status::InvalidArgument("PlanRequest::max_seqs must be > 0");
    }
    if (!std::isfinite(request.host_ram_safety_ratio) ||
        request.host_ram_safety_ratio <= 0.0 || request.host_ram_safety_ratio > 1.0) {
        return Status::InvalidArgument("PlanRequest::host_ram_safety_ratio must be in (0, 1]");
    }
    if (!std::isfinite(request.fragmentation_reserve_ratio) ||
        request.fragmentation_reserve_ratio < 0.0 || request.fragmentation_reserve_ratio >= 1.0) {
        return Status::InvalidArgument(
            "PlanRequest::fragmentation_reserve_ratio must be in [0, 1)");
    }
    return Status::Ok();
}

Result<ModelExecutionSpec> resolve_execution_spec(const ModelLayoutSpec& spec) {
    if (spec.execution_spec.layers.empty()) {
        if (!spec.execution_spec.lookup_tables.empty()) {
            return Status::InvalidArgument(
                "ModelLayoutSpec::execution_spec.layers must be populated when lookup_tables are specified");
        }
        return make_default_execution_spec(spec.config);
    }
    if (auto st = spec.execution_spec.validate(); !st.ok()) {
        return st;
    }
    if (spec.execution_spec.layers.size() != spec.config.num_hidden_layers) {
        return Status::InvalidArgument(
            "ModelLayoutSpec::execution_spec.layers size must match config.num_hidden_layers");
    }
    return spec.execution_spec;
}

std::vector<bool> build_boundary_valid_mask(const ModelExecutionSpec& exec_spec) {
    const std::uint32_t L = static_cast<std::uint32_t>(exec_spec.layers.size());
    const std::vector<std::uint32_t> span_end = exec_spec.kv_group_span_end();
    std::vector<bool> valid(static_cast<std::size_t>(L) + 1U, true);
    std::uint32_t max_end = 0U;
    for (std::uint32_t k = 1U; k <= L; ++k) {
        max_end = std::max(max_end, span_end[k - 1U]);
        valid[k] = (max_end <= k);
    }
    return valid;
}

Status allocate_host_lookup_tables(const ModelExecutionSpec& exec_spec,
                                   bool has_host_ram_limit,
                                   std::uint64_t& ram_rem,
                                   MultiGpuLoadPlan& plan,
                                   std::vector<std::string>& diagnostics) {
    for (const auto& tbl : exec_spec.lookup_tables) {
        if (!has_host_ram_limit) {
            plan.host_lookup_resident_bytes += tbl.total_bytes;
            continue;
        }
        if (tbl.total_bytes <= ram_rem) {
            plan.host_lookup_resident_bytes += tbl.total_bytes;
            ram_rem -= tbl.total_bytes;
            continue;
        }
        if (tbl.allow_nvme_backing) {
            const std::uint64_t resident = ram_rem;
            const std::uint64_t overflow = tbl.total_bytes - resident;
            plan.host_lookup_resident_bytes += resident;
            plan.nvme_lookup_overflow_bytes += overflow;
            ram_rem = 0ULL;
            diagnostics.push_back(
                "HostLookup table '" + tbl.name + "' (" + fmt_gib(tbl.total_bytes) +
                ") exceeds remaining host RAM; resident=" + fmt_gib(resident) +
                ", nvme_overflow=" + fmt_gib(overflow));
            continue;
        }
        std::ostringstream oss;
        oss << "HostLookup table '" << tbl.name << "' (" << fmt_gib(tbl.total_bytes)
            << ") exceeds remaining host RAM (" << fmt_gib(ram_rem)
            << ") and NVMe backing is disabled";
        return Status::InvalidArgument(oss.str());
    }
    return Status::Ok();
}

Result<std::vector<UsableDevice>> build_usable_devices(
    const DeviceSelectionResult& sel,
    std::uint64_t scratchpad_bytes,
    std::uint64_t cublas_bytes,
    const PlanRequest& request,
    std::vector<GpuDeviceInfo>& out_excluded,
    std::vector<std::string>& out_diagnostics) {
    out_excluded.clear();
    for (const auto& d : sel.all_devices) {
        if (!d.eligible) {
            out_excluded.push_back(d);
        }
    }

    std::vector<UsableDevice> usable;
    const bool has_split = !sel.normalized_split.empty();

    for (std::size_t i = 0; i < sel.eligible_devices.size(); ++i) {
        const auto& dev = sel.eligible_devices[i];
        const std::uint64_t frag_bytes = static_cast<std::uint64_t>(std::ceil(
            static_cast<double>(dev.free_vram_bytes) * request.fragmentation_reserve_ratio));
        const std::uint64_t reserve =
            request.cuda_context_reserve_bytes + scratchpad_bytes + cublas_bytes + frag_bytes;

        if (dev.free_vram_bytes <= reserve) {
            GpuDeviceInfo skipped = dev;
            skipped.eligible = false;
            skipped.exclude_reason = "usable VRAM <= 0 after runtime reserve (" +
                                     fmt_mib(reserve) + " required, " +
                                     fmt_mib(dev.free_vram_bytes) + " free)";
            out_diagnostics.push_back("Skipped gpu" + std::to_string(dev.device_id) + ": " +
                                      skipped.exclude_reason);
            out_excluded.push_back(std::move(skipped));
            if (has_split) {
                return Status::ResourceExhausted(
                    "GPU " + std::to_string(dev.device_id) +
                    " specified in tensor_split has <= 0 usable VRAM after runtime reserve (" +
                    fmt_mib(reserve) + " required, " + fmt_mib(dev.free_vram_bytes) + " free)");
            }
            continue;
        }

        UsableDevice ud;
        ud.info = dev;
        ud.runtime_reserve = reserve;
        ud.usable_vram = dev.free_vram_bytes - reserve;
        if (has_split) {
            ud.split_weight = sel.normalized_split[i];
        }
        usable.push_back(std::move(ud));
    }

    if (usable.empty()) {
        return Status::ResourceExhausted(
            "All candidate GPUs have <= 0 usable VRAM after runtime reserve");
    }
    return usable;
}

void compute_link_topology(const std::vector<UsableDevice>& usable,
                           bool p2p_enabled,
                           bool lm_head_returns_to_stage0,
                           MultiGpuLoadPlan& plan) {
    plan.edge_links.clear();
    if (usable.size() <= 1U) {
        plan.link_mode = StageLinkKind::None;
        return;
    }

    auto pair_link = [&](const GpuDeviceInfo& a, const GpuDeviceInfo& b) -> StageLinkKind {
        if (p2p_enabled && a.device_id != b.device_id && a.can_access_peer(b.device_id)) {
            return StageLinkKind::P2P;
        }
        return StageLinkKind::PinnedStaging;
    };

    bool all_p2p = true;
    for (std::size_t i = 0; i + 1U < usable.size(); ++i) {
        const StageLinkKind lk = pair_link(usable[i].info, usable[i + 1U].info);
        plan.edge_links.push_back(lk);
        if (lk != StageLinkKind::P2P) {
            all_p2p = false;
        }
    }
    if (lm_head_returns_to_stage0) {
        const StageLinkKind ret_lk = pair_link(usable.back().info, usable.front().info);
        if (ret_lk != StageLinkKind::P2P) {
            all_p2p = false;
        }
    }
    plan.link_mode = all_p2p ? StageLinkKind::P2P : StageLinkKind::PinnedStaging;
}

/// Assigns contiguous layer range [0, num_layers) across `usable.size()` GPU stages using
/// exact DP minimizing deviation from `target_weights` subject to `seg_cost <= cap[i]`.
bool partition_contiguous_dense(std::uint32_t num_layers,
                                const std::vector<std::uint64_t>& layer_cost_prefix,
                                const std::vector<std::uint64_t>& stage_cap,
                                const std::vector<double>& target_weights,
                                const std::vector<bool>& boundary_valid,
                                bool allow_empty_stages,
                                std::vector<std::pair<std::uint32_t, std::uint32_t>>& out_ranges) {
    const std::size_t N = stage_cap.size();
    out_ranges.assign(N, {0U, 0U});
    if (N == 0U) {
        return false;
    }
    if (num_layers == 0U) {
        return true;
    }

    const std::uint64_t total_cost = layer_cost_prefix[num_layers];
    const bool allow_empty = (num_layers < N) || allow_empty_stages;
    const double kInf = std::numeric_limits<double>::infinity();

    std::vector<std::vector<double>> dp(
        N, std::vector<double>(static_cast<std::size_t>(num_layers) + 1U, kInf));
    std::vector<std::vector<std::uint32_t>> parent(
        N, std::vector<std::uint32_t>(static_cast<std::size_t>(num_layers) + 1U, 0U));

    // Base case: stage 0 takes [0, end)
    const std::uint32_t min_end_0 = allow_empty ? 0U : 1U;
    for (std::uint32_t e = min_end_0; e <= num_layers; ++e) {
        if (!boundary_valid[e]) {
            continue;
        }
        const std::uint64_t cost = layer_cost_prefix[e];
        if (cost > stage_cap[0]) {
            break;
        }
        const double target = target_weights[0] * static_cast<double>(total_cost);
        const double err =
            (static_cast<double>(cost) - target) / std::max(1.0, static_cast<double>(total_cost));
        dp[0][e] = err * err;
        parent[0][e] = 0U;
    }

    for (std::size_t i = 1U; i < N; ++i) {
        for (std::uint32_t e = 0U; e <= num_layers; ++e) {
            if (!boundary_valid[e]) {
                continue;
            }
            const std::uint32_t s_max = allow_empty ? e : (e > 0U ? e - 1U : 0U);
            if (!allow_empty && e == 0U) {
                continue;
            }
            for (std::uint32_t s = 0U; s <= s_max; ++s) {
                if (!boundary_valid[s] || !std::isfinite(dp[i - 1U][s])) {
                    continue;
                }
                const std::uint64_t seg = layer_cost_prefix[e] - layer_cost_prefix[s];
                if (seg > stage_cap[i]) {
                    continue;
                }
                const double target = target_weights[i] * static_cast<double>(total_cost);
                const double err = (static_cast<double>(seg) - target) /
                                   std::max(1.0, static_cast<double>(total_cost));
                const double cand = dp[i - 1U][s] + err * err;
                if (cand < dp[i][e]) {
                    dp[i][e] = cand;
                    parent[i][e] = s;
                }
            }
        }
    }

    if (!std::isfinite(dp[N - 1U][num_layers])) {
        return false;
    }

    std::uint32_t cur = num_layers;
    for (std::size_t i = N; i-- > 0U;) {
        const std::uint32_t s = parent[i][cur];
        out_ranges[i] = {s, cur};
        cur = s;
    }
    return true;
}

std::vector<double> compute_waterfilled_hot_targets(
    const std::vector<std::uint64_t>& stage_cap,
    const std::vector<double>& bw_weights,
    std::uint64_t total_hot_pool,
    std::uint64_t min_layer_skel_kv) {
    const std::size_t N = stage_cap.size();
    std::vector<double> targets(N, 0.0);
    std::vector<double> max_hot(N, 0.0);
    std::vector<bool> active(N, false);

    for (std::size_t i = 0; i < N; ++i) {
        const std::uint64_t headroom =
            stage_cap[i] > min_layer_skel_kv ? (stage_cap[i] - min_layer_skel_kv) : stage_cap[i];
        max_hot[i] = static_cast<double>(headroom);
        if (max_hot[i] > 0.0) {
            active[i] = true;
        }
    }

    double remaining = static_cast<double>(total_hot_pool);
    for (std::size_t iter = 0; iter < N; ++iter) {
        double active_w_sum = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            if (active[i]) {
                active_w_sum += bw_weights[i];
            }
        }
        if (active_w_sum <= 0.0 || remaining <= 0.0) {
            break;
        }
        bool clamped_any = false;
        for (std::size_t i = 0; i < N; ++i) {
            if (!active[i]) {
                continue;
            }
            const double share = remaining * (bw_weights[i] / active_w_sum);
            if (share > max_hot[i]) {
                targets[i] = max_hot[i];
                remaining -= max_hot[i];
                active[i] = false;
                clamped_any = true;
            }
        }
        if (!clamped_any) {
            for (std::size_t i = 0; i < N; ++i) {
                if (active[i]) {
                    targets[i] = remaining * (bw_weights[i] / active_w_sum);
                }
            }
            remaining = 0.0;
            break;
        }
    }
    return targets;
}

Result<MultiGpuLoadPlan> plan_dense_internal(
    const ModelLayoutSpec& spec,
    const ModelExecutionSpec& exec_spec,
    const std::vector<UsableDevice>& usable,
    const DeviceSelectionResult& sel,
    const PlanRequest& request,
    std::uint64_t per_layer_kv_bytes,
    std::uint32_t logical_kv_blocks,
    bool allow_cpu_hybrid,
    std::vector<GpuDeviceInfo> excluded_devices,
    std::vector<std::string> diagnostics) {
    const std::uint32_t L = spec.config.num_hidden_layers;
    const std::size_t N = usable.size();
    const std::vector<bool> boundary_valid = build_boundary_valid_mask(exec_spec);

    std::vector<std::uint64_t> layer_cost_prefix(static_cast<std::size_t>(L) + 1U, 0ULL);
    std::vector<std::uint64_t> layer_weight_prefix(static_cast<std::size_t>(L) + 1U, 0ULL);
    std::vector<std::uint64_t> layer_kv_prefix(static_cast<std::size_t>(L) + 1U, 0ULL);
    std::vector<std::uint64_t> layer_state_prefix(static_cast<std::size_t>(L) + 1U, 0ULL);
    for (std::uint32_t l = 0; l < L; ++l) {
        const auto& ls = exec_spec.layers[l];
        const std::uint64_t l_kv =
            (ls.kv_role == KvRole::ProduceAndConsume) ? per_layer_kv_bytes : 0ULL;
        const std::uint64_t l_state =
            (ls.attn_kind == LayerAttnKind::LinearRecurrent)
                ? (static_cast<std::uint64_t>(request.max_seqs) * ls.state_bytes_per_seq)
                : 0ULL;
        layer_weight_prefix[l + 1U] = layer_weight_prefix[l] + spec.layer_total_bytes[l];
        layer_kv_prefix[l + 1U] = layer_kv_prefix[l] + l_kv;
        layer_state_prefix[l + 1U] = layer_state_prefix[l] + l_state;
        layer_cost_prefix[l + 1U] =
            layer_cost_prefix[l] + spec.layer_total_bytes[l] + l_kv + l_state;
    }

    auto try_gpu_prefix = [&](std::uint32_t gpu_layers, MultiGpuLoadPlan& out,
                              std::vector<std::string>& out_diag,
                              std::string* lookup_err = nullptr) -> bool {
        if (gpu_layers < L && !boundary_valid[gpu_layers]) {
            return false;
        }
        const bool all_gpu = (gpu_layers == L);
        const bool has_split = !sel.normalized_split.empty();
        const bool lm_head_returns =
            all_gpu && spec.tied_embeddings && (N > 1U);

        std::vector<std::uint64_t> anchor(N, 0ULL);
        std::vector<bool> stage_embd(N, false);
        std::vector<bool> stage_norm(N, false);
        std::vector<bool> stage_head(N, false);

        if (gpu_layers > 0U) {
            stage_embd[0] = true;
            anchor[0] += spec.token_embd_bytes;
        }
        if (all_gpu) {
            if (lm_head_returns) {
                stage_norm[0] = true;
                anchor[0] += spec.final_norm_bytes;
            } else {
                stage_norm[N - 1U] = true;
                anchor[N - 1U] += spec.final_norm_bytes;
                if (!spec.tied_embeddings) {
                    stage_head[N - 1U] = true;
                    anchor[N - 1U] += spec.lm_head_bytes;
                }
            }
        }

        std::vector<std::uint64_t> cap(N, 0ULL);
        std::uint64_t sum_cap = 0ULL;
        for (std::size_t i = 0; i < N; ++i) {
            if (usable[i].usable_vram < anchor[i]) {
                return false;
            }
            cap[i] = usable[i].usable_vram - anchor[i];
            sum_cap += cap[i];
        }
        if (layer_cost_prefix[gpu_layers] > sum_cap) {
            return false;
        }

        std::vector<double> target_w(N, 0.0);
        for (std::size_t i = 0; i < N; ++i) {
            target_w[i] = has_split
                              ? usable[i].split_weight
                              : (sum_cap > 0ULL
                                     ? static_cast<double>(cap[i]) / static_cast<double>(sum_cap)
                                     : 1.0 / static_cast<double>(N));
        }

        std::vector<std::pair<std::uint32_t, std::uint32_t>> ranges;
        if (!partition_contiguous_dense(
                gpu_layers, layer_cost_prefix, cap, target_w, boundary_valid,
                exec_spec.has_cross_layer_kv_sharing(), ranges)) {
            return false;
        }

        const bool has_host_ram_limit = (request.host_avail_ram_bytes > 0ULL);
        const std::uint64_t host_safe =
            has_host_ram_limit
                ? static_cast<std::uint64_t>(std::floor(
                      static_cast<double>(request.host_avail_ram_bytes) *
                      request.host_ram_safety_ratio))
                : 0ULL;
        std::uint64_t ram_rem = host_safe;

        // Check host RAM budget for CPU suffix if hybrid.
        CpuOffloadStagePlan cpu_stage;
        if (!all_gpu) {
            cpu_stage.active = true;
            cpu_stage.layer_start = gpu_layers;
            cpu_stage.layer_end = L;
            cpu_stage.has_token_embd = (gpu_layers == 0U || spec.tied_embeddings);
            cpu_stage.has_final_norm = true;
            cpu_stage.has_lm_head = !spec.tied_embeddings;

            const std::uint64_t suffix_w =
                layer_weight_prefix[L] - layer_weight_prefix[gpu_layers];
            const std::uint64_t cpu_anchor =
                (cpu_stage.has_token_embd ? spec.token_embd_bytes : 0ULL) +
                spec.final_norm_bytes +
                (cpu_stage.has_lm_head ? spec.lm_head_bytes : 0ULL);
            cpu_stage.cpu_weight_bytes = suffix_w + cpu_anchor;
            cpu_stage.cpu_kv_bytes = layer_kv_prefix[L] - layer_kv_prefix[gpu_layers];

            const std::uint64_t cpu_state_bytes =
                layer_state_prefix[L] - layer_state_prefix[gpu_layers];
            const std::uint64_t cpu_need =
                cpu_stage.cpu_weight_bytes + cpu_stage.cpu_kv_bytes + cpu_state_bytes;
            if (has_host_ram_limit && cpu_need > host_safe) {
                return false;
            }
            if (has_host_ram_limit) {
                ram_rem = host_safe - cpu_need;
            }
        }

        out = MultiGpuLoadPlan{};
        out.host_safe_ram_budget_bytes = host_safe;
        out.total_recurrent_state_bytes = layer_state_prefix[L];
        out_diag.clear();
        if (auto st = allocate_host_lookup_tables(
                exec_spec, has_host_ram_limit, ram_rem, out, out_diag);
            !st.ok()) {
            if (lookup_err != nullptr) {
                *lookup_err = st.message();
            }
            return false;
        }
        if (has_host_ram_limit) {
            out.host_kv_tier_budget_bytes = ram_rem;
        }

        out.effective_mode =
            all_gpu ? MultiGpuRunMode::PureGpuDense : MultiGpuRunMode::DenseCpuHybrid;
        out.total_layers = L;
        out.max_context_tokens = request.target_context_tokens;
        out.logical_kv_blocks = logical_kv_blocks;
        out.per_layer_kv_bytes = per_layer_kv_bytes;
        out.kv_quant = request.kv_quant;
        out.tied_embeddings = spec.tied_embeddings;
        out.lm_head_returns_to_stage0 = lm_head_returns;
        out.host_avail_ram_bytes = request.host_avail_ram_bytes;
        out.cpu_stage = cpu_stage;
        out.stages.clear();

        for (std::size_t i = 0; i < N; ++i) {
            StagePlan sp;
            sp.stage_index = static_cast<int>(i);
            sp.device_id = usable[i].info.device_id;
            sp.device_name = usable[i].info.name;
            sp.sm_major = usable[i].info.sm_major;
            sp.sm_minor = usable[i].info.sm_minor;
            sp.est_bandwidth_gbps = usable[i].info.est_bandwidth_gbps;
            sp.free_vram_bytes = usable[i].info.free_vram_bytes;
            sp.runtime_reserve_bytes = usable[i].runtime_reserve;
            sp.usable_vram_bytes = usable[i].usable_vram;
            sp.layer_start = ranges[i].first;
            sp.layer_end = ranges[i].second;
            sp.has_token_embd = stage_embd[i];
            sp.has_final_norm = stage_norm[i];
            sp.has_lm_head = stage_head[i];
            sp.anchor_bytes = anchor[i];
            sp.skeleton_weight_bytes =
                layer_weight_prefix[sp.layer_end] - layer_weight_prefix[sp.layer_start];
            sp.kv_cache_bytes = layer_kv_prefix[sp.layer_end] - layer_kv_prefix[sp.layer_start];
            sp.recurrent_state_bytes =
                layer_state_prefix[sp.layer_end] - layer_state_prefix[sp.layer_start];
            out.stages.push_back(std::move(sp));
        }

        compute_link_topology(usable, sel.p2p_enabled, lm_head_returns, out);
        return true;
    };

    MultiGpuLoadPlan plan;
    std::vector<std::string> lookup_diag;
    std::string lookup_err;
    if (request.mode == MultiGpuRunMode::PureGpuDense) {
        if (!try_gpu_prefix(L, plan, lookup_diag, &lookup_err)) {
            if (!lookup_err.empty()) {
                return Status::InvalidArgument(lookup_err);
            }
            if (exec_spec.has_cross_layer_kv_sharing()) {
                return Status::InvalidArgument(
                    "PureGpuDense plan infeasible: model weights, KV, or an indivisible cross-layer KV sharing group exceed usable multi-GPU VRAM");
            }
            return Status::InvalidArgument(
                "PureGpuDense plan infeasible: model weights and KV exceed usable multi-GPU VRAM");
        }
        diagnostics.insert(diagnostics.end(), lookup_diag.begin(), lookup_diag.end());
        plan.excluded_devices = std::move(excluded_devices);
        plan.diagnostics = std::move(diagnostics);
        return plan;
    }

    if (!allow_cpu_hybrid) {
        if (!try_gpu_prefix(L, plan, lookup_diag, &lookup_err)) {
            if (!lookup_err.empty()) {
                return Status::InvalidArgument(lookup_err);
            }
            if (exec_spec.has_cross_layer_kv_sharing()) {
                return Status::InvalidArgument(
                    "Model weights, KV, or an indivisible cross-layer KV sharing group exceed usable multi-GPU VRAM (CPU hybrid disabled)");
            }
            return Status::InvalidArgument(
                "Model weights and KV exceed usable multi-GPU VRAM (CPU hybrid disabled)");
        }
        diagnostics.insert(diagnostics.end(), lookup_diag.begin(), lookup_diag.end());
        plan.excluded_devices = std::move(excluded_devices);
        plan.diagnostics = std::move(diagnostics);
        return plan;
    }

    // Try requested gpu_layers if explicitly provided, else scan from L down to 1.
    if (request.requested_gpu_layers >= 0) {
        const std::uint32_t g = std::min<std::uint32_t>(
            static_cast<std::uint32_t>(request.requested_gpu_layers), L);
        if (try_gpu_prefix(g, plan, lookup_diag, &lookup_err)) {
            if (g < L) {
                diagnostics.push_back(
                    "Dense+CPU Hybrid offloaded suffix layers [" + std::to_string(g) + ", " +
                    std::to_string(L) + ") to host CPU");
            }
            diagnostics.insert(diagnostics.end(), lookup_diag.begin(), lookup_diag.end());
            plan.excluded_devices = std::move(excluded_devices);
            plan.diagnostics = std::move(diagnostics);
            return plan;
        }
        if (!lookup_err.empty()) {
            return Status::InvalidArgument(lookup_err);
        }
        return Status::InvalidArgument(
            "DenseCpuHybrid plan infeasible for requested_gpu_layers=" + std::to_string(g));
    }

    for (std::uint32_t g = L; g >= 1U; --g) {
        if (try_gpu_prefix(g, plan, lookup_diag, &lookup_err)) {
            if (g < L) {
                diagnostics.push_back(
                    "Dense+CPU Hybrid offloaded suffix layers [" + std::to_string(g) + ", " +
                    std::to_string(L) + ") to host CPU");
            }
            diagnostics.insert(diagnostics.end(), lookup_diag.begin(), lookup_diag.end());
            plan.excluded_devices = std::move(excluded_devices);
            plan.diagnostics = std::move(diagnostics);
            return plan;
        }
    }

    if (!lookup_err.empty()) {
        return Status::InvalidArgument(lookup_err);
    }
    if (exec_spec.has_cross_layer_kv_sharing()) {
        return Status::InvalidArgument(
            "DenseCpuHybrid plan infeasible: indivisible cross-layer KV sharing group or CPU suffix exceeds VRAM/RAM budgets");
    }
    return Status::InvalidArgument(
        "DenseCpuHybrid plan infeasible: even 1 GPU layer + anchor or CPU suffix exceeds VRAM/RAM budgets");
}

Result<MultiGpuLoadPlan> plan_moe_internal(
    const ModelLayoutSpec& spec,
    const ModelExecutionSpec& exec_spec,
    const std::vector<UsableDevice>& usable,
    const DeviceSelectionResult& sel,
    const PlanRequest& request,
    std::uint64_t per_layer_kv_bytes,
    std::uint32_t logical_kv_blocks,
    std::vector<GpuDeviceInfo> excluded_devices,
    std::vector<std::string> diagnostics) {
    const std::uint32_t L = spec.config.num_hidden_layers;
    const std::uint32_t E = std::max<std::uint32_t>(1U, spec.config.num_experts);
    const std::size_t N = usable.size();
    const std::vector<bool> boundary_valid = build_boundary_valid_mask(exec_spec);

    std::vector<std::uint64_t> skel_kv_prefix(static_cast<std::size_t>(L) + 1U, 0ULL);
    std::vector<std::uint64_t> skel_w_prefix(static_cast<std::size_t>(L) + 1U, 0ULL);
    std::vector<std::uint64_t> kv_prefix(static_cast<std::size_t>(L) + 1U, 0ULL);
    std::vector<std::uint64_t> state_prefix(static_cast<std::size_t>(L) + 1U, 0ULL);
    std::vector<std::uint64_t> exp_prefix(static_cast<std::size_t>(L) + 1U, 0ULL);
    std::uint64_t max_one_expert_raw = 0ULL;
    std::uint64_t min_layer_skel_kv = std::numeric_limits<std::uint64_t>::max();

    for (std::uint32_t l = 0; l < L; ++l) {
        const auto& ls = exec_spec.layers[l];
        const std::uint64_t l_kv =
            (ls.kv_role == KvRole::ProduceAndConsume) ? per_layer_kv_bytes : 0ULL;
        const std::uint64_t l_state =
            (ls.attn_kind == LayerAttnKind::LinearRecurrent)
                ? (static_cast<std::uint64_t>(request.max_seqs) * ls.state_bytes_per_seq)
                : 0ULL;
        const std::uint64_t eb = spec.layer_expert_bytes.empty() ? 0ULL : spec.layer_expert_bytes[l];
        const std::uint64_t skel = spec.layer_total_bytes[l] - eb;
        const std::uint64_t skel_kv = skel + l_kv + l_state;
        skel_w_prefix[l + 1U] = skel_w_prefix[l] + skel;
        kv_prefix[l + 1U] = kv_prefix[l] + l_kv;
        state_prefix[l + 1U] = state_prefix[l] + l_state;
        skel_kv_prefix[l + 1U] = skel_kv_prefix[l] + skel_kv;
        exp_prefix[l + 1U] = exp_prefix[l] + eb;
        min_layer_skel_kv = std::min(min_layer_skel_kv, skel_kv);
        if (eb > 0ULL) {
            max_one_expert_raw = std::max(max_one_expert_raw, eb / E);
        }
    }
    if (min_layer_skel_kv == std::numeric_limits<std::uint64_t>::max()) {
        min_layer_skel_kv = 0ULL;
    }

    const std::uint64_t slot_bytes =
        spec.expert_slot_bytes > 0ULL
            ? spec.expert_slot_bytes
            : align_up_u64(max_one_expert_raw, 256ULL);
    if (slot_bytes == 0ULL || exp_prefix[L] == 0ULL) {
        return Status::InvalidArgument(
            "MoeHybrid plan requires non-zero expert weights and slot size");
    }

    const bool lm_head_returns = spec.tied_embeddings && (N > 1U);
    std::vector<std::uint64_t> anchor(N, 0ULL);
    std::vector<bool> stage_embd(N, false);
    std::vector<bool> stage_norm(N, false);
    std::vector<bool> stage_head(N, false);

    stage_embd[0] = true;
    anchor[0] += spec.token_embd_bytes;
    if (lm_head_returns) {
        stage_norm[0] = true;
        anchor[0] += spec.final_norm_bytes;
    } else {
        stage_norm[N - 1U] = true;
        anchor[N - 1U] += spec.final_norm_bytes;
        if (!spec.tied_embeddings) {
            stage_head[N - 1U] = true;
            anchor[N - 1U] += spec.lm_head_bytes;
        }
    }

    std::vector<std::uint64_t> cap(N, 0ULL);
    std::uint64_t total_cap = 0ULL;
    std::uint64_t total_anchors = 0ULL;
    for (std::size_t i = 0; i < N; ++i) {
        total_anchors += anchor[i];
        if (usable[i].usable_vram <= anchor[i]) {
            std::ostringstream oss;
            oss << "MoE Hybrid: GPU " << usable[i].info.device_id
                << " usable VRAM (" << fmt_mib(usable[i].usable_vram)
                << ") cannot hold required anchor weights (" << fmt_mib(anchor[i]) << ")";
            return Status::ResourceExhausted(oss.str());
        }
        cap[i] = usable[i].usable_vram - anchor[i];
        total_cap += cap[i];
    }

    const std::uint64_t total_skel_kv = skel_kv_prefix[L];
    if (total_cap < total_skel_kv) {
        std::uint64_t total_usable = 0ULL;
        for (const auto& u : usable) total_usable += u.usable_vram;
        std::ostringstream oss;
        oss << "MoE minimum skeleton + KV requires " << fmt_mib(total_anchors + total_skel_kv)
            << " (anchors=" << fmt_mib(total_anchors)
            << ", non-expert+KV=" << fmt_mib(total_skel_kv)
            << "), exceeding combined usable multi-GPU VRAM (" << fmt_mib(total_usable) << ")";
        return Status::ResourceExhausted(oss.str());
    }

    const std::uint64_t total_hot_pool = total_cap - total_skel_kv;
    const std::uint64_t total_exp_bytes = exp_prefix[L];
    const bool has_split = !sel.normalized_split.empty();

    std::vector<double> bw_w(N, 0.0);
    if (has_split) {
        for (std::size_t i = 0; i < N; ++i) {
            bw_w[i] = usable[i].split_weight;
        }
    } else {
        double bw_sum = 0.0;
        for (const auto& u : usable) {
            bw_sum += std::max(0.0, u.info.est_bandwidth_gbps);
        }
        if (bw_sum > 0.0) {
            for (std::size_t i = 0; i < N; ++i) {
                const double bw = usable[i].info.est_bandwidth_gbps > 0.0
                                      ? usable[i].info.est_bandwidth_gbps
                                      : (bw_sum / static_cast<double>(N));
                bw_w[i] = bw;
            }
            double norm_sum = 0.0;
            for (double w : bw_w) {
                norm_sum += w;
            }
            for (double& w : bw_w) {
                w /= norm_sum;
            }
        } else {
            for (std::size_t i = 0; i < N; ++i) {
                bw_w[i] = static_cast<double>(cap[i]) / static_cast<double>(total_cap);
            }
        }
    }

    const std::vector<double> target_hot =
        compute_waterfilled_hot_targets(cap, bw_w, total_hot_pool, min_layer_skel_kv);
    const bool enforce_nonzero_hot = (total_hot_pool >= static_cast<std::uint64_t>(N) * slot_bytes);

    // Exact DP over stages 0..N-1 and layers [0, L) minimizing cold expert bytes,
    // starvation penalty (0 hot slots on any stage), and deviation from bandwidth-weighted target_hot.
    const bool allow_empty = (L < N) || exec_spec.has_cross_layer_kv_sharing();
    const double kInf = std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> dp(
        N, std::vector<double>(static_cast<std::size_t>(L) + 1U, kInf));
    std::vector<std::vector<std::uint32_t>> parent(
        N, std::vector<std::uint32_t>(static_cast<std::size_t>(L) + 1U, 0U));

    auto eval_segment = [&](std::size_t i, std::uint32_t s, std::uint32_t e, double& out_cost) -> bool {
        const std::uint64_t skel_kv = skel_kv_prefix[e] - skel_kv_prefix[s];
        if (skel_kv > cap[i]) {
            return false;
        }
        const std::uint64_t hot_budget = cap[i] - skel_kv;
        const std::uint64_t seg_exp = exp_prefix[e] - exp_prefix[s];
        const std::uint32_t seg_experts = (e - s) * E;
        const std::uint32_t cap_slots = static_cast<std::uint32_t>(hot_budget / slot_bytes);
        const std::uint32_t hot_slots = std::min(seg_experts, cap_slots);

        std::uint64_t covered_exp = 0ULL;
        if (seg_experts > 0U && hot_slots == seg_experts) {
            covered_exp = seg_exp;
        } else if (seg_experts > 0U) {
            const std::uint64_t avg_exp = seg_exp / seg_experts;
            covered_exp = std::min(seg_exp, static_cast<std::uint64_t>(hot_slots) * avg_exp);
        }
        const std::uint64_t uncovered_exp = (seg_exp > covered_exp) ? (seg_exp - covered_exp) : 0ULL;

        const double cold_term =
            1000.0 * (static_cast<double>(uncovered_exp) /
                      std::max(1.0, static_cast<double>(total_exp_bytes)));
        const double starve_term = (enforce_nonzero_hot && (e > s) && hot_slots == 0U) ? 100.0 : 0.0;
        const double hot_diff = (static_cast<double>(hot_budget) - target_hot[i]) /
                                std::max(1.0, static_cast<double>(total_hot_pool));
        const double skel_diff = (static_cast<double>(skel_kv) /
                                  std::max(1.0, static_cast<double>(total_skel_kv))) -
                                 bw_w[i];
        out_cost = cold_term + starve_term + (hot_diff * hot_diff) + 0.01 * (skel_diff * skel_diff);
        return true;
    };

    const std::uint32_t min_end_0 = allow_empty ? 0U : 1U;
    for (std::uint32_t e = min_end_0; e <= L; ++e) {
        if (!boundary_valid[e]) {
            continue;
        }
        double c = 0.0;
        if (!eval_segment(0U, 0U, e, c)) {
            break;
        }
        dp[0][e] = c;
        parent[0][e] = 0U;
    }

    for (std::size_t i = 1U; i < N; ++i) {
        for (std::uint32_t e = 0U; e <= L; ++e) {
            if (!boundary_valid[e]) {
                continue;
            }
            if (!allow_empty && e == 0U) {
                continue;
            }
            const std::uint32_t s_max = allow_empty ? e : (e - 1U);
            for (std::uint32_t s = 0U; s <= s_max; ++s) {
                if (!boundary_valid[s] || !std::isfinite(dp[i - 1U][s])) {
                    continue;
                }
                double seg_cost = 0.0;
                if (!eval_segment(i, s, e, seg_cost)) {
                    continue;
                }
                const double cand = dp[i - 1U][s] + seg_cost;
                if (cand < dp[i][e]) {
                    dp[i][e] = cand;
                    parent[i][e] = s;
                }
            }
        }
    }

    if (!std::isfinite(dp[N - 1U][L])) {
        if (exec_spec.has_cross_layer_kv_sharing()) {
            return Status::ResourceExhausted(
                "MoE Hybrid: indivisible cross-layer KV sharing group cannot fit on any single GPU among " +
                std::to_string(N) + " device(s) (refusing to silently split shared KV across stages)");
        }
        return Status::InvalidArgument(
            "MoE Hybrid: unable to partition all " + std::to_string(L) +
            " skeleton layers + KV across " + std::to_string(N) + " GPUs");
    }

    std::vector<std::pair<std::uint32_t, std::uint32_t>> ranges(N, {0U, 0U});
    std::uint32_t cur = L;
    for (std::size_t i = N; i-- > 0U;) {
        ranges[i] = {parent[i][cur], cur};
        cur = parent[i][cur];
    }

    MultiGpuLoadPlan plan;
    plan.effective_mode = MultiGpuRunMode::MoeHybrid;
    plan.total_layers = L;
    plan.max_context_tokens = request.target_context_tokens;
    plan.logical_kv_blocks = logical_kv_blocks;
    plan.per_layer_kv_bytes = per_layer_kv_bytes;
    plan.kv_quant = request.kv_quant;
    plan.tied_embeddings = spec.tied_embeddings;
    plan.lm_head_returns_to_stage0 = lm_head_returns;
    plan.host_avail_ram_bytes = request.host_avail_ram_bytes;
    plan.total_recurrent_state_bytes = state_prefix[L];

    std::uint64_t total_covered_expert_bytes = 0ULL;
    for (std::size_t i = 0; i < N; ++i) {
        StagePlan sp;
        sp.stage_index = static_cast<int>(i);
        sp.device_id = usable[i].info.device_id;
        sp.device_name = usable[i].info.name;
        sp.sm_major = usable[i].info.sm_major;
        sp.sm_minor = usable[i].info.sm_minor;
        sp.est_bandwidth_gbps = usable[i].info.est_bandwidth_gbps;
        sp.free_vram_bytes = usable[i].info.free_vram_bytes;
        sp.runtime_reserve_bytes = usable[i].runtime_reserve;
        sp.usable_vram_bytes = usable[i].usable_vram;
        sp.layer_start = ranges[i].first;
        sp.layer_end = ranges[i].second;
        sp.has_token_embd = stage_embd[i];
        sp.has_final_norm = stage_norm[i];
        sp.has_lm_head = stage_head[i];
        sp.anchor_bytes = anchor[i];
        sp.skeleton_weight_bytes = skel_w_prefix[sp.layer_end] - skel_w_prefix[sp.layer_start];
        sp.kv_cache_bytes = kv_prefix[sp.layer_end] - kv_prefix[sp.layer_start];
        sp.recurrent_state_bytes = state_prefix[sp.layer_end] - state_prefix[sp.layer_start];

        const std::uint64_t skel_kv =
            sp.skeleton_weight_bytes + sp.kv_cache_bytes + sp.recurrent_state_bytes;
        const std::uint64_t headroom = cap[i] > skel_kv ? (cap[i] - skel_kv) : 0ULL;
        const std::uint32_t seg_experts = sp.layer_count() * E;
        const std::uint32_t cap_slots = static_cast<std::uint32_t>(headroom / slot_bytes);
        sp.hot_expert_slots = std::min(seg_experts, cap_slots);

        const std::uint64_t needed_for_all_seg_experts =
            static_cast<std::uint64_t>(seg_experts) * slot_bytes;
        sp.hot_expert_budget_bytes = std::min(headroom, needed_for_all_seg_experts);

        const std::uint64_t seg_exp_bytes =
            exp_prefix[sp.layer_end] - exp_prefix[sp.layer_start];
        std::uint64_t stage_covered = 0ULL;
        if (seg_experts > 0U && sp.hot_expert_slots == seg_experts) {
            stage_covered = seg_exp_bytes;
        } else if (seg_experts > 0U) {
            const std::uint64_t avg_exp = seg_exp_bytes / seg_experts;
            stage_covered = std::min(
                seg_exp_bytes, static_cast<std::uint64_t>(sp.hot_expert_slots) * avg_exp);
        }
        total_covered_expert_bytes += stage_covered;

        plan.stages.push_back(std::move(sp));
    }

    const std::uint64_t cold_expert_bytes =
        total_exp_bytes > total_covered_expert_bytes
            ? (total_exp_bytes - total_covered_expert_bytes)
            : 0ULL;
    plan.host_cold_expert_bytes = cold_expert_bytes;

    // Host RAM hard partitioning order (Invariant 4):
    //   cold_experts -> lookup_table_resident (optional NVMe overflow) -> hiradix_tier1 KV/State.
    if (request.host_avail_ram_bytes > 0ULL) {
        const std::uint64_t host_safe = static_cast<std::uint64_t>(std::floor(
            static_cast<double>(request.host_avail_ram_bytes) * request.host_ram_safety_ratio));
        plan.host_safe_ram_budget_bytes = host_safe;

        if (cold_expert_bytes > host_safe) {
            std::ostringstream oss;
            oss << "MoE cold experts (" << fmt_gib(cold_expert_bytes)
                << ") exceed host RAM safety watermark (" << fmt_gib(host_safe) << ")";
            return Status::InvalidArgument(oss.str());
        }

        std::uint64_t ram_rem = host_safe - cold_expert_bytes;
        if (auto st = allocate_host_lookup_tables(
                exec_spec, true, ram_rem, plan, diagnostics);
            !st.ok()) {
            return st;
        }
        const std::uint64_t num_producers =
            std::max<std::uint32_t>(1U, exec_spec.num_kv_producer_layers());
        const std::uint64_t one_logical_kv_block =
            num_producers *
            kv_block_pair_bytes(kKvBlockTokens, spec.config.num_key_value_heads,
                                spec.config.head_dim, sizeof(std::uint16_t),
                                request.kv_quant);
        if (ram_rem < one_logical_kv_block) {
            plan.host_kv_tier_budget_bytes = 0ULL;
            diagnostics.push_back(
                "Remaining host RAM after cold experts/lookup (" + fmt_mib(ram_rem) +
                ") is smaller than 1 logical KV block (" + fmt_mib(one_logical_kv_block) +
                "); host_kv_tier_budget_bytes set to 0");
        } else {
            plan.host_kv_tier_budget_bytes = ram_rem;
        }
    } else {
        plan.host_safe_ram_budget_bytes = 0ULL;
        plan.host_kv_tier_budget_bytes = 0ULL;
        std::uint64_t dummy_rem = 0ULL;
        if (auto st = allocate_host_lookup_tables(
                exec_spec, false, dummy_rem, plan, diagnostics);
            !st.ok()) {
            return st;
        }
        if (cold_expert_bytes > 0ULL) {
            diagnostics.push_back(
                "host_avail_ram_bytes not specified; host_kv_tier_budget_bytes set to 0");
        }
    }

    plan.cpu_stage.active = (cold_expert_bytes > 0ULL);
    plan.cpu_stage.cold_expert_bytes = cold_expert_bytes;

    compute_link_topology(usable, sel.p2p_enabled, lm_head_returns, plan);
    plan.excluded_devices = std::move(excluded_devices);
    plan.diagnostics = std::move(diagnostics);
    return plan;
}

} // namespace

const char* multi_gpu_run_mode_name(MultiGpuRunMode mode) noexcept {
    switch (mode) {
    case MultiGpuRunMode::Auto: return "auto";
    case MultiGpuRunMode::PureGpuDense: return "pure_gpu_dense";
    case MultiGpuRunMode::DenseCpuHybrid: return "dense_cpu_hybrid";
    case MultiGpuRunMode::MoeHybrid: return "moe_hybrid";
    }
    return "unknown";
}

const char* stage_link_kind_name(StageLinkKind kind) noexcept {
    switch (kind) {
    case StageLinkKind::None: return "none";
    case StageLinkKind::P2P: return "P2P";
    case StageLinkKind::PinnedStaging: return "PinnedStaging";
    }
    return "unknown";
}

std::string MultiGpuLoadPlan::format_plan_summary() const {
    std::ostringstream oss;
    oss << "=== MultiGpuLoadPlan Summary ===\n";
    oss << "Mode: " << multi_gpu_run_mode_name(effective_mode)
        << " | Layers: " << total_layers
        << " | Context: " << max_context_tokens << " tokens"
        << " (" << logical_kv_blocks << " logical KV blocks, "
        << kv_cache_quant_name(kv_quant) << ", "
        << fmt_mib(per_layer_kv_bytes) << "/layer)\n";
    oss << "Embeddings: " << (tied_embeddings ? "tied" : "untied")
        << " | lm_head_returns_to_stage0: " << (lm_head_returns_to_stage0 ? "true" : "false")
        << " | LinkMode: " << stage_link_kind_name(link_mode);
    if (!edge_links.empty()) {
        oss << " [";
        for (std::size_t i = 0; i < edge_links.size(); ++i) {
            if (i > 0U) {
                oss << ", ";
            }
            oss << "s" << i << "->s" << (i + 1U) << ":" << stage_link_kind_name(edge_links[i]);
        }
        oss << "]";
    }
    oss << "\n";

    for (const auto& s : stages) {
        oss << "  Stage " << s.stage_index << " [gpu" << s.device_id << ": " << s.device_name
            << ", sm_" << s.sm_major << s.sm_minor
            << ", bw=" << static_cast<std::uint64_t>(s.est_bandwidth_gbps) << " GB/s]: "
            << "free=" << fmt_gib(s.free_vram_bytes)
            << ", reserve=" << fmt_mib(s.runtime_reserve_bytes)
            << ", usable=" << fmt_gib(s.usable_vram_bytes)
            << " | layers=[" << s.layer_start << ", " << s.layer_end << ")"
            << " | anchor=" << fmt_mib(s.anchor_bytes)
            << ", skeleton=" << fmt_mib(s.skeleton_weight_bytes)
            << ", kv=" << fmt_mib(s.kv_cache_bytes);
        if (s.recurrent_state_bytes > 0ULL) {
            oss << ", state=" << fmt_mib(s.recurrent_state_bytes);
        }
        oss << ", hot_expert_budget=" << fmt_mib(s.hot_expert_budget_bytes)
            << " (" << s.hot_expert_slots << " slots)"
            << ", slack=" << fmt_mib(s.slack_vram_bytes())
            << " [";
        bool any_tag = false;
        if (s.has_token_embd) {
            oss << "embd";
            any_tag = true;
        }
        if (s.has_final_norm) {
            oss << (any_tag ? "+norm" : "norm");
            any_tag = true;
        }
        if (s.has_lm_head) {
            oss << (any_tag ? "+lm_head" : "lm_head");
            any_tag = true;
        }
        if (!any_tag) {
            oss << "body";
        }
        oss << "]\n";
    }

    if (cpu_stage.active) {
        oss << "  CPU Stage: ";
        if (cpu_stage.layer_end > cpu_stage.layer_start) {
            oss << "layers=[" << cpu_stage.layer_start << ", " << cpu_stage.layer_end << ")"
                << ", weights=" << fmt_gib(cpu_stage.cpu_weight_bytes)
                << ", kv=" << fmt_mib(cpu_stage.cpu_kv_bytes) << "\n";
        } else {
            oss << "cold_experts=" << fmt_gib(cpu_stage.cold_expert_bytes) << "\n";
        }
    }

    if (host_avail_ram_bytes > 0ULL || host_cold_expert_bytes > 0ULL ||
        host_lookup_resident_bytes > 0ULL || nvme_lookup_overflow_bytes > 0ULL) {
        oss << "  Host RAM Partition: avail=" << fmt_gib(host_avail_ram_bytes)
            << ", safe_watermark=" << fmt_gib(host_safe_ram_budget_bytes)
            << ", cold_experts=" << fmt_gib(host_cold_expert_bytes);
        if (host_lookup_resident_bytes > 0ULL) {
            oss << ", lookup_ram=" << fmt_gib(host_lookup_resident_bytes);
        }
        if (nvme_lookup_overflow_bytes > 0ULL) {
            oss << ", lookup_nvme=" << fmt_gib(nvme_lookup_overflow_bytes);
        }
        oss << ", hiradix_tier1_kv_budget=" << fmt_gib(host_kv_tier_budget_bytes) << "\n";
    }

    if (!excluded_devices.empty()) {
        oss << "  Excluded Devices:\n";
        for (const auto& d : excluded_devices) {
            oss << "    - gpu" << d.device_id << " (" << (d.name.empty() ? "unknown" : d.name)
                << ", sm_" << d.sm_major << d.sm_minor << ", free=" << fmt_mib(d.free_vram_bytes)
                << "): " << d.exclude_reason << "\n";
        }
    }

    if (!diagnostics.empty()) {
        oss << "  Diagnostics:\n";
        for (const auto& msg : diagnostics) {
            oss << "    * " << msg << "\n";
        }
    }
    return oss.str();
}

Result<MultiGpuLoadPlan> MultiGpuContextPlanner::plan(
    const ModelLayoutSpec& spec,
    const std::vector<GpuDeviceInfo>& devices,
    const MultiGpuPolicy& policy,
    const PlanRequest& request) {
    if (auto st = validate_inputs(spec, request); !st.ok()) {
        return st;
    }

    auto exec_spec_res = resolve_execution_spec(spec);
    if (!exec_spec_res.ok()) {
        return exec_spec_res.status();
    }
    const ModelExecutionSpec& exec_spec = exec_spec_res.value();

    auto sel_res = select_eligible_devices(devices, policy);
    if (!sel_res.ok()) {
        return sel_res.status();
    }

    auto scratch_res = compute_scratchpad_bytes(spec, request);
    if (!scratch_res.ok()) {
        return scratch_res.status();
    }

    std::vector<GpuDeviceInfo> excluded;
    std::vector<std::string> diagnostics;
    auto usable_res = build_usable_devices(
        sel_res.value(), scratch_res.value(), spec.cublas_workspace_bytes,
        request, excluded, diagnostics);
    if (!usable_res.ok()) {
        return usable_res.status();
    }

    const std::uint32_t blocks_per_seq =
        (request.target_context_tokens + kKvBlockTokens - 1U) / kKvBlockTokens;
    const std::uint32_t logical_kv_blocks = blocks_per_seq * request.max_seqs;
    const std::uint64_t pair_blk_bytes = static_cast<std::uint64_t>(kv_block_pair_bytes(
        kKvBlockTokens, spec.config.num_key_value_heads, spec.config.head_dim,
        sizeof(std::uint16_t), request.kv_quant));
    const std::uint64_t per_layer_kv_bytes =
        pair_blk_bytes * static_cast<std::uint64_t>(logical_kv_blocks);

    MultiGpuRunMode effective_req_mode = request.mode;
    if (effective_req_mode == MultiGpuRunMode::Auto) {
        effective_req_mode = (spec.config.arch == ModelArchKind::SparseMoE)
                                 ? MultiGpuRunMode::MoeHybrid
                                 : MultiGpuRunMode::Auto;
    }

    if (effective_req_mode == MultiGpuRunMode::MoeHybrid) {
        if (spec.config.arch != ModelArchKind::SparseMoE) {
            return Status::InvalidArgument("MoeHybrid mode requires ModelArchKind::SparseMoE");
        }
        return plan_moe_internal(
            spec, exec_spec, usable_res.value(), sel_res.value(), request,
            per_layer_kv_bytes, logical_kv_blocks,
            std::move(excluded), std::move(diagnostics));
    }

    const bool allow_cpu =
        (effective_req_mode == MultiGpuRunMode::DenseCpuHybrid) ||
        (request.requested_gpu_layers >= 0 &&
         static_cast<std::uint32_t>(request.requested_gpu_layers) <
             spec.config.num_hidden_layers) ||
        (effective_req_mode == MultiGpuRunMode::Auto && request.host_avail_ram_bytes > 0ULL);

    return plan_dense_internal(
        spec, exec_spec, usable_res.value(), sel_res.value(), request,
        per_layer_kv_bytes, logical_kv_blocks, allow_cpu,
        std::move(excluded), std::move(diagnostics));
}

Result<MultiGpuLoadPlan> MultiGpuContextPlanner::replan_after_allocation_failure(
    const ModelLayoutSpec& spec,
    const std::vector<GpuDeviceInfo>& devices,
    const MultiGpuPolicy& policy,
    const PlanRequest& request,
    const MultiGpuLoadPlan& previous_plan,
    int failed_stage_idx,
    std::uint64_t actual_free_vram_bytes) {
    if (failed_stage_idx < 0 ||
        static_cast<std::size_t>(failed_stage_idx) >= previous_plan.stages.size()) {
        return Status::InvalidArgument("failed_stage_idx out of range in replan_after_allocation_failure");
    }

    const int failed_dev_id =
        previous_plan.stages[static_cast<std::size_t>(failed_stage_idx)].device_id;
    std::vector<GpuDeviceInfo> updated_devices = devices;
    bool found = false;
    for (auto& d : updated_devices) {
        if (d.device_id == failed_dev_id) {
            d.free_vram_bytes = std::min(d.free_vram_bytes, actual_free_vram_bytes);
            found = true;
        }
    }
    if (!found) {
        return Status::NotFound("Failed device_id not found in device list during replan");
    }

    const std::string oom_note =
        "Replanned after allocation failure on stage " + std::to_string(failed_stage_idx) +
        " (gpu" + std::to_string(failed_dev_id) + ", actual_free=" +
        fmt_mib(actual_free_vram_bytes) + ")";

    // Step 1: Re-run at the same context (for MoE this shrinks hot_expert_budget_bytes first;
    // for Dense Auto with host RAM this may immediately fall back to DenseCpuHybrid).
    if (auto res = plan(spec, updated_devices, policy, request); res.ok()) {
        res.value().diagnostics.push_back(oom_note + ": adjusted allocation at target context");
        return res;
    }

    // Step 2: Progressively step down target context length while keeping the same mode.
    std::uint32_t ctx = request.target_context_tokens;
    constexpr std::uint32_t kMinReplanCtx = 64U;
    while (ctx > kMinReplanCtx) {
        ctx = std::max(kMinReplanCtx, ctx / 2U);
        PlanRequest stepped = request;
        stepped.target_context_tokens = ctx;
        if (auto res = plan(spec, updated_devices, policy, stepped); res.ok()) {
            res.value().diagnostics.push_back(
                oom_note + ": reduced context window to " + std::to_string(ctx) + " tokens");
            return res;
        }
        if (ctx == kMinReplanCtx) {
            break;
        }
    }

    // Step 3: For Dense workloads that failed PureGpuDense even at minimum context, fall back
    // to DenseCpuHybrid (offloading tail layers to CPU).
    if (spec.config.arch == ModelArchKind::Dense) {
        PlanRequest hybrid_req = request;
        hybrid_req.mode = MultiGpuRunMode::DenseCpuHybrid;
        if (auto res = plan(spec, updated_devices, policy, hybrid_req); res.ok()) {
            res.value().diagnostics.push_back(
                oom_note + ": offloaded tail layers to CPU via DenseCpuHybrid");
            return res;
        }
        ctx = request.target_context_tokens;
        while (ctx > kMinReplanCtx) {
            ctx = std::max(kMinReplanCtx, ctx / 2U);
            hybrid_req.target_context_tokens = ctx;
            if (auto res = plan(spec, updated_devices, policy, hybrid_req); res.ok()) {
                res.value().diagnostics.push_back(
                    oom_note + ": reduced context to " + std::to_string(ctx) +
                    " and offloaded tail layers to CPU");
                return res;
            }
            if (ctx == kMinReplanCtx) {
                break;
            }
        }
    }

    return Status::ResourceExhausted(
        oom_note + ": all fallback strategies (hot-slot shrink, context shrink, CPU offload) exhausted");
}

std::vector<std::uint64_t> compute_multi_gpu_stage_budgets(
    const std::vector<GpuDeviceInfo>& stage_devices,
    std::uint64_t aggregate_vram_budget_bytes,
    const std::vector<double>& tensor_split) {
    const std::size_t n = stage_devices.size();
    if (n == 0U) {
        return {};
    }

    std::vector<std::uint64_t> live_free(n, 0ULL);
    std::vector<std::uint64_t> live_safe(n, 0ULL);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t share_count = 0U;
        for (const auto& d : stage_devices) {
            if (d.device_id == stage_devices[i].device_id) {
                ++share_count;
            }
        }
        share_count = std::max<std::uint32_t>(1U, share_count);
        const std::uint64_t phys_free = stage_devices[i].free_vram_bytes;
        const std::uint64_t phys_total = stage_devices[i].total_vram_bytes;
        const std::uint64_t phys_reserve =
            std::min<std::uint64_t>(512ULL * kMiB, phys_total / 10ULL);
        const std::uint64_t phys_safe =
            (phys_free > phys_reserve) ? (phys_free - phys_reserve) : (phys_free * 85ULL) / 100ULL;
        live_free[i] = phys_free / share_count;
        live_safe[i] = phys_safe / share_count;
    }

    if (aggregate_vram_budget_bytes == 0ULL) {
        return live_safe;
    }

    if (n == 1U) {
        const std::uint64_t b = (live_safe[0] > 0ULL)
                                    ? std::min(live_safe[0], aggregate_vram_budget_bytes)
                                    : aggregate_vram_budget_bytes;
        return {b};
    }

    bool valid_split = (tensor_split.size() == n);
    double weight_sum = 0.0;
    std::vector<double> weights(n, 0.0);
    if (valid_split) {
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(tensor_split[i]) || tensor_split[i] <= 0.0) {
                valid_split = false;
                break;
            }
            weights[i] = tensor_split[i];
            weight_sum += weights[i];
        }
    }
    if (!valid_split || weight_sum <= 0.0) {
        weight_sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            weights[i] = static_cast<double>(live_safe[i] > 0ULL ? live_safe[i] : live_free[i]);
            weight_sum += weights[i];
        }
    }
    if (weight_sum <= 0.0) {
        for (std::size_t i = 0; i < n; ++i) {
            weights[i] = 1.0;
        }
        weight_sum = static_cast<double>(n);
    }

    std::uint64_t total_live_safe = 0ULL;
    for (std::uint64_t s : live_safe) total_live_safe += s;
    const std::uint64_t target_total =
        (total_live_safe > 0ULL) ? std::min(aggregate_vram_budget_bytes, total_live_safe)
                                 : aggregate_vram_budget_bytes;

    std::vector<std::uint64_t> out(n, 0ULL);
    std::vector<bool> capped(n, false);
    std::uint64_t remaining = target_total;
    for (std::size_t round = 0; round < n && remaining > 0ULL; ++round) {
        double active_w = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!capped[i]) active_w += weights[i];
        }
        if (active_w <= 0.0) break;

        std::uint64_t assigned_round = 0ULL;
        bool any_capped = false;
        for (std::size_t i = 0; i < n; ++i) {
            if (capped[i]) continue;
            const std::uint64_t share = static_cast<std::uint64_t>(std::floor(
                static_cast<double>(remaining) * (weights[i] / active_w)));
            const std::uint64_t headroom =
                (live_safe[i] > 0ULL)
                    ? (live_safe[i] > out[i] ? (live_safe[i] - out[i]) : 0ULL)
                    : share;
            if (live_safe[i] > 0ULL && share >= headroom) {
                out[i] += headroom;
                assigned_round += headroom;
                capped[i] = true;
                any_capped = true;
            } else {
                out[i] += share;
                assigned_round += share;
            }
        }
        remaining = remaining > assigned_round ? (remaining - assigned_round) : 0ULL;
        if (!any_capped || valid_split) {
            break;
        }
    }

    if (remaining > 0ULL) {
        for (std::size_t i = 0; i < n && remaining > 0ULL; ++i) {
            if (live_safe[i] == 0ULL) {
                out[i] += remaining;
                remaining = 0ULL;
                break;
            }
            const std::uint64_t headroom = live_safe[i] > out[i] ? (live_safe[i] - out[i]) : 0ULL;
            const std::uint64_t add = std::min(remaining, headroom);
            out[i] += add;
            remaining -= add;
        }
    }
    return out;
}

} // namespace udf::core
