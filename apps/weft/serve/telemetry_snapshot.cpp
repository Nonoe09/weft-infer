#include <algorithm>
#include <mutex>

#include "serve/http_handler.hpp"

#include "serve/calibration.hpp"
#include "udf/backends/compute_backend.hpp"
#include "udf/pal/sys_probe.hpp"
#include "weft_commands.hpp"

namespace weft {

udf::core::AdvisorHardware advisor_hardware_for(const ModelSupervisor& supervisor) {
    std::string profile;
    if (auto rt = supervisor.current()) profile = rt->profile_json();
    if (profile.empty()) {
        (void)read_text_file(supervisor.options().profile_path, profile);
    }
    auto hw = udf::core::advisor_hardware_from_profile_json(profile);
    const auto live = udf::backends::probe_live_hardware();
    if (live.available) {
        if (hw.backend.empty() || hw.backend == "cpu") hw.backend = live.backend;
        if (hw.device_name.empty() || hw.device_name == hw.backend) {
            hw.device_name = live.device_name;
        }
        if (!live.gpu_devices.empty()) {
            hw.gpus = live.gpu_devices;
            hw.gpu_count = live.gpu_count;
            if (live.eligible_gpu_count > 1U) {
                hw.device_name = live.device_name;
                hw.device_budget_bytes = live.safe_working_set_bytes;
                if (live.est_bandwidth_gbps > 0.0) {
                    hw.device_bw_gbps = live.est_bandwidth_gbps;
                }
            }
        }
        if (hw.device_budget_bytes == 0) hw.device_budget_bytes = live.safe_working_set_bytes;
        if (hw.device_bw_gbps <= 0.0 && live.est_bandwidth_gbps > 0.0) {
            hw.device_bw_gbps = live.est_bandwidth_gbps;
        }
        if (live.backend == "metal") hw.unified_memory = true;
    }
    if (hw.ram_bytes == 0) {
        if (auto probe = udf::pal::create_sys_probe()) {
            if (auto mem = probe->probe_host_memory(); mem.ok()) {
                hw.ram_bytes = mem.value().total_ram_bytes;
            }
        }
    }
    if (hw.device_bw_gbps <= 0.0) {
        hw.device_bw_gbps =
            resolve_baseline_bw_gbps(supervisor.options().profile_path, hw.backend);
    }
    if (hw.disk_free_bytes == 0) {
        if (auto probe = udf::pal::create_sys_probe()) {
            const std::string kv_dir = supervisor.options().kv_cache_dir.empty()
                                           ? default_kv_cache_dir()
                                           : supervisor.options().kv_cache_dir;
            if (auto res = probe->discover_storage_targets({kv_dir}); res.ok()) {
                for (const auto& d : res.value()) {
                    if (d.free_bytes > hw.disk_free_bytes) hw.disk_free_bytes = d.free_bytes;
                }
            }
        }
        hw.disk_cache_budget_bytes =
            std::min<std::uint64_t>(hw.disk_free_bytes / 10ULL, 32ULL * 1024ULL * 1024ULL * 1024ULL);
    }
    std::string quant = "q4_k";
    if (auto rt = supervisor.current()) {
        const std::string name = rt->model_id().empty() ? rt->model_dir() : rt->model_id();
        quant = quant_family_from_model_name(name);
    }
    const auto calibration = HardwareCalibration::instance().lookup(hw.backend, quant);
    if (calibration.calibrated && calibration.efficiency > 0.0) {
        hw.calibrated = true;
        hw.empirical_bw_efficiency = calibration.efficiency;
    }
    return hw;
}

SystemTelemetry WeftServeHandler::snapshot_telemetry() const {
    SystemTelemetry t;
    const ModelState state = supervisor_.state();
    t.loaded = state == ModelState::Ready;
    t.state = state == ModelState::Empty ? "empty"
              : state == ModelState::Loading ? "loading"
              : state == ModelState::Failed ? "failed"
                                            : "ready";
    t.state_message = supervisor_.state_message();
    const auto lp = supervisor_.loading_progress();
    t.loading_stage = lp.stage;
    t.last_error = supervisor_.last_error();
    t.load_active = lp.active;
    t.load_target_model = lp.target_model;
    t.load_stage = lp.stage;
    t.load_progress = lp.progress;
    t.load_elapsed_ms = lp.elapsed_ms;
    t.load_error = lp.error;

    if (auto rt = supervisor_.current()) {
        std::lock_guard<std::mutex> lk(rt->health().mu);
        const auto& h = rt->health();
        t.backend = h.backend;
        t.model = h.model;
        t.chat_template = h.chat_template;
        t.kv_quant = h.kv_quant;
        t.device_name = h.device_name;
        t.device_kind = h.device_kind;
        t.device_bw_gbps = h.device_bw_gbps;
        t.ram_bytes = h.ram_bytes;
        t.usable_ram_bytes = h.usable_ram_bytes;
        t.active_step_mb = h.active_step_mb;
        t.vram_used_mb = h.vram_used_mb;
        t.vram_budget_mb = h.vram_budget_mb;
        t.kv_blocks_free = h.kv_blocks_free;
        t.kv_blocks_total = h.kv_blocks_total;
        t.kv_tiering_active = h.kv_tiering_active;
        t.kv_sparse_active = h.kv_sparse_active;
        t.max_seq_len = h.max_seq_len;
        t.model_max_context = h.model_max_context;
        t.requested_max_seq_len = h.requested_max_seq_len;
        t.model_native_max_seq_len = h.native_max_seq_len;
        t.max_concurrency = h.max_concurrency;
        t.rope_extended = h.rope_extended;
        t.ram_kv_budget_mb = h.ram_kv_budget_mb;
        t.kv_sparse_topk = h.kv_sparse_topk;
        t.load_adjustments = h.adjustments;
        t.kv_tier0_blocks = h.kv_tier0_blocks;
        t.kv_tier1_blocks = h.kv_tier1_blocks;
        t.kv_tier2_blocks = h.kv_tier2_blocks;
        t.hiradix_ram_hits = h.hiradix_ram_hits;
        t.hiradix_disk_hits = h.hiradix_disk_hits;
        t.pooled_kv_tokens = h.pooled_kv_tokens;
        t.disk_free_bytes = h.disk_free_bytes;
        t.disk_cache_budget_bytes = h.disk_cache_budget_bytes;
        t.radix_enabled = h.radix_enabled;
        t.vision = h.vision;
        t.thinking = h.thinking;
        t.thinking_default = h.thinking_default;
        t.offload_active = h.offload_active;
        t.offload_gpu_layers = h.offload_gpu_layers;
        t.offload_total_layers = h.offload_total_layers;
        t.offload_ram_weights_mb = h.offload_ram_weights_mb;
        t.offload_moe_hybrid = h.offload_moe_hybrid;
        t.offload_gpu_experts = h.offload_gpu_experts;
        t.offload_total_experts = h.offload_total_experts;
        t.offload_hot_hit_rate = h.offload_hot_hit_rate;
        t.offload_hot_migrations = h.offload_hot_migrations;
        t.offload_ram_expert_mb = h.offload_ram_expert_mb;
        t.vision_model = h.vision_model;
        t.vision_backend = h.vision_backend;
        t.vision_encode_ms = h.vision_encode_ms;
        t.vision_peak_mb = h.vision_peak_mb;
        t.kv_disk_read_bytes = h.kv_disk_read_bytes;
        t.kv_swaps_out = h.kv_swaps_out;
        t.kv_swaps_in = h.kv_swaps_in;
        t.radix_cached_blocks = h.sched.radix.cached_blocks;
        t.radix_prefix_hits = h.sched.radix.prefix_hits;
        t.radix_tokens_reused = h.sched.radix.cached_tokens_reused;
        t.radix_evictions = h.sched.radix.evictions;
        t.scheduler_steps = h.sched.total_steps;
        t.decode_steps = h.sched.total_decode_steps;
        t.prefill_slots = h.sched.prefill_slots;
        t.decode_slots = h.sched.decode_slots;
        t.delay_hit_waits = h.sched.delay_hit_waits;
        t.delay_hit_attaches = h.sched.delay_hit_attaches;
        t.delay_hit_reused_tokens = h.sched.delay_hit_reused_tokens;
        t.shadow_prefills_started = h.sched.shadow_prefills_started;
        t.shadow_prefills_completed = h.sched.shadow_prefills_completed;
        t.shadow_prefills_aborted = h.sched.shadow_prefills_aborted;
        t.spec_mean_accepted = h.sched.mean_accepted;
        t.spec_acceptance = h.sched.acceptance;
        t.speculative_drafted_tokens = h.sched.speculative_drafted_tokens;
        t.speculative_accepted_tokens = h.sched.speculative_accepted_tokens;
        t.mean_accept_len = h.sched.mean_accept_len;
        t.ngram_spec_rounds = h.sched.ngram_spec_rounds;
        t.waiting_interactive = h.sched.waiting_interactive;
        t.waiting_agent = h.sched.waiting_agent;
        t.waiting_background = h.sched.waiting_background;
        t.fidelity = udf::core::fidelity_mode_name(rt->fidelity().mode);
        t.fidelity_reasons = udf::core::fidelity_reason_names(rt->fidelity().reasons);
        t.multi_gpu = h.multi_gpu;
        t.gpus = h.gpu_devices;
        t.gpu_count = static_cast<std::uint32_t>(t.gpus.size());
    }

    if (t.disk_free_bytes == 0) {
        if (auto probe = udf::pal::create_sys_probe()) {
            const std::string kv_dir = supervisor_.options().kv_cache_dir.empty()
                                           ? default_kv_cache_dir()
                                           : supervisor_.options().kv_cache_dir;
            if (auto res = probe->discover_storage_targets({kv_dir}); res.ok()) {
                for (const auto& d : res.value()) {
                    if (d.free_bytes > t.disk_free_bytes) t.disk_free_bytes = d.free_bytes;
                }
            }
        }
        t.disk_cache_budget_bytes =
            std::min<std::uint64_t>(t.disk_free_bytes / 10ULL, 32ULL * 1024ULL * 1024ULL * 1024ULL);
    }

    if (auto cluster = supervisor_.cluster()) {
        const auto cs = cluster->stats();
        t.cluster_mode = cs.degraded ? "degraded_local" : "hetero_pp_active";
        if (!supervisor_.current()) {
            t.backend = cs.backend;
            t.model = cs.model_id;
            t.device_kind = cs.backend;
            t.device_name = cs.backend;
            t.fidelity = cs.wire_codec == "int8" ? "approx" : "exact";
            t.fidelity_reasons = cs.wire_codec == "int8" ? "int8_activations" : "";
        }
    }
    if (!supervisor_.current() && !supervisor_.cluster()) {
        const auto hw = advisor_hardware_for(supervisor_);
        t.backend = hw.backend;
        t.device_kind = hw.backend;
        t.device_name = hw.device_name;
        t.device_bw_gbps = hw.device_bw_gbps;
        t.ram_bytes = hw.ram_bytes;
        t.usable_ram_bytes = (hw.ram_bytes / 10U) * 8U;
        t.vram_budget_mb =
            static_cast<double>(hw.device_budget_bytes) / (1024.0 * 1024.0);
        const auto live = udf::backends::probe_live_hardware();
        if (live.available) {
            if (!live.device_name.empty()) t.device_name = live.device_name;
            if (live.total_bytes > live.free_bytes && live.free_bytes > 0) {
                t.vram_used_mb = static_cast<double>(live.total_bytes - live.free_bytes) /
                                 (1024.0 * 1024.0);
            }
            if (t.vram_budget_mb <= 0.0 && live.safe_working_set_bytes > 0) {
                t.vram_budget_mb =
                    static_cast<double>(live.safe_working_set_bytes) / (1024.0 * 1024.0);
            }
            t.gpus = live.gpu_devices;
            t.gpu_count = live.gpu_count;
        }
        if (t.gpus.empty() && !hw.gpus.empty()) {
            t.gpus = hw.gpus;
            t.gpu_count = hw.gpu_count;
        }
    }
    if (t.model.empty() && lp.active && !lp.target_model.empty()) t.model = lp.target_model;
    if (t.max_concurrency == 0U) t.max_concurrency = supervisor_.options().max_concurrency;
    t.auth_required = !api_key_.empty();
    t.models_dir = models_dir_;
    t.models_disk_free_bytes = downloader_ ? downloader_->disk_free_bytes() : 0;
    {
        const double now = now_ms();
        double live = 0.0;
        for (const auto& entry : active_reqs_) {
            const auto& ar = entry.second;
            if (!ar.stream || ar.first_token_ms <= 0.0 || ar.emitted == 0U) continue;
            const double seconds = (now - ar.first_token_ms) / 1000.0;
            if (seconds > 0.2) live += static_cast<double>(ar.emitted) / seconds;
        }
        t.live_tok_s = live;
    }

    const auto history = supervisor_.perf_history();
    if (!history.empty()) {
        const auto& last = history.back();
        t.last_ttft_ms = last.ttft_ms;
        t.last_tok_s = last.tok_s;
        t.last_achieved_bw_gbps = last.bw_gbps;
        t.last_eta_bw = t.device_bw_gbps > 0.0 ? std::min(1.0, last.bw_gbps / t.device_bw_gbps)
                                               : 0.0;
        t.perf_history.reserve(history.size());
        for (const auto& p : history) t.perf_history.push_back(PerfPoint{p.ts_ms, p.ttft_ms, p.tok_s});
    }
    return t;
}


}  // namespace weft
