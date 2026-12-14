#include <algorithm>
#include <mutex>

#include "serve/http_handler.hpp"

namespace weft {

SystemTelemetry WeftServeHandler::snapshot_telemetry() const {
    SystemTelemetry t;
    const ModelState state = supervisor_.state();
    t.loaded = state == ModelState::Ready;
    t.state = state == ModelState::Empty ? "empty"
              : state == ModelState::Loading ? "loading"
              : state == ModelState::Failed ? "failed"
                                            : "ready";
    t.state_message = supervisor_.state_message();
    t.loading_stage = supervisor_.loading_stage();
    t.last_error = supervisor_.last_error();

    if (auto rt = supervisor_.current()) {
        std::lock_guard<std::mutex> lk(rt->health().mu);
        const auto& h = rt->health();
        t.backend = h.backend;
        t.model = h.model;
        t.chat_template = h.chat_template;
        t.device_name = h.device_name;
        t.device_kind = h.device_kind;
        t.device_bw_gbps = h.device_bw_gbps;
        t.active_step_mb = h.active_step_mb;
        t.vram_used_mb = h.vram_used_mb;
        t.vram_budget_mb = h.vram_budget_mb;
        t.kv_blocks_free = h.kv_blocks_free;
        t.kv_blocks_total = h.kv_blocks_total;
        t.kv_tiering_active = h.kv_tiering_active;
        t.kv_sparse_active = h.kv_sparse_active;
        t.max_seq_len = h.max_seq_len;
        t.model_max_context = h.model_max_context;
        t.kv_tier0_blocks = h.kv_tier0_blocks;
        t.radix_enabled = h.radix_enabled;
        t.vision = h.vision;
        t.thinking = h.thinking;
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
        t.spec_mean_accepted = h.sched.mean_accepted;
        t.spec_acceptance = h.sched.acceptance;
        t.waiting_interactive = h.sched.waiting_interactive;
        t.waiting_agent = h.sched.waiting_agent;
        t.waiting_background = h.sched.waiting_background;
        t.fidelity = udf::core::fidelity_mode_name(rt->fidelity().mode);
        t.fidelity_reasons = udf::core::fidelity_reason_names(rt->fidelity().reasons);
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
    t.auth_required = !api_key_.empty();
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
