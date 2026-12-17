#include "serve_system_api.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include <zlib.h>

#include "ui/weft_ui_embedded.hpp"
#include "weft_version.hpp"

namespace weft {

namespace {

std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const char ch : text) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out += ch;
                }
        }
    }
    return out;
}

void append_kv(std::string& out, const char* key, const std::string& value) {
    out += '"';
    out += key;
    out += "\":\"";
    out += json_escape(value);
    out += '"';
}

void append_num(std::string& out, const char* key, double value, int digits = 2) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s:%.*f", "", digits, value);
    out += '"';
    out += key;
    out += "\":";
    std::snprintf(buf, sizeof(buf), "%.*f", digits, value);
    out += buf;
}

void append_u64(std::string& out, const char* key, std::uint64_t value) {
    out += '"';
    out += key;
    out += "\":";
    out += std::to_string(value);
}

void append_bool(std::string& out, const char* key, bool value) {
    out += '"';
    out += key;
    out += "\":";
    out += value ? "true" : "false";
}

void append_offload(std::string& out, const SystemTelemetry& t) {
    out += "\"offload\":{";
    append_bool(out, "active", t.offload_active);
    out += ',';
    append_u64(out, "gpu_layers", t.offload_gpu_layers);
    out += ',';
    append_u64(out, "total_layers", t.offload_total_layers);
    out += ',';
    append_num(out, "ram_weights_mb", t.offload_ram_weights_mb, 1);
    out += ',';
    append_bool(out, "moe_hybrid", t.offload_moe_hybrid);
    out += ',';
    append_u64(out, "gpu_experts", t.offload_gpu_experts);
    out += ',';
    append_u64(out, "total_experts", t.offload_total_experts);
    out += ',';
    append_num(out, "hot_hit_rate", t.offload_hot_hit_rate, 4);
    out += ',';
    append_u64(out, "migrations", t.offload_hot_migrations);
    out += ',';
    append_num(out, "ram_expert_mb", t.offload_ram_expert_mb, 1);
    out += '}';
}

void append_loading(std::string& out, const SystemTelemetry& t) {
    out += "\"loading\":{";
    append_bool(out, "active", t.load_active);
    out += ',';
    append_kv(out, "target_model", t.load_target_model);
    out += ',';
    append_kv(out, "stage", t.load_stage);
    out += ',';
    append_u64(out, "progress", static_cast<std::uint64_t>(std::clamp(t.load_progress, 0, 100)));
    out += ',';
    append_num(out, "elapsed_ms", t.load_elapsed_ms, 1);
    out += ',';
    append_kv(out, "error", t.load_error);
    out += '}';
}

void append_gpus_json(std::string& out, const std::vector<udf::core::GpuDeviceInfo>& gpus) {
    out += '[';
    for (std::size_t i = 0; i < gpus.size(); ++i) {
        if (i != 0U) out += ',';
        const auto& g = gpus[i];
        std::string peers;
        for (int pid = 0; pid < 64; ++pid) {
            if (g.can_access_peer(pid)) {
                if (!peers.empty()) peers += ',';
                peers += std::to_string(pid);
            }
        }
        out += '{';
        append_u64(out, "id", static_cast<std::uint64_t>(std::max(0, g.device_id)));
        out += ',';
        append_kv(out, "name", g.name);
        out += ',';
        append_kv(out, "sm", "sm_" + std::to_string(g.sm_major) + std::to_string(g.sm_minor));
        out += ',';
        append_u64(out, "total_vram_bytes", g.total_vram_bytes);
        out += ',';
        append_u64(out, "free_vram_bytes", g.free_vram_bytes);
        out += ',';
        append_num(out, "bandwidth_gbps", g.est_bandwidth_gbps, 1);
        out += ",\"p2p_peers\":[" + peers + "],";
        append_bool(out, "eligible", g.eligible);
        out += ',';
        append_kv(out, "exclude_reason", g.exclude_reason);
        out += '}';
    }
    out += ']';
}

void append_multi_gpu(std::string& out, const udf::backends::MultiGpuTelemetry& m) {
    out += "\"multi_gpu\":{";
    append_bool(out, "active", m.active);
    out += ',';
    append_bool(out, "virtual_multi_stage", m.virtual_multi_stage);
    out += ',';
    append_bool(out, "lm_head_returns_to_stage0", m.lm_head_returns_to_stage0);
    out += ',';
    append_kv(out, "link_mode", m.link_mode.empty() ? "single_gpu" : m.link_mode);
    out += ',';
    append_u64(out, "stage_count", m.stages.size());
    out += ",\"stages\":[";
    for (std::size_t i = 0; i < m.stages.size(); ++i) {
        if (i != 0U) out += ',';
        const auto& s = m.stages[i];
        out += '{';
        append_u64(out, "stage_index", static_cast<std::uint64_t>(std::max(0, s.stage_index)));
        out += ',';
        append_u64(out, "device_id", static_cast<std::uint64_t>(std::max(0, s.device_id)));
        out += ',';
        append_u64(out, "layer_start", s.layer_start);
        out += ',';
        append_u64(out, "layer_end", s.layer_end);
        out += ',';
        append_num(out, "vram_used_mb",
                   static_cast<double>(s.allocated_vram_bytes) / (1024.0 * 1024.0), 1);
        out += ',';
        append_u64(out, "hot_expert_slots", s.hot_expert_slots);
        out += ',';
        append_u64(out, "hot_expert_hits", s.hot_expert_hits);
        out += ',';
        append_u64(out, "cold_expert_evals", s.cold_expert_evals);
        out += ',';
        append_u64(out, "hot_migrations", s.hot_migrations);
        out += '}';
    }
    out += "]}";
}

}  // namespace

std::string build_health_json(const SystemTelemetry& t) {
    std::string out = "{";
    append_kv(out, "status", "ok");
    out += ',';
    append_kv(out, "version", kWefVersion);
    out += ',';
    append_kv(out, "backend", t.backend);
    out += ',';
    append_kv(out, "model", t.model);
    out += ',';
    append_kv(out, "models_dir", t.models_dir);
    out += ',';
    append_u64(out, "models_disk_free_bytes", t.models_disk_free_bytes);
    out += ',';
    append_kv(out, "kv_quant", t.kv_quant);
    out += ',';
    append_num(out, "vram_used_mb", t.vram_used_mb, 1);
    out += ',';
    append_num(out, "vram_budget_mb", t.vram_budget_mb, 1);
    out += ',';
    append_u64(out, "kv_blocks_free", t.kv_blocks_free);
    out += ',';
    append_u64(out, "kv_blocks_total", t.kv_blocks_total);
    out += ',';
    append_bool(out, "kv_tiering_active", t.kv_tiering_active);
    out += ',';
    append_bool(out, "radix_enabled", t.radix_enabled);
    out += ',';
    append_u64(out, "max_seq_len", t.max_seq_len);
    out += ',';
    append_u64(out, "effective_max_seq_len", t.max_seq_len);
    out += ',';
    append_u64(out, "requested_max_seq_len", t.requested_max_seq_len);
    out += ',';
    append_u64(out, "model_native_max_seq_len", t.model_native_max_seq_len);
    out += ',';
    append_u64(out, "max_concurrency", t.max_concurrency);
    out += ',';
    append_bool(out, "rope_extended", t.rope_extended);
    out += ',';
    append_num(out, "ram_kv_budget_mb", t.ram_kv_budget_mb, 1);
    out += ',';
    append_u64(out, "kv_sparse_topk", t.kv_sparse_topk);
    out += ',';
    append_bool(out, "auth_required", t.auth_required);
    out += ',';
    append_bool(out, "vision", t.vision);
    out += ',';
    append_bool(out, "thinking", t.thinking);
    out += ',';
    append_bool(out, "thinking_default", t.thinking_default);
    out += ',';
    append_kv(out, "vision_backend", t.vision_backend);
    out += ',';
    append_num(out, "vision_encode_ms", t.vision_encode_ms, 1);
    out += ',';
    append_kv(out, "cluster_mode", t.cluster_mode);
    out += ',';
    append_bool(out, "kv_sparse_active", t.kv_sparse_active);
    out += ',';
    append_u64(out, "kv_disk_read_bytes", t.kv_disk_read_bytes);
    out += ',';
    append_u64(out, "kv_swaps_out", t.kv_swaps_out);
    out += ',';
    append_u64(out, "kv_swaps_in", t.kv_swaps_in);
    out += ',';
    append_u64(out, "tier0_blocks", t.kv_tier0_blocks);
    out += ',';
    append_u64(out, "tier1_blocks", t.kv_tier1_blocks);
    out += ',';
    append_u64(out, "tier2_blocks", t.kv_tier2_blocks);
    out += ',';
    append_u64(out, "hiradix_ram_hits", t.hiradix_ram_hits);
    out += ',';
    append_u64(out, "hiradix_disk_hits", t.hiradix_disk_hits);
    out += ',';
    append_u64(out, "pooled_kv_tokens", t.pooled_kv_tokens);
    out += ',';
    append_u64(out, "disk_free_bytes", t.disk_free_bytes);
    out += ',';
    append_u64(out, "disk_cache_budget_bytes", t.disk_cache_budget_bytes);
    out += ',';
    append_u64(out, "radix_cached_blocks", t.radix_cached_blocks);
    out += ',';
    append_u64(out, "radix_prefix_hits", t.radix_prefix_hits);
    out += ',';
    append_u64(out, "radix_tokens_reused", t.radix_tokens_reused);
    out += ',';
    append_u64(out, "radix_evictions", t.radix_evictions);
    out += ',';
    append_u64(out, "scheduler_steps", t.scheduler_steps);
    out += ',';
    append_u64(out, "decode_steps", t.decode_steps);
    out += ',';
    append_u64(out, "delay_hit_waits", t.delay_hit_waits);
    out += ',';
    append_u64(out, "delay_hit_attaches", t.delay_hit_attaches);
    out += ',';
    append_u64(out, "shadow_prefills_completed", t.shadow_prefills_completed);
    out += ',';
    append_num(out, "spec_mean_accepted_len", t.spec_mean_accepted, 3);
    out += ',';
    append_num(out, "spec_acceptance_rate", t.spec_acceptance, 4);
    out += ',';
    append_u64(out, "speculative_drafted_tokens", t.speculative_drafted_tokens);
    out += ',';
    append_u64(out, "speculative_accepted_tokens", t.speculative_accepted_tokens);
    out += ',';
    append_num(out, "mean_accept_len", t.mean_accept_len, 3);
    out += ',';
    append_u64(out, "ngram_spec_rounds", t.ngram_spec_rounds);
    out += ',';
    append_offload(out, t);
    out += ',';
    append_loading(out, t);
    out += ',';
    out += "\"adjustments\":";
    out += load_adjustments_json(t.load_adjustments);
    out += '}';
    return out;
}

std::string build_telemetry_json(const SystemTelemetry& t) {
    std::string out = "{";
    append_kv(out, "status", "ok");
    out += ',';
    append_kv(out, "version", kWefVersion);
    out += ',';
    append_kv(out, "backend", t.backend);
    out += ',';
    append_kv(out, "model", t.model);
    out += ',';
    append_kv(out, "models_dir", t.models_dir);
    out += ',';
    append_u64(out, "disk_free_bytes", t.models_disk_free_bytes);
    out += ',';
    append_u64(out, "models_disk_free_bytes", t.models_disk_free_bytes);
    out += ',';
    append_kv(out, "template", t.chat_template);
    out += ',';
    append_bool(out, "auth_required", t.auth_required);
    out += ',';
    append_bool(out, "vision", t.vision);
    out += ',';
    append_bool(out, "thinking", t.thinking);
    out += ',';
    append_bool(out, "thinking_default", t.thinking_default);
    out += ',';
    append_kv(out, "vision_backend", t.vision_backend);
    out += ',';
    append_num(out, "vision_encode_ms", t.vision_encode_ms, 1);
    out += ',';
    append_num(out, "vision_peak_mb", t.vision_peak_mb, 1);
    out += ',';
    append_u64(out, "requested_max_seq_len", t.requested_max_seq_len);
    out += ',';
    append_u64(out, "effective_max_seq_len", t.max_seq_len);
    out += ',';
    append_u64(out, "model_native_max_seq_len", t.model_native_max_seq_len);
    out += ',';
    append_u64(out, "max_concurrency", t.max_concurrency);
    out += ',';
    append_bool(out, "rope_extended", t.rope_extended);
    out += ',';
    out += "\"adjustments\":";
    out += load_adjustments_json(t.load_adjustments);
    out += ',';
    append_offload(out, t);

    out += ",\"state\":{";
    append_bool(out, "loaded", t.loaded);
    out += ',';
    append_kv(out, "phase", t.state.empty() ? "empty" : t.state);
    out += ',';
    append_kv(out, "message", t.state_message);
    out += ',';
    append_kv(out, "loading_stage", t.loading_stage.empty() ? "empty" : t.loading_stage);
    out += ',';
    append_kv(out, "last_error", t.last_error);
    out += '}';

    out += ",\"fidelity\":{";
    append_kv(out, "mode", t.fidelity);
    out += ',';
    append_kv(out, "reasons", t.fidelity_reasons);
    out += '}';

    out += ",\"priority_queue\":{";
    append_u64(out, "interactive", t.waiting_interactive);
    out += ',';
    append_u64(out, "agent", t.waiting_agent);
    out += ',';
    append_u64(out, "background", t.waiting_background);
    out += ',';
    append_u64(out, "waiting", static_cast<std::uint64_t>(t.waiting_interactive) +
                                   t.waiting_agent + t.waiting_background);
    out += '}';

    out += ",\"device\":{";
    append_kv(out, "name", t.device_name);
    out += ',';
    append_kv(out, "kind", t.device_kind);
    out += ',';
    append_num(out, "bw_gbps", t.device_bw_gbps, 1);
    out += '}';

    out += ",\"memory\":{";
    append_u64(out, "ram_bytes", t.ram_bytes);
    out += ',';
    append_u64(out, "usable_ram_bytes", t.usable_ram_bytes);
    out += ',';
    append_num(out, "vram_used_mb", t.vram_used_mb, 1);
    out += ',';
    append_num(out, "vram_budget_mb", t.vram_budget_mb, 1);
    out += ',';
    append_num(out, "active_step_mb", t.active_step_mb, 1);
    out += '}';

    out += ",\"context\":{";
    append_u64(out, "max_seq_len", t.max_seq_len);
    out += ',';
    append_u64(out, "effective_max_seq_len", t.max_seq_len);
    out += ',';
    append_u64(out, "requested_max_seq_len", t.requested_max_seq_len);
    out += ',';
    append_u64(out, "model_native_max_seq_len", t.model_native_max_seq_len);
    out += ',';
    append_u64(out, "max_concurrency", t.max_concurrency);
    out += ',';
    append_bool(out, "rope_extended", t.rope_extended);
    out += ',';
    append_num(out, "ram_kv_budget_mb", t.ram_kv_budget_mb, 1);
    out += ',';
    append_u64(out, "kv_sparse_topk", t.kv_sparse_topk);
    out += ',';
    append_kv(out, "kv_quant", t.kv_quant);
    out += ',';
    append_u64(out, "model_max_context", t.model_max_context);
    out += ',';
    append_bool(out, "kv_tiered", t.kv_tiering_active);
    out += ',';
    append_u64(out, "kv_tier0_blocks", t.kv_tier0_blocks);
    out += ',';
    append_bool(out, "radix_enabled", t.radix_enabled);
    out += ',';
    out += "\"adjustments\":";
    out += load_adjustments_json(t.load_adjustments);
    out += '}';

    out += ",\"kv\":{";
    append_u64(out, "blocks_free", t.kv_blocks_free);
    out += ',';
    append_kv(out, "quant", t.kv_quant);
    out += ',';
    append_u64(out, "blocks_total", t.kv_blocks_total);
    out += ',';
    append_bool(out, "tiering", t.kv_tiering_active);
    out += ',';
    append_bool(out, "sparse", t.kv_sparse_active);
    out += ',';
    append_u64(out, "disk_read_bytes", t.kv_disk_read_bytes);
    out += ',';
    append_u64(out, "swaps_out", t.kv_swaps_out);
    out += ',';
    append_u64(out, "swaps_in", t.kv_swaps_in);
    out += ',';
    append_u64(out, "tier0_blocks", t.kv_tier0_blocks);
    out += ',';
    append_u64(out, "tier1_blocks", t.kv_tier1_blocks);
    out += ',';
    append_u64(out, "tier2_blocks", t.kv_tier2_blocks);
    out += ',';
    append_u64(out, "hiradix_ram_hits", t.hiradix_ram_hits);
    out += ',';
    append_u64(out, "hiradix_disk_hits", t.hiradix_disk_hits);
    out += ',';
    append_u64(out, "pooled_kv_tokens", t.pooled_kv_tokens);
    out += ',';
    append_u64(out, "disk_free_bytes", t.disk_free_bytes);
    out += ',';
    append_u64(out, "disk_cache_budget_bytes", t.disk_cache_budget_bytes);
    out += '}';

    out += ",\"radix\":{";
    append_u64(out, "cached_blocks", t.radix_cached_blocks);
    out += ',';
    append_u64(out, "prefix_hits", t.radix_prefix_hits);
    out += ',';
    append_u64(out, "tokens_reused", t.radix_tokens_reused);
    out += ',';
    append_u64(out, "evictions", t.radix_evictions);
    out += '}';

    out += ",\"scheduler\":{";
    append_u64(out, "steps", t.scheduler_steps);
    out += ',';
    append_u64(out, "decode_steps", t.decode_steps);
    out += ',';
    append_u64(out, "prefill_slots", t.prefill_slots);
    out += ',';
    append_u64(out, "decode_slots", t.decode_slots);
    out += ',';
    append_u64(out, "active_slots", t.prefill_slots + t.decode_slots);
    out += ',';
    append_u64(out, "delay_hit_waits", t.delay_hit_waits);
    out += ',';
    append_u64(out, "delay_hit_attaches", t.delay_hit_attaches);
    out += ',';
    append_u64(out, "delay_hit_reused_tokens", t.delay_hit_reused_tokens);
    out += ',';
    append_u64(out, "shadow_prefills_started", t.shadow_prefills_started);
    out += ',';
    append_u64(out, "shadow_prefills_completed", t.shadow_prefills_completed);
    out += ',';
    append_u64(out, "shadow_prefills_aborted", t.shadow_prefills_aborted);
    out += ',';
    append_num(out, "spec_mean_accepted", t.spec_mean_accepted, 3);
    out += ',';
    append_num(out, "spec_acceptance", t.spec_acceptance, 4);
    out += ',';
    append_u64(out, "speculative_drafted_tokens", t.speculative_drafted_tokens);
    out += ',';
    append_u64(out, "speculative_accepted_tokens", t.speculative_accepted_tokens);
    out += ',';
    append_num(out, "mean_accept_len", t.mean_accept_len, 3);
    out += ',';
    append_u64(out, "ngram_spec_rounds", t.ngram_spec_rounds);
    out += '}';

    out += ",\"perf\":{";
    append_num(out, "ttft_ms", t.last_ttft_ms, 2);
    out += ',';
    append_num(out, "tok_s", t.last_tok_s, 2);
    out += ',';
    append_num(out, "achieved_bw_gbps", t.last_achieved_bw_gbps, 2);
    out += ',';
    append_num(out, "eta_bw", t.last_eta_bw, 4);
    out += ',';
    append_num(out, "live_tok_s", t.live_tok_s, 2);
    out += '}';

    out += ",\"perf_history\":[";
    for (std::size_t i = 0; i < t.perf_history.size(); ++i) {
        if (i != 0U) out += ',';
        out += '{';
        append_num(out, "at_ms", t.perf_history[i].ts_ms, 0);
        out += ',';
        append_num(out, "ttft_ms", t.perf_history[i].ttft_ms, 2);
        out += ',';
        append_num(out, "tok_s", t.perf_history[i].tok_s, 2);
        out += '}';
    }
    out += ']';

    out += ',';
    append_loading(out, t);
    out += ',';
    append_u64(out, "gpu_count",
               t.gpu_count > 0U ? t.gpu_count : static_cast<std::uint64_t>(t.gpus.size()));
    out += ",\"gpus\":";
    append_gpus_json(out, t.gpus);
    out += ',';
    append_multi_gpu(out, t.multi_gpu);
    out += '}';
    return out;
}

std::string build_hardware_json(const udf::core::AdvisorHardware& hw,
                                std::uint64_t usable_ram_bytes) {
    std::string out = "{";
    append_kv(out, "backend", hw.backend);
    out += ',';
    append_kv(out, "device", hw.device_name);
    out += ',';
    append_u64(out, "budget_bytes", hw.device_budget_bytes);
    out += ',';
    append_num(out, "device_bw_gbps", hw.device_bw_gbps, 1);
    out += ',';
    append_num(out, "cpu_bw_gbps", hw.cpu_bw_gbps, 1);
    out += ',';
    append_num(out, "pcie_gbps", hw.pcie_gbps, 1);
    out += ',';
    append_bool(out, "unified_memory", hw.unified_memory);
    out += ',';
    append_bool(out, "nvme_hot_kv", hw.nvme_hot_kv);
    out += ',';
    append_bool(out, "calibrated", hw.calibrated);
    out += ',';
    append_num(out, "empirical_bw_efficiency", hw.empirical_bw_efficiency, 4);
    out += ',';
    append_u64(out, "ram_bytes", hw.ram_bytes);
    out += ',';
    append_u64(out, "usable_ram_bytes", usable_ram_bytes);
    out += ',';
    append_u64(out, "disk_free_bytes", hw.disk_free_bytes);
    out += ',';
    append_u64(out, "disk_cache_budget_bytes", hw.disk_cache_budget_bytes);
    out += ',';
    append_u64(out, "gpu_count",
               hw.gpu_count > 0U ? hw.gpu_count : static_cast<std::uint64_t>(hw.gpus.size()));
    out += ",\"gpus\":";
    append_gpus_json(out, hw.gpus);
    out += '}';
    return out;
}

namespace {

const std::string& ui_index_html_storage() {
    // Decompressed once on first use and kept for the process lifetime. The response path
    // for gzip-capable clients never touches this buffer.
    static const std::string page = [] {
        std::string out(ui::kIndexHtmlSize, '\0');
        z_stream stream{};
        stream.next_in = reinterpret_cast<Bytef*>(
            const_cast<char*>(ui_index_html_gzip()));
        stream.avail_in = static_cast<uInt>(ui::kIndexHtmlGzipSize);
        stream.next_out = reinterpret_cast<Bytef*>(out.data());
        stream.avail_out = static_cast<uInt>(out.size());
        if (inflateInit2(&stream, MAX_WBITS + 16) != Z_OK) return std::string();
        const int rc = inflate(&stream, Z_FINISH);
        const std::size_t produced = static_cast<std::size_t>(stream.total_out);
        inflateEnd(&stream);
        if (rc != Z_STREAM_END || produced != out.size()) return std::string();
        return out;
    }();
    return page;
}

bool equals_ci(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        const unsigned char la = ca >= 'A' && ca <= 'Z' ? static_cast<unsigned char>(ca + 32) : ca;
        const unsigned char lb = cb >= 'A' && cb <= 'Z' ? static_cast<unsigned char>(cb + 32) : cb;
        if (la != lb) return false;
    }
    return true;
}

std::string_view trim_ascii(std::string_view value) {
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
        value.remove_prefix(1);
    }
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) {
        value.remove_suffix(1);
    }
    return value;
}

}  // namespace

bool accepts_gzip_encoding(std::string_view accept_encoding) {
    bool gzip_seen = false;
    bool gzip_ok = false;
    bool star_ok = false;
    std::size_t pos = 0;
    while (pos <= accept_encoding.size()) {
        const std::size_t comma = accept_encoding.find(',', pos);
        std::string_view item = trim_ascii(accept_encoding.substr(
            pos, comma == std::string_view::npos ? std::string_view::npos : comma - pos));
        std::string_view coding = item;
        std::string_view params;
        const std::size_t semi = item.find(';');
        if (semi != std::string_view::npos) {
            coding = trim_ascii(item.substr(0, semi));
            params = item.substr(semi + 1);
        }
        bool allowed = true;
        while (!params.empty()) {
            const std::size_t next = params.find(';');
            const std::string_view param = trim_ascii(params.substr(
                0, next == std::string_view::npos ? std::string_view::npos : next));
            if (param.size() >= 2 && (param[0] == 'q' || param[0] == 'Q') && param[1] == '=') {
                const std::string value(trim_ascii(param.substr(2)));
                char* end = nullptr;
                const double q = value.empty() ? 0.0 : std::strtod(value.c_str(), &end);
                allowed = !value.empty() && end != value.c_str() && q > 0.0;
            }
            if (next == std::string_view::npos) break;
            params.remove_prefix(next + 1);
        }
        if (equals_ci(coding, "gzip") || equals_ci(coding, "x-gzip")) {
            gzip_seen = true;
            gzip_ok = allowed;
        } else if (coding == "*") {
            star_ok = allowed;
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return gzip_seen ? gzip_ok : star_ok;
}

std::string build_ui_html_response(std::string_view accept_encoding, bool keep_alive) {
    if (accepts_gzip_encoding(accept_encoding)) {
        const char* extra =
            "Content-Encoding: gzip\r\n"
            "Vary: Accept-Encoding\r\n";
        return make_http_response(200, "OK", kHtmlContentType,
                                  std::string_view(ui_index_html_gzip(),
                                                   ui_index_html_gzip_size()),
                                  keep_alive, extra);
    }
    return make_http_response(200, "OK", kHtmlContentType,
                              std::string_view(ui_index_html(), ui_index_html_size()),
                              keep_alive, "Vary: Accept-Encoding\r\n");
}

const char* ui_index_html() { return ui_index_html_storage().c_str(); }
std::size_t ui_index_html_size() { return ui::kIndexHtmlSize; }

const char* ui_index_html_gzip() {
    static const std::string packed = [] {
        std::string out;
        out.reserve(ui::kIndexHtmlGzipSize);
        std::size_t remaining = ui::kIndexHtmlGzipSize;
        for (std::size_t i = 0; i < ui::kIndexHtmlGzipPartCount && remaining > 0; ++i) {
            const std::size_t take = remaining < ui::kIndexHtmlGzipPartSize
                                         ? remaining
                                         : ui::kIndexHtmlGzipPartSize;
            out.append(ui::kIndexHtmlGzipParts[i], take);
            remaining -= take;
        }
        return out;
    }();
    return packed.c_str();
}

std::size_t ui_index_html_gzip_size() { return ui::kIndexHtmlGzipSize; }

bool ui_html_looks_valid(std::string* why) {
    auto fail = [&](const char* message) {
        if (why) *why = message;
        return false;
    };
    const std::string html = ui_index_html_storage();
    if (html.size() != ui_index_html_size()) return fail("dashboard failed to decompress");
    if (html.size() < 4096U) return fail("dashboard is unexpectedly small");
    if (html.find("<!doctype html>") == std::string::npos) return fail("missing doctype");
    if (html.find("tab-chat") == std::string::npos) return fail("missing chat tab");
    if (html.find("tab-sys") == std::string::npos) return fail("missing system tab");
    if (html.find("/v1/chat/completions") == std::string::npos) {
        return fail("chat tab does not call /v1/chat/completions");
    }
    if (html.find("/v1/system/telemetry") == std::string::npos) {
        return fail("telemetry panel does not poll /v1/system/telemetry");
    }
    if (html.find("/v1/system/recommend") == std::string::npos) {
        return fail("advisor tab does not call /v1/system/recommend");
    }
    // The bundle legitimately contains XML namespace strings and license comments, so the
    // check looks for real external *references*, not for the substring "http".
    if (html.find("<script src") != std::string::npos ||
        html.find("<script type=\"module\" src") != std::string::npos) {
        return fail("dashboard loads an external script");
    }
    if (html.find("<link") != std::string::npos && html.find("rel=\"stylesheet\"") != std::string::npos &&
        html.find("<style") == std::string::npos) {
        return fail("dashboard uses an external stylesheet");
    }
    if (html.find("@import url(http") != std::string::npos ||
        html.find("<img src=\"http") != std::string::npos ||
        html.find("fetch(\"http") != std::string::npos ||
        html.find("fetch('http") != std::string::npos) {
        return fail("dashboard references an external URL (must work offline)");
    }
    if (why) why->clear();
    return true;
}

}  // namespace weft
