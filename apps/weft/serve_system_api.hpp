#pragma once

// System-facing HTTP payloads: the embedded dashboard and the JSON snapshots that
// `GET /health`, `GET /v1/system/telemetry` and `GET /v1/system/recommend` expose.
//
// Kept free of the serve loop so the payloads can be unit tested without sockets,
// a model or a tokenizer.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "serve/context_window.hpp"
#include "serve/http_wire.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/model_advisor.hpp"
#include "udf/core/multi_gpu_topology.hpp"

namespace weft {

/// One point of the rolling throughput history the dashboard plots.
struct PerfPoint {
    double ts_ms = 0.0;
    double ttft_ms = 0.0;
    double tok_s = 0.0;
};

/// Everything the dashboard renders, assembled by the serve loop.
struct SystemTelemetry {
    bool loaded = false;
    std::string state;          // empty | loading | ready | failed
    std::string state_message;   // human readable reason when not ready
    std::string loading_stage;   // idle | unloading | reading_weights | allocating_vram | warming_up | ready | error
    std::string last_error;      // last failed load, empty when none
    bool load_active = false;
    std::string load_target_model;
    std::string load_stage = "idle";
    int load_progress = 0;
    double load_elapsed_ms = 0.0;
    std::string load_error;
    std::string fidelity = "exact";
    std::string fidelity_reasons;  // comma separated, empty when exact
    std::uint32_t waiting_interactive = 0;
    std::uint32_t waiting_agent = 0;
    std::uint32_t waiting_background = 0;
    std::vector<PerfPoint> perf_history;
    std::string backend;
    std::string model;
    std::string chat_template;
    std::string kv_quant = "fp16";
    std::string device_name;
    std::string device_kind;  // metal / cuda / cpu

    double device_bw_gbps = 0.0;
    double vram_used_mb = 0.0;
    double vram_budget_mb = 0.0;
    double active_step_mb = 0.0;

    std::uint64_t ram_bytes = 0;
    std::uint64_t usable_ram_bytes = 0;

    std::uint32_t kv_blocks_free = 0;
    std::uint32_t kv_blocks_total = 0;
    bool kv_tiering_active = false;
    bool kv_sparse_active = false;
    /// Context window actually in effect and the model's native ceiling.
    std::uint32_t max_seq_len = 0;
    std::uint32_t model_max_context = 0;
    std::uint32_t requested_max_seq_len = 0;
    std::uint32_t model_native_max_seq_len = 0;
    std::uint32_t max_concurrency = 0;
    bool rope_extended = false;
    double ram_kv_budget_mb = 0.0;
    std::uint32_t kv_sparse_topk = 0;
    std::vector<LoadAdjustment> load_adjustments;
    std::uint32_t kv_tier0_blocks = 0;
    std::uint32_t kv_tier1_blocks = 0;
    std::uint32_t kv_tier2_blocks = 0;
    std::uint64_t hiradix_ram_hits = 0;
    std::uint64_t hiradix_disk_hits = 0;
    std::uint64_t pooled_kv_tokens = 0;
    std::uint64_t disk_free_bytes = 0;
    std::uint64_t disk_cache_budget_bytes = 0;
    /// Effective model storage root and its free space (models-dir, not KV cache dir).
    std::string models_dir;
    std::uint64_t models_disk_free_bytes = 0;
    /// False when tiered KV forced the Radix prefix cache off.
    bool radix_enabled = false;
    bool vision = false;
    bool thinking = false;
    bool thinking_default = false;
    bool offload_active = false;
    std::uint32_t offload_gpu_layers = 0;
    std::uint32_t offload_total_layers = 0;
    double offload_ram_weights_mb = 0.0;
    bool offload_moe_hybrid = false;
    std::uint32_t offload_gpu_experts = 0;
    std::uint32_t offload_total_experts = 0;
    double offload_hot_hit_rate = 0.0;
    std::uint64_t offload_hot_migrations = 0;
    double offload_ram_expert_mb = 0.0;
    std::string vision_model;
    std::string vision_backend;
    double vision_encode_ms = 0.0;
    double vision_peak_mb = 0.0;
    std::uint64_t kv_disk_read_bytes = 0;
    std::uint64_t kv_swaps_out = 0;
    std::uint64_t kv_swaps_in = 0;

    std::uint64_t radix_cached_blocks = 0;
    std::uint64_t radix_prefix_hits = 0;
    std::uint64_t radix_tokens_reused = 0;
    std::uint64_t radix_evictions = 0;

    std::uint64_t scheduler_steps = 0;
    std::uint64_t decode_steps = 0;
    std::uint32_t prefill_slots = 0;
    std::uint32_t decode_slots = 0;
    std::uint64_t delay_hit_waits = 0;
    std::uint64_t delay_hit_attaches = 0;
    std::uint64_t delay_hit_reused_tokens = 0;
    std::uint64_t shadow_prefills_started = 0;
    std::uint64_t shadow_prefills_completed = 0;
    std::uint64_t shadow_prefills_aborted = 0;
    double spec_mean_accepted = 0.0;
    double spec_acceptance = 0.0;
    std::uint64_t speculative_drafted_tokens = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    double mean_accept_len = 0.0;
    std::uint64_t ngram_spec_rounds = 0;

    // Rolling figures from the most recently completed request.
    double last_ttft_ms = 0.0;
    double last_tok_s = 0.0;
    double last_achieved_bw_gbps = 0.0;
    double last_eta_bw = 0.0;
    /// Decode speed of requests currently streaming (0 when idle).
    double live_tok_s = 0.0;
    /// True when the server requires an API key on /v1/*.
    bool auth_required = false;
    /// single_node | hetero_pp_active | degraded_local (from the cluster snapshot).
    std::string cluster_mode = "single_node";
    std::uint32_t gpu_count = 0;
    std::vector<udf::core::GpuDeviceInfo> gpus;
    udf::backends::MultiGpuTelemetry multi_gpu;
};

/// Flat compatibility snapshot (the original /health body).
[[nodiscard]] std::string build_health_json(const SystemTelemetry& t);

/// Nested snapshot for the dashboard: device / memory / kv / radix / scheduler / perf.
[[nodiscard]] std::string build_telemetry_json(const SystemTelemetry& t);

/// Aggregated + per-card hardware descriptor for `GET /v1/system/hardware`.
[[nodiscard]] std::string build_hardware_json(const udf::core::AdvisorHardware& hw,
                                              std::uint64_t usable_ram_bytes);

/// The embedded single-file dashboard (gzip-9 compressed bytes and decoded HTML).
[[nodiscard]] const char* ui_index_html();
[[nodiscard]] std::size_t ui_index_html_size();
[[nodiscard]] const char* ui_index_html_gzip();
[[nodiscard]] std::size_t ui_index_html_gzip_size();

/// True when an `Accept-Encoding` header permits a gzip response.
[[nodiscard]] bool accepts_gzip_encoding(std::string_view accept_encoding);

/// HTTP response for `/` and `/index.html`: precompressed gzip when accepted, plain
/// HTML otherwise. Both carry `Content-Type: text/html; charset=utf-8`.
[[nodiscard]] std::string build_ui_html_response(std::string_view accept_encoding,
                                                 bool keep_alive);

/// Structural sanity check used by the integration test: doctype, both tabs, the
/// endpoints the page calls, and no external network references.
[[nodiscard]] bool ui_html_looks_valid(std::string* why = nullptr);

}  // namespace weft
