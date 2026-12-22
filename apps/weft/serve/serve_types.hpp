#pragma once

// Shared state types for the serve runtime: the inbound/outbound hand-off between the
// HTTP reactor and the engine thread, plus the per-request streaming record.

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "serve/context_window.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/multi_gpu_topology.hpp"
#include "udf/core/scheduler.hpp"
#include "udf/core/tokenizer.hpp"

namespace weft {

enum class InboundCmdKind : std::uint8_t {
    Enqueue = 0,
    Abort = 1,
    ToolHint = 2,
};

struct ServeInboundCmd {
    InboundCmdKind kind = InboundCmdKind::Enqueue;
    std::uint32_t pool_slot = 0;
    std::uint64_t request_id = 0;
    std::uint32_t aux = 0;
};

struct InboundPayloadSlot {
    std::atomic<bool> in_use{false};
    udf::core::ScheduledRequestSpec spec;
    std::vector<udf::core::DeterministicDraftRule> deterministic_drafts;
};

struct ServeOutboundEv {
    udf::core::StepEventKind kind = udf::core::StepEventKind::Token;
    std::uint64_t request_id = 0;
    std::int32_t token_id = -1;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t prefix_cached_tokens = 0;
    std::uint32_t generated_tokens = 0;
    bool stopped_by_eos = false;
    bool thinking_clamped = false;
    char error_msg[96]{};
};

/// Health/telemetry snapshot written by the engine thread, read by the HTTP thread.
struct HealthSnapshot {
    std::mutex mu;
    std::string backend;
    std::string model;
    std::string chat_template;
    std::string kv_quant = "fp16";
    std::string device_name;
    std::string device_kind;
    double device_bw_gbps = 0.0;
    double active_step_mb = 0.0;
    double last_ttft_ms = 0.0;
    double last_tok_s = 0.0;
    double last_achieved_bw_gbps = 0.0;
    double last_eta_bw = 0.0;
    std::uint64_t ram_bytes = 0;
    std::uint64_t usable_ram_bytes = 0;
    double vram_used_mb = 0.0;
    double vram_budget_mb = 0.0;
    std::uint32_t kv_blocks_free = 0;
    std::uint32_t kv_blocks_total = 0;
    bool kv_tiering_active = false;
    bool kv_sparse_active = false;
    std::uint32_t max_seq_len = 0;
    std::uint32_t model_max_context = 0;
    std::uint32_t requested_max_seq_len = 0;
    std::uint32_t native_max_seq_len = 0;
    std::uint32_t max_concurrency = 0;
    bool rope_extended = false;
    double ram_kv_budget_mb = 0.0;
    std::uint32_t kv_sparse_topk = 0;
    std::vector<LoadAdjustment> adjustments;
    std::uint32_t kv_tier0_blocks = 0;
    std::uint32_t kv_tier1_blocks = 0;
    std::uint32_t kv_tier2_blocks = 0;
    std::uint64_t hiradix_ram_hits = 0;
    std::uint64_t hiradix_disk_hits = 0;
    std::uint64_t pooled_kv_tokens = 0;
    std::uint64_t disk_free_bytes = 0;
    std::uint64_t disk_cache_budget_bytes = 0;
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
    udf::backends::MultiGpuTelemetry multi_gpu;
    std::vector<udf::core::GpuDeviceInfo> gpu_devices;
    udf::core::SchedulerStats sched;
};

/// One in-flight HTTP request being streamed back to its connection.
struct ActiveHttpConnRequest {
    std::uint64_t request_id = 0;
    std::uint64_t conn_id = 0;
    bool is_chat = false;
    bool stream = false;
    bool keep_alive = true;
    std::uint64_t created_ts = 0;
    double started_ms = 0.0;
    double first_token_ms = 0.0;
    std::uint32_t emitted = 0;
    std::vector<std::string> stop_strings;
    std::size_t max_stop_len = 0;
    udf::core::BpeTokenizer::StreamingDecoder decoder{nullptr, true};
    std::string stop_pending;
    std::string full_text;
    bool aborted = false;
};

}  // namespace weft
