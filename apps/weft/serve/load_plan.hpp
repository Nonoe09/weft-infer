#pragma once

// Shared load-option preparation and model planning for `weft serve`.
//
// Both `LoadedModelRuntime::create` and the synchronous `/v1/models/load` receipt use
// these helpers so the decision returned to clients matches what the worker applies.

#include <cstdint>
#include <string>
#include <vector>

#include "serve/context_window.hpp"
#include "serve/serve_options.hpp"

namespace weft {

struct PreparedLoad {
    bool cuda_backend = false;
    udf::core::KvCacheQuant kv_quant = udf::core::KvCacheQuant::Fp16;
    std::uint64_t device_budget_bytes = 0;
    std::uint32_t engine_max_seqs = 1;
    bool tiered_active = false;
    std::vector<int> gpu_device_indices;
    std::vector<double> gpu_tensor_split;
    bool disable_p2p = false;
    std::vector<LoadAdjustment> adjustments;
};

struct ModelLoadSpec {
    bool is_gguf = false;
    udf::core::ModelConfig base_cfg;
    GgufWeightLayout layout;
    std::uint64_t weight_bytes = 0;
    std::uint64_t host_total_bytes = 0;
    std::uint64_t host_available_bytes = 0;
};

struct ModelLoadPlanResult {
    bool ok = true;
    bool hybrid = false;
    bool moe_hybrid = false;
    bool gpu_lm_head = false;
    std::int32_t gpu_layers = -1;
    std::uint32_t hot_expert_slots = 0;
    std::uint64_t gpu_weights_bytes = 0;
    std::uint64_t host_weights_bytes = 0;
    std::uint64_t host_kv_bytes = 0;
    udf::core::ModelConfig final_cfg;
    ContextWindowPlan context;
    std::string error;
};

struct LoadReceipt {
    bool ok = false;
    std::string error;
    std::string backend;
    std::uint32_t requested_max_seq_len = 0;
    std::uint32_t effective_max_seq_len = 0;
    std::uint32_t model_native_max_seq_len = 0;
    std::uint32_t max_concurrency = 1;
    std::string kv_quant = "fp16";
    bool kv_tiered = false;
    bool rope_extended = false;
    std::string thinking_mode = "auto";
    bool thinking_default = false;
    std::uint32_t kv_tier0_blocks = 0;
    std::uint64_t effective_vram_budget_bytes = 0;
    std::vector<LoadAdjustment> adjustments;
};

/// Validates and resolves per-load options: KV quant, device budget, sparse conflicts,
/// radix adjustments, and the real engine sequence slot count (no hidden +1 slot when
/// concurrency is already a CUDA Graph bucket).
/// `reclaimed_device_bytes` is only used by the pre-load receipt: the currently served
/// runtime is destroyed before the new model allocates, so its GPU bytes return to the
/// live safe working set estimate.
[[nodiscard]] bool prepare_load_options(ServeCliOptions& opts, PreparedLoad& out,
                                        std::string& err,
                                        std::uint64_t reclaimed_device_bytes = 0);

/// Probes host RAM with the same sys-probe + profile fallback used at load time.
void probe_host_memory_for_load(const ServeCliOptions& opts, std::uint64_t& total_bytes,
                                std::uint64_t& available_bytes);

/// Plans context, offload placement, RoPE extension and all user-visible adjustments.
[[nodiscard]] ModelLoadPlanResult plan_model_load(const ServeCliOptions& opts,
                                                  const PreparedLoad& prepared,
                                                  const ModelLoadSpec& spec);

/// Synchronous metadata-only receipt for the 202 response of `POST /v1/models/load`.
[[nodiscard]] LoadReceipt preview_load_receipt(const ServeCliOptions& opts,
                                               const std::string& model_dir,
                                               std::uint64_t reclaimed_device_bytes = 0);

}  // namespace weft
