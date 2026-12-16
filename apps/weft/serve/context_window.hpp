#pragma once

// Chooses the context window a model is actually served with.
//
// `max_seq_len` used to be a hard-coded 2048, which wasted every long-context model
// and silently throttled agent workloads. The plan below keeps an explicit request
// (CLI flag or `POST /v1/models/load`) verbatim, and otherwise derives the largest
// safe window from the model's native limit and the KV bytes the device can hold.

#include <cstdint>
#include <string>
#include <vector>

#include "udf/core/gguf_model.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/paged_kv_layout.hpp"

namespace weft {

/// One concrete parameter adjustment made while planning a load. Surfaced verbatim by
/// `/v1/models/load`, `/health` and telemetry so no clamp or fallback is silent.
struct LoadAdjustment {
    std::string field;
    std::string requested;
    std::string effective;
    std::string reason_code;
    std::string detail;
};

[[nodiscard]] std::string load_adjustments_json(const std::vector<LoadAdjustment>& adjustments);

struct ContextWindowPlan {
    /// Window the engine, scheduler, KV pool and protocol layer all use.
    std::uint32_t max_seq_len = 2048;
    /// Effective model ceiling for this load (native unless RoPE extension is active).
    std::uint32_t model_max_context = 2048;
    /// Original `max_position_embeddings` before any runtime RoPE extension.
    std::uint32_t native_max_seq_len = 2048;
    /// Explicit caller request (0 when auto).
    std::uint32_t requested_max_seq_len = 0;
    /// True when the value came from the budget heuristic rather than the caller.
    bool auto_selected = false;
    /// True when the load extended RoPE beyond the model's native context ceiling.
    bool rope_extended = false;
    /// Tier-0 KV block cap actually handed to the session (0 = full residency).
    std::uint32_t kv_tier0_blocks = 0;
    std::vector<LoadAdjustment> adjustments;
};

/// Bytes of KV state per cached token: two tensors (K and V), every layer.
/// `kv_quant` selects FP16 or the aligned Q8_0 block layout.
[[nodiscard]] std::uint64_t kv_bytes_per_token(const udf::core::ModelConfig& cfg,
                                               udf::core::KvCacheQuant kv_quant =
                                                   udf::core::KvCacheQuant::Fp16) noexcept;

/// `requested` of 0 means "auto". `device_budget_bytes` is the safe VRAM / unified
/// wired limit (0 when unknown); `weight_bytes` is the resident weight footprint.
/// With `tiered` the overflow spills to RAM/SSD, so the RAM budget may extend the
/// window as well.
/// Default Tier-2 directory used when tiered KV is enabled without an explicit
/// `kv_cache_dir`: `$XDG_CACHE_HOME/weft/kv` or `~/.cache/weft/kv`.
[[nodiscard]] std::string default_kv_cache_dir();

[[nodiscard]] ContextWindowPlan plan_context_window(const udf::core::ModelConfig& cfg,
                                                    std::uint32_t requested,
                                                    std::uint64_t device_budget_bytes,
                                                    std::uint64_t weight_bytes,
                                                    bool tiered,
                                                    std::uint64_t ram_kv_budget_bytes,
                                                    std::uint32_t max_seqs,
                                                    udf::core::KvCacheQuant kv_quant =
                                                        udf::core::KvCacheQuant::Fp16,
                                                    std::uint32_t native_max_seq_len = 0,
                                                    std::uint32_t kv_tier0_blocks_cap = 0);

/// Measured per-layer GGUF footprint (weights + float norms) used for joint
/// VRAM + Host-RAM offload planning.
struct GgufWeightLayout {
    std::vector<std::uint64_t> layer_bytes;
    /// Raw 3-D expert tensor bytes per layer (0 for dense); GGUF MoE hybrid keeps
    /// only a VRAM hot-slot subset of these and streams the rest from host RAM.
    std::vector<std::uint64_t> layer_expert_bytes;
    std::uint64_t embed_bytes = 0;
    std::uint64_t lm_head_bytes = 0;
    std::uint64_t final_norm_bytes = 0;
    std::uint64_t total_bytes = 0;
    bool tied_lm_head = false;
};

[[nodiscard]] GgufWeightLayout gguf_weight_layout(const udf::core::GgufModelLoader& loader);

struct GgufOffloadPlan {
    bool feasible = true;
    bool hybrid = false;
    bool gpu_lm_head = false;
    bool moe_hybrid = false;
    std::uint32_t gpu_layers = 0;
    std::uint32_t hot_expert_slots = 0;
    std::uint64_t host_expert_bytes = 0;
    std::uint32_t total_layers = 0;
    std::uint32_t max_seq_len = 2048;
    bool auto_selected = true;
    std::uint64_t device_budget_bytes = 0;
    std::uint64_t host_ram_budget_bytes = 0;
    std::uint64_t gpu_weights_bytes = 0;
    std::uint64_t host_weights_bytes = 0;
    std::uint64_t gpu_kv_bytes = 0;
    std::uint64_t host_kv_bytes = 0;
    /// Context-First planner outputs: Tier-0 active KV block cap and pooled three-tier tokens.
    std::uint32_t kv_tier0_blocks = 0;
    std::uint64_t pooled_kv_tokens = 0;
    std::uint32_t requested_max_seq_len = 0;
    std::uint32_t model_max_context = 0;
    std::uint32_t native_max_seq_len = 0;
    bool rope_extended = false;
    std::vector<LoadAdjustment> adjustments;
    std::string error;
};

/// Joint VRAM + Host-RAM planner for dense GGUF. Keeps the legacy full-GPU path
/// (and its context window) when all weights + fixed overhead + 256 MiB reserve fit.
[[nodiscard]] GgufOffloadPlan plan_gguf_offload(
    const udf::core::ModelConfig& cfg, const GgufWeightLayout& layout,
    std::uint32_t requested_max_seq_len, std::uint64_t device_budget_bytes,
    std::uint64_t host_ram_total_bytes, std::uint64_t host_ram_available_bytes,
    bool kv_tiered, std::uint64_t ram_kv_budget_bytes, std::uint32_t max_seqs,
    std::uint32_t max_batch_tokens, std::int32_t requested_gpu_layers,
    udf::core::KvCacheQuant kv_quant = udf::core::KvCacheQuant::Fp16,
    std::uint32_t kv_tier0_blocks_cap = 0,
    std::uint32_t requested_hot_experts = 0,
    std::uint32_t native_max_seq_len = 0);

}  // namespace weft
