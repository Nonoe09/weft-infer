#pragma once

// `weft serve` command line: options plus their parser.
//
// Kept separate from cmd_serve.cpp so the entry point stays a thin forwarder and the
// options can be reused by tests that drive the server in-process.

#include <cstdint>
#include <string>

#include "speculative_support.hpp"
#include "udf/core/hetero_planner.hpp"
#include "udf/core/kv_tier_manager.hpp"

namespace weft {

struct ServeCliOptions {
    SpeculativeOptions speculative;
    std::string model_dir;
    /// Optional companion vision encoder (mmproj GGUF); auto-detected when empty.
    std::string mmproj_path;
    /// Root directory that `/v1/models/load` may resolve model directories under.
    std::string models_dir;
    std::string served_model_name;
    std::string host = "127.0.0.1";
    /// Bearer / x-api-key value required on /v1/* when non-empty.
    std::string api_key;
    std::uint16_t port = 8080;
    std::string profile_path;
    std::string backend = "auto";
    bool enable_cuda_graphs = true;
    bool enable_radix_cache = true;
    std::uint32_t max_concurrency = 8;
    /// Requested context window. 0 (or `max_seq_len_set == false`) means "auto":
    /// `plan_context_window` derives the largest safe window from the model's native
    /// limit and the device KV budget.
    std::uint32_t max_seq_len = 0;
    bool max_seq_len_set = false;
    std::uint32_t prefill_chunk = 512;
    /// KV cache storage precision: "auto" | "fp16" | "q8_0".
    std::string kv_type = "auto";
    udf::core::KvCacheQuant kv_quant = udf::core::KvCacheQuant::Fp16;
    std::uint32_t threads = 0;
    std::uint64_t vram_budget_bytes = 0;
    /// Multi-GPU policy: `--gpus <auto|0,1|0>`, `--tensor-split <w0,w1,...>`, `--disable-p2p`.
    std::string gpus = "auto";
    std::string tensor_split;
    bool disable_p2p = false;
    /// GGUF dense hybrid offload: -1 = auto (full GPU when it fits), 0..L = explicit GPU layers.
    std::int32_t gpu_layers = -1;
    /// GGUF MoE joint-planner result (all attention layers GPU + hot expert slots).
    bool gguf_moe_hybrid = false;
    std::uint32_t hot_expert_slots = 0;
    bool hot_expert_slots_set = false;
    udf::core::HeteroModePolicy hetero_mode = udf::core::HeteroModePolicy::Auto;
    std::string kv_cache_dir;
    std::uint64_t ram_kv_budget_bytes = 0;
    udf::core::KvSparseOffloadMode kv_sparse_offload = udf::core::KvSparseOffloadMode::Off;
    std::uint32_t kv_sparse_topk = 64;
    std::uint32_t kv_tier0_blocks = 0;
    bool kv_tier0_blocks_set = false; // explicit cap forces Mode A/B tiering
    /// Tiered KV (VRAM pin + RAM/SSD spill). On CUDA this keeps the Radix prefix cache
    /// active as HiRadix (global block IDs); non-CUDA backends still disable Radix.
    bool kv_tiered = false;
    /// Explicit opt-in to extend RoPE beyond the model's native ceiling (YaRN/linear).
    bool allow_extended_context = false;
    /// RoPE scaling method used when extending: auto (yarn) | yarn | linear | off.
    std::string rope_scaling = "yarn";
    /// Default thinking mode for this load: auto | on | off. `off` injects an empty
    /// think block on reasoning models unless a request explicitly overrides it.
    std::string thinking_mode = "auto";
    /// Default thinking token budget across requests (0 = unlimited).
    std::uint32_t max_thinking_tokens = 0;
    bool show_help = false;
};

void print_serve_usage(const char* argv0);
[[nodiscard]] bool parse_serve_cli(int argc, char** argv, ServeCliOptions& opts);

}  // namespace weft
