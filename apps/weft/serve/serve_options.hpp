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
    std::uint32_t max_seq_len = 2048;
    std::uint32_t prefill_chunk = 512;
    std::uint32_t threads = 0;
    std::uint64_t vram_budget_bytes = 0;
    udf::core::HeteroModePolicy hetero_mode = udf::core::HeteroModePolicy::Auto;
    std::string kv_cache_dir;
    std::uint64_t ram_kv_budget_bytes = 0;
    udf::core::KvSparseOffloadMode kv_sparse_offload = udf::core::KvSparseOffloadMode::Off;
    std::uint32_t kv_sparse_topk = 64;
    std::uint32_t kv_tier0_blocks = 0;
    bool kv_tier0_blocks_set = false; // explicit cap forces Mode A/B tiering
    bool show_help = false;
};

void print_serve_usage(const char* argv0);
[[nodiscard]] bool parse_serve_cli(int argc, char** argv, ServeCliOptions& opts);

}  // namespace weft
