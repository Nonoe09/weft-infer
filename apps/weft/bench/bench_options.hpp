#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace weft {

struct BenchOptions {
    // Target selection: external `--url` or self-hosted in-process `weft serve`.
    std::string url;
    std::string model;
    std::string api_key;

    // Self-hosted server options (forwarded to ServeCliOptions).
    std::string backend = "auto";
    std::string profile_path;
    std::string gpus = "auto";
    std::string vram_budget;
    std::string tensor_split;
    bool disable_p2p = false;
    std::string kv_type = "auto";
    bool kv_tiered = false;
    std::string kv_cache_dir;
    std::uint32_t max_seq_len = 0;
    bool max_seq_len_set = false;
    std::uint32_t max_concurrency = 0;
    std::uint32_t prefill_chunk = 512;
    std::int32_t gpu_layers = -1;
    std::uint32_t threads = 0;
    std::string thinking_mode = "off";
    std::uint32_t max_thinking_tokens = 0;

    // Suite selection & parameters.
    bool run_single = true;
    bool run_agent = true;
    bool run_concurrent = true;
    bool run_agent_think_branch = false;
    std::string suite = "all";
    std::vector<std::uint32_t> prompt_tokens = {512U, 4096U};
    std::uint32_t gen_tokens = 128U;
    std::uint32_t agent_prefix_tokens = 4096U;
    std::uint32_t agent_turns = 5U;
    std::uint32_t clients = 4U;
    std::uint32_t warmup = 1U;

    // Output & regression gate.
    std::string output_path;
    std::string compare_path;
    double max_decode_drop_pct = 3.0;
    double max_ttft_regress_pct = 10.0;
    bool require_exact_hash = false;

    bool show_help = false;
};

void print_bench_usage(const char* argv0);
[[nodiscard]] bool parse_bench_cli(int argc, char** argv, BenchOptions& opts, std::string& err);

/// True when the invocation targets the legacy hardware-probe / safetensors `--probe-verify`
/// path rather than the standardized HTTP/SSE suite runner.
[[nodiscard]] bool is_legacy_bench_invocation(int argc, char** argv);

} // namespace weft
