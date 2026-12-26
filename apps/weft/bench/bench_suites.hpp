#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "bench/bench_http.hpp"
#include "bench/bench_options.hpp"

namespace weft {

struct BenchSingleResult {
    std::uint32_t target_prompt_tokens = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t completion_tokens = 0;
    std::uint32_t cached_tokens = 0;
    double ttft_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    double total_ms = 0.0;
    std::string output_sha256;
    std::string error;
};

struct BenchAgentTurnResult {
    std::uint32_t turn_idx = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t cached_tokens = 0;
    std::uint32_t completion_tokens = 0;
    double ttft_ms = 0.0;
    double decode_tok_s = 0.0;
    double total_ms = 0.0;
    std::string output_sha256;
    std::string error;
};

struct BenchAgentResult {
    std::uint32_t prefix_tokens = 0;
    double ttft_speedup = 1.0;
    std::vector<BenchAgentTurnResult> turns;
};

struct BenchConcurrentResult {
    std::uint32_t clients = 0;
    std::uint32_t requests_ok = 0;
    std::uint32_t errors = 0;
    std::uint64_t total_completion_tokens = 0;
    double wall_ms = 0.0;
    double agg_decode_tok_s = 0.0;
    double ttft_p50_ms = 0.0;
    double ttft_p95_ms = 0.0;
    double tpot_p50_ms = 0.0;
    double tpot_p95_ms = 0.0;
};

struct BenchThinkBranchTurnResult {
    std::uint32_t turn_idx = 0;
    std::uint32_t clients = 0;
    std::uint32_t ok = 0;
    std::uint32_t avg_prompt_tokens = 0;
    std::uint32_t avg_cached_tokens = 0;
    double ttft_p50_ms = 0.0;
    double ttft_p95_ms = 0.0;
    double agg_decode_tok_s = 0.0;
    std::string combined_sha256;
};

struct BenchThinkBranchResult {
    std::uint32_t prefix_tokens = 0;
    std::uint32_t clients = 0;
    double ttft_speedup = 1.0;
    std::vector<BenchThinkBranchTurnResult> turns;
};

struct BenchHardwareInfo {
    std::string backend;
    double host_stream_bw_gbps = 0.0;
    double cpu_w4a8_bw_gbps = 0.0;
    double gpu_vram_bw_gbps = 0.0;
};

struct BenchReport {
    int schema_version = 1;
    std::string weft_version;
    std::string mode; // "self-hosted" | "external"
    std::string model_id;
    std::string target_url;
    BenchHardwareInfo hardware;
    std::string gpus;
    std::string vram_budget;
    std::string kv_type;
    bool kv_tiered = false;
    std::uint32_t gen_tokens = 0;
    std::uint32_t agent_prefix_tokens = 0;
    std::uint32_t agent_turns = 0;
    std::uint32_t clients = 0;
    std::uint32_t warmup = 0;
    std::string planner_summary;

    bool has_single = false;
    std::vector<BenchSingleResult> single;
    bool has_agent = false;
    BenchAgentResult agent;
    bool has_concurrent = false;
    BenchConcurrentResult concurrent;
    bool has_think_branch = false;
    BenchThinkBranchResult think_branch;
};

/// Generates deterministic code-like text approximately matching `approx_tokens`.
[[nodiscard]] std::string make_deterministic_code_corpus(std::uint32_t approx_tokens,
                                                         std::uint32_t seed);

/// Computes lowercase hex SHA-256 of `s` using `udf::core::sha256`.
[[nodiscard]] std::string bench_sha256_hex(const std::string& s);

/// Runs configured suites (`single`, `agent`, `concurrent`) against `base`.
[[nodiscard]] bool run_bench_suites(const ParsedHttpUrl& base,
                                    const std::string& model_id,
                                    const BenchOptions& opts,
                                    BenchReport& report,
                                    std::string& err);

/// Formats a clean Markdown summary table for terminal output.
[[nodiscard]] std::string format_bench_markdown(const BenchReport& report);

/// Serializes `report` to structured JSON (schema_version: 1).
[[nodiscard]] std::string serialize_bench_json(const BenchReport& report);

/// Loads a baseline JSON report and checks regression gates.
/// Prints a PASS/FAIL Markdown comparison table to `out_table`.
/// Returns true iff all checks pass.
[[nodiscard]] bool compare_bench_reports(const BenchReport& current,
                                         const std::string& baseline_json,
                                         double max_decode_drop_pct,
                                         double max_ttft_regress_pct,
                                         bool require_exact_hash,
                                         std::string& out_table,
                                         std::string& err);

} // namespace weft
