#include "bench/bench_options.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <sstream>

namespace weft {

namespace {

bool parse_u32_arg(const char* s, std::uint32_t& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    const unsigned long v = std::strtoul(s, &end, 10);
    if (end == s || *end != '\0') return false;
    out = static_cast<std::uint32_t>(v);
    return true;
}

bool parse_double_arg(const char* s, double& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || *end != '\0') return false;
    out = v;
    return true;
}

bool parse_prompt_list(const std::string& s, std::vector<std::uint32_t>& out) {
    out.clear();
    std::istringstream iss(s);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        if (tok.empty()) continue;
        std::uint32_t v = 0;
        if (!parse_u32_arg(tok.c_str(), v) || v == 0U) {
            return false;
        }
        out.push_back(v);
    }
    return !out.empty();
}

bool parse_suite_spec(const std::string& spec, BenchOptions& opts) {
    opts.run_single = false;
    opts.run_agent = false;
    opts.run_concurrent = false;
    opts.run_agent_think_branch = false;
    if (spec == "all") {
        opts.run_single = true;
        opts.run_agent = true;
        opts.run_concurrent = true;
        return true;
    }
    std::istringstream iss(spec);
    std::string tok;
    bool any = false;
    while (std::getline(iss, tok, ',')) {
        if (tok.empty()) continue;
        if (tok == "single") {
            opts.run_single = true;
            any = true;
        } else if (tok == "agent") {
            opts.run_agent = true;
            any = true;
        } else if (tok == "concurrent") {
            opts.run_concurrent = true;
            any = true;
        } else if (tok == "agent-think-branch") {
            opts.run_agent_think_branch = true;
            any = true;
        } else {
            return false;
        }
    }
    return any;
}

} // namespace

void print_bench_usage(const char* argv0) {
    std::cout
        << "Usage: " << argv0 << " [options]\n\n"
        << "Modes:\n"
        << "  Self-hosted (default): pass --model <path> to start an in-process 127.0.0.1:0 server\n"
        << "  External target      : pass --url <http://host:port> to benchmark an OpenAI-compatible server\n\n"
        << "Target & Server Options:\n"
        << "  --model <path|name>          GGUF/model path (self-hosted) or model ID (external)\n"
        << "  --url <http://host:port>     External OpenAI-compatible base URL\n"
        << "  --api-key <key>              Bearer API key for external target\n"
        << "  --backend <mode>             auto | cpu | metal | cuda (default: auto)\n"
        << "  --gpus <spec>                auto | 0 | 0,1 (default: auto)\n"
        << "  --vram-budget <spec>         VRAM budget cap (e.g. 14G)\n"
        << "  --tensor-split <w0,w1,...>   Explicit multi-GPU split weights\n"
        << "  --disable-p2p                Disable GPU peer-to-peer copies\n"
        << "  --kv-type <type>             auto | fp16 | q8_0 | k8v4 | q4_0 (default: auto)\n"
        << "  --kv-tiered                  Enable tiered KV cache (VRAM/RAM/NVMe)\n"
        << "  --kv-cache-dir <dir>         Directory for Tier-2 NVMe KV spill\n"
        << "  --max-seq-len <N>            Maximum context length (0 = auto)\n"
        << "  --max-concurrency <N>        Server concurrency limit (0 = auto >= clients)\n"
        << "  --prefill-chunk <N>          Prefill chunk size (default: 512)\n"
        << "  --gpu-layers <N>             Dense hybrid GPU prefix layers (-1 = auto)\n"
        << "  --threads <N>                CPU thread count (0 = auto)\n"
        << "  --thinking <mode>            auto | on | off (default: off for stable bench)\n"
        << "  --max-thinking-tokens <N>    Thinking token budget (0 = unlimited)\n"
        << "  --profile <json>             Optional hardware profile.json path\n\n"
        << "Suite Options:\n"
        << "  --suite <spec>               all | single | agent | concurrent (comma-separated, default: all)\n"
        << "  --prompt-tokens <list>       Comma-separated prompt token targets (default: 512,4096)\n"
        << "  --gen-tokens <N>             Completion tokens per request (default: 128)\n"
        << "  --agent-prefix-tokens <N>    Shared system/codebase prefix tokens (default: 4096)\n"
        << "  --agent-turns <N>            Number of agent turns (default: 5)\n"
        << "  --clients <N>                Concurrent client threads (default: 4)\n"
        << "  --warmup <N>                 Warmup requests before timing (default: 1)\n\n"
        << "Output & Regression Gate:\n"
        << "  --output <path.json>         Write structured JSON benchmark report\n"
        << "  --compare <baseline.json>    Compare against baseline JSON and exit non-zero on regression\n"
        << "  --max-decode-drop-pct <F>    Max allowed decode tok/s drop %% (default: 3.0)\n"
        << "  --max-ttft-regress-pct <F>   Max allowed TTFT ms increase %% (default: 10.0)\n"
        << "  --require-exact-hash         Fail --compare if output_sha256 differs\n"
        << "  --help                       Show this help message\n";
}

bool is_legacy_bench_invocation(int argc, char** argv) {
    bool saw_probe_verify = false;
    bool saw_new_flag = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--probe-verify" || a == "--steps" || a == "--draft-model") {
            saw_probe_verify = true;
        }
        if (a == "--url" || a == "--suite" || a == "--prompt-tokens" || a == "--gen-tokens" ||
            a == "--agent-prefix-tokens" || a == "--agent-turns" || a == "--clients" ||
            a == "--warmup" || a == "--output" || a == "--compare" ||
            a == "--max-decode-drop-pct" || a == "--max-ttft-regress-pct" ||
            a == "--require-exact-hash" || a == "--gpus" || a == "--tensor-split" ||
            a == "--kv-type" || a == "--kv-tiered" || a == "--kv-cache-dir" ||
            a == "--max-seq-len" || a == "--thinking" || a == "--max-thinking-tokens") {
            saw_new_flag = true;
        }
    }
    if (saw_probe_verify) return true;
    if (saw_new_flag) return false;
    // Empty `weft bench` stays hardware checkup for backward compatibility.
    return argc <= 1;
}

bool parse_bench_cli(int argc, char** argv, BenchOptions& opts, std::string& err) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                err = std::string("Missing value for ") + name;
                return nullptr;
            }
            return argv[++i];
        };

        if (a == "--help" || a == "-h") {
            opts.show_help = true;
            return true;
        }
        if (a == "--url") {
            const char* v = need_val("--url"); if (!v) return false;
            opts.url = v; continue;
        }
        if (a == "--model") {
            const char* v = need_val("--model"); if (!v) return false;
            opts.model = v; continue;
        }
        if (a == "--api-key") {
            const char* v = need_val("--api-key"); if (!v) return false;
            opts.api_key = v; continue;
        }
        if (a == "--backend") {
            const char* v = need_val("--backend"); if (!v) return false;
            opts.backend = v; continue;
        }
        if (a == "--profile") {
            const char* v = need_val("--profile"); if (!v) return false;
            opts.profile_path = v; continue;
        }
        if (a == "--gpus") {
            const char* v = need_val("--gpus"); if (!v) return false;
            opts.gpus = v; continue;
        }
        if (a == "--vram-budget") {
            const char* v = need_val("--vram-budget"); if (!v) return false;
            opts.vram_budget = v; continue;
        }
        if (a == "--tensor-split") {
            const char* v = need_val("--tensor-split"); if (!v) return false;
            opts.tensor_split = v; continue;
        }
        if (a == "--disable-p2p") {
            opts.disable_p2p = true; continue;
        }
        if (a == "--kv-type") {
            const char* v = need_val("--kv-type"); if (!v) return false;
            opts.kv_type = v; continue;
        }
        if (a == "--kv-tiered") {
            opts.kv_tiered = true; continue;
        }
        if (a == "--kv-cache-dir") {
            const char* v = need_val("--kv-cache-dir"); if (!v) return false;
            opts.kv_cache_dir = v; continue;
        }
        if (a == "--max-seq-len") {
            const char* v = need_val("--max-seq-len"); if (!v) return false;
            if (!parse_u32_arg(v, opts.max_seq_len)) {
                err = "Invalid --max-seq-len value"; return false;
            }
            opts.max_seq_len_set = true;
            continue;
        }
        if (a == "--max-concurrency") {
            const char* v = need_val("--max-concurrency"); if (!v) return false;
            if (!parse_u32_arg(v, opts.max_concurrency)) {
                err = "Invalid --max-concurrency value"; return false;
            }
            continue;
        }
        if (a == "--prefill-chunk") {
            const char* v = need_val("--prefill-chunk"); if (!v) return false;
            if (!parse_u32_arg(v, opts.prefill_chunk) || opts.prefill_chunk == 0U) {
                err = "Invalid --prefill-chunk value"; return false;
            }
            continue;
        }
        if (a == "--gpu-layers") {
            const char* v = need_val("--gpu-layers"); if (!v) return false;
            opts.gpu_layers = static_cast<std::int32_t>(std::strtol(v, nullptr, 10));
            continue;
        }
        if (a == "--threads") {
            const char* v = need_val("--threads"); if (!v) return false;
            if (!parse_u32_arg(v, opts.threads)) {
                err = "Invalid --threads value"; return false;
            }
            continue;
        }
        if (a == "--thinking") {
            const char* v = need_val("--thinking"); if (!v) return false;
            opts.thinking_mode = v; continue;
        }
        if (a == "--max-thinking-tokens") {
            const char* v = need_val("--max-thinking-tokens"); if (!v) return false;
            if (!parse_u32_arg(v, opts.max_thinking_tokens)) {
                err = "Invalid --max-thinking-tokens value"; return false;
            }
            continue;
        }
        if (a == "--suite") {
            const char* v = need_val("--suite"); if (!v) return false;
            opts.suite = v;
            if (!parse_suite_spec(opts.suite, opts)) {
                err = "Invalid --suite value: " + opts.suite;
                return false;
            }
            continue;
        }
        if (a == "--prompt-tokens") {
            const char* v = need_val("--prompt-tokens"); if (!v) return false;
            if (!parse_prompt_list(v, opts.prompt_tokens)) {
                err = "Invalid --prompt-tokens list"; return false;
            }
            continue;
        }
        if (a == "--gen-tokens") {
            const char* v = need_val("--gen-tokens"); if (!v) return false;
            if (!parse_u32_arg(v, opts.gen_tokens) || opts.gen_tokens == 0U) {
                err = "Invalid --gen-tokens value"; return false;
            }
            continue;
        }
        if (a == "--agent-prefix-tokens") {
            const char* v = need_val("--agent-prefix-tokens"); if (!v) return false;
            if (!parse_u32_arg(v, opts.agent_prefix_tokens) || opts.agent_prefix_tokens == 0U) {
                err = "Invalid --agent-prefix-tokens value"; return false;
            }
            continue;
        }
        if (a == "--agent-turns") {
            const char* v = need_val("--agent-turns"); if (!v) return false;
            if (!parse_u32_arg(v, opts.agent_turns) || opts.agent_turns == 0U) {
                err = "Invalid --agent-turns value"; return false;
            }
            continue;
        }
        if (a == "--clients") {
            const char* v = need_val("--clients"); if (!v) return false;
            if (!parse_u32_arg(v, opts.clients) || opts.clients == 0U) {
                err = "Invalid --clients value"; return false;
            }
            continue;
        }
        if (a == "--warmup") {
            const char* v = need_val("--warmup"); if (!v) return false;
            if (!parse_u32_arg(v, opts.warmup)) {
                err = "Invalid --warmup value"; return false;
            }
            continue;
        }
        if (a == "--output") {
            const char* v = need_val("--output"); if (!v) return false;
            opts.output_path = v; continue;
        }
        if (a == "--compare") {
            const char* v = need_val("--compare"); if (!v) return false;
            opts.compare_path = v; continue;
        }
        if (a == "--max-decode-drop-pct") {
            const char* v = need_val("--max-decode-drop-pct"); if (!v) return false;
            if (!parse_double_arg(v, opts.max_decode_drop_pct) || opts.max_decode_drop_pct < 0.0) {
                err = "Invalid --max-decode-drop-pct value"; return false;
            }
            continue;
        }
        if (a == "--max-ttft-regress-pct") {
            const char* v = need_val("--max-ttft-regress-pct"); if (!v) return false;
            if (!parse_double_arg(v, opts.max_ttft_regress_pct) || opts.max_ttft_regress_pct < 0.0) {
                err = "Invalid --max-ttft-regress-pct value"; return false;
            }
            continue;
        }
        if (a == "--require-exact-hash") {
            opts.require_exact_hash = true; continue;
        }
        err = "Unknown argument: " + a;
        return false;
    }

    if (opts.url.empty() && opts.model.empty()) {
        err = "Either --model <path> (self-hosted) or --url <http://host:port> (external) is required";
        return false;
    }
    return true;
}

} // namespace weft
