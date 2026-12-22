#include "serve/serve_options.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iostream>

#include "udf/core/multi_gpu_topology.hpp"
#include "weft_commands.hpp"

namespace weft {

namespace {

bool read_api_key_file(const std::string& path, std::string& out) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::string line;
    while (std::getline(in, line)) {
        const auto begin = line.find_first_not_of(" \t\r\n");
        if (begin == std::string::npos) continue;
        const auto end = line.find_last_not_of(" \t\r\n");
        out = line.substr(begin, end - begin + 1);
        return !out.empty();
    }
    return false;
}

}  // namespace

void print_serve_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [--model <hf_model_dir>] [options]\n"
              << speculative_usage
              << "  --model <dir>         HuggingFace model directory (optional: start empty, load later)\n"
              << "  --mmproj <path>       Vision projector GGUF for VL models (auto-detected if omitted)\n"
              << "  --models-dir <dir>    Root allowed for /v1/models/load (default: --model's parent)\n"
              << "  --served-model-name <n> Model ID reported in /v1/models (default: dir name)\n"
              << "  --host <ip>           Listen address (default: 127.0.0.1)\n"
              << "  --api-key <key>       Require Bearer/x-api-key on /v1/* (env: WEFT_API_KEY)\n"
              << "  --api-key-file <path> Read the API key from the first non-empty line of a file\n"
              << "  --port <N>            Listen port (default: 8080)\n"
              << "  --max-concurrency <N> Max concurrent sequences 1..16 (default: 8)\n"
              << "  --max-seq-len <N>     Max KV tokens per sequence (default: auto from VRAM)\n"
              << "  --kv-tiered           Tier-0 VRAM pin + RAM/SSD spill KV (HiRadix on CUDA)\n"
              << "  --allow-extended-context  Allow context beyond the native RoPE ceiling\n"
              << "  --rope-scaling <mode> RoPE extension: auto | yarn | linear | off (default: yarn)\n"
              << "  --thinking <mode>     Default thinking mode: auto | on | off (default: auto)\n"
              << "  --max-thinking-tokens <N>  Thinking token budget before auto-close </think> (0=unlimited)\n"
              << "  --prefill-chunk <N>   Interleaved chunk size (default: 512)\n"
              << "  --kv-type <type>     KV precision: auto | fp16 | q8_0 | k8v4 | q4_0 (default: auto)\n"
              << "  --backend <mode>      auto | cpu | metal | cuda (default: auto)\n"
              << "  --profile <json>      Optional profile.json (auto-probes & caches if omitted)\n"
              << "  --vram-budget <spec>  Hard GPU/unified memory ceiling (e.g. 6144MiB, 8G)\n"
              << "  --gpus <auto|0,1|0>   Select CUDA GPUs (auto filters sm < 75 or < 2GiB free)\n"
              << "  --tensor-split <w...> Comma-separated positive split weights across selected GPUs\n"
              << "  --disable-p2p         Force PinnedStaging host bounce links instead of GPU P2P\n"
              << "  --gpu-layers <N>      GGUF hybrid offload GPU layers (default: auto)\n"
              << "  --hetero-mode <mode>  auto | cpu_cold | pcie_only\n"
              << "  --kv-cache-dir <path> NVMe/SSD Tier-2 cold KV cache directory\n"
              << "  --ram-kv-budget <spec> Host RAM KV cache ceiling\n"
              << "  --kv-sparse-offload <m> off | int8\n"
              << "  --kv-sparse-topk <K>  Mode B cold Top-K block budget (default: 64)\n"
              << "  --kv-tier0-blocks <N> Cap Tier-0 KV blocks (forces Mode A/B tiering)\n"
              << "  --threads <N>         Override CPU thread count\n"
              << "  --no-cuda-graph       Disable bucketed CUDA Graph capture/replay\n"
              << "  --no-radix-cache      Disable immutable Block=16 Radix prefix tree\n"
              << "  --help                Show this help message\n";
}

bool parse_serve_cli(int argc, char** argv, ServeCliOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const int spec_arg = parse_speculative_option(i, argc, argv, opts.speculative);
        if (spec_arg < 0) return false;
        if (spec_arg > 0) continue;
        if (arg == "--help" || arg == "-h") { opts.show_help = true; return true; }
        if (arg == "--no-cuda-graph") { opts.enable_cuda_graphs = false; continue; }
        if (arg == "--no-radix-cache") { opts.enable_radix_cache = false; continue; }
        if (arg == "--models-dir" && i + 1 < argc) { opts.models_dir = argv[++i]; continue; }
        if (arg == "--model" && i + 1 < argc) { opts.model_dir = argv[++i]; continue; }
        if (arg == "--mmproj" && i + 1 < argc) { opts.mmproj_path = argv[++i]; continue; }
        if (arg == "--served-model-name" && i + 1 < argc) {
            opts.served_model_name = argv[++i];
            continue;
        }
        if (arg == "--host" && i + 1 < argc) { opts.host = argv[++i]; continue; }
        if (arg == "--api-key" && i + 1 < argc) { opts.api_key = argv[++i]; continue; }
        if (arg == "--api-key-file" && i + 1 < argc) {
            const std::string path = argv[++i];
            if (!read_api_key_file(path, opts.api_key)) {
                std::cerr << "Failed to read a non-empty API key from " << path << "\n";
                return false;
            }
            continue;
        }
        if (arg == "--port" && i + 1 < argc) {
            opts.port = static_cast<std::uint16_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--max-concurrency" && i + 1 < argc) {
            opts.max_concurrency = std::clamp<std::uint32_t>(
                static_cast<std::uint32_t>(std::stoul(argv[++i])), 1U, 16U);
            continue;
        }
        if (arg == "--max-seq-len" && i + 1 < argc) {
            opts.max_seq_len = std::max<std::uint32_t>(
                64U, static_cast<std::uint32_t>(std::stoul(argv[++i])));
            opts.max_seq_len_set = true;
            continue;
        }
        if (arg == "--kv-tiered") {
            opts.kv_tiered = true;
            continue;
        }
        if (arg == "--allow-extended-context") {
            opts.allow_extended_context = true;
            continue;
        }
        if (arg == "--rope-scaling" && i + 1 < argc) {
            const std::string val = argv[++i];
            if (val != "auto" && val != "yarn" && val != "linear" && val != "off") {
                std::cerr << "Invalid --rope-scaling (expected auto|yarn|linear|off): " << val
                          << "\n";
                return false;
            }
            opts.rope_scaling = val;
            continue;
        }
        if (arg == "--thinking" && i + 1 < argc) {
            const std::string val = argv[++i];
            if (val != "auto" && val != "on" && val != "off") {
                std::cerr << "Invalid --thinking (expected auto|on|off): " << val << "\n";
                return false;
            }
            opts.thinking_mode = val;
            continue;
        }
        if (arg == "--max-thinking-tokens" && i + 1 < argc) {
            opts.max_thinking_tokens = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--prefill-chunk" && i + 1 < argc) {
            opts.prefill_chunk = std::max<std::uint32_t>(
                16U, static_cast<std::uint32_t>(std::stoul(argv[++i])));
            continue;
        }
        if (arg == "--kv-type" && i + 1 < argc) {
            const std::string val = argv[++i];
            if (val != "auto" && val != "fp16" && val != "q8_0" && val != "q8" &&
                val != "k8v4" && val != "q8q4" && val != "q4_0" && val != "q4") {
                std::cerr << "Invalid --kv-type (expected auto|fp16|q8_0|k8v4|q4_0): " << val << "\n";
                return false;
            }
            opts.kv_type = val;
            continue;
        }
        if (arg == "--profile" && i + 1 < argc) { opts.profile_path = argv[++i]; continue; }
        if (arg == "--backend" && i + 1 < argc) { opts.backend = argv[++i]; continue; }
        if (arg == "--kv-tier0-blocks" && i + 1 < argc) {
            opts.kv_tier0_blocks = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            opts.kv_tier0_blocks_set = true;
            continue;
        }
        if (arg == "--threads" && i + 1 < argc) {
            opts.threads = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--gpus" && i + 1 < argc) {
            opts.gpus = argv[++i];
            auto pol = udf::core::parse_multi_gpu_cli_policy(
                opts.gpus, opts.tensor_split, opts.disable_p2p);
            if (!pol.ok() && opts.tensor_split.empty()) {
                std::cerr << pol.status().message() << "\n";
                return false;
            }
            if (opts.tensor_split.empty()) {
                // Validate --gpus syntax independently in case --tensor-split appears later.
                auto gp = udf::core::parse_multi_gpu_cli_policy(opts.gpus, "", opts.disable_p2p);
                if (!gp.ok()) {
                    std::cerr << gp.status().message() << "\n";
                    return false;
                }
            }
            continue;
        }
        if (arg == "--tensor-split" && i + 1 < argc) {
            opts.tensor_split = argv[++i];
            auto sp = udf::core::parse_multi_gpu_cli_policy("auto", opts.tensor_split, opts.disable_p2p);
            if (!sp.ok()) {
                std::cerr << sp.status().message() << "\n";
                return false;
            }
            continue;
        }
        if (arg == "--disable-p2p") {
            opts.disable_p2p = true;
            continue;
        }
        if (arg == "--gpu-layers" && i + 1 < argc) {
            opts.gpu_layers = static_cast<std::int32_t>(std::stol(argv[++i]));
            continue;
        }
        if (arg == "--vram-budget" && i + 1 < argc) {
            auto r = udf::core::parse_vram_budget_string(argv[++i]);
            if (!r.ok()) { std::cerr << r.status().message() << "\n"; return false; }
            opts.vram_budget_bytes = r.value();
            continue;
        }
        if (arg == "--hetero-mode" && i + 1 < argc) {
            auto r = udf::core::parse_hetero_mode_string(argv[++i]);
            if (!r.ok()) { std::cerr << r.status().message() << "\n"; return false; }
            opts.hetero_mode = r.value();
            continue;
        }
        if (arg == "--kv-cache-dir" && i + 1 < argc) { opts.kv_cache_dir = argv[++i]; continue; }
        if (arg == "--ram-kv-budget" && i + 1 < argc) {
            auto r = udf::core::parse_vram_budget_string(argv[++i]);
            if (!r.ok()) { std::cerr << r.status().message() << "\n"; return false; }
            opts.ram_kv_budget_bytes = r.value();
            continue;
        }
        if (arg == "--kv-sparse-offload" && i + 1 < argc) {
            auto r = udf::core::parse_kv_sparse_offload_string(argv[++i]);
            if (!r.ok()) { std::cerr << r.status().message() << "\n"; return false; }
            opts.kv_sparse_offload = r.value();
            continue;
        }
        if (arg == "--kv-sparse-topk" && i + 1 < argc) {
            opts.kv_sparse_topk = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        std::cerr << "Unknown or incomplete option: " << arg << "\n";
        return false;
    }
    if (opts.api_key.empty()) {
        if (const char* env = std::getenv("WEFT_API_KEY"); env && *env) opts.api_key = env;
    }
    auto mgpu_check = udf::core::parse_multi_gpu_cli_policy(
        opts.gpus, opts.tensor_split, opts.disable_p2p);
    if (!mgpu_check.ok()) {
        std::cerr << mgpu_check.status().message() << "\n";
        return false;
    }
    return true;
}

}  // namespace weft
