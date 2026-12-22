#include "udf/core/chat_template.hpp"
#include "udf/core/roofline.hpp"
#include "weft_commands.hpp"
#include "speculative_support.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "udf/backends/compute_backend.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "gguf_split_support.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/hetero_planner.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/kv_tier_manager.hpp"
#include "udf/core/multi_gpu_topology.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/tokenizer.hpp"
#include "udf/core/vram_arena.hpp"
#include "udf/pal/mapped_file.hpp"

namespace weft {

namespace {

struct RunCliOptions {
    SpeculativeOptions speculative;
    std::string model_dir;
    std::string prompt;
    std::string prompt_file;
    std::string system_prompt = "You are a helpful assistant.";
    std::string profile_path;
    std::string backend = "auto";
    bool chat_template = false;
    bool interactive = false;
    bool tokenize_only = false;
    bool enable_cuda_graphs = true;
    std::uint32_t max_tokens = 128;
    std::uint32_t max_seq_len = 2048;
    std::uint32_t threads = 0;
    std::uint64_t vram_budget_bytes = 0;
    std::string gpus = "auto";
    std::string tensor_split;
    bool disable_p2p = false;
    udf::core::HeteroModePolicy hetero_mode = udf::core::HeteroModePolicy::Auto;
    std::string kv_cache_dir;
    std::uint64_t ram_kv_budget_bytes = 0;
    udf::core::KvSparseOffloadMode kv_sparse_offload = udf::core::KvSparseOffloadMode::Off;
    std::string kv_type = "auto";
    udf::core::KvCacheQuant kv_quant = udf::core::KvCacheQuant::Fp16;
    std::uint32_t kv_sparse_topk = 64;
    std::uint32_t max_thinking_tokens = 0;
    std::uint32_t kv_tier0_blocks = 0;
    bool kv_tier0_blocks_set = false; // explicit cap forces Mode A/B tiering
    float temperature = 0.0f;
    std::uint32_t top_k = 40;
    float top_p = 0.95f;
    float rep_penalty = 1.0f;
    std::uint64_t seed = 42;
    bool show_help = false;
};

void print_run_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " --model <hf_model_dir> --prompt <text> [options]\n"
              << speculative_usage
              << "  --model <dir>         HuggingFace model directory (config.json, tokenizer.json, safetensors)\n"
              << "  --model <file.gguf>   Single-file GGUF (embedded tokenizer, CPU backend in 3A)\n"
              << "  --prompt <text>       Input prompt string\n"
              << "  --prompt-file <path>  Read prompt text from file\n"
              << "  --chat                Use the model's chat template (ChatML/Llama3/Mistral auto)\n"
              << "  -i, --interactive     Multi-turn REPL keeping the KV cache alive\n"
              << "  --system <text>       System prompt when --chat is active\n"
              << "  --max-tokens <N>      Maximum tokens to generate (default: 128)\n"
              << "  --max-seq-len <N>     Maximum context KV capacity (default: 2048)\n"
              << "  --temp <float>        Sampling temperature, 0 = greedy (default: 0.0)\n"
              << "  --top-k <N>           Top-K cutoff (default: 40)\n"
              << "  --top-p <float>       Nucleus Top-P cutoff (default: 0.95)\n"
              << "  --rep-penalty <float> Repetition penalty (default: 1.0)\n"
              << "  --seed <uint64>       RNG seed (default: 42)\n"
              << "  --profile <json>      Optional profile.json (auto-probes & caches if omitted)\n"
              << "  --backend <mode>      Execution backend: auto | cpu | metal | cuda (default: auto)\n"
              << "  --no-cuda-graph       Disable bucketed CUDA Graph capture/replay\n"
              << "  --vram-budget <spec>  Hard GPU/unified memory ceiling (e.g. 6144MiB, 8G)\n"
              << "  --gpus <auto|0,1|0>   Select CUDA GPUs (auto filters sm < 75 or < 2GiB free)\n"
              << "  --tensor-split <w...> Comma-separated positive split weights across selected GPUs\n"
              << "  --disable-p2p         Force PinnedStaging host bounce links instead of GPU P2P\n"
              << "  --hetero-mode <mode>  MoE offload: auto | cpu_cold | pcie_only (default: auto)\n"
              << "  --kv-cache-dir <path> Directory for NVMe/SSD Tier-2 cold KV cache swaps\n"
              << "  --kv-type <type>      KV precision: auto | fp16 | q8_0 | k8v4 | q4_0 (default: auto)\n"
              << "  --max-thinking-tokens <N>  Thinking token budget before auto-close </think> (0=unlimited)\n"
              << "  --ram-kv-budget <spec> Host RAM KV tier ceiling (e.g. 512MiB, 4G; default: auto)\n"
              << "  --kv-sparse-offload <m> Long-context Mode B cold KV offload: off | int8 (default: off)\n"
              << "  --kv-sparse-topk <K>  Mode B cold Top-K block budget (default: 64)\n"
              << "  --kv-tier0-blocks <N> Cap Tier-0 KV blocks (forces Mode A/B tiering)\n"
              << "  --threads <N>         Override worker thread count (default: auto from profile)\n"
              << "  --help                Show this help message\n";
}

bool parse_run_cli(int argc, char** argv, RunCliOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const int spec_arg = parse_speculative_option(i, argc, argv, opts.speculative);
        if (spec_arg < 0) return false;
        if (spec_arg > 0) continue;
        if (arg == "--help" || arg == "-h") { opts.show_help = true; return true; }
        if (arg == "--chat") { opts.chat_template = true; continue; }
        if (arg == "-i" || arg == "--interactive") { opts.interactive = true; continue; }
        if (arg == "--tokenize-only") { opts.tokenize_only = true; continue; }
        if (arg == "--no-cuda-graph") { opts.enable_cuda_graphs = false; continue; }
        if (arg == "--model" && i + 1 < argc) { opts.model_dir = argv[++i]; continue; }
        if (arg == "--prompt" && i + 1 < argc) { opts.prompt = argv[++i]; continue; }
        if (arg == "--prompt-file" && i + 1 < argc) { opts.prompt_file = argv[++i]; continue; }
        if (arg == "--system" && i + 1 < argc) { opts.system_prompt = argv[++i]; continue; }
        if (arg == "--profile" && i + 1 < argc) { opts.profile_path = argv[++i]; continue; }
        if (arg == "--backend" && i + 1 < argc) {
            opts.backend = argv[++i];
            if (opts.backend != "auto" && opts.backend != "cpu" && opts.backend != "metal" &&
                opts.backend != "cuda") {
                std::cerr << "Invalid --backend value '" << opts.backend
                          << "' (expected auto, cpu, metal, or cuda)\n";
                return false;
            }
            continue;
        }
        if (arg == "--max-tokens" && i + 1 < argc) {
            opts.max_tokens = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--max-seq-len" && i + 1 < argc) {
            opts.max_seq_len = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--temp" && i + 1 < argc) { opts.temperature = std::stof(argv[++i]); continue; }
        if (arg == "--top-k" && i + 1 < argc) {
            opts.top_k = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--top-p" && i + 1 < argc) { opts.top_p = std::stof(argv[++i]); continue; }
        if (arg == "--rep-penalty" && i + 1 < argc) {
            opts.rep_penalty = std::stof(argv[++i]);
            continue;
        }
        if (arg == "--seed" && i + 1 < argc) { opts.seed = std::stoull(argv[++i]); continue; }
        if (arg == "--kv-tier0-blocks" && i + 1 < argc) {
            opts.kv_tier0_blocks = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            opts.kv_tier0_blocks_set = true;
            continue;
        }
        if (arg == "--threads" && i + 1 < argc) {
            opts.threads = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--vram-budget" && i + 1 < argc) {
            auto parsed = udf::core::parse_vram_budget_string(argv[++i]);
            if (!parsed.ok()) {
                std::cerr << "Invalid --vram-budget: " << parsed.status().message() << "\n";
                return false;
            }
            opts.vram_budget_bytes = parsed.value();
            continue;
        }
        if (arg == "--gpus" && i + 1 < argc) {
            opts.gpus = argv[++i];
            auto gp = udf::core::parse_multi_gpu_cli_policy(opts.gpus, "", opts.disable_p2p);
            if (!gp.ok()) {
                std::cerr << gp.status().message() << "\n";
                return false;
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
        if (arg == "--hetero-mode" && i + 1 < argc) {
            auto parsed = udf::core::parse_hetero_mode_string(argv[++i]);
            if (!parsed.ok()) {
                std::cerr << parsed.status().message() << "\n";
                return false;
            }
            opts.hetero_mode = parsed.value();
            continue;
        }
        if (arg == "--kv-cache-dir" && i + 1 < argc) { opts.kv_cache_dir = argv[++i]; continue; }
        if (arg == "--max-thinking-tokens" && i + 1 < argc) {
            opts.max_thinking_tokens = static_cast<std::uint32_t>(std::stoul(argv[++i]));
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
            if (val != "auto") {
                auto parsed = udf::core::parse_kv_cache_quant_string(val);
                if (!parsed.ok()) {
                    std::cerr << parsed.status().message() << "\n";
                    return false;
                }
                opts.kv_quant = parsed.value();
            }
            continue;
        }
        if (arg == "--ram-kv-budget" && i + 1 < argc) {
            auto parsed = udf::core::parse_vram_budget_string(argv[++i]);
            if (!parsed.ok()) {
                std::cerr << "Invalid --ram-kv-budget: " << parsed.status().message() << "\n";
                return false;
            }
            opts.ram_kv_budget_bytes = parsed.value();
            continue;
        }
        if (arg == "--kv-sparse-offload" && i + 1 < argc) {
            auto parsed = udf::core::parse_kv_sparse_offload_string(argv[++i]);
            if (!parsed.ok()) {
                std::cerr << parsed.status().message() << "\n";
                return false;
            }
            opts.kv_sparse_offload = parsed.value();
            continue;
        }
        if (arg == "--kv-sparse-topk" && i + 1 < argc) {
            opts.kv_sparse_topk = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        std::cerr << "Unknown or incomplete option: " << arg << "\n";
        return false;
    }
    auto mgpu_check = udf::core::parse_multi_gpu_cli_policy(
        opts.gpus, opts.tensor_split, opts.disable_p2p);
    if (!mgpu_check.ok()) {
        std::cerr << mgpu_check.status().message() << "\n";
        return false;
    }
    return true;
}

bool configure_cuda_run_options(const RunCliOptions& opts,
                                  const udf::backends::KvTierOptions& kv_tier_opts,
                                  udf::backends::CudaSessionOptions& copts,
                                  std::string& out_err) {
    copts = udf::backends::CudaSessionOptions{};
    copts.profile_path = opts.profile_path;
    copts.max_seq_len = opts.max_seq_len;
    copts.max_seqs = 1;
    // CUDA Graphs cannot currently be captured across the speculative verification
    // head; disable them only for speculative runs (plain decode keeps them).
    copts.enable_cuda_graphs = opts.enable_cuda_graphs && opts.speculative.draft_model.empty();
    copts.vram_budget_bytes = opts.vram_budget_bytes;
    copts.hetero_mode = opts.hetero_mode;
    copts.cpu_threads_override = opts.threads;
    copts.kv_tier = kv_tier_opts;

    auto pol_res = udf::core::parse_multi_gpu_cli_policy(
        opts.gpus, opts.tensor_split, opts.disable_p2p);
    if (!pol_res.ok()) {
        out_err = pol_res.status().message();
        return false;
    }
    copts.disable_p2p = pol_res.value().disable_p2p;
    auto sel_res = udf::backends::resolve_cuda_gpu_selection(pol_res.value());
    if (!sel_res.ok()) {
        out_err = sel_res.status().message();
        return false;
    }
    const auto& sel = sel_res.value();
    copts.device_indices.clear();
    for (const auto& d : sel.eligible_devices) {
        copts.device_indices.push_back(d.device_id);
    }
    if (!copts.device_indices.empty()) {
        copts.device_index = static_cast<std::uint32_t>(copts.device_indices.front());
    }
    copts.tensor_split = sel.normalized_split;
    for (const auto& d : sel.all_devices) {
        if (!d.eligible) {
            std::cerr << "[cuda] skipped gpu" << d.device_id << " (" << d.name
                      << "): " << d.exclude_reason << "\n";
        }
    }
    return true;
}

// Multi-turn REPL. The KV cache is never rebuilt: each turn only feeds the new
// turn tokens (system preamble once), so the reused prefix is exactly the number
// of tokens already materialised in slot 0.
int run_interactive_repl(udf::core::MvpEngine& engine, const udf::core::BpeTokenizer& tokenizer,
                         udf::core::SamplingParams sampling, const RunCliOptions& opts,
                         const char* prog_label, udf::core::ChatTemplateKind chat_kind) {
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](const Clock::time_point& t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    auto is_stop = [&](std::int32_t tid) {
        return (tokenizer.eos_token_id() >= 0 && tid == tokenizer.eos_token_id()) ||
               (tokenizer.im_end_token_id() >= 0 && tid == tokenizer.im_end_token_id()) ||
               (tokenizer.eot_token_id() >= 0 && tid == tokenizer.eot_token_id());
    };

    std::printf("[%s] interactive mode (%s template). Commands: /reset /stats /exit\n",
                prog_label, udf::core::chat_template_name(chat_kind));

    std::vector<std::int32_t> history;
    std::uint32_t next_pos = 0;
    std::uint32_t turn = 0;
    std::uint64_t total_generated = 0;
    double total_ms = 0.0;
    bool have_system = false;

    // The engine batch is capped by its scratchpad; long turns are chunked, with
    // sampling only on the final chunk.
    const std::uint32_t batch_capacity = engine.scratchpad_plan().max_tokens;
    auto feed = [&](const std::vector<std::int32_t>& toks, std::int32_t& out_token) -> bool {
        if (toks.empty()) return false;
        if (next_pos + toks.size() > opts.max_seq_len) {
            std::printf("[%s] context full at %u tokens; use /reset\n", prog_label, next_pos);
            return false;
        }
        std::size_t off = 0;
        while (off < toks.size()) {
            const std::uint32_t n = static_cast<std::uint32_t>(
                std::min<std::size_t>(batch_capacity, toks.size() - off));
            const bool last_chunk = (off + n == toks.size());
            std::vector<std::int32_t> positions(n);
            std::vector<std::int32_t> slots(n, 0);
            for (std::uint32_t i = 0; i < n; ++i) {
                positions[i] = static_cast<std::int32_t>(next_pos + i);
            }
            // Index is relative to this chunk's row count.
            std::int32_t last = static_cast<std::int32_t>(n - 1);
            std::int32_t slot = 0;
            udf::core::StepBatchInput in{};
            in.token_ids = toks.data() + off;
            in.positions = positions.data();
            in.token_seq_slots = slots.data();
            in.num_tokens = n;
            in.last_token_indices = &last;
            in.active_seq_slots = &slot;
            in.num_seqs = 1;
            // Non-final chunks only need their KV rows. Sampling a discarded token
            // greedily keeps the user's RNG stream untouched.
            std::int32_t discard = 0;
            udf::core::StepBatchOutput out{};
            out.sampled_token_ids = last_chunk ? &out_token : &discard;
            out.num_seqs = 1;
            udf::core::SamplingParams chunk_sampling = sampling;
            if (!last_chunk) chunk_sampling.temperature = 0.0f;
            if (auto st = engine.step(in, chunk_sampling, out); !st.ok()) {
                std::printf("[%s] step failed: %s\n", prog_label, st.message().c_str());
                return false;
            }
            next_pos += n;
            history.insert(history.end(), toks.begin() + static_cast<std::ptrdiff_t>(off),
                           toks.begin() + static_cast<std::ptrdiff_t>(off + n));
            off += n;
        }
        return true;
    };

    auto decode_turn = [&](std::int32_t first_token) -> std::uint32_t {
        udf::core::BpeTokenizer::StreamingDecoder decoder(&tokenizer, true);
        std::printf("assistant> ");
        std::fflush(stdout);
        std::uint32_t produced = 0;
        std::int32_t tok = first_token;
        while (produced < opts.max_tokens) {
            if (is_stop(tok)) break;
            std::printf("%s", decoder.push_token(tok).c_str());
            std::fflush(stdout);
            ++produced;
            ++total_generated;
            if (produced >= opts.max_tokens) break;
            history.push_back(tok);
            std::int32_t next = 0;
            if (!feed({tok}, next)) break;
            tok = next;
        }
        std::printf("%s\n", decoder.flush().c_str());
        return produced;
    };

    std::string line;
    while (true) {
        std::printf("\n> ");
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) continue;
        if (line == "/exit" || line == "/quit") break;
        if (line == "/reset") {
            engine.release_sequence(0);
            history.clear();
            next_pos = 0;
            have_system = false;
            turn = 0;
            std::printf("[%s] session reset\n", prog_label);
            continue;
        }
        if (line == "/stats") {
            const double tps = total_ms > 0.0 ? static_cast<double>(total_generated) * 1000.0 / total_ms
                                              : 0.0;
            std::printf("[%s] turns=%u tokens=%llu avg_tok_s=%.2f context=%u\n", prog_label, turn,
                        static_cast<unsigned long long>(total_generated), tps, next_pos);
            continue;
        }

        const auto t_turn0 = Clock::now();
        const std::uint32_t reused = next_pos;
        std::string turn_text;
        if (opts.chat_template) {
            const bool mistral = chat_kind == udf::core::ChatTemplateKind::Mistral;
            if (!have_system) {
                if (mistral) {
                    turn_text = "<s>[INST] " + opts.system_prompt + "\n\n" + line + " [/INST]";
                } else {
                    turn_text +=
                        udf::core::render_chat_system_prefix(chat_kind, opts.system_prompt);
                    turn_text += udf::core::render_chat_turn_suffix(chat_kind, "user", line, true);
                }
                have_system = true;
            } else {
                turn_text += udf::core::render_chat_turn_suffix(chat_kind, "user", line, false);
            }
            if (!mistral) turn_text += udf::core::render_chat_assistant_prefix(chat_kind);
        } else {
            turn_text = line;
        }
        auto enc = tokenizer.encode(turn_text, true);
        if (!enc.ok() || enc.value().empty()) {
            std::printf("[%s] failed to encode the turn\n", prog_label);
            continue;
        }
        std::int32_t first = 0;
        if (!feed(enc.value(), first)) continue;
        const double ttft_ms = ms_since(t_turn0);
        const auto t_decode0 = Clock::now();
        const std::uint32_t produced = decode_turn(first);
        const double turn_ms = ms_since(t_turn0);
        const double decode_ms = ms_since(t_decode0);
        total_ms += turn_ms;
        ++turn;
        const double tps = decode_ms > 0.0 ? static_cast<double>(produced) * 1000.0 / decode_ms : 0.0;
        std::printf("\n[stats] ttft=%.1fms tok_s=%.2f generated=%u prefix_reused_tokens=%u "
                    "context=%u\n",
                    ttft_ms, tps, produced, reused, next_pos);
    }
    return 0;
}

} // namespace

int run_gguf_file(const RunCliOptions& opts, const char* prog_label) {
    MappedGgufSet gguf_set;
    if (auto st = map_gguf_set_ro(opts.model_dir, gguf_set); !st.ok()) {
        std::cerr << "Failed to mmap GGUF: " << st.message() << "\n";
        return 1;
    }
    udf::core::GgufModelLoader loader;
    if (auto st = open_gguf_model_from_set(gguf_set, loader); !st.ok()) {
        std::cerr << "Failed to parse GGUF: " << st.message() << "\n";
        return 1;
    }
    if (opts.backend != "auto" && opts.backend != "cpu" && opts.backend != "metal" &&
        opts.backend != "cuda") {
        std::cerr << "Invalid GGUF backend " << opts.backend << "\n";
        return 1;
    }
    udf::core::BpeTokenizer tokenizer;
    if (auto st = loader.init_tokenizer(tokenizer); !st.ok()) {
        std::cerr << "Failed to initialise embedded tokenizer: " << st.message() << "\n";
        return 1;
    }
    const auto& cfg = loader.config();
    if (tokenizer.vocab_id_limit() > cfg.vocab_size) {
        std::cerr << "GGUF logits do not cover tokenizer IDs\n";
        return 1;
    }

    const auto chat_kind = loader.chat_template_kind();
    const std::string effective_prompt =
        (opts.chat_template && !opts.interactive)
            ? udf::core::render_chat_prompt(chat_kind, opts.prompt, opts.system_prompt)
            : opts.prompt;
    std::vector<std::int32_t> prompt_tokens;
    if (!effective_prompt.empty()) {
        auto enc = tokenizer.encode(effective_prompt, true);
        if (!enc.ok() || enc.value().empty()) {
            std::cerr << "Failed to encode prompt\n";
            return 1;
        }
        prompt_tokens = std::move(enc.value());
    }
    if (opts.tokenize_only) {
        std::cout << "{\"ids\":[";
        for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << prompt_tokens[i];
        }
        std::cout << "]}\n";
        return 0;
    }

    RunCliOptions adjusted = opts;
    adjusted.profile_path = resolve_or_auto_profile(opts.profile_path, true);
    const std::uint32_t prompt_len = static_cast<std::uint32_t>(prompt_tokens.size());
    if (prompt_len + adjusted.max_tokens > adjusted.max_seq_len) {
        adjusted.max_seq_len = prompt_len + adjusted.max_tokens + 16;
    }
    const std::uint32_t batch_capacity = std::max(prompt_len, 7U);

    const auto t_load0 = std::chrono::steady_clock::now();
    std::unique_ptr<udf::backends::IExecutionSession> session;
    auto try_cpu = [&]() -> bool {
        udf::backends::CpuSessionOptions o;
        o.profile_path = adjusted.profile_path;
        o.threads_override = adjusted.threads;
        o.max_seq_len = adjusted.max_seq_len;
        o.max_seqs = 1;
        o.kv_quant = adjusted.kv_quant;
        o.kv_tier.kv_cache_dir = adjusted.kv_cache_dir;
        o.kv_tier.ram_kv_budget_bytes = adjusted.ram_kv_budget_bytes;
        o.kv_tier.kv_sparse_offload = adjusted.kv_sparse_offload;
        o.kv_tier.kv_sparse_topk = adjusted.kv_sparse_topk;
        if (adjusted.kv_tier0_blocks_set) o.kv_tier.tier0_kv_blocks_cap = adjusted.kv_tier0_blocks;
        auto s = udf::backends::create_cpu_execution_session(o);
        if (auto st = s->load_from_gguf(cfg, loader, batch_capacity); !st.ok()) {
            std::cerr << "Failed to load GGUF on CPU: " << st.message() << "\n";
            return false;
        }
        session = std::move(s);
        return true;
    };
    auto try_metal = [&]() -> bool {
        if (!udf::backends::is_metal_device_available()) return false;
        udf::backends::MetalSessionOptions o;
        o.profile_path = adjusted.profile_path;
        o.max_seq_len = adjusted.max_seq_len;
        o.max_seqs = 1;
        o.vram_budget_bytes = adjusted.vram_budget_bytes;
        o.kv_quant = adjusted.kv_quant;
        o.kv_tier.kv_cache_dir = adjusted.kv_cache_dir;
        o.kv_tier.ram_kv_budget_bytes = adjusted.ram_kv_budget_bytes;
        o.kv_tier.kv_sparse_offload = adjusted.kv_sparse_offload;
        o.kv_tier.kv_sparse_topk = adjusted.kv_sparse_topk;
        auto s = udf::backends::create_metal_execution_session(o);
        if (!s) return false;
        if (auto st = s->load_from_gguf(cfg, loader, batch_capacity); !st.ok()) {
            std::cerr << "Metal GGUF load failed: " << st.message() << "\n";
            return false;
        }
        session = std::move(s);
        return true;
    };
    udf::backends::KvTierOptions kv_tier_opts;
    kv_tier_opts.kv_cache_dir = adjusted.kv_cache_dir;
    kv_tier_opts.ram_kv_budget_bytes = adjusted.ram_kv_budget_bytes;
    kv_tier_opts.kv_sparse_offload = adjusted.kv_sparse_offload;
    kv_tier_opts.kv_sparse_topk = adjusted.kv_sparse_topk;
    if (adjusted.kv_tier0_blocks_set) kv_tier_opts.tier0_kv_blocks_cap = adjusted.kv_tier0_blocks;

    bool explicit_cuda_failure = false;
    auto try_cuda = [&]() -> bool {
        if (!udf::backends::is_cuda_device_available()) return false;
        udf::backends::CudaSessionOptions o;
        std::string sel_err;
        if (!configure_cuda_run_options(adjusted, kv_tier_opts, o, sel_err)) {
            std::cerr << "Multi-GPU selection failed: " << sel_err << "\n";
            explicit_cuda_failure = true;
            return false;
        }
        o.kv_quant = adjusted.kv_quant;
        auto s = udf::backends::create_cuda_execution_session(o);
        if (!s) return false;
        if (auto st = s->load_from_gguf(cfg, loader, batch_capacity); !st.ok()) {
            std::cerr << "CUDA GGUF load failed: " << st.message() << "\n";
            if (adjusted.backend == "cuda" || adjusted.vram_budget_bytes > 0 ||
                (adjusted.gpus != "auto" && !adjusted.gpus.empty()) ||
                !adjusted.tensor_split.empty() || adjusted.disable_p2p ||
                st.code() == udf::core::StatusCode::ResourceExhausted) {
                explicit_cuda_failure = true;
            }
            return false;
        }
        const std::string plan_summary = s->multi_gpu_plan_summary();
        if (!plan_summary.empty()) {
            std::cerr << plan_summary;
            if (plan_summary.back() != '\n') std::cerr << "\n";
        }
        session = std::move(s);
        return true;
    };
    bool ready = false;
    if (adjusted.backend == "cpu") ready = try_cpu();
    else if (adjusted.backend == "metal") ready = try_metal();
    else if (adjusted.backend == "cuda") ready = try_cuda();
    else {
        ready = try_cuda();
        if (!ready && !explicit_cuda_failure) {
            ready = try_metal() || try_cpu();
        }
    }
    if (!ready || !session) {
        std::cerr << "Failed to create a GGUF execution session for backend "
                  << adjusted.backend << "\n";
        return 1;
    }
    udf::core::MvpEngine engine;
    if (auto st = engine.initialize(cfg, session->model_weights(), session.get(),
                                   batch_capacity, 1, adjusted.max_seq_len, adjusted.kv_quant);
        !st.ok()) {
        std::cerr << "Failed to initialize MvpEngine: " << st.message() << "\n";
        return 1;
    }
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    udf::core::SamplingParams sampling;
    sampling.temperature = adjusted.temperature;
    sampling.top_k = adjusted.top_k;
    sampling.top_p = adjusted.top_p;
    sampling.repetition_penalty = adjusted.rep_penalty;
    sampling.seed = adjusted.seed;
    sampling.vocab_limit = static_cast<std::uint32_t>(tokenizer.vocab_id_limit());

    std::cerr << "[" << prog_label << "] backend=" << session->backend_name()
              << " gguf=1 model=" << cfg.model_name
              << " layers=" << cfg.num_hidden_layers << " hidden=" << cfg.hidden_size
              << " threads=" << session->active_threads() << " prompt_tokens=" << prompt_len
              << " load_ms=" << load_ms << "\n";

    if (adjusted.interactive) {
        return run_interactive_repl(engine, tokenizer, sampling, adjusted, prog_label, chat_kind);
    }
    // Explicit prefill + decode loop for exact TTFT/Decode telemetry and thinking budget clamp.
    const std::int32_t think_open_id = tokenizer.token_id("<think>");
    const std::int32_t think_close_id = tokenizer.token_id("</think>");
    std::vector<std::int32_t> close_seq;
    if (think_close_id >= 0) {
        const auto enc = tokenizer.encode("\n</think>\n", false);
        if (enc.ok() && !enc.value().empty() &&
            std::find(enc.value().begin(), enc.value().end(), think_close_id) !=
                enc.value().end()) {
            close_seq = enc.value();
        } else {
            close_seq = {think_close_id};
        }
    }
    bool thinking_open = false;
    if (think_open_id >= 0 && think_close_id >= 0) {
        for (auto it = prompt_tokens.rbegin(); it != prompt_tokens.rend(); ++it) {
            if (*it == think_close_id) break;
            if (*it == think_open_id) { thinking_open = true; break; }
        }
    }
    std::uint32_t thinking_tokens_generated = 0;
    bool thinking_clamped = false;
    std::vector<std::int32_t> forced_queue;
    std::size_t forced_head = 0;

    std::vector<std::int32_t> history = prompt_tokens;
    std::vector<std::int32_t> gen_tokens;
    gen_tokens.reserve(adjusted.max_tokens);
    std::vector<std::int32_t> positions(prompt_tokens.size());
    for (std::size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<std::int32_t>(i);
    std::vector<std::int32_t> slots(prompt_tokens.size(), 0);
    const std::int32_t slot = 0;
    std::int32_t last_idx = static_cast<std::int32_t>(prompt_tokens.size() - 1U);
    const std::int32_t* hist_ptr = history.data();
    std::uint32_t hist_len = static_cast<std::uint32_t>(history.size());
    std::int32_t sampled = -1;

    udf::core::StepBatchInput in;
    in.token_ids = prompt_tokens.data();
    in.positions = positions.data();
    in.token_seq_slots = slots.data();
    in.num_tokens = static_cast<std::uint32_t>(prompt_tokens.size());
    in.last_token_indices = &last_idx;
    in.active_seq_slots = &slot;
    in.num_seqs = 1;
    in.history_ptrs = &hist_ptr;
    in.history_lens = &hist_len;
    udf::core::StepBatchOutput out;
    out.sampled_token_ids = &sampled;

    const auto t_prefill0 = std::chrono::steady_clock::now();
    if (auto st = engine.step(in, sampling, out); !st.ok()) {
        std::cerr << "GGUF prefill failed: " << st.message() << "\n";
        return 1;
    }
    const auto t_prefill1 = std::chrono::steady_clock::now();
    const double ttft_ms =
        std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();

    auto update_think = [&](std::int32_t tok) {
        if (think_open_id < 0 || think_close_id < 0) return;
        if (tok == think_open_id) {
            thinking_open = true;
        } else if (tok == think_close_id) {
            thinking_open = false;
        } else if (thinking_open) {
            ++thinking_tokens_generated;
            if (adjusted.max_thinking_tokens > 0U && !thinking_clamped &&
                forced_head >= forced_queue.size()) {
                const bool hit_budget =
                    (thinking_tokens_generated >= adjusted.max_thinking_tokens);
                const bool hit_margin =
                    (adjusted.max_tokens > close_seq.size() + 16U) &&
                    (static_cast<std::uint32_t>(gen_tokens.size()) +
                         static_cast<std::uint32_t>(close_seq.size()) + 16U >=
                     adjusted.max_tokens);
                if (hit_budget || hit_margin) {
                    forced_queue = close_seq;
                    forced_head = 0;
                    thinking_clamped = true;
                }
            }
        }
    };

    const std::int32_t eos_id = tokenizer.eos_token_id();
    const std::int32_t im_end_id = tokenizer.im_end_token_id();
    auto is_stop = [&](std::int32_t tok) {
        return (eos_id >= 0 && tok == eos_id) || (im_end_id >= 0 && tok == im_end_id);
    };

    std::int32_t cur_tok = sampled;
    if (adjusted.max_tokens > 0U && !is_stop(cur_tok)) {
        gen_tokens.push_back(cur_tok);
        update_think(cur_tok);
    }

    const auto t_dec0 = std::chrono::steady_clock::now();
    std::uint32_t decode_steps = 0;
    while (gen_tokens.size() < adjusted.max_tokens &&
           history.size() + 1U < adjusted.max_seq_len) {
        if (is_stop(cur_tok)) break;
        const std::int32_t pos = static_cast<std::int32_t>(history.size());
        history.push_back(cur_tok);
        last_idx = 0;
        hist_ptr = history.data();
        hist_len = static_cast<std::uint32_t>(history.size());
        in.token_ids = &cur_tok;
        in.positions = &pos;
        in.token_seq_slots = &slot;
        in.num_tokens = 1U;
        in.last_token_indices = &last_idx;
        in.history_ptrs = &hist_ptr;
        in.history_lens = &hist_len;
        if (auto st = engine.step(in, sampling, out); !st.ok()) {
            std::cerr << "GGUF decode failed: " << st.message() << "\n";
            return 1;
        }
        ++decode_steps;
        bool forced = false;
        std::int32_t next_tok = sampled;
        if (forced_head < forced_queue.size()) {
            next_tok = forced_queue[forced_head++];
            forced = true;
        }
        if (!forced && is_stop(next_tok)) break;
        gen_tokens.push_back(next_tok);
        update_think(next_tok);
        cur_tok = next_tok;
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    const double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
    const double decode_tok_s =
        (decode_steps > 0U && dec_s > 0.0) ? (static_cast<double>(decode_steps) / dec_s) : 0.0;
    std::cerr << "[" << prog_label << "] kv_type="
              << udf::core::kv_cache_quant_name(adjusted.kv_quant)
              << " gen_tokens=" << gen_tokens.size()
              << " ttft_ms=" << ttft_ms
              << " decode_tok_s=" << decode_tok_s
              << " thinking_tokens=" << thinking_tokens_generated
              << " thinking_clamped=" << (thinking_clamped ? 1 : 0) << "\n";
    const auto text = tokenizer.decode(gen_tokens, true);
    if (text.ok()) {
        std::cout << text.value() << std::flush;
    }
    std::cout << "\n";
    return 0;
}

int cmd_run(int argc, char** argv, const char* prog_label) {
    RunCliOptions opts;
    if (!parse_run_cli(argc, argv, opts)) {
        print_run_usage(argv[0]);
        return 1;
    }
    if (opts.show_help || opts.model_dir.empty()) {
        print_run_usage(argv[0]);
        return opts.show_help ? 0 : 1;
    }

    if (!opts.prompt_file.empty()) {
        if (!read_text_file(opts.prompt_file, opts.prompt)) {
            std::cerr << "Failed to read prompt file: " << opts.prompt_file << "\n";
            return 1;
        }
    }
    if (opts.prompt.empty() && !opts.interactive) {
        std::cerr << "Prompt must not be empty (pass --prompt, --prompt-file or --interactive)\n";
        return 1;
    }

    if (std::filesystem::path(opts.model_dir).extension() == ".gguf") {
        return run_gguf_file(opts, prog_label);
    }

    const std::filesystem::path model_dir(opts.model_dir);
    std::string tok_json;
    if (!read_text_file(model_dir / "tokenizer.json", tok_json)) {
        std::cerr << "Missing tokenizer.json in " << opts.model_dir << "\n";
        return 1;
    }
    std::string tok_cfg_json;
    read_text_file(model_dir / "tokenizer_config.json", tok_cfg_json);

    udf::core::BpeTokenizer tokenizer;
    if (auto st = tokenizer.load_from_json_bytes(tok_json, tok_cfg_json); !st.ok()) {
        std::cerr << "Failed to parse tokenizer.json: " << st.message() << "\n";
        return 1;
    }

    std::string cfg_json;
    read_text_file(model_dir / "config.json", cfg_json);
    const std::string model_type =
        udf::core::extract_json_string_field(cfg_json, "model_type");
    const auto chat_kind = udf::core::detect_chat_template(model_type, tok_cfg_json);
    // The REPL renders each turn itself, so the one-shot prompt is unused there.
    const std::string effective_prompt =
        (opts.chat_template && !opts.interactive)
            ? udf::core::render_chat_prompt(chat_kind, opts.prompt, opts.system_prompt)
            : opts.prompt;
    std::vector<std::int32_t> prompt_tokens;
    if (!effective_prompt.empty()) {
        auto enc_res = tokenizer.encode(effective_prompt, true);
        if (!enc_res.ok() || enc_res.value().empty()) {
            std::cerr << "Failed to encode prompt\n";
            return 1;
        }
        prompt_tokens = std::move(enc_res.value());
    }

    if (opts.tokenize_only) {
        std::cout << "{\"ids\":[";
        for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << prompt_tokens[i];
        }
        std::cout << "]}\n";
        return 0;
    }

    opts.profile_path = resolve_or_auto_profile(opts.profile_path, true);
    const auto t_load0 = std::chrono::steady_clock::now();

    auto opener = [](const std::string& path)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(path);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };

    udf::core::HfModelLoader loader(opener);
    if (auto st = loader.open(opts.model_dir); !st.ok()) {
        std::cerr << "Failed to load HF model: " << st.message() << "\n";
        return 1;
    }
    if (tokenizer.vocab_id_limit() > loader.config().vocab_size) {
        std::cerr << "Model logits do not cover tokenizer IDs\n";
        return 1;
    }
    const std::uint32_t prompt_len = static_cast<std::uint32_t>(prompt_tokens.size());
    if (prompt_len + opts.max_tokens > opts.max_seq_len) {
        opts.max_seq_len = prompt_len + opts.max_tokens + 16;
    }

    const std::uint32_t batch_capacity = std::max(prompt_len, 7U);
    DraftRuntime draft;
    if (auto st = draft.load(opts.speculative, opts.model_dir, loader.config(), opts.backend,
                             opts.profile_path, opts.max_seq_len, 1U, batch_capacity,
                             opts.vram_budget_bytes, opts.threads); !st.ok()) {
        std::cerr << "Draft load failed: " << st.message() << "\n";
        return 1;
    }
    udf::backends::KvTierOptions kv_tier_opts;
    kv_tier_opts.speculative_enabled = !opts.speculative.draft_model.empty();
    kv_tier_opts.kv_cache_dir = opts.kv_cache_dir;
    kv_tier_opts.ram_kv_budget_bytes = opts.ram_kv_budget_bytes;
    kv_tier_opts.kv_sparse_offload = opts.kv_sparse_offload;
    kv_tier_opts.kv_sparse_topk = opts.kv_sparse_topk;
    if (opts.kv_tier0_blocks_set) kv_tier_opts.tier0_kv_blocks_cap = opts.kv_tier0_blocks;

    std::unique_ptr<udf::backends::IExecutionSession> session;
    auto init_cpu_session = [&]() -> bool {
        udf::backends::CpuSessionOptions session_opts;
        session_opts.profile_path = opts.profile_path;
        session_opts.threads_override = opts.threads;
        session_opts.max_seq_len = opts.max_seq_len;
        session_opts.max_seqs = 1;
        session_opts.kv_tier = kv_tier_opts;
        session = udf::backends::create_cpu_execution_session(session_opts);
        if (auto st = session->load_from_safetensors(loader.config(), loader.weights(), batch_capacity);
            !st.ok()) {
            std::cerr << "Failed to load CPU model weights: " << st.message() << "\n";
            return false;
        }
        return true;
    };

    if (opts.backend == "cuda") {
        if (!udf::backends::is_cuda_device_available()) {
            std::cerr << "Requested --backend cuda, but no CUDA GPU device is available\n";
            return 1;
        }
        udf::backends::CudaSessionOptions copts;
        std::string sel_err;
        if (!configure_cuda_run_options(opts, kv_tier_opts, copts, sel_err)) {
            std::cerr << "Multi-GPU selection failed: " << sel_err << "\n";
            return 1;
        }
        session = udf::backends::create_cuda_execution_session(copts);
        if (auto st = session->load_from_safetensors(loader.config(), loader.weights(), batch_capacity);
            !st.ok()) {
            std::cerr << "Failed to load CUDA model weights: " << st.message() << "\n";
            return 1;
        }
    } else if (opts.backend == "metal") {
        if (!udf::backends::is_metal_device_available()) {
            std::cerr << "Requested --backend metal, but MTLCreateSystemDefaultDevice() returned nil\n";
            return 1;
        }
        udf::backends::MetalSessionOptions mopts;
        mopts.profile_path = opts.profile_path;
        mopts.max_seq_len = opts.max_seq_len;
        mopts.max_seqs = 1;
        mopts.vram_budget_bytes = opts.vram_budget_bytes;
        mopts.kv_tier = kv_tier_opts;
        session = udf::backends::create_metal_execution_session(mopts);
        if (auto st = session->load_from_safetensors(loader.config(), loader.weights(), batch_capacity);
            !st.ok()) {
            std::cerr << "Failed to load Metal model weights: " << st.message() << "\n";
            return 1;
        }
    } else if (opts.backend == "auto" && udf::backends::is_cuda_device_available()) {
        udf::backends::CudaSessionOptions copts;
        std::string sel_err;
        std::unique_ptr<udf::backends::IExecutionSession> c_sess;
        udf::core::Status c_st = udf::core::Status::NotSupported("CUDA unavailable");
        if (configure_cuda_run_options(opts, kv_tier_opts, copts, sel_err)) {
            c_sess = udf::backends::create_cuda_execution_session(copts);
            c_st = c_sess ? c_sess->load_from_safetensors(loader.config(), loader.weights(), batch_capacity)
                          : udf::core::Status::NotSupported("CUDA unavailable");
        } else {
            c_st = udf::core::Status::InvalidArgument(sel_err);
        }
        if (c_st.ok()) {
            session = std::move(c_sess);
        } else {
            const bool explicit_gpu_select = opts.gpus != "auto" && !opts.gpus.empty();
            if (opts.vram_budget_bytes > 0 || explicit_gpu_select || !opts.tensor_split.empty()) {
                std::cerr << "CUDA initialization failed: " << c_st.message() << "\n";
                return 1;
            }
            std::cerr << "[" << prog_label << "] CUDA fallback to CPU: " << c_st.message() << "\n";
            if (!init_cpu_session()) {
                return 1;
            }
        }
    } else if (opts.backend == "auto" && udf::backends::is_metal_device_available()) {
        udf::backends::MetalSessionOptions mopts;
        mopts.profile_path = opts.profile_path;
        mopts.max_seq_len = opts.max_seq_len;
        mopts.max_seqs = 1;
        mopts.vram_budget_bytes = opts.vram_budget_bytes;
        mopts.kv_tier = kv_tier_opts;
        auto m_sess = udf::backends::create_metal_execution_session(mopts);
        auto m_st = m_sess ? m_sess->load_from_safetensors(loader.config(), loader.weights(), batch_capacity)
                           : udf::core::Status::NotSupported("Metal unavailable");
        if (m_st.ok()) {
            session = std::move(m_sess);
        } else {
            if (opts.vram_budget_bytes > 0) {
                std::cerr << "Metal --vram-budget check failed: " << m_st.message() << "\n";
                return 1;
            }
            std::cerr << "[" << prog_label << "] Metal fallback to CPU: " << m_st.message() << "\n";
            if (!init_cpu_session()) {
                return 1;
            }
        }
    } else {
        if (!init_cpu_session()) {
            return 1;
        }
    }

    udf::core::MvpEngine engine;
    if (auto st = engine.initialize(
            loader.config(), session->model_weights(), session.get(), batch_capacity, 1,
            opts.max_seq_len);
        !st.ok()) {
        std::cerr << "Failed to initialize MvpEngine: " << st.message() << "\n";
        return 1;
    }

    if (draft.session) {
        if (auto st = draft.bind(&engine, opts.speculative); !st.ok()) {
            std::cerr << "Speculative initialization failed: " << st.message() << "\n";
            return 1;
        }
    }
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    const std::string active_bname = session->backend_name();
    const bool is_gpu = (active_bname == "metal" || active_bname == "cuda");
    const double baseline_bw_gbps = resolve_baseline_bw_gbps(opts.profile_path, active_bname);
    const auto wstats = session->weight_stats();
    const auto& cfg = loader.config();

    std::cerr << "[" << prog_label << "] backend=" << active_bname
              << " model=" << cfg.model_name
              << " layers=" << cfg.num_hidden_layers
              << " hidden=" << cfg.hidden_size;
    if (is_gpu) {
    const auto arena = session->arena_telemetry();
        std::cerr << (active_bname == "cuda" ? " vram_used_mb=" : " wired_used_mb=")
                  << std::fixed << std::setprecision(1)
                  << (static_cast<double>(session->allocated_device_bytes()) / (1024.0 * 1024.0))
                  << "/"
                  << (static_cast<double>(session->wired_budget_bytes()) / (1024.0 * 1024.0))
                  << " arena_pages=" << arena.total_pages << "/" << arena.budget_total_pages
                  << " kv_slabs=" << arena.kv_slab_pages
                  << " hot_expert_slots=" << arena.hot_expert_capacity_slots;
    } else {
        std::cerr << " threads=" << session->active_threads()
                  << " p_only=" << (session->prefer_p_core_only() ? 1 : 0);
    }
    const std::string plan_summary = session->multi_gpu_plan_summary();
    if (!plan_summary.empty()) {
        std::cerr << "\n" << plan_summary;
    }
    std::cerr << " resident_mb=" << std::fixed << std::setprecision(1)
              << (static_cast<double>(wstats.total_resident_weight_bytes) / (1024.0 * 1024.0))
              << " active_step_mb="
              << (static_cast<double>(wstats.active_decode_weight_bytes) / (1024.0 * 1024.0))
              << " prompt_tokens=" << prompt_len
              << " load_ms=" << load_ms << "\n";

    udf::core::SamplingParams sampling;
    sampling.temperature = opts.temperature;
    sampling.top_k = opts.top_k;
    sampling.top_p = opts.top_p;
    sampling.repetition_penalty = opts.rep_penalty;
    sampling.seed = opts.seed;
    sampling.vocab_limit = static_cast<std::uint32_t>(tokenizer.vocab_id_limit());

    if (opts.interactive) {
        return run_interactive_repl(engine, tokenizer, sampling, opts, prog_label, chat_kind);
    }

    std::vector<std::int32_t> history = prompt_tokens;
    history.reserve(prompt_len + opts.max_tokens);
    std::vector<std::int32_t> positions(prompt_len);
    for (std::uint32_t i = 0; i < prompt_len; ++i) {
        positions[i] = static_cast<std::int32_t>(i);
    }
    std::vector<std::int32_t> seq_slots(prompt_len, 0);

    const std::int32_t last_idx = static_cast<std::int32_t>(prompt_len - 1);
    const std::int32_t seq_slot = 0;
    const std::int32_t* hist_ptr = history.data();
    std::uint32_t hist_len = static_cast<std::uint32_t>(history.size());
    std::int32_t next_tok = 0;

    const auto t_prefill0 = std::chrono::steady_clock::now();
    udf::core::StepBatchInput prefill_in;
    prefill_in.token_ids = prompt_tokens.data();
    prefill_in.positions = positions.data();
    prefill_in.token_seq_slots = seq_slots.data();
    prefill_in.num_tokens = prompt_len;
    prefill_in.last_token_indices = &last_idx;
    prefill_in.active_seq_slots = &seq_slot;
    prefill_in.num_seqs = 1;
    prefill_in.history_ptrs = &hist_ptr;
    prefill_in.history_lens = &hist_len;

    udf::core::StepBatchOutput prefill_out{&next_tok, 1};
    if (auto st = engine.step(prefill_in, sampling, prefill_out); !st.ok()) {
        std::cerr << "Prefill failed: " << st.message() << "\n";
        return 1;
    }
    if (draft.session) {
        std::int32_t ignored = 0;
        udf::core::StepBatchOutput draft_out{&ignored, 1};
        if (auto st = draft.engine.step(prefill_in, sampling, draft_out); !st.ok()) {
            std::cerr << "Draft prefill failed: " << st.message() << "\n";
            return 1;
        }
    }
    const auto t_prefill1 = std::chrono::steady_clock::now();
    const double ttft_ms = std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();

    auto is_stop_token = [&](std::int32_t tid) {
        return (tokenizer.eos_token_id() >= 0 && tid == tokenizer.eos_token_id()) ||
               (tokenizer.im_end_token_id() >= 0 && tid == tokenizer.im_end_token_id()) ||
               (tokenizer.eot_token_id() >= 0 && tid == tokenizer.eot_token_id());
    };

    udf::core::BpeTokenizer::StreamingDecoder decoder(&tokenizer, true);
    std::uint32_t generated_count = 0;
    std::uint32_t decode_steps = 0;
    std::uint64_t spec_proposed = 0, spec_accepted = 0, spec_rounds = 0;
    double decode_total_ms = 0.0;
    std::uint64_t kv_read_bytes_total = 0;
    const std::uint64_t kv_bytes_per_token_all_layers =
        2ULL * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim *
        session->activation_elem_bytes();

    if (opts.max_tokens > 0 && !is_stop_token(next_tok)) {
        std::cout << decoder.push_token(next_tok) << std::flush;
        ++generated_count;

        if (draft.session) {
            while (generated_count < opts.max_tokens) {
                history.push_back(next_tok);
                udf::core::SpeculativeRoundInput input;
                input.pending_token = next_tok;
                input.history = history.data();
                input.history_len = static_cast<std::uint32_t>(history.size());
                input.max_output_tokens = std::min(opts.max_tokens - generated_count,
                    opts.max_seq_len - static_cast<std::uint32_t>(history.size()));
                if (input.max_output_tokens == 0) break;
                udf::core::SpeculativeRoundOutput output;
                const auto start = std::chrono::steady_clock::now();
                if (auto st = draft.controller.round(input, sampling, output); !st.ok()) {
                    std::cerr << "Speculative decode failed: " << st.message() << "\n";
                    return 1;
                }
                decode_total_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                ++spec_rounds; spec_proposed += output.proposed; spec_accepted += output.accepted;
                bool stopped = false;
                for (std::uint32_t j = 0; j < output.num_tokens; ++j) {
                    next_tok = output.token_ids[j];
                    ++decode_steps;
                    if (is_stop_token(next_tok)) { stopped = true; break; }
                    std::cout << decoder.push_token(next_tok) << std::flush;
                    ++generated_count;
                    if (j + 1 < output.num_tokens) history.push_back(next_tok);
                }
                if (stopped || output.num_tokens == 0) break;
            }
        } else for (std::uint32_t s = 1; s < opts.max_tokens; ++s) {
            const std::int32_t pos = static_cast<std::int32_t>(history.size());
            history.push_back(next_tok);
            hist_ptr = history.data();
            hist_len = static_cast<std::uint32_t>(history.size());

            const std::int32_t zero_idx = 0;
            udf::core::StepBatchInput dec_in;
            dec_in.token_ids = &next_tok;
            dec_in.positions = &pos;
            dec_in.token_seq_slots = &seq_slot;
            dec_in.num_tokens = 1;
            dec_in.last_token_indices = &zero_idx;
            dec_in.active_seq_slots = &seq_slot;
            dec_in.num_seqs = 1;
            dec_in.history_ptrs = &hist_ptr;
            dec_in.history_lens = &hist_len;

            udf::core::StepBatchOutput dec_out{&next_tok, 1};
            const auto t_d0 = std::chrono::steady_clock::now();
            if (auto st = engine.step(dec_in, sampling, dec_out); !st.ok()) {
                std::cerr << "\nDecode failed: " << st.message() << "\n";
                return 1;
            }
            const auto t_d1 = std::chrono::steady_clock::now();
            decode_total_ms += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
            ++decode_steps;
            kv_read_bytes_total += static_cast<std::uint64_t>(pos + 1) * kv_bytes_per_token_all_layers;

            if (is_stop_token(next_tok)) {
                break;
            }
            std::cout << decoder.push_token(next_tok) << std::flush;
            ++generated_count;
        }
    }
    std::cout << decoder.flush() << "\n";

    const double tpot_ms = (decode_steps > 0) ? (decode_total_ms / decode_steps) : 0.0;
    const double tok_per_sec = (tpot_ms > 0.0) ? (1000.0 / tpot_ms) : 0.0;
    const double avg_kv_read =
        (decode_steps > 0) ? (static_cast<double>(kv_read_bytes_total) / decode_steps) : 0.0;
    const double bytes_per_decode_step =
        static_cast<double>(wstats.active_decode_weight_bytes) + avg_kv_read;
    const double achieved_bw_gbps =
        (tpot_ms > 0.0) ? ((bytes_per_decode_step / (tpot_ms * 1e-3)) / 1e9) : 0.0;
    const double eta_bw_pct =
        (baseline_bw_gbps > 0.0) ? ((achieved_bw_gbps / baseline_bw_gbps) * 100.0) : 0.0;

    std::cerr << std::fixed << std::setprecision(2)
              << "\n--- " << prog_label << " telemetry ---\n"
              << "load_ms           : " << load_ms << " ms\n"
              << "ttft_ms           : " << ttft_ms << " ms\n"
              << "generated_tokens  : " << generated_count << " (decode_steps=" << decode_steps << ")\n"
              << "decode_tpot_ms    : " << tpot_ms << " ms/tok\n"
              << "decode_throughput : " << tok_per_sec << " tok/s\n";
    if (!draft.session) std::cerr
              << "active_read_step  : " << (bytes_per_decode_step / (1024.0 * 1024.0)) << " MiB/tok\n"
              << "achieved_bw_gbps  : " << achieved_bw_gbps << " GB/s\n"
              << "baseline_bw_gbps  : " << baseline_bw_gbps << " GB/s\n"
              << "eta_bw            : " << eta_bw_pct << " %\n";
    if (draft.session) {
        std::cerr << "spec_mean_accepted_len : " << (spec_rounds ? double(spec_accepted) / spec_rounds : 0.0)
                  << "\nspec_acceptance_rate   : " << (spec_proposed ? double(spec_accepted) / spec_proposed : 0.0)
                  << "\nspec_draft_steps       : " << spec_proposed
                  << "\nspec_verify_steps      : " << spec_rounds
                  << "\nspec_speedup_vs_ar     : unavailable (no measured AR baseline)\n";
    }
    const auto arena = session->arena_telemetry();
    if (is_gpu) {
        std::cerr << "arena_page_kib         : " << (arena.page_bytes / 1024ULL) << " KiB ("
                  << arena.kv_blocks_per_page << " kv_blocks/page)\n"
                  << "arena_pages            : " << arena.total_pages << " prealloc / "
                  << arena.budget_total_pages << " budget_max\n"
                  << "arena_kv_peak          : " << arena.peak_kv_slab_pages << " slabs ("
                  << arena.peak_kv_blocks << " blocks)\n"
                  << "arena_expert_slots     : " << arena.hot_expert_capacity_slots << "\n"
                  << "vram_footprint_mb      : "
                  << (static_cast<double>(session->allocated_device_bytes()) / (1024.0 * 1024.0))
                  << " / "
                  << (static_cast<double>(session->wired_budget_bytes()) / (1024.0 * 1024.0))
                  << " MB\n";
        if (arena.hetero_offload_active ||
            (arena.hot_expert_hits + arena.hot_expert_misses) > 0) {
            const std::uint64_t total_lookups =
                arena.hot_expert_hits + arena.hot_expert_misses;
            const double hit_rate =
                (total_lookups > 0)
                    ? (100.0 * static_cast<double>(arena.hot_expert_hits) / total_lookups)
                    : 0.0;
            std::cerr << "hetero_mode            : "
                      << udf::core::hetero_mode_name(arena.hetero_mode) << "\n"
                      << "hot_expert_hit_rate    : " << hit_rate << " % ("
                      << arena.hot_expert_hits << "/" << total_lookups << ")\n"
                      << "cpu_cold_expert_evals  : " << arena.cpu_cold_expert_evals << "\n"
                      << "pcie_cold_weight_h2d_mb: "
                      << (static_cast<double>(arena.pcie_cold_weight_h2d_bytes) /
                          (1024.0 * 1024.0))
                      << " MB\n"
                      << "arena_evictions        : " << arena.arena_evictions << "\n";
        }
    }
    if (arena.kv_tiering_active || !opts.kv_cache_dir.empty() || opts.ram_kv_budget_bytes > 0 ||
        opts.kv_sparse_offload != udf::core::KvSparseOffloadMode::Off) {
        std::string hdd_decision = "not_rotational";
        if (arena.kv_disk_policy == udf::core::TierPolicy::SequentialSnapshotOnly) {
            udf::core::SnapshotCostInput sci;
            sci.prefix_tokens = prompt_len;
            sci.prefix_kv_bytes =
                static_cast<std::uint64_t>(prompt_len) * kv_bytes_per_token_all_layers;
            sci.disk_seq_read_mbps = 120.0;
            sci.measured_prefill_tps =
                (ttft_ms > 0.0) ? (static_cast<double>(prompt_len) / (ttft_ms * 1e-3)) : 0.0;
            sci.tier_policy = arena.kv_disk_policy;
            const auto dec = udf::core::evaluate_snapshot_restore_cost(sci);
            hdd_decision = udf::core::snapshot_action_name(dec.action);
        }
        std::cerr << "kv_tier_swaps_out      : " << arena.kv_tier_swaps_out << "\n"
                  << "kv_tier_swaps_in       : " << arena.kv_tier_swaps_in << "\n"
                  << "kv_vram_stage_hits     : " << arena.kv_vram_stage_hits << "\n"
                  << "kv_ram_warm_hits       : " << arena.kv_ram_warm_hits << "\n"
                  << "kv_prefetch_hit_rate   : " << arena.kv_prefetch_hit_rate_pct << " %\n"
                  << "kv_disk_read_mb        : "
                  << (static_cast<double>(arena.kv_disk_read_bytes) / (1024.0 * 1024.0))
                  << " MB\n"
                  << "hdd_snapshot_decision  : " << hdd_decision << "\n";
    }
    if (active_bname == "cuda") {
        std::cerr << "cuda_graph_replays: " << session->graph_replay_count() << "\n";
    }
    return 0;
}

} // namespace weft
