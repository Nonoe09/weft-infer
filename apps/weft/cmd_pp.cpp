// `weft pp`: two-node heterogeneous pipeline parallel.
//
//   weft pp --role tail --model <dir> --split auto --policy capacity
//           --vram-budget 3000MiB --port 47820 --psk-file ...
//   weft pp --role head --model <dir> --split auto --policy capacity
//           --vram-budget 3000MiB --peer <SERVER_IP>:47820 --psk-file ...
//           --concurrency 4 --prompt "..." --max-tokens 32
//
// Negotiation: both sides send their device profile (memory, bandwidth-derived
// layer/lm_head cost, concurrency, codecs) and the 5A link model. The exhaustive
// 5B-1 oracle then picks the cut from the exchanged numbers; each side recomputes
// it and rejects a disagreement. `--split <k>` remains a manual override.
//
// This file is only the CLI: option parsing, prompt preparation and the printed
// benchmark report. The stage machinery lives in `pp/` and is shared with
// `weft serve` in ClusterHead mode (POST /v1/cluster/connect).

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "pp/pp_head_session.hpp"
#include "pp/pp_options.hpp"
#include "pp/pp_stage.hpp"
#include "pp/pp_tail_server.hpp"
#include "udf/core/activation_codec.hpp"
#include "udf/core/chat_template.hpp"
#include "gguf_split_support.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/tokenizer.hpp"
#include "udf/core/vram_arena.hpp"
#include "udf/pal/mapped_file.hpp"
#include "weft_commands.hpp"

namespace weft {
namespace {

using pp::PpOptions;
using pp::WirePref;

void print_pp_usage(const char* argv0) {
    std::cout
        << "Usage: " << argv0 << " pp --role head|tail --model <dir> --split auto|N [options]\n\n"
        << "  --role <head|tail>      Stage role on this node (required)\n"
        << "  --model <dir>           HuggingFace model directory (same bytes on both nodes)\n"
        << "  --split auto|N          auto = 5B-1 oracle decides, N = manual cut (required)\n"
        << "  --policy balanced|capacity  Auto-placement objective (default: balanced)\n"
        << "  --vram-budget <spec>    Hard device budget, e.g. 3000MiB (enforced at load)\n"
        << "  --usable-memory <spec>  Planner memory ceiling when --vram-budget is unset\n"
        << "  --layer-ms <f>          Planner override for per-layer cost\n"
        << "  --lm-head-ms <f>        Planner override for lm_head cost\n"
        << "  --node-id <id>          Planner identity (default: role-backend)\n"
        << "  --backend <mode>        auto | cpu | metal | cuda (default: auto)\n"
        << "  --profile <json>        Optional profile.json for the backend planner\n"
        << "  --concurrency <N>       Independent sequences kept in flight: 1|4|8 (default: 1)\n"
        << "  --pp-allow-reconnect    Keep the transcript and wait for a fresh epoch\n"
        << "  --recv-timeout-ms <N>   Idle timeout before a stage counts as dead (default: 120000)\n"
        << "  --wire-codec <mode>     auto | fp16 | int8 (default: auto)\n"
        << "  --max-seq-len <N>       KV capacity per sequence (default: 2048)\n"
        << "  --max-batch-tokens <N>  Activation scratch capacity per step (default: 256)\n"
        << "  --threads <N>           CPU worker threads (default: auto)\n"
        << "  --psk <text>            Pre-shared HMAC key (>= 8 bytes)\n"
        << "  --psk-file <path>       Read the pre-shared key from a file\n\n"
        << "tail only:\n"
        << "  --bind <host>           Listen address (default: 0.0.0.0)\n"
        << "  --port <P>              Listen port (required)\n"
        << "  --max-tokens <N>        Safety cap on activation frames (default: 64)\n"
        << "  --dump-logits <path>    Write the first prefill's float32 logits (quality A/B)\n\n"
        << "head only:\n"
        << "  --peer <host:port>      Tail endpoint (required)\n"
        << "  --prompt <text>         Prompt string (replicated per concurrent sequence)\n"
        << "  --prompt-file <path>    Read the prompt from a file\n"
        << "  --chat                  Wrap the prompt in the model's chat template\n"
        << "  --system <text>         System prompt when --chat is active\n"
        << "  --max-tokens <N>        Maximum generated tokens per sequence (default: 64)\n"
        << "  --temp/--top-k/--top-p/--rep-penalty/--seed   Sampling controls\n";
}

bool parse_pp_cli(int argc, char** argv, PpOptions& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            o.show_help = true;
            return true;
        }
        if (a == "--role") { const char* v = need("--role"); if (!v) return false; o.role = v; continue; }
        if (a == "--model") { const char* v = need("--model"); if (!v) return false; o.model_dir = v; continue; }
        if (a == "--backend") { const char* v = need("--backend"); if (!v) return false; o.backend = v; continue; }
        if (a == "--profile") { const char* v = need("--profile"); if (!v) return false; o.profile_path = v; continue; }
        if (a == "--psk") { const char* v = need("--psk"); if (!v) return false; o.psk = v; continue; }
        if (a == "--psk-file") { const char* v = need("--psk-file"); if (!v) return false; o.psk_file = v; continue; }
        if (a == "--bind") { const char* v = need("--bind"); if (!v) return false; o.bind_host = v; continue; }
        if (a == "--port") {
            const char* v = need("--port");
            if (!v) return false;
            o.port = static_cast<std::uint32_t>(std::stoul(v));
            continue;
        }
        if (a == "--peer") { const char* v = need("--peer"); if (!v) return false; o.peer = v; continue; }
        if (a == "--prompt") { const char* v = need("--prompt"); if (!v) return false; o.prompt = v; continue; }
        if (a == "--prompt-file") { const char* v = need("--prompt-file"); if (!v) return false; o.prompt_file = v; continue; }
        if (a == "--system") { const char* v = need("--system"); if (!v) return false; o.system_prompt = v; continue; }
        if (a == "--chat") { o.chat = true; continue; }
        if (a == "--node-id") { const char* v = need("--node-id"); if (!v) return false; o.node_id = v; continue; }
        if (a == "--dump-logits") { const char* v = need("--dump-logits"); if (!v) return false; o.dump_logits = v; continue; }
        if (a == "--split") {
            const char* v = need("--split");
            if (!v) return false;
            if (std::string(v) == "auto") {
                o.split_auto = true;
            } else {
                o.split = static_cast<std::uint32_t>(std::stoul(v));
            }
            continue;
        }
        if (a == "--policy") {
            const char* v = need("--policy");
            if (!v) return false;
            o.policy = v;
            if (o.policy != "balanced" && o.policy != "capacity") {
                std::cerr << "--policy must be balanced or capacity\n";
                return false;
            }
            continue;
        }
        if (a == "--vram-budget") {
            const char* v = need("--vram-budget");
            if (!v) return false;
            auto parsed = udf::core::parse_vram_budget_string(v);
            if (!parsed.ok()) {
                std::cerr << "Invalid --vram-budget: " << parsed.status().message() << "\n";
                return false;
            }
            o.vram_budget_bytes = parsed.value();
            continue;
        }
        if (a == "--usable-memory") {
            const char* v = need("--usable-memory");
            if (!v) return false;
            auto parsed = udf::core::parse_vram_budget_string(v);
            if (!parsed.ok()) {
                std::cerr << "Invalid --usable-memory: " << parsed.status().message() << "\n";
                return false;
            }
            o.usable_memory_bytes = parsed.value();
            continue;
        }
        if (a == "--layer-ms") { const char* v = need("--layer-ms"); if (!v) return false; o.layer_ms = std::stod(v); continue; }
        if (a == "--lm-head-ms") { const char* v = need("--lm-head-ms"); if (!v) return false; o.lm_head_ms = std::stod(v); continue; }
        if (a == "--concurrency") {
            const char* v = need("--concurrency");
            if (!v) return false;
            o.concurrency = static_cast<std::uint32_t>(std::stoul(v));
            if (o.concurrency != 1 && o.concurrency != 4 && o.concurrency != 8) {
                std::cerr << "--concurrency must be 1, 4 or 8\n";
                return false;
            }
            continue;
        }
        if (a == "--pp-allow-reconnect") { o.allow_reconnect = true; continue; }
        if (a == "--recv-timeout-ms") { const char* v = need("--recv-timeout-ms"); if (!v) return false; o.recv_timeout_ms = static_cast<std::uint32_t>(std::stoul(v)); continue; }
        if (a == "--wire-codec") {
            const char* v = need("--wire-codec");
            if (!v) return false;
            const std::string mode = v;
            if (mode == "auto") o.wire_pref = WirePref::Auto;
            else if (mode == "fp16") o.wire_pref = WirePref::Fp16;
            else if (mode == "int8") o.wire_pref = WirePref::Int8;
            else {
                std::cerr << "--wire-codec must be auto, fp16 or int8\n";
                return false;
            }
            continue;
        }
        if (a == "--max-tokens") { const char* v = need("--max-tokens"); if (!v) return false; o.max_tokens = static_cast<std::uint32_t>(std::stoul(v)); continue; }
        if (a == "--max-seq-len") { const char* v = need("--max-seq-len"); if (!v) return false; o.max_seq_len = static_cast<std::uint32_t>(std::stoul(v)); continue; }
        if (a == "--max-batch-tokens") { const char* v = need("--max-batch-tokens"); if (!v) return false; o.max_batch_tokens = static_cast<std::uint32_t>(std::stoul(v)); continue; }
        if (a == "--threads") { const char* v = need("--threads"); if (!v) return false; o.threads = static_cast<std::uint32_t>(std::stoul(v)); continue; }
        if (a == "--temp") { const char* v = need("--temp"); if (!v) return false; o.temperature = std::stof(v); continue; }
        if (a == "--top-k") { const char* v = need("--top-k"); if (!v) return false; o.top_k = static_cast<std::uint32_t>(std::stoul(v)); continue; }
        if (a == "--top-p") { const char* v = need("--top-p"); if (!v) return false; o.top_p = std::stof(v); continue; }
        if (a == "--rep-penalty") { const char* v = need("--rep-penalty"); if (!v) return false; o.rep_penalty = std::stof(v); continue; }
        if (a == "--seed") { const char* v = need("--seed"); if (!v) return false; o.seed = std::stoull(v); continue; }
        std::cerr << "Unknown option '" << a << "'\n";
        return false;
    }
    return true;
}

bool load_psk(const PpOptions& o, udf::core::Psk& psk) {
    if (!o.psk_file.empty()) {
        std::string text;
        if (!read_text_file(o.psk_file, text)) {
            std::cerr << "Failed to read --psk-file " << o.psk_file << "\n";
            return false;
        }
        while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
        psk.assign(text.begin(), text.end());
    } else {
        psk.assign(o.psk.begin(), o.psk.end());
    }
    if (psk.size() < 8U) {
        std::cerr << "A pre-shared key of at least 8 bytes is required (--psk or --psk-file)\n";
        return false;
    }
    return true;
}

/// Tokenizes the prompt exactly the way the head will ship it (optional chat template).
bool encode_prompt(const PpOptions& o, std::string& prompt_text,
                   std::vector<std::int32_t>& tokens, std::string& err) {
    udf::core::BpeTokenizer tokenizer;
    udf::core::ChatTemplateKind chat_kind = udf::core::ChatTemplateKind::Raw;
    if (std::filesystem::path(o.model_dir).extension() == ".gguf") {
        MappedGgufSet gguf_set;
        if (auto st = map_gguf_set_ro(o.model_dir, gguf_set); !st.ok()) {
            err = "Failed to mmap GGUF: " + st.message();
            return false;
        }
        udf::core::GgufModelLoader loader;
        if (auto st = open_gguf_model_from_set(gguf_set, loader); !st.ok()) {
            err = "Failed to parse GGUF: " + st.message();
            return false;
        }
        if (auto st = loader.init_tokenizer(tokenizer); !st.ok()) {
            err = "Failed to init GGUF tokenizer: " + st.message();
            return false;
        }
        chat_kind = loader.chat_template_kind();
    } else {
        std::string tokenizer_json;
        if (!read_text_file(std::filesystem::path(o.model_dir) / "tokenizer.json", tokenizer_json)) {
            err = "Missing tokenizer.json";
            return false;
        }
        std::string tokenizer_cfg_json;
        read_text_file(std::filesystem::path(o.model_dir) / "tokenizer_config.json",
                       tokenizer_cfg_json);
        if (auto st = tokenizer.load_from_json_bytes(tokenizer_json, tokenizer_cfg_json); !st.ok()) {
            err = "Failed to parse tokenizer.json: " + st.message();
            return false;
        }
        std::string model_cfg_json;
        read_text_file(std::filesystem::path(o.model_dir) / "config.json", model_cfg_json);
        chat_kind = udf::core::detect_chat_template(
            udf::core::extract_json_string_field(model_cfg_json, "model_type"), tokenizer_cfg_json);
    }
    prompt_text = o.chat ? udf::core::render_chat_prompt(chat_kind, prompt_text, o.system_prompt)
                         : prompt_text;
    auto enc = tokenizer.encode(prompt_text, true);
    if (!enc.ok() || enc.value().empty()) {
        err = "Failed to encode the prompt";
        return false;
    }
    tokens = std::move(enc.value());
    return true;
}

void print_head_report(const PpOptions& opts, const pp::PpGenerationOutcome& r,
                       const std::string& peer) {
    const double wall_ms = r.wall_ms;
    const double agg_tok_s =
        wall_ms > 0.0 ? static_cast<double>(r.generated) * 1000.0 / wall_ms : 0.0;
    const double ttft_mean = pp::mean(r.ttft_ms);
    const double ttft_p95 = pp::percentile(r.ttft_ms, 0.95);
    const double tpot_mean = pp::mean(r.token_ms);
    const double tpot_p50 = pp::percentile(r.token_ms, 0.50);
    const double tpot_p95 = pp::percentile(r.token_ms, 0.95);
    const double head_avg = pp::mean(r.head_ms);
    const double net_avg = pp::mean(r.net_ms);
    const double tail_avg = pp::mean(r.tail_ms);
    const double seal_avg = pp::mean(r.seal_ms);
    const double open_avg = pp::mean(r.open_ms);

    std::printf("[pp] head split=%u peer=%s prompts=%u x %u tokens generated=%llu\n", r.split,
                peer.c_str(), opts.concurrency, opts.max_tokens,
                static_cast<unsigned long long>(r.generated));
    std::printf("[pp] ttft_ms mean=%.3f p95=%.3f tpot_ms mean=%.3f p50=%.3f p95=%.3f "
                "agg_tok_s=%.2f\n",
                ttft_mean, ttft_p95, tpot_mean, tpot_p50, tpot_p95, agg_tok_s);
    std::printf("[pp] per_step_ms head=%.3f net=%.3f tail=%.3f seal=%.3f open=%.3f "
                "int8_frames=%llu fp16_frames=%llu\n",
                head_avg, net_avg, tail_avg, seal_avg, open_avg,
                static_cast<unsigned long long>(r.int8_frames),
                static_cast<unsigned long long>(r.fp16_frames));
    std::printf("[pp] activation_bytes prefill=%llu decode=%llu\n",
                static_cast<unsigned long long>(r.prefill_bytes),
                static_cast<unsigned long long>(r.decode_bytes));
    std::printf("[pp] recovery faults=%u last=%s action=%s degraded=%s recovery_ms=%.3f "
                "recovered_tokens=%u epoch=%u\n",
                r.faults, r.last_fault.c_str(), r.recovery_action.c_str(),
                r.degraded ? "yes" : "no", r.recovery_ms, r.recovered_tokens, r.session_epoch);
    std::printf("[pp] json={\"role\":\"head\",\"split\":%u,\"concurrency\":%u,"
                "\"prompt_tokens\":%u,\"generated\":%llu,"
                "\"ttft_mean_ms\":%.3f,\"ttft_p95_ms\":%.3f,\"tpot_mean_ms\":%.3f,"
                "\"tpot_p50_ms\":%.3f,\"tpot_p95_ms\":%.3f,\"agg_tok_s\":%.2f,"
                "\"head_ms\":%.3f,\"net_ms\":%.3f,\"tail_ms\":%.3f,\"seal_ms\":%.3f,"
                "\"activation_prefill_bytes\":%llu,\"activation_decode_bytes\":%llu,"
                "\"int8_frames\":%llu,\"fp16_frames\":%llu,\"faults\":%u,"
                "\"last_fault\":\"%s\",\"recovery_action\":\"%s\","
                "\"degraded\":%s,\"recovery_ms\":%.3f,\"recovered_tokens\":%u}\n",
                r.split, opts.concurrency, r.prompt_tokens,
                static_cast<unsigned long long>(r.generated), ttft_mean, ttft_p95, tpot_mean,
                tpot_p50, tpot_p95, agg_tok_s, head_avg, net_avg, tail_avg, seal_avg,
                static_cast<unsigned long long>(r.prefill_bytes),
                static_cast<unsigned long long>(r.decode_bytes),
                static_cast<unsigned long long>(r.int8_frames),
                static_cast<unsigned long long>(r.fp16_frames), r.faults, r.last_fault.c_str(),
                r.recovery_action.c_str(), r.degraded ? "true" : "false", r.recovery_ms,
                r.recovered_tokens);
}

int run_head(const PpOptions& o, const udf::core::Psk& psk) {
    if (o.prompt.empty() && o.prompt_file.empty()) {
        std::cerr << "The head needs --prompt or --prompt-file\n";
        return 1;
    }
    if (o.peer.find(':') == std::string::npos) {
        std::cerr << "--peer must be host:port\n";
        return 1;
    }
    std::string prompt = o.prompt;
    if (!o.prompt_file.empty() && !read_text_file(o.prompt_file, prompt)) {
        std::cerr << "Failed to read prompt file\n";
        return 1;
    }
    std::string err;
    std::vector<std::int32_t> prompt_tokens;
    if (!encode_prompt(o, prompt, prompt_tokens, err)) {
        std::cerr << err << "\n";
        return 1;
    }
    if (prompt_tokens.size() > o.max_batch_tokens) {
        std::cerr << "prompt has " << prompt_tokens.size() << " tokens but --max-batch-tokens is "
                  << o.max_batch_tokens << "\n";
        return 1;
    }

    PpOptions stage_opts = o;
    if (prompt_tokens.size() + static_cast<std::size_t>(o.max_tokens) + 2U > o.max_seq_len) {
        stage_opts.max_seq_len =
            static_cast<std::uint32_t>(prompt_tokens.size() + o.max_tokens + 16U);
        std::cerr << "[pp] raising max_seq_len to " << stage_opts.max_seq_len << "\n";
    }

    pp::PpHeadSession session(stage_opts, psk);
    if (!session.connect(err)) {
        std::cerr << "stage handshake failed: " << err << "\n";
        return 1;
    }

    pp::PpGenerationRequest req;
    req.prompt_tokens = prompt_tokens;
    req.max_tokens = stage_opts.max_tokens;
    req.sampling.temperature = stage_opts.temperature;
    req.sampling.top_k = stage_opts.top_k;
    req.sampling.top_p = stage_opts.top_p;
    req.sampling.repetition_penalty = stage_opts.rep_penalty;
    req.sampling.seed = stage_opts.seed;

    udf::core::BpeTokenizer::StreamingDecoder decoder(session.tokenizer(), true);
    pp::PpTokenSink sink;
    sink.on_token = [&](std::uint32_t idx, std::int32_t token) {
        if (idx != 0U || stage_opts.concurrency != 1U) return;
        std::cout << decoder.push_token(token) << std::flush;
    };

    pp::PpGenerationOutcome outcome;
    const auto status = session.generate(req, stage_opts.concurrency, sink, outcome);
    if (outcome.insufficient_capacity) {
        std::printf("[pp] json={\"role\":\"head\",\"error\":\"insufficient_capacity\","
                    "\"fault\":\"%s\",\"action\":\"%s\",\"prompt_tokens\":%u,"
                    "\"committed_tokens\":%llu,\"required_bytes\":%llu,"
                    "\"usable_bytes\":%llu,\"split\":%u}\n",
                    outcome.last_fault.c_str(), outcome.recovery_action.c_str(),
                    outcome.prompt_tokens, static_cast<unsigned long long>(outcome.generated),
                    static_cast<unsigned long long>(outcome.required_bytes),
                    static_cast<unsigned long long>(outcome.usable_bytes), outcome.split);
        return 3;
    }
    if (!status.ok()) {
        std::cerr << "[pp] head failed: " << status.message() << "\n";
        return 1;
    }
    if (stage_opts.concurrency == 1U) std::cout << decoder.flush() << "\n";

    if (!outcome.degraded) session.finish_remote();
    print_head_report(stage_opts, outcome, o.peer);
    return 0;
}

}  // namespace

int cmd_pp(int argc, char** argv) {
    PpOptions opts;
    if (!parse_pp_cli(argc, argv, opts)) {
        print_pp_usage(argv[0]);
        return 1;
    }
    if (opts.show_help) {
        print_pp_usage(argv[0]);
        return 0;
    }
    if (opts.role != "head" && opts.role != "tail") {
        std::cerr << "--role must be head or tail\n";
        return 1;
    }
    if (opts.model_dir.empty() || (!opts.split_auto && opts.split == 0)) {
        std::cerr << "--model and --split auto|N are required\n";
        return 1;
    }
    if (opts.role == "tail" && opts.port == 0) {
        std::cerr << "The tail needs --port\n";
        return 1;
    }
    if (opts.role == "head" && opts.peer.find(':') == std::string::npos) {
        std::cerr << "The head needs --peer host:port\n";
        return 1;
    }
    if (opts.role == "head" && !opts.dump_logits.empty()) {
        std::cerr << "--dump-logits is a tail-side option\n";
        return 1;
    }
    udf::core::Psk psk;
    if (!load_psk(opts, psk)) return 1;
    return opts.role == "tail" ? pp::run_tail_server(opts, psk) : run_head(opts, psk);
}

}  // namespace weft
