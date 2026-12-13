// Milestone 5C: automatic placement, credit-bounded microbatch pipelining and
// threshold-adaptive INT8 activations for `weft pp`.
//
//   weft pp --role tail --model <dir> --split auto --policy capacity
//           --vram-budget 3000MiB --port 47820 --psk-file ...
//   weft pp --role head --model <dir> --split auto --policy capacity
//           --vram-budget 3000MiB --peer 192.168.1.102:47820 --psk-file ...
//           --concurrency 4 --prompt "..." --max-tokens 32
//
// Negotiation: both sides send their device profile (memory, bandwidth-derived
// layer/lm_head cost, concurrency, codecs) and the 5A link model. The exhaustive
// 5B-1 oracle then picks the cut from the exchanged numbers; each side recomputes
// it and rejects a disagreement. `--split <k>` remains a manual override.
//
// Codec: FP16 below 64 KiB of payload, symmetric per-token INT8 at or above it
// when both sides support it; `--wire-codec` forces either mode for A/B runs.
//
// Pipelining: up to `--concurrency` independent sequences are kept in flight.
// A core PpMicrobatchLedger enforces the byte/slot credit window and per-request
// microbatch ordering, so the scheduler never overruns the receiver or mixes
// replies from different requests.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "udf/backends/execution_context.hpp"
#include "udf/core/activation_codec.hpp"
#include "udf/core/chat_template.hpp"
#include "udf/core/cluster_protocol.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/pp_ledger.hpp"
#include "udf/core/pp_negotiation.hpp"
#include "udf/core/pp_recovery.hpp"
#include "udf/core/roofline.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/stage_contract_io.hpp"
#include "udf/core/stage_executor.hpp"
#include "udf/core/tokenizer.hpp"
#include "udf/core/vram_arena.hpp"
#include "udf/pal/async_transport.hpp"
#include "udf/pal/mapped_file.hpp"
#include "weft_commands.hpp"

namespace weft {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t idx = static_cast<std::size_t>(std::min<double>(
        static_cast<double>(v.size() - 1), p * static_cast<double>(v.size() - 1)));
    return v[idx];
}

double mean(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}

constexpr std::size_t kMaxFrameBytes = 64U * 1024U * 1024U;

enum class WirePref : std::uint8_t { Auto = 0, Fp16 = 1, Int8 = 2 };

struct PpOptions {
    std::string role;
    std::string model_dir;
    std::string backend = "auto";
    std::string profile_path;
    std::string psk;
    std::string psk_file;
    std::string bind_host = "0.0.0.0";
    std::uint32_t port = 0;
    std::string peer;
    std::string prompt;
    std::string prompt_file;
    std::string system_prompt = "You are a helpful assistant.";
    std::string node_id;
    std::string dump_logits;

    bool split_auto = false;
    std::uint32_t split = 0;
    std::string policy = "balanced";

    std::uint64_t vram_budget_bytes = 0;
    std::uint64_t usable_memory_bytes = 0;
    double layer_ms = 0.0;
    double lm_head_ms = 0.0;

    std::uint32_t concurrency = 1;
    WirePref wire_pref = WirePref::Auto;

    bool allow_reconnect = false;
    std::uint32_t recv_timeout_ms = 120000;
    std::uint32_t reconnect_wait_ms = 60000;

    std::uint32_t max_tokens = 64;
    std::uint32_t max_seq_len = 2048;
    std::uint32_t max_batch_tokens = 256;
    std::uint32_t threads = 0;
    bool chat = false;
    float temperature = 0.0f;
    std::uint32_t top_k = 40;
    float top_p = 0.95f;
    float rep_penalty = 1.0f;
    std::uint64_t seed = 42;
    bool show_help = false;
};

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
        << "  --chat                  Wrap the prompt in the Qwen chat template\n"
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
        if (a == "--help" || a == "-h") { o.show_help = true; return true; }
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
            if (o.concurrency > udf::core::PpMicrobatchLedger::kMaxRequests) {
                std::cerr << "--concurrency exceeds the ledger capacity\n";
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

udf::core::PlacementPolicy placement_policy(const PpOptions& o) {
    return o.policy == "capacity" ? udf::core::PlacementPolicy::Capacity
                                  : udf::core::PlacementPolicy::Balanced;
}

std::string planned_backend(const PpOptions& o) {
    if (o.backend == "cpu" || o.backend == "metal" || o.backend == "cuda") return o.backend;
    if (udf::backends::is_cuda_device_available()) return "cuda";
    if (udf::backends::is_metal_device_available()) return "metal";
    return "cpu";
}

struct ModelInfo {
    explicit ModelInfo(udf::core::ByteRegionOpener opener) : loader(std::move(opener)) {}

    udf::core::HfModelLoader loader;
    udf::core::ModelConfig total_cfg{};
    udf::core::StageContract base{};
    std::uint64_t bytes_per_layer = 1;
    std::uint64_t vocab_bytes = 0;
    std::uint32_t total_layers = 0;
};

bool open_model(const PpOptions& o, ModelInfo& mi) {
    auto opener = [](const std::string& path)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(path);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };
    mi = ModelInfo(opener);
    if (auto st = mi.loader.open(o.model_dir); !st.ok()) {
        std::cerr << "Failed to open HF model: " << st.message() << "\n";
        return false;
    }
    mi.total_cfg = mi.loader.config();
    if (mi.total_cfg.num_hidden_layers < 2U) {
        std::cerr << "The model needs at least two layers for a pipeline split\n";
        return false;
    }
    mi.total_layers = mi.total_cfg.num_hidden_layers;
    mi.vocab_bytes = static_cast<std::uint64_t>(mi.total_cfg.vocab_size) *
                     mi.total_cfg.hidden_size * sizeof(std::uint16_t);

    mi.base.model_digest = udf::core::compute_model_digest(mi.total_cfg, mi.loader.weights());
    std::string tokenizer_json;
    read_text_file(std::filesystem::path(o.model_dir) / "tokenizer.json", tokenizer_json);
    mi.base.tokenizer_digest = udf::core::compute_tokenizer_digest(tokenizer_json);
    mi.base.quant_method = mi.loader.quant_metadata().quant_method;
    mi.base.bits = mi.loader.quant_metadata().bits;
    mi.base.group_size = mi.loader.quant_metadata().group_size;
    mi.base.wire_codec = 1;
    mi.base.hidden_size = mi.total_cfg.hidden_size;
    mi.base.total_layers = mi.total_layers;
    mi.base.stage_begin = 0;
    mi.base.stage_end = 0;

    std::uint64_t layer_bytes = 0;
    for (const auto& t : mi.loader.weights().list_tensors()) {
        if (t.name == "model.embed_tokens.weight" || t.name == "lm_head.weight" ||
            t.name == "model.norm.weight") {
            continue;
        }
        layer_bytes += t.byte_size;
    }
    mi.bytes_per_layer = std::max<std::uint64_t>(layer_bytes / mi.total_layers, 1ULL);
    return true;
}

udf::core::PpNodeProfile build_local_profile(const PpOptions& o, const ModelInfo& mi,
                                  const std::string& backend, const std::string& node_id,
                                  const std::string& profile_path) {
    udf::core::PpNodeProfile p;
    p.node_id = node_id;
    p.backend = backend == "cuda" ? udf::core::PpBackendKind::Cuda
               : backend == "metal" ? udf::core::PpBackendKind::Metal
                                    : udf::core::PpBackendKind::Cpu;
    p.usable_memory_bytes = o.usable_memory_bytes;
    if (p.usable_memory_bytes == 0) p.usable_memory_bytes = o.vram_budget_bytes;
    if (p.usable_memory_bytes == 0) p.usable_memory_bytes = 1ULL << 40;
    p.vram_budget_bytes = o.vram_budget_bytes;
    p.max_concurrency = o.concurrency;
    p.wire_flags = udf::core::kPpWireFp16 | udf::core::kPpWireInt8;

    double bw_gbps = resolve_baseline_bw_gbps(profile_path, backend);
    if (!(bw_gbps > 0.0)) bw_gbps = backend == "cpu" ? 20.0 : 50.0;
    const double bytes_per_ms = bw_gbps * 1.0e6;
    p.layer_ms = o.layer_ms > 0.0 ? o.layer_ms
                                  : static_cast<double>(mi.bytes_per_layer) / bytes_per_ms;
    p.lm_head_ms = o.lm_head_ms > 0.0
                       ? o.lm_head_ms
                       : static_cast<double>(mi.vocab_bytes) / bytes_per_ms;
    p.layer_ms = std::max(p.layer_ms, 1.0e-3);
    p.lm_head_ms = std::max(p.lm_head_ms, 1.0e-3);
    p.vocab_bytes = mi.vocab_bytes;
    return p;
}

struct SplitPlan {
    std::uint32_t split = 0;
    udf::core::PpPlanCosts costs{};
};

bool decide_split(const ModelInfo& mi, const udf::core::PpNodeProfile& head, const udf::core::PpNodeProfile& tail,
                  const udf::core::PpLinkProfile& link, udf::core::PlacementPolicy policy,
                  std::int32_t requested, SplitPlan& out, std::string& err) {
    udf::core::PpNodeCost a{head.node_id, head.usable_memory_bytes, head.layer_ms, head.lm_head_ms,
                            head.vocab_bytes};
    udf::core::PpNodeCost b{tail.node_id, tail.usable_memory_bytes, tail.layer_ms, tail.lm_head_ms,
                            tail.vocab_bytes};
    udf::core::PpLinkCost cost;
    cost.decode_rtt_ms = link.decode_rtt_ms;
    cost.decode_bytes_per_token = link.decode_bytes_per_token;
    cost.decode_bw_bytes_per_ms = link.decode_bw_bytes_per_ms;
    cost.prefill_bytes = link.prefill_bytes;
    cost.prefill_bw_bytes_per_ms = link.prefill_bw_bytes_per_ms;
    cost.embed_ms = link.embed_ms;

    const auto plan = udf::core::plan_two_node_pp_exhaustive(
        mi.total_layers, mi.bytes_per_layer, a, b, cost, policy,
        requested >= 0 ? requested : -1);
    if (requested >= 0) {
        // A manual cut is a placement decision, not a search: validate it
        // directly instead of letting the oracle reorder the two hosts.
        const std::uint32_t l0 = static_cast<std::uint32_t>(requested);
        const std::uint32_t l1 = mi.total_layers - l0;
        if (l0 == 0U || l1 == 0U) {
            err = "the manual split leaves an empty stage";
            return false;
        }
        const std::uint64_t b0 = static_cast<std::uint64_t>(l0) * mi.bytes_per_layer +
                                 head.vocab_bytes;
        const std::uint64_t b1 = static_cast<std::uint64_t>(l1) * mi.bytes_per_layer +
                                 tail.vocab_bytes;
        if (b0 > head.usable_memory_bytes || b1 > tail.usable_memory_bytes) {
            err = "the manual split exceeds a node's memory budget";
            return false;
        }
        out.split = l0;
        if (plan.feasible && plan.stages.size() == 2U && plan.stages[0].node_id == head.node_id) {
            out.costs = plan;
        } else {
            udf::core::PpPlanCosts composed;
            composed.feasible = true;
            composed.stages.push_back({head.node_id, 0U, l0});
            composed.stages.push_back({tail.node_id, l0, l1});
            composed.stage0_bytes = b0;
            composed.stage1_bytes = b1;
            const double decode_comm =
                (link.decode_rtt_ms +
                 link.decode_bytes_per_token / link.decode_bw_bytes_per_ms) *
                (1.0 + 0.05);
            const double prefill_comm =
                (link.decode_rtt_ms + link.prefill_bytes / link.prefill_bw_bytes_per_ms) *
                (1.0 + 0.13);
            const double stage_ms = static_cast<double>(l0) * head.layer_ms +
                                    static_cast<double>(l1) * tail.layer_ms + tail.lm_head_ms;
            composed.decode_ms_per_token = stage_ms + decode_comm;
            composed.prefill_ms_per_chunk = stage_ms + prefill_comm;
            out.costs = composed;
        }
        return true;
    }
    if (!plan.feasible || plan.stages.size() != 2U) {
        err = "no feasible two-stage plan for the exchanged profiles";
        return false;
    }
    if (plan.stages[0].node_id != head.node_id) {
        err = "the oracle prefers the opposite node order; swap --role on the two hosts";
        return false;
    }
    if (plan.stages[0].layer_count == 0U || plan.stages[1].layer_count == 0U) {
        err = "the oracle produced an empty stage";
        return false;
    }
    out.split = plan.stages[0].layer_count;
    out.costs = plan;
    return true;
}

std::unique_ptr<udf::backends::IExecutionSession> create_session(
    const PpOptions& o, const std::string& profile_path, std::string& backend) {
    auto make_cpu = [&]() {
        udf::backends::CpuSessionOptions opts;
        opts.profile_path = profile_path;
        opts.threads_override = o.threads;
        opts.max_seq_len = o.max_seq_len;
        opts.max_seqs = o.concurrency;
        return udf::backends::create_cpu_execution_session(opts);
    };
    auto make_cuda = [&]() {
        udf::backends::CudaSessionOptions opts;
        opts.profile_path = profile_path;
        opts.max_seq_len = o.max_seq_len;
        opts.max_seqs = o.concurrency;
        opts.cpu_threads_override = o.threads;
        opts.vram_budget_bytes = o.vram_budget_bytes;
        return udf::backends::create_cuda_execution_session(opts);
    };
    auto make_metal = [&]() {
        udf::backends::MetalSessionOptions opts;
        opts.profile_path = profile_path;
        opts.max_seq_len = o.max_seq_len;
        opts.max_seqs = o.concurrency;
        opts.vram_budget_bytes = o.vram_budget_bytes;
        return udf::backends::create_metal_execution_session(opts);
    };

    std::unique_ptr<udf::backends::IExecutionSession> session;
    if (o.backend == "cpu") {
        session = make_cpu();
    } else if (o.backend == "cuda") {
        if (!udf::backends::is_cuda_device_available()) {
            std::cerr << "Requested --backend cuda, but no CUDA device is available\n";
            return nullptr;
        }
        session = make_cuda();
    } else if (o.backend == "metal") {
        if (!udf::backends::is_metal_device_available()) {
            std::cerr << "Requested --backend metal, but MTLCreateSystemDefaultDevice() returned nil\n";
            return nullptr;
        }
        session = make_metal();
    } else if (udf::backends::is_cuda_device_available()) {
        session = make_cuda();
        if (!session) session = make_cpu();
    } else if (udf::backends::is_metal_device_available()) {
        session = make_metal();
        if (!session) session = make_cpu();
    } else {
        session = make_cpu();
    }
    if (session) backend = session->backend_name();
    return session;
}

struct StageRuntime {
    std::unique_ptr<udf::backends::IExecutionSession> session;
    udf::core::MvpEngine engine;
    udf::core::StageContract contract{};
    udf::core::ModelConfig cfg{};
    std::string backend_name;
    bool supports_int8 = false;
};

bool load_stage(const PpOptions& o, ModelInfo& mi, std::uint32_t split,
                udf::core::StageRole role, StageRuntime& rt) {
    udf::core::LayerSliceSpec slice;
    slice.stage_begin = role == udf::core::StageRole::Head ? 0U : (role == udf::core::StageRole::Local ? 0U : split);
    slice.stage_end = role == udf::core::StageRole::Head ? split : mi.total_layers;
    slice.load_embed = role != udf::core::StageRole::Tail;
    slice.load_lm_head = role != udf::core::StageRole::Head;
    if (auto st = mi.loader.apply_layer_slice(slice); !st.ok()) {
        std::cerr << "Failed to apply layer slice: " << st.message() << "\n";
        return false;
    }

    const std::string profile_path = resolve_or_auto_profile(o.profile_path, true);
    rt.session = create_session(o, profile_path, rt.backend_name);
    if (!rt.session) {
        std::cerr << "Failed to create the " << o.backend << " execution session\n";
        return false;
    }
    const std::uint32_t batch_capacity = std::max(o.max_batch_tokens, 8U);
    if (auto st = rt.session->load_from_safetensors(mi.loader.config(), mi.loader.weights(),
                                                   batch_capacity);
        !st.ok()) {
        std::cerr << "Failed to load " << rt.backend_name << " weights: " << st.message() << "\n";
        return false;
    }
    rt.cfg = mi.loader.config();
    if (auto st = rt.engine.initialize(rt.cfg, rt.session->model_weights(), rt.session.get(),
                                       batch_capacity, o.concurrency, o.max_seq_len);
        !st.ok()) {
        std::cerr << "Failed to initialize MvpEngine: " << st.message() << "\n";
        return false;
    }
    rt.engine.set_stage_mode(
        role == udf::core::StageRole::Head
            ? udf::core::MvpEngine::StageMode::Head
            : (role == udf::core::StageRole::Tail ? udf::core::MvpEngine::StageMode::Tail
                                                  : udf::core::MvpEngine::StageMode::Full));
    rt.supports_int8 = rt.session->supports_int8_codec();
    rt.contract = mi.base;
    rt.contract.stage_begin = slice.stage_begin;
    rt.contract.stage_end = slice.stage_end;

    const auto stats = rt.session->weight_stats();
    std::cerr << "[pp] role="
              << (role == udf::core::StageRole::Head
                      ? "head"
                      : (role == udf::core::StageRole::Tail ? "tail" : "local"))
              << " backend=" << rt.backend_name << " layers=[" << rt.contract.stage_begin << ","
              << rt.contract.stage_end << ") of " << mi.total_layers
              << " hidden=" << rt.cfg.hidden_size << " resident_mb="
              << (static_cast<double>(stats.total_resident_weight_bytes) / (1024.0 * 1024.0))
              << " int8=" << (rt.supports_int8 ? "yes" : "no") << " concurrency="
              << o.concurrency << " contract=" << std::hex;
    for (int i = 0; i < 4; ++i) std::cerr << static_cast<int>(rt.contract.model_digest[i]);
    std::cerr << std::dec << "\n";
    return true;
}

bool send_message(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk,
                  udf::core::FrameType type, std::uint32_t epoch, std::uint32_t seq,
                  const udf::core::WeftFrameHeader& base, const void* payload,
                  std::uint32_t bytes) {
    udf::core::WeftFrameHeader h = base;
    h.frame_type = type;
    h.session_epoch = epoch;
    h.seq_generation = seq;
    h.payload_bytes = bytes;
    const auto frame = udf::core::seal_frame(
        h, static_cast<const std::uint8_t*>(payload), bytes, psk);
    return t.send_frame(frame.data(), frame.size(), udf::pal::Deadline::after_ms(60000)).ok();
}

struct Received {
    udf::core::WeftFrameHeader header{};
    std::vector<std::uint8_t> bytes;
    const std::uint8_t* payload = nullptr;
    double open_ms = 0.0;
};

bool recv_checked(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, Received& out,
                  std::uint32_t timeout_ms, std::string& err) {
    const auto io = t.recv_frame(out.bytes, kMaxFrameBytes,
                                 udf::pal::Deadline::after_ms(timeout_ms));
    if (!io.ok()) {
        err = std::string("recv: ") + udf::pal::io_status_name(io.status) +
              (io.detail.empty() ? "" : (" " + io.detail));
        return false;
    }
    const auto t_open0 = Clock::now();
    udf::core::OpenedFrame opened{};
    const auto rej = udf::core::open_frame(out.bytes.data(), out.bytes.size(), psk,
                                           udf::core::FrameLimits{}, opened);
    out.open_ms = ms_since(t_open0);
    if (rej != udf::core::FrameReject::Ok) {
        err = std::string("frame rejected: ") + udf::core::frame_reject_name(rej);
        return false;
    }
    out.header = opened.header;
    out.payload = opened.payload;
    return true;
}

// head hello -> tail hello -> head ack. Both sides verify identity and agree on
// the cut before loading a single weight.
bool handshake_head(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, ModelInfo& mi,
                    const udf::core::PpNodeProfile& self, const udf::core::PpLinkProfile& link,
                    udf::core::PlacementPolicy policy, std::int32_t requested,
                    SplitPlan& plan, udf::core::PpNodeProfile& peer, std::string& err) {
    udf::core::ReplayGuard guard;
    udf::core::WeftFrameHeader base{};
    const udf::core::PpHellow hello{mi.base, self, link, static_cast<std::uint32_t>(policy),
                                    requested, mi.total_layers};
    const auto payload = udf::core::encode_pp_hello(hello);
    if (!send_message(t, psk, udf::core::FrameType::Control, 1, 1, base, payload.data(),
                      static_cast<std::uint32_t>(payload.size()))) {
        err = "failed to send the stage hello";
        return false;
    }
    Received rx;
    if (!recv_checked(t, psk, rx, 15000, err)) return false;
    if (guard.observe(rx.header.session_epoch, rx.header.seq_generation) !=
        udf::core::FrameReject::Ok) {
        err = "stale or replayed hello";
        return false;
    }
    udf::core::PpHellow reply{};
    if (!udf::core::decode_pp_hello(rx.payload, rx.header.payload_bytes, reply)) {
        err = "malformed stage hello";
        return false;
    }
    if (auto st = udf::core::verify_stage_identity(mi.base, reply.contract); !st.ok()) {
        err = st.message();
        return false;
    }
    peer = reply.node;
    if (reply.node.max_concurrency != self.max_concurrency) {
        err = "both nodes must use the same --concurrency";
        return false;
    }
    if (reply.requested_split < 1 ||
        static_cast<std::uint32_t>(reply.requested_split) >= mi.total_layers) {
        err = "peer returned an invalid split";
        return false;
    }
    SplitPlan recomputed;
    if (!decide_split(mi, self, reply.node, link, policy, reply.requested_split, recomputed,
                      err)) {
        return false;
    }
    if (recomputed.split != static_cast<std::uint32_t>(reply.requested_split)) {
        err = "local planner disagrees with the peer's cut";
        return false;
    }
    plan = recomputed;
    if (!send_message(t, psk, udf::core::FrameType::Control, 1, 2, base, nullptr, 0)) {
        err = "failed to acknowledge the stage hello";
        return false;
    }
    return true;
}

bool handshake_tail(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, ModelInfo& mi,
                    const udf::core::PpNodeProfile& self, SplitPlan& plan, udf::core::PpNodeProfile& head,
                    udf::core::PpLinkProfile& link, std::string& err) {
    udf::core::ReplayGuard guard;
    Received rx;
    if (!recv_checked(t, psk, rx, 15000, err)) return false;
    udf::core::PpHellow hello{};
    if (!udf::core::decode_pp_hello(rx.payload, rx.header.payload_bytes, hello)) {
        err = "malformed stage hello";
        return false;
    }
    if (guard.observe(rx.header.session_epoch, rx.header.seq_generation) !=
        udf::core::FrameReject::Ok) {
        err = "stale or replayed hello";
        return false;
    }
    if (auto st = udf::core::verify_stage_identity(mi.base, hello.contract); !st.ok()) {
        err = st.message();
        return false;
    }
    if (hello.node.max_concurrency != self.max_concurrency) {
        err = "both nodes must use the same --concurrency";
        return false;
    }
    const auto policy = hello.policy == 0U ? udf::core::PlacementPolicy::Capacity
                                           : udf::core::PlacementPolicy::Balanced;
    if (!decide_split(mi, hello.node, self, hello.link, policy, hello.requested_split, plan,
                      err)) {
        return false;
    }
    head = hello.node;
    link = hello.link;

    // Reply with our profile and the agreed cut.
    udf::core::WeftFrameHeader base{};
    const udf::core::PpHellow reply{mi.base, self, hello.link, hello.policy,
                                    static_cast<std::int32_t>(plan.split), mi.total_layers};
    const auto payload = udf::core::encode_pp_hello(reply);
    if (!send_message(t, psk, udf::core::FrameType::Control, 1, 1, base, payload.data(),
                      static_cast<std::uint32_t>(payload.size()))) {
        err = "failed to send the stage hello";
        return false;
    }
    if (!recv_checked(t, psk, rx, 15000, err)) return false;
    if (guard.observe(rx.header.session_epoch, rx.header.seq_generation) !=
        udf::core::FrameReject::Ok) {
        err = "stale or replayed hello ack";
        return false;
    }
    return true;
}

udf::core::PpSignal signal_from_io(udf::pal::IoStatus status) {
    switch (status) {
        case udf::pal::IoStatus::Ok: return udf::core::PpSignal::Ok;
        case udf::pal::IoStatus::Timeout: return udf::core::PpSignal::Timeout;
        case udf::pal::IoStatus::Closed: return udf::core::PpSignal::Closed;
        case udf::pal::IoStatus::Truncated: return udf::core::PpSignal::Truncated;
        case udf::pal::IoStatus::Malformed: return udf::core::PpSignal::Malformed;
        default: return udf::core::PpSignal::Other;
    }
}

// Full-model footprint for the post-fault capacity decision: packed weights from
// the checkpoint metadata plus the exact KV/scratch the engine will allocate.
struct CapacityEstimate {
    std::uint64_t weights = 0;
    std::uint64_t kv = 0;
    std::uint64_t scratch = 0;
    std::uint64_t total = 0;
};

bool estimate_full_model(const PpOptions& o, CapacityEstimate& est) {
    auto opener = [](const std::string& path)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(path);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };
    udf::core::HfModelLoader loader(opener);
    if (!loader.open(o.model_dir).ok()) return false;
    for (const auto& t : loader.weights().list_tensors()) est.weights += t.byte_size;
    const auto& cfg = loader.config();
    auto sp = udf::core::ActivationScratchpadPlan::build(
        cfg, std::max(o.max_batch_tokens, 8U), std::max(o.concurrency, 8U), 2);
    if (sp.ok()) est.scratch = sp.value().total_bytes;
    auto kv = udf::core::PagedKvPoolPlan::build(cfg, o.max_seq_len, o.concurrency, 0, 2);
    if (kv.ok()) est.kv = kv.value().total_kv_bytes;
    est.total = est.weights + est.scratch + est.kv;
    return true;
}

bool send_fin(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, std::uint32_t seq) {
    udf::core::WeftFrameHeader base{};
    base.flags = 1U;
    return send_message(t, psk, udf::core::FrameType::Control, 1, seq, base, nullptr, 0);
}

int run_tail(const PpOptions& o, const udf::core::Psk& psk) {
    for (;;) {
        ModelInfo mi(nullptr);
        if (!open_model(o, mi)) return 1;
        const std::string backend = planned_backend(o);
        const std::string profile_path = resolve_or_auto_profile(o.profile_path, true);
        const std::string node_id = o.node_id.empty() ? ("tail-" + backend) : o.node_id;
        const udf::core::PpNodeProfile self =
            build_local_profile(o, mi, backend, node_id, profile_path);

        std::string err;
        auto listener = udf::pal::create_async_listener(
            o.bind_host, static_cast<std::uint16_t>(o.port), err);
        if (!listener.ok()) {
            std::cerr << "listen failed: " << err << " (" << listener.status().message() << ")\n";
            return 1;
        }
        std::cerr << "[pp] tail listening on " << o.bind_host << ":" << o.port << " (psk "
                  << psk.size() << " bytes, concurrency " << o.concurrency << ")\n";
        auto t = std::move(listener.value());
        if (!t->accept(udf::pal::Deadline::never()).ok()) {
            std::cerr << "accept failed\n";
            return 1;
        }
        SplitPlan plan;
        udf::core::PpNodeProfile head{};
        udf::core::PpLinkProfile link{};
        if (!handshake_tail(*t, psk, mi, self, plan, head, link, err)) {
            std::cerr << "stage handshake failed: " << err << "\n";
            return 1;
        }
        std::cerr << "[pp] handshake ok: split=" << plan.split << " peer=" << head.node_id
                  << " planner_decode_ms=" << plan.costs.decode_ms_per_token
                  << " stage_bytes=" << plan.costs.stage0_bytes << "/" << plan.costs.stage1_bytes
                  << "\n";

        StageRuntime rt;
        if (!load_stage(o, mi, plan.split, udf::core::StageRole::Tail, rt)) return 1;

        // Tell the head the stage is warm before it starts timing. Without this the
        // first send would block on our weight upload and pollute TTFT.
        {
            udf::core::WeftFrameHeader ready_base{};
            if (!send_message(*t, psk, udf::core::FrameType::Control, 1, 2, ready_base, nullptr,
                              0)) {
                std::cerr << "failed to announce readiness\n";
                return 1;
            }
        }

        const std::uint32_t hidden = rt.cfg.hidden_size;
        const std::uint32_t capacity = std::max(o.max_batch_tokens, 8U);
        std::vector<std::int32_t> positions(o.max_seq_len);
        std::vector<std::int32_t> slots(capacity, 0);
        udf::core::SamplingParams sampling;
        sampling.temperature = o.temperature;
        sampling.top_k = o.top_k;
        sampling.top_p = o.top_p;
        sampling.repetition_penalty = o.rep_penalty;
        sampling.seed = o.seed;

        const std::uint32_t frame_budget = o.max_tokens + 16U;
        std::vector<std::uint32_t> next_mb(o.concurrency, 0U);
        udf::core::ReplayGuard guard;
        Received rx;
        // token + tail_ms + the sampler state after this draw, so a degraded head
        // can resume the exact random stream (RFC-005 §7.1).
        std::vector<std::uint8_t> reply(16);
        std::vector<std::uint8_t> reply_frame(4 + udf::core::kFrameHeaderBytes + reply.size());
        std::uint32_t accepted = 0;
        std::uint32_t seq = 2;
        std::uint32_t epoch = 1;
        std::uint64_t bytes_in = 0;
        std::uint64_t fp16_frames = 0;
        std::uint64_t int8_frames = 0;
        bool dumped = false;
        int rc = 0;

        while (true) {
            if (!recv_checked(*t, psk, rx, o.recv_timeout_ms, err)) {
                std::cerr << "[pp] tail fault: " << err << "\n";
                rc = 1;
                break;
            }
            const auto rej = guard.observe(rx.header.session_epoch, rx.header.seq_generation);
            if (rej == udf::core::FrameReject::StaleEpoch ||
                rej == udf::core::FrameReject::ReplayedFrame) {
                std::cerr << "[pp] tail dropped a stale frame (epoch " << rx.header.session_epoch
                          << ")\n";
                continue;
            }
            if (rej != udf::core::FrameReject::Ok) {
                std::cerr << "tail rejected a frame: " << udf::core::frame_reject_name(rej)
                          << "\n";
                rc = 1;
                break;
            }
            epoch = rx.header.session_epoch;
            if (rx.header.frame_type == udf::core::FrameType::Control) {
                if ((rx.header.flags & 1U) != 0U) {
                    send_fin(*t, psk, ++seq);
                    break;
                }
                std::cerr << "unexpected control frame\n";
                rc = 1;
                break;
            }
            const std::uint32_t rows = rx.header.rows;
            const std::uint32_t req = static_cast<std::uint32_t>(rx.header.request_id);
            if (req >= o.concurrency) {
                std::cerr << "request id " << req << " exceeds --concurrency\n";
                rc = 1;
                break;
            }
            if (rx.header.microbatch_id != next_mb[req]) {
                std::cerr << "out-of-order microbatch " << rx.header.microbatch_id
                          << " for request " << req << " (expected " << next_mb[req] << ")\n";
                rc = 1;
                break;
            }
            if (rows == 0U || rows > capacity) {
                std::cerr << "activation rows " << rows << " exceed capacity " << capacity
                          << "\n";
                rc = 1;
                break;
            }
            const bool int8 = rx.header.codec == udf::core::FrameCodec::Int8;
            const std::size_t expect_bytes =
                int8 ? static_cast<std::size_t>(rows) * (hidden + 2U)
                     : static_cast<std::size_t>(rows) * hidden * sizeof(std::uint16_t);
            if (rx.header.cols != hidden || rx.header.payload_bytes != expect_bytes ||
                rx.payload == nullptr) {
                std::cerr << "malformed activation frame (codec="
                          << static_cast<int>(rx.header.codec)
                          << " bytes=" << rx.header.payload_bytes << " expected=" << expect_bytes
                          << ")\n";
                rc = 1;
                break;
            }
            if (accepted >= frame_budget) {
                std::cerr << "activation budget exhausted (--max-tokens " << o.max_tokens << ")\n";
                rc = 1;
                break;
            }
            if (rx.header.model_digest != rt.contract.model_digest) {
                std::cerr << "activation frame carries a different model digest\n";
                rc = 1;
                break;
            }
            const std::uint32_t base_pos = rx.header.token_begin;
            if (base_pos + rows > o.max_seq_len) {
                std::cerr << "activating rows beyond the position capacity\n";
                rc = 1;
                break;
            }
            for (std::uint32_t i = 0; i < rows; ++i) {
                positions[i] = static_cast<std::int32_t>(base_pos + i);
                slots[i] = static_cast<std::int32_t>(req);
            }
            std::int32_t last_idx = static_cast<std::int32_t>(rows - 1);
            const std::int32_t active_slot = static_cast<std::int32_t>(req);

            udf::core::StepBatchInput in{};
            in.positions = positions.data();
            in.token_seq_slots = slots.data();
            in.num_tokens = rows;
            in.last_token_indices = &last_idx;
            in.active_seq_slots = &active_slot;
            in.num_seqs = 1;
            in.stage_activation = const_cast<std::uint8_t*>(rx.payload);
            in.stage_activation_bytes = rx.header.payload_bytes;

            std::int32_t token = 0;
            udf::core::StepBatchOutput out{};
            out.sampled_token_ids = &token;
            out.num_seqs = 1;
            rt.engine.set_stage_activation_codec(
                int8 ? udf::core::MvpEngine::StageActivationCodec::Int8
                     : udf::core::MvpEngine::StageActivationCodec::Fp16);
            const auto t0 = Clock::now();
            if (auto st = rt.engine.step(in, sampling, out); !st.ok()) {
                std::cerr << "tail step failed: " << st.message() << "\n";
                rc = 1;
                break;
            }
            const double step_ms = ms_since(t0);

            if (!o.dump_logits.empty() && !dumped) {
                std::vector<float> logits(rt.cfg.vocab_size, 0.0f);
                bool have = rt.session->copy_last_step_logits(logits.data(), logits.size()).ok();
                if (!have && out.logits) {
                    std::memcpy(logits.data(), out.logits, logits.size() * sizeof(float));
                    have = true;
                }
                if (have) {
                    std::ofstream ofs(o.dump_logits, std::ios::binary);
                    ofs.write(reinterpret_cast<const char*>(logits.data()),
                              static_cast<std::streamsize>(logits.size() * sizeof(float)));
                    dumped = true;
                    std::cerr << "[pp] dumped prefill logits to " << o.dump_logits << "\n";
                }
            }

            std::memcpy(reply.data(), &token, sizeof(token));
            const float f = static_cast<float>(step_ms);
            std::memcpy(reply.data() + sizeof(token), &f, sizeof(f));
            const std::uint64_t rng = rt.engine.sequence_rng_state(req);
            std::memcpy(reply.data() + sizeof(token) + sizeof(f), &rng, sizeof(rng));
            udf::core::WeftFrameHeader h{};
            h.frame_type = udf::core::FrameType::Data;
            h.codec = udf::core::FrameCodec::Raw;
            h.session_epoch = epoch;
            h.seq_generation = ++seq;
            h.request_id = req;
            h.microbatch_id = rx.header.microbatch_id;
            h.rows = 1;
            h.cols = 1;
            h.payload_bytes = static_cast<std::uint32_t>(reply.size());
            const std::size_t frame_len =
                udf::core::seal_frame_into(h, reply.data(), h.payload_bytes, psk,
                                           reply_frame.data(), reply_frame.size());
            if (frame_len == 0U ||
                !t->send_frame(reply_frame.data(), frame_len,
                               udf::pal::Deadline::after_ms(60000)).ok()) {
                std::cerr << "failed to send the sampled token\n";
                rc = 1;
                break;
            }
            ++next_mb[req];
            bytes_in += rx.header.payload_bytes;
            if (int8) ++int8_frames; else ++fp16_frames;
            ++accepted;
            std::fprintf(stderr, "[pp] step %u req=%u rows=%u %s tail_ms=%.3f\n", accepted, req,
                         rows, int8 ? "int8" : "fp16", step_ms);
        }

        std::printf("[pp] json={\"role\":\"tail\",\"steps\":%u,\"activation_bytes_in\":%llu,"
                    "\"int8_frames\":%llu,\"fp16_frames\":%llu,\"backend\":\"%s\",\"split\":%u,"
                    "\"concurrency\":%u,\"epoch\":%u}\n",
                    accepted, static_cast<unsigned long long>(bytes_in),
                    static_cast<unsigned long long>(int8_frames),
                    static_cast<unsigned long long>(fp16_frames), rt.backend_name.c_str(),
                    plan.split, o.concurrency, epoch);
        t->close();
        if (rc == 0 || !o.allow_reconnect) return rc;
        std::cerr << "[pp] tail waiting for a new epoch handshake\n";
    }
}

struct ReqState {
    std::vector<std::int32_t> prompt;
    std::vector<std::int32_t> transcript;  // prompt + every committed token
    std::vector<std::int32_t> committed;   // tokens emitted from the reply stream
    std::vector<std::int32_t> positions;   // max_seq_len, prefilled 0..len-1
    std::vector<std::int32_t> slots;       // max_batch_tokens, all own id
    std::uint32_t next_pos = 0;
    std::uint32_t generated = 0;
    std::uint32_t microbatch = 0;
    std::int32_t pending = -1;
    std::int32_t decode_pos = 0;
    bool need_prefill = true;
    bool in_flight = false;
    bool done = false;
    double admit = 0.0;
    double ttft = 0.0;
    double last_send = 0.0;
    double step_begin = 0.0;
    double last_head_ms = 0.0;
    double last_seal_ms = 0.0;
    double last_send_ms = 0.0;
    std::vector<double> token_ms;
};

int run_head(const PpOptions& o, const udf::core::Psk& psk) {
    if (o.prompt.empty() && o.prompt_file.empty()) {
        std::cerr << "The head needs --prompt or --prompt-file\n";
        return 1;
    }
    std::string prompt = o.prompt;
    if (!o.prompt_file.empty() && !read_text_file(o.prompt_file, prompt)) {
        std::cerr << "Failed to read prompt file\n";
        return 1;
    }
    const auto slash = o.peer.rfind(':');
    if (slash == std::string::npos) {
        std::cerr << "--peer must be host:port\n";
        return 1;
    }
    const std::string host = o.peer.substr(0, slash);
    const auto port = static_cast<std::uint16_t>(std::stoul(o.peer.substr(slash + 1)));

    std::string tokenizer_json;
    if (!read_text_file(std::filesystem::path(o.model_dir) / "tokenizer.json", tokenizer_json)) {
        std::cerr << "Missing tokenizer.json\n";
        return 1;
    }
    std::string tokenizer_cfg_json;
    read_text_file(std::filesystem::path(o.model_dir) / "tokenizer_config.json",
                   tokenizer_cfg_json);
    udf::core::BpeTokenizer tokenizer;
    if (auto st = tokenizer.load_from_json_bytes(tokenizer_json, tokenizer_cfg_json); !st.ok()) {
        std::cerr << "Failed to parse tokenizer.json: " << st.message() << "\n";
        return 1;
    }
    std::string model_cfg_json;
    read_text_file(std::filesystem::path(o.model_dir) / "config.json", model_cfg_json);
    const auto chat_kind = udf::core::detect_chat_template(
        udf::core::extract_json_string_field(model_cfg_json, "model_type"), tokenizer_cfg_json);
    const std::string effective_prompt =
        o.chat ? udf::core::render_chat_prompt(chat_kind, prompt, o.system_prompt) : prompt;
    auto enc = tokenizer.encode(effective_prompt, true);
    if (!enc.ok() || enc.value().empty()) {
        std::cerr << "Failed to encode the prompt\n";
        return 1;
    }
    const std::vector<std::int32_t> prompt_tokens = std::move(enc.value());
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

    ModelInfo mi(nullptr);
    if (!open_model(stage_opts, mi)) return 1;
    const std::string backend = planned_backend(stage_opts);
    const std::string profile_path = resolve_or_auto_profile(stage_opts.profile_path, true);
    const std::string node_id = stage_opts.node_id.empty() ? ("head-" + backend) : stage_opts.node_id;
    const udf::core::PpNodeProfile self =
        build_local_profile(stage_opts, mi, backend, node_id, profile_path);

    std::string err;
    auto connector = udf::pal::create_async_connector(host, port, err);
    if (!connector.ok()) {
        std::cerr << "connect setup failed: " << err << " (" << connector.status().message()
                  << ")\n";
        return 1;
    }
    auto t = std::move(connector.value());
    if (!t->connect(udf::pal::Deadline::after_ms(15000)).ok()) {
        std::cerr << "connect to " << o.peer << " failed\n";
        return 1;
    }
    const std::int32_t requested = stage_opts.split_auto
                                       ? -1
                                       : static_cast<std::int32_t>(stage_opts.split);
    SplitPlan plan;
    udf::core::PpNodeProfile tail{};
    udf::core::PpLinkProfile link{};
    if (!handshake_head(*t, psk, mi, self, link, placement_policy(stage_opts), requested, plan,
                        tail, err)) {
        std::cerr << "stage handshake failed: " << err << "\n";
        return 1;
    }
    std::cerr << "[pp] handshake ok: split=" << plan.split << " peer=" << tail.node_id
              << " planner_decode_ms=" << plan.costs.decode_ms_per_token
              << " stage_bytes=" << plan.costs.stage0_bytes << "/" << plan.costs.stage1_bytes
              << "\n";

    StageRuntime rt;
    if (!load_stage(stage_opts, mi, plan.split, udf::core::StageRole::Head, rt)) return 1;
    if (stage_opts.wire_pref == WirePref::Int8 && !(tail.wire_flags & udf::core::kPpWireInt8)) {
        std::cerr << "peer does not support INT8 activation frames\n";
        return 1;
    }
    if (stage_opts.wire_pref == WirePref::Int8 && !rt.supports_int8) {
        std::cerr << "local backend does not support INT8 activation frames\n";
        return 1;
    }
    const bool peer_int8 = (tail.wire_flags & udf::core::kPpWireInt8) != 0U && rt.supports_int8;

    // The tail announces readiness after its weight upload; anything earlier would
    // charge our first send with the peer's load time.
    udf::core::ReplayGuard ready_guard;
    {
        Received ready;
        if (!recv_checked(*t, psk, ready, 60000, err)) {
            std::cerr << "failed to receive the tail readiness frame: " << err << "\n";
            return 1;
        }
        if (ready.header.frame_type != udf::core::FrameType::Control ||
            ready_guard.observe(ready.header.session_epoch, ready.header.seq_generation) !=
                udf::core::FrameReject::Ok) {
            std::cerr << "malformed or replayed readiness frame\n";
            return 1;
        }
    }

    const std::uint32_t hidden = rt.cfg.hidden_size;
    const std::uint32_t capacity = std::max(stage_opts.max_batch_tokens, 8U);
    const std::size_t max_fp16_bytes =
        static_cast<std::size_t>(capacity) * hidden * sizeof(std::uint16_t);
    const std::size_t max_int8_bytes =
        static_cast<std::size_t>(capacity) * (hidden + 2U);
    const std::size_t max_wire_bytes = std::max(max_fp16_bytes, max_int8_bytes);
    std::vector<std::uint8_t> activation(max_wire_bytes, 0);
    std::vector<std::uint8_t> frame_buf(4 + udf::core::kFrameHeaderBytes + max_wire_bytes);

    udf::core::SamplingParams sampling;
    sampling.temperature = stage_opts.temperature;
    sampling.top_k = stage_opts.top_k;
    sampling.top_p = stage_opts.top_p;
    sampling.repetition_penalty = stage_opts.rep_penalty;
    sampling.seed = stage_opts.seed;
    sampling.vocab_limit = static_cast<std::uint32_t>(tokenizer.vocab_id_limit());

    auto is_stop = [&](std::int32_t id) {
        return (tokenizer.eos_token_id() >= 0 && id == tokenizer.eos_token_id()) ||
               (tokenizer.im_end_token_id() >= 0 && id == tokenizer.im_end_token_id()) ||
               (tokenizer.eot_token_id() >= 0 && id == tokenizer.eot_token_id());
    };

    const std::uint32_t requests = stage_opts.concurrency;
    const std::uint32_t prompt_len = static_cast<std::uint32_t>(prompt_tokens.size());
    std::vector<ReqState> reqs(requests);
    for (std::uint32_t r = 0; r < requests; ++r) {
        ReqState& q = reqs[r];
        q.prompt = prompt_tokens;
        q.transcript = prompt_tokens;
        q.positions.resize(stage_opts.max_seq_len);
        for (std::uint32_t i = 0; i < stage_opts.max_seq_len; ++i) {
            q.positions[i] = static_cast<std::int32_t>(i);
        }
        q.slots.assign(capacity, static_cast<std::int32_t>(r));
        q.next_pos = prompt_len;
    }

    // Credit window: every request may hold one activation in flight; the byte
    // budget covers all of them in the largest (FP16) frame form.
    udf::core::PpMicrobatchLedger ledger(
        static_cast<std::uint64_t>(requests) * max_fp16_bytes, requests);

    const udf::core::WireCodecPref codec_pref =
        stage_opts.wire_pref == WirePref::Fp16
            ? udf::core::WireCodecPref::Fp16
            : stage_opts.wire_pref == WirePref::Int8 ? udf::core::WireCodecPref::Int8
                                                    : udf::core::WireCodecPref::Auto;

    udf::core::BpeTokenizer::StreamingDecoder decoder(&tokenizer, true);
    udf::core::ReplayGuard guard;
    Received rx;
    std::uint32_t seq = 2;
    std::uint32_t active = requests;
    std::uint64_t generated_total = 0;
    std::uint64_t prefill_bytes = 0;
    std::uint64_t decode_bytes = 0;
    std::uint64_t int8_frames = 0;
    std::uint64_t fp16_frames = 0;
    std::vector<double> head_ms, net_ms, tail_ms, seal_ms, open_ms, step_ms, ttft_ms, token_ms;

    // --- failure recovery state (RFC-005 §7.1) --------------------------------
    udf::core::PpRecoveryState recovery(1U);
    std::uint32_t epoch = recovery.session_epoch();
    std::vector<udf::core::PpCommitRecord> commit(requests);
    for (std::uint32_t r = 0; r < requests; ++r) {
        commit[r].request_id = r;
        commit[r].session_epoch = epoch;
        commit[r].prompt_len = prompt_len;
        commit[r].rng_state = sampling.seed;
    }
    ModelInfo local_mi(nullptr);
    StageRuntime local_rt;
    bool local_ready = false;
    bool using_local = false;
    double recovery_ms = 0.0;
    double fault_at = 0.0;
    std::uint32_t recovered_tokens = 0;
    std::uint32_t recovery_count = 0;
    bool recovery_timed = false;
    std::string fault_name = "none";
    std::string action_name = "none";

    const auto t_run0 = Clock::now();
    for (auto& q : reqs) q.admit = ms_since(t_run0);

    auto finish_token = [&](std::uint32_t idx, std::int32_t token, double latency,
                            double tail_step_ms) {
        ReqState& q = reqs[idx];
        ++q.generated;
        ++generated_total;
        q.transcript.push_back(token);
        q.committed.push_back(token);
        commit[idx].committed_tokens = q.generated;
        commit[idx].session_epoch = epoch;
        commit[idx].sampler_step = q.generated;
        // Position rule: prompt + committed - 1 is where the next input token goes.
        q.next_pos = prompt_len + q.generated - 1U;
        commit[idx].kv_written_len =
            q.need_prefill ? prompt_len : prompt_len + q.generated - 1U;
        if (q.need_prefill) {
            q.need_prefill = false;
            q.ttft = ms_since(t_run0) - q.admit;
            ttft_ms.push_back(q.ttft);
        } else {
            q.token_ms.push_back(latency);
            token_ms.push_back(latency);
        }
        if (requests == 1U && !is_stop(token)) {
            std::cout << decoder.push_token(token) << std::flush;
        }
        head_ms.push_back(q.last_head_ms);
        seal_ms.push_back(q.last_seal_ms);
        net_ms.push_back(q.last_send_ms);
        tail_ms.push_back(tail_step_ms);
        step_ms.push_back(q.last_head_ms + q.last_send_ms + tail_step_ms);
        if (using_local) {
            if (!recovery_timed) {
                recovery_ms = ms_since(t_run0) - fault_at;
                recovery_timed = true;
            }
            ++recovered_tokens;
        }
        if (is_stop(token) || q.generated >= stage_opts.max_tokens) {
            q.done = true;
            --active;
        } else {
            q.pending = token;
        }
    };

    // Sends one microbatch for request `idx`. Returns Ok on success, a transport
    // signal on a recoverable fault, or Other when local execution itself failed.
    auto send_one = [&](std::uint32_t idx, ReqState& q) -> udf::core::PpSignal {
        q.step_begin = ms_since(t_run0);
        const bool prefill = q.need_prefill;
        const std::uint32_t rows =
            prefill ? static_cast<std::uint32_t>(q.transcript.size()) : 1U;
        if (rows > capacity) {
            std::cerr << "transcript of " << rows << " tokens exceeds --max-batch-tokens "
                      << capacity << "\n";
            return udf::core::PpSignal::Other;
        }
        const std::uint32_t start_pos = prefill ? 0U : q.next_pos;
        const std::size_t fp16_bytes =
            static_cast<std::size_t>(rows) * hidden * sizeof(std::uint16_t);
        const bool int8 = udf::core::select_int8_codec(codec_pref, fp16_bytes, peer_int8);
        const std::size_t wire_bytes = int8 ? static_cast<std::size_t>(rows) * (hidden + 2U)
                                             : fp16_bytes;

        udf::core::StepBatchInput in{};
        in.token_ids = prefill ? q.transcript.data() : &q.pending;
        if (prefill) {
            in.positions = q.positions.data();
        } else {
            q.decode_pos = static_cast<std::int32_t>(start_pos);
            in.positions = &q.decode_pos;
        }
        in.token_seq_slots = q.slots.data();
        in.num_tokens = rows;
        std::int32_t last_idx = static_cast<std::int32_t>(rows - 1);
        in.last_token_indices = &last_idx;
        const std::int32_t slot = static_cast<std::int32_t>(idx);
        in.active_seq_slots = &slot;
        in.num_seqs = 1;

        std::int32_t unused_token = 0;
        udf::core::StepBatchOutput out{};
        out.sampled_token_ids = &unused_token;
        out.num_seqs = 1;
        out.stage_activation = activation.data();
        out.stage_activation_bytes = activation.size();
        rt.engine.set_stage_activation_codec(
            int8 ? udf::core::MvpEngine::StageActivationCodec::Int8
                 : udf::core::MvpEngine::StageActivationCodec::Fp16);

        const auto t_step0 = Clock::now();
        if (auto st = rt.engine.step(in, sampling, out); !st.ok()) {
            std::cerr << "head step failed: " << st.message() << "\n";
            return udf::core::PpSignal::Other;
        }
        const double head_step = ms_since(t_step0);
        if (out.stage_activation_bytes != wire_bytes) {
            std::cerr << "head produced " << out.stage_activation_bytes << " bytes, expected "
                      << wire_bytes << "\n";
            return udf::core::PpSignal::Other;
        }

        udf::core::WeftFrameHeader h{};
        h.frame_type = udf::core::FrameType::Data;
        h.codec = int8 ? udf::core::FrameCodec::Int8 : udf::core::FrameCodec::Fp16;
        h.session_epoch = epoch;
        h.seq_generation = ++seq;
        h.request_id = idx;
        h.microbatch_id = static_cast<std::uint16_t>(q.microbatch);
        h.token_begin = start_pos;
        h.token_end = start_pos + rows;
        h.stage_begin = rt.contract.stage_begin;
        h.stage_end = rt.contract.stage_end;
        h.rows = rows;
        h.cols = hidden;
        h.payload_bytes = static_cast<std::uint32_t>(wire_bytes);
        h.model_digest = rt.contract.model_digest;

        const auto t_seal0 = Clock::now();
        const std::size_t frame_len =
            udf::core::seal_frame_into(h, activation.data(), h.payload_bytes, psk,
                                       frame_buf.data(), frame_buf.size());
        const double seal = ms_since(t_seal0);
        if (frame_len == 0U) {
            std::cerr << "frame buffer too small for the activation\n";
            return udf::core::PpSignal::Other;
        }

        if (!ledger.admit(idx, q.microbatch, wire_bytes).ok()) {
            std::cerr << "credit window rejected the microbatch\n";
            return udf::core::PpSignal::Other;
        }
        const auto t_send0 = Clock::now();
        const auto io = t->send_frame(frame_buf.data(), frame_len,
                                      udf::pal::Deadline::after_ms(60000));
        const double send = ms_since(t_send0);
        if (!io.ok()) {
            (void)ledger.complete(idx, q.microbatch);
            std::cerr << "[pp] send failed: " << udf::pal::io_status_name(io.status) << "\n";
            return signal_from_io(io.status);
        }

        q.last_send = ms_since(t_run0);
        q.last_head_ms = head_step;
        q.last_seal_ms = seal;
        q.last_send_ms = send;
        q.in_flight = true;
        ++q.microbatch;
        if (prefill) prefill_bytes += wire_bytes;
        else decode_bytes += wire_bytes;
        if (int8) ++int8_frames; else ++fp16_frames;
        return udf::core::PpSignal::Ok;
    };

    // One round of the remote pipeline: admit what fits, then collect one reply.
    auto remote_round = [&]() -> udf::core::PpSignal {
        bool sent = false;
        for (std::uint32_t r = 0; r < requests; ++r) {
            ReqState& q = reqs[r];
            if (q.done || q.in_flight) continue;
            const std::size_t upper =
                static_cast<std::size_t>(q.need_prefill ? q.transcript.size() : 1U) * hidden *
                sizeof(std::uint16_t);
            if (!ledger.can_admit(r, upper)) continue;
            const auto sig = send_one(r, q);
            if (sig != udf::core::PpSignal::Ok) return sig;
            sent = true;
        }
        if (ledger.slots_in_flight() == 0U) {
            if (!sent) {
                std::cerr << "scheduler stalled with no request in flight\n";
                return udf::core::PpSignal::Other;
            }
            return udf::core::PpSignal::Ok;
        }

        const auto t_recv0 = Clock::now();
        if (!recv_checked(*t, psk, rx, stage_opts.recv_timeout_ms, err)) {
            std::cerr << "[pp] recv fault: " << err << "\n";
            return udf::core::PpSignal::Closed;
        }
        const double recv = ms_since(t_recv0);
        // Old-epoch residue is dropped without touching the ledger or KV state.
        if (rx.header.session_epoch != epoch) {
            std::cerr << "[pp] dropping a frame from epoch " << rx.header.session_epoch
                      << " while running epoch " << epoch << "\n";
            return udf::core::PpSignal::Ok;
        }
        const auto rej = guard.observe(rx.header.session_epoch, rx.header.seq_generation);
        if (rej == udf::core::FrameReject::StaleEpoch ||
            rej == udf::core::FrameReject::ReplayedFrame) {
            return udf::core::PpSignal::Ok;
        }
        if (rej != udf::core::FrameReject::Ok) {
            std::cerr << "[pp] reply rejected: " << udf::core::frame_reject_name(rej) << "\n";
            return udf::core::PpSignal::Malformed;
        }
        const std::uint64_t req = rx.header.request_id;
        if (req >= requests || rx.header.payload_bytes < 4U || rx.payload == nullptr) {
            std::cerr << "[pp] malformed reply frame\n";
            return udf::core::PpSignal::Malformed;
        }
        ReqState& q = reqs[req];
        const std::uint32_t mb = rx.header.microbatch_id;
        if (!q.in_flight || mb + 1U != q.microbatch) {
            std::cerr << "[pp] reply for an unexpected microbatch\n";
            return udf::core::PpSignal::Malformed;
        }
        if (!ledger.complete(static_cast<std::uint32_t>(req), mb).ok()) {
            std::cerr << "ledger rejected the completed microbatch\n";
            return udf::core::PpSignal::Other;
        }
        std::int32_t token = 0;
        std::memcpy(&token, rx.payload, sizeof(token));
        float tail_step_ms = 0.0f;
        if (rx.header.payload_bytes >= 8U) {
            std::memcpy(&tail_step_ms, rx.payload + sizeof(token), sizeof(tail_step_ms));
        }
        std::uint64_t tail_rng = 0;
        if (rx.header.payload_bytes >= 16U) {
            std::memcpy(&tail_rng, rx.payload + 8U, sizeof(tail_rng));
        } else {
            tail_rng = commit[req].rng_state;
        }
        commit[req].rng_state = tail_rng;
        const double latency = ms_since(t_run0) - q.step_begin;
        q.in_flight = false;
        q.last_send_ms += recv;
        open_ms.push_back(rx.open_ms);
        finish_token(static_cast<std::uint32_t>(req), token, latency,
                     static_cast<double>(tail_step_ms));
        return udf::core::PpSignal::Ok;
    };

    // Local degraded execution: one synchronous step per active request.
    auto local_round = [&]() -> bool {
        for (std::uint32_t r = 0; r < requests; ++r) {
            ReqState& q = reqs[r];
            if (q.done) continue;
            const bool prefill = q.need_prefill;
            const std::uint32_t rows =
                prefill ? static_cast<std::uint32_t>(q.transcript.size()) : 1U;
            if (rows > capacity) {
                std::cerr << "local replay needs " << rows << " rows > --max-batch-tokens\n";
                return false;
            }
            udf::core::StepBatchInput in{};
            in.token_ids = prefill ? q.transcript.data() : &q.pending;
            if (prefill) {
                in.positions = q.positions.data();
            } else {
                q.decode_pos = static_cast<std::int32_t>(q.next_pos);
                in.positions = &q.decode_pos;
            }
            in.token_seq_slots = q.slots.data();
            in.num_tokens = rows;
            std::int32_t last_idx = static_cast<std::int32_t>(rows - 1);
            in.last_token_indices = &last_idx;
            const std::int32_t slot = static_cast<std::int32_t>(r);
            in.active_seq_slots = &slot;
            in.num_seqs = 1;

            std::int32_t token = 0;
            udf::core::StepBatchOutput out{};
            out.sampled_token_ids = &token;
            out.num_seqs = 1;
            const auto t_step0 = Clock::now();
            local_rt.engine.set_stage_activation_codec(
                udf::core::MvpEngine::StageActivationCodec::Fp16);
            if (auto st = local_rt.engine.step(in, sampling, out); !st.ok()) {
                std::cerr << "local replay step failed: " << st.message() << "\n";
                return false;
            }
            const double step = ms_since(t_step0);
            q.last_head_ms = step;
            q.last_seal_ms = 0.0;
            q.last_send_ms = 0.0;
            commit[r].rng_state = local_rt.engine.sequence_rng_state(r);
            finish_token(r, token, step, 0.0);
        }
        return true;
    };

    // Build a whole-model stage on this node, verify the committed prefix by
    // teacher forcing, and resume. Returns false when the budget cannot hold it.
    auto degrade_local = [&](const CapacityEstimate& est, bool& insufficient) -> bool {
        insufficient = false;
        const std::uint64_t usable =
            stage_opts.vram_budget_bytes ? stage_opts.vram_budget_bytes
                                         : stage_opts.usable_memory_bytes;
        udf::core::PpRecoveryBudget budget;
        budget.required_full_model_bytes = est.total;
        budget.usable_bytes = usable;
        budget.allow_reconnect = stage_opts.allow_reconnect;
        budget.peer_may_reconnect = stage_opts.allow_reconnect;
        const auto action = udf::core::PpRecoveryState::decide(budget);
        action_name = udf::core::pp_recovery_action_name(action);
        std::cerr << "[pp] recovery decision=" << action_name << " required_bytes=" << est.total
                  << " usable_bytes=" << usable << "\n";
        if (action == udf::core::PpRecoveryAction::FailInsufficientCapacity) {
            insufficient = true;
            return false;
        }
        if (action == udf::core::PpRecoveryAction::AwaitReconnect) {
            return false;  // handled by the reconnect path
        }
        if (!open_model(stage_opts, local_mi)) {
            insufficient = true;
            return false;
        }
        if (!load_stage(stage_opts, local_mi, local_mi.total_layers,
                        udf::core::StageRole::Local, local_rt)) {
            insufficient = true;
            return false;
        }
        local_ready = true;
        // Replay every active transcript from row 0 and restore the sampler state.
        for (std::uint32_t r = 0; r < requests; ++r) {
            ReqState& q = reqs[r];
            q.in_flight = false;
            q.microbatch = 0;
            if (q.done) continue;
            q.transcript.clear();
            q.transcript.insert(q.transcript.end(), q.prompt.begin(), q.prompt.end());
            q.transcript.insert(q.transcript.end(), q.committed.begin(), q.committed.end());
            q.need_prefill = true;
            q.pending = -1;
            std::cerr << "[pp] replay request " << r << ": prompt+" << q.generated
                      << " committed = " << q.transcript.size() << " rows\n";
            if (auto st = local_rt.engine.set_sequence_rng_state(r, commit[r].rng_state);
                !st.ok()) {
                std::cerr << "[pp] cannot restore the sampler state: " << st.message() << "\n";
                return false;
            }
        }
        using_local = true;
        return true;
    };

    // Reconnect to the peer, redo the PSK + contract handshake on a new epoch and
    // replay the transcript remotely. Any reuse of unverified old KV is refused.
    auto reconnect = [&]() -> bool {
        const auto deadline = Clock::now() + std::chrono::milliseconds(stage_opts.reconnect_wait_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            std::string cerr_text;
            auto conn = udf::pal::create_async_connector(host, port, cerr_text);
            if (conn.ok()) {
                auto fresh = std::move(conn.value());
                if (fresh->connect(udf::pal::Deadline::after_ms(2000)).ok()) {
                    SplitPlan replan;
                    udf::core::PpNodeProfile rtail{};
                    if (handshake_head(*fresh, psk, mi, self, link, placement_policy(stage_opts),
                                       static_cast<std::int32_t>(plan.split), replan, rtail,
                                       err)) {
                        if (replan.split != plan.split) {
                            std::cerr << "[pp] peer re-planned to split=" << replan.split
                                      << "; refusing to reuse the loaded shard\n";
                            fresh->close();
                            return false;
                        }
                        t = std::move(fresh);
                        recovery.reattach(recovery.session_epoch());
                        epoch = recovery.session_epoch();
                        guard.reset();
                        ledger.reset();
                        seq = 2;
                        for (std::uint32_t r = 0; r < requests; ++r) {
                            ReqState& q = reqs[r];
                            q.in_flight = false;
                            q.microbatch = 0;
                            commit[r].session_epoch = epoch;
                            if (q.done) continue;
                            q.transcript.clear();
                            q.transcript.insert(q.transcript.end(), q.prompt.begin(),
                                                q.prompt.end());
                            q.transcript.insert(q.transcript.end(), q.committed.begin(),
                                                q.committed.end());
                            q.need_prefill = true;
                            q.pending = -1;
                        }
                        std::cerr << "[pp] reconnected on epoch " << epoch
                                  << "; replaying the committed transcript\n";
                        return true;
                    }
                    fresh->close();
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
        return false;
    };

    while (active > 0U) {
        if (using_local) {
            if (!local_round()) return 1;
            continue;
        }
        const auto sig = remote_round();
        if (sig == udf::core::PpSignal::Ok) continue;
        if (sig == udf::core::PpSignal::Other) return 1;

        // Recoverable transport fault.
        const auto kind = udf::core::classify_signal(sig);
        fault_name = udf::core::pp_fault_kind_name(kind);
        fault_at = ms_since(t_run0);
        ++recovery_count;
        t->close();
        epoch = recovery.trip(kind);
        ledger.reset();
        for (auto& q : reqs) q.in_flight = false;
        std::cerr << "[pp] fault=" << fault_name << " epoch=" << epoch
                  << " committed=" << generated_total << "\n";

        CapacityEstimate est;
        const bool measured = estimate_full_model(stage_opts, est);
        const std::uint64_t usable =
            stage_opts.vram_budget_bytes ? stage_opts.vram_budget_bytes
                                         : stage_opts.usable_memory_bytes;
        udf::core::PpRecoveryBudget budget;
        budget.required_full_model_bytes = measured ? est.total : 0;
        budget.usable_bytes = usable;
        budget.allow_reconnect = stage_opts.allow_reconnect;
        budget.peer_may_reconnect = stage_opts.allow_reconnect;
        const auto action = udf::core::PpRecoveryState::decide(budget);
        action_name = udf::core::pp_recovery_action_name(action);

        if (action == udf::core::PpRecoveryAction::DegradeLocal) {
            bool insufficient = false;
            if (degrade_local(est, insufficient)) continue;
            if (!insufficient) {
                std::cerr << "[pp] local replay could not be started\n";
                return 1;
            }
            // fall through to the structured capacity error
        } else if (action == udf::core::PpRecoveryAction::AwaitReconnect) {
            if (reconnect()) continue;
        }

        // Structured, non-hanging refusal: keep the committed prefix and exit.
        std::uint64_t committed_tokens = 0;
        for (const auto& c : commit) committed_tokens += c.committed_tokens;
        std::printf("[pp] json={\"role\":\"head\",\"error\":\"insufficient_capacity\","
                    "\"fault\":\"%s\",\"action\":\"%s\",\"prompt_tokens\":%u,"
                    "\"committed_tokens\":%llu,\"required_bytes\":%llu,"
                    "\"usable_bytes\":%llu,\"split\":%u}\n",
                    fault_name.c_str(), action_name.c_str(), prompt_len,
                    static_cast<unsigned long long>(committed_tokens),
                    static_cast<unsigned long long>(measured ? est.total : 0),
                    static_cast<unsigned long long>(usable), plan.split);
        std::cerr << "[pp] insufficient capacity for local degradation: "
                  << (measured ? est.total : 0) << " bytes required, " << usable
                  << " usable; committed prefix kept (" << committed_tokens << " tokens)\n";
        t->close();
        return 3;
    }
    const double wall_ms = ms_since(t_run0);
    if (requests == 1U) std::cout << decoder.flush() << "\n";

    if (!using_local) {
        send_fin(*t, psk, ++seq);
        t->close();
    }

    const double agg_tok_s =
        wall_ms > 0.0 ? static_cast<double>(generated_total) * 1000.0 / wall_ms : 0.0;
    const double step_n = static_cast<double>(step_ms.size());
    double net_sum = 0.0;
    for (double v : net_ms) net_sum += v;
    double tail_sum = 0.0;
    for (double v : tail_ms) tail_sum += v;
    double head_sum = 0.0;
    for (double v : head_ms) head_sum += v;

    const double head_avg = step_n > 0.0 ? head_sum / step_n : 0.0;
    const double net_avg = step_n > 0.0 ? net_sum / step_n : 0.0;
    const double tail_avg = step_n > 0.0 ? tail_sum / step_n : 0.0;
    const double ttft_mean = mean(ttft_ms);
    const double ttft_p95 = percentile(ttft_ms, 0.95);
    const double tpot_mean = mean(token_ms);
    const double tpot_p50 = percentile(token_ms, 0.50);
    const double tpot_p95 = percentile(token_ms, 0.95);
    const double seal_avg = mean(seal_ms);
    const double open_avg = mean(open_ms);

    std::printf("[pp] head split=%u backend=%s peer=%s prompts=%u x %u tokens generated=%llu\n",
                plan.split, rt.backend_name.c_str(), o.peer.c_str(), requests,
                static_cast<unsigned>(stage_opts.max_tokens),
                static_cast<unsigned long long>(generated_total));
    std::printf("[pp] ttft_ms mean=%.3f p95=%.3f tpot_ms mean=%.3f p50=%.3f p95=%.3f "
                "agg_tok_s=%.2f\n",
                ttft_mean, ttft_p95, tpot_mean, tpot_p50, tpot_p95, agg_tok_s);
    std::printf("[pp] per_step_ms head=%.3f net=%.3f tail=%.3f seal=%.3f open=%.3f "
                "int8_frames=%llu fp16_frames=%llu\n",
                head_avg, net_avg, tail_avg, seal_avg, open_avg,
                static_cast<unsigned long long>(int8_frames),
                static_cast<unsigned long long>(fp16_frames));
    std::printf("[pp] activation_bytes prefill=%llu decode=%llu\n",
                static_cast<unsigned long long>(prefill_bytes),
                static_cast<unsigned long long>(decode_bytes));
    std::printf("[pp] recovery faults=%u last=%s action=%s degraded=%s recovery_ms=%.3f "
                "recovered_tokens=%u epoch=%u\n",
                recovery_count, fault_name.c_str(), action_name.c_str(),
                using_local ? "yes" : "no", recovery_ms, recovered_tokens, epoch);
    std::printf("[pp] json={\"role\":\"head\",\"split\":%u,\"backend\":\"%s\","
                "\"concurrency\":%u,\"prompt_tokens\":%u,\"generated\":%llu,"
                "\"ttft_mean_ms\":%.3f,\"ttft_p95_ms\":%.3f,\"tpot_mean_ms\":%.3f,"
                "\"tpot_p50_ms\":%.3f,\"tpot_p95_ms\":%.3f,\"agg_tok_s\":%.2f,"
                "\"head_ms\":%.3f,\"net_ms\":%.3f,\"tail_ms\":%.3f,\"seal_ms\":%.3f,"
                "\"activation_prefill_bytes\":%llu,\"activation_decode_bytes\":%llu,"
                "\"int8_frames\":%llu,\"fp16_frames\":%llu,\"faults\":%u,"
                "\"last_fault\":\"%s\",\"recovery_action\":\"%s\","
                "\"degraded\":%s,\"recovery_ms\":%.3f,\"recovered_tokens\":%u}\n",
                plan.split, rt.backend_name.c_str(), requests, prompt_len,
                static_cast<unsigned long long>(generated_total), ttft_mean, ttft_p95,
                tpot_mean, tpot_p50, tpot_p95, agg_tok_s, head_avg, net_avg, tail_avg,
                seal_avg, static_cast<unsigned long long>(prefill_bytes),
                static_cast<unsigned long long>(decode_bytes),
                static_cast<unsigned long long>(int8_frames),
                static_cast<unsigned long long>(fp16_frames), recovery_count,
                fault_name.c_str(), action_name.c_str(), using_local ? "true" : "false",
                recovery_ms, recovered_tokens);
    (void)local_ready;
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
    if (opts.role == "head" && opts.dump_logits.empty() == false) {
        std::cerr << "--dump-logits is a tail-side option\n";
        return 1;
    }
    udf::core::Psk psk;
    if (!load_psk(opts, psk)) return 1;
    return opts.role == "tail" ? run_tail(opts, psk) : run_head(opts, psk);
}

}  // namespace weft
