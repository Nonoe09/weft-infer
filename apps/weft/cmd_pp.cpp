// Milestone 5B-2: real cross-machine heterogeneous pipeline parallelism.
//
//   tail (owns lm_head, usually the CUDA 3090):
//     weft pp --role tail --model <dir> --split 12 --port 47800 --psk-file ...
//   head (owns embeddings, usually the Metal/CPU Mac):
//     weft pp --role head --model <dir> --split 12 --peer 192.168.1.102:47800 \
//              --psk-file ... --prompt "..." --max-tokens 32
//
// The head runs embed + layers [0, split), exports the FP16 residual stream and
// frames it with the 5A protocol (WFT1 + HMAC-SHA256). The tail imports those
// bytes, runs [split, L) + final norm + lm_head + sampling and sends back the
// sampled token plus its own compute time. Both sides verify the StageContract
// (model/tokenizer digests, quant params, codec, depth, cut) before the first
// activation, so a mismatch fails fast instead of producing silent garbage.
//
// Reported numbers: TTFT, per-token TPOT (mean/p50/p95), head compute, tail
// compute (measured remotely), wire send/recv, seal/open HMAC cost and the
// activation byte volume in both directions.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "udf/backends/execution_context.hpp"
#include "udf/core/cluster_protocol.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/stage_contract_io.hpp"
#include "udf/core/stage_executor.hpp"
#include "udf/core/tokenizer.hpp"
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

constexpr std::size_t kMaxFrameBytes = 64U * 1024U * 1024U;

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
    std::uint32_t split = 0;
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
        << "Usage: " << argv0 << " pp --role head|tail --model <dir> --split <N> [options]\n"
        << "Pipeline parallelism: the head owns embeddings + layers [0, split), the tail\n"
        << "owns layers [split, L) + final norm + lm_head + sampling.\n\n"
        << "  --role <head|tail>      Stage role on this node (required)\n"
        << "  --model <dir>           HuggingFace model directory (same bytes on both nodes)\n"
        << "  --split <N>             Global layer index where the tail starts (required)\n"
        << "  --backend <mode>        auto | cpu | metal | cuda (default: auto)\n"
        << "  --profile <json>        Optional profile.json for the backend planner\n"
        << "  --max-seq-len <N>       KV capacity per sequence (default: 2048)\n"
        << "  --max-batch-tokens <N>  Activation scratch capacity per step (default: 256)\n"
        << "  --threads <N>           CPU worker threads (default: auto)\n"
        << "  --psk <text>            Pre-shared HMAC key (>= 8 bytes)\n"
        << "  --psk-file <path>       Read the pre-shared key from a file\n\n"
        << "tail only:\n"
        << "  --bind <host>           Listen address (default: 0.0.0.0)\n"
        << "  --port <P>              Listen port (required)\n"
        << "  --max-tokens <N>        Safety cap on activations accepted (default: 64)\n\n"
        << "head only:\n"
        << "  --peer <host:port>      Tail endpoint (required)\n"
        << "  --prompt <text>         Prompt string\n"
        << "  --prompt-file <path>    Read the prompt from a file\n"
        << "  --chat                  Wrap the prompt in the Qwen chat template\n"
        << "  --system <text>         System prompt when --chat is active\n"
        << "  --max-tokens <N>        Maximum generated tokens (default: 64)\n"
        << "  --temp/--top-k/--top-p/--rep-penalty/--seed   Sampling controls\n"
        << "  --help                  Show this help\n";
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
        if (a == "--split") { const char* v = need("--split"); if (!v) return false; o.split = static_cast<std::uint32_t>(std::stoul(v)); continue; }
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
        // Strip a trailing newline so `openssl rand -hex 32 > file` works directly.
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

struct StageRuntime {
    std::unique_ptr<udf::backends::IExecutionSession> session;
    udf::core::MvpEngine engine;
    udf::core::StageContract contract{};
    udf::core::ModelConfig cfg{};
    std::string backend_name;
};

std::unique_ptr<udf::backends::IExecutionSession> create_backend_session(
    const PpOptions& o, const std::string& resolved_profile, std::string& backend_name) {
    const std::uint32_t max_seq_len = o.max_seq_len;
    auto make_cpu = [&]() {
        udf::backends::CpuSessionOptions opts;
        opts.profile_path = resolved_profile;
        opts.threads_override = o.threads;
        opts.max_seq_len = max_seq_len;
        opts.max_seqs = 1;
        return udf::backends::create_cpu_execution_session(opts);
    };
    auto make_cuda = [&]() {
        udf::backends::CudaSessionOptions opts;
        opts.profile_path = resolved_profile;
        opts.max_seq_len = max_seq_len;
        opts.max_seqs = 1;
        opts.cpu_threads_override = o.threads;
        return udf::backends::create_cuda_execution_session(opts);
    };
    auto make_metal = [&]() {
        udf::backends::MetalSessionOptions opts;
        opts.profile_path = resolved_profile;
        opts.max_seq_len = max_seq_len;
        opts.max_seqs = 1;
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
    if (session) backend_name = session->backend_name();
    return session;
}

bool load_stage(const PpOptions& o, udf::core::StageRole role, StageRuntime& rt) {
    auto opener = [](const std::string& path)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(path);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };

    udf::core::HfModelLoader loader(opener);
    if (auto st = loader.open(o.model_dir); !st.ok()) {
        std::cerr << "Failed to open HF model: " << st.message() << "\n";
        return false;
    }
    const udf::core::ModelConfig total_cfg = loader.config();
    if (o.split == 0U || o.split >= total_cfg.num_hidden_layers) {
        std::cerr << "--split " << o.split << " must be in [1, "
                  << total_cfg.num_hidden_layers - 1 << "]\n";
        return false;
    }

    // Identity is computed on the whole checkpoint, before slicing mutates the
    // reported depth, so both nodes hash the same thing.
    rt.contract.model_digest = udf::core::compute_model_digest(total_cfg, loader.weights());
    std::string tokenizer_json;
    read_text_file(std::filesystem::path(o.model_dir) / "tokenizer.json", tokenizer_json);
    rt.contract.tokenizer_digest = udf::core::compute_tokenizer_digest(tokenizer_json);
    rt.contract.quant_method = loader.quant_metadata().quant_method;
    rt.contract.bits = loader.quant_metadata().bits;
    rt.contract.group_size = loader.quant_metadata().group_size;
    rt.contract.wire_codec = 1;  // raw row-major FP16
    rt.contract.hidden_size = total_cfg.hidden_size;
    rt.contract.total_layers = total_cfg.num_hidden_layers;
    rt.contract.stage_begin = (role == udf::core::StageRole::Head) ? 0U : o.split;
    rt.contract.stage_end = (role == udf::core::StageRole::Head) ? o.split : total_cfg.num_hidden_layers;

    udf::core::LayerSliceSpec slice;
    slice.stage_begin = rt.contract.stage_begin;
    slice.stage_end = rt.contract.stage_end;
    slice.load_embed = (role == udf::core::StageRole::Head);
    slice.load_lm_head = (role == udf::core::StageRole::Tail);
    if (auto st = loader.apply_layer_slice(slice); !st.ok()) {
        std::cerr << "Failed to apply layer slice: " << st.message() << "\n";
        return false;
    }

    // The head must reject a peer whose tokenizer covers more ids than the logits.
    // (The prompt tokenizer itself is parsed by run_head, which owns the text.)

    const std::string resolved_profile = resolve_or_auto_profile(o.profile_path, true);
    rt.session = create_backend_session(o, resolved_profile, rt.backend_name);
    if (!rt.session) {
        std::cerr << "Failed to create the " << o.backend << " execution session\n";
        return false;
    }
    const std::uint32_t batch_capacity = std::max(o.max_batch_tokens, 8U);
    if (auto st = rt.session->load_from_safetensors(loader.config(), loader.weights(),
                                                   batch_capacity);
        !st.ok()) {
        std::cerr << "Failed to load " << rt.backend_name << " weights: " << st.message() << "\n";
        return false;
    }
    rt.cfg = loader.config();
    if (auto st = rt.engine.initialize(rt.cfg, rt.session->model_weights(), rt.session.get(),
                                       batch_capacity, 1, o.max_seq_len);
        !st.ok()) {
        std::cerr << "Failed to initialize MvpEngine: " << st.message() << "\n";
        return false;
    }
    rt.engine.set_stage_mode(role == udf::core::StageRole::Head
                                 ? udf::core::MvpEngine::StageMode::Head
                                 : udf::core::MvpEngine::StageMode::Tail);

    const auto stats = rt.session->weight_stats();
    std::cerr << "[pp] role=" << (role == udf::core::StageRole::Head ? "head" : "tail")
              << " backend=" << rt.backend_name << " model=" << total_cfg.model_name
              << " layers=[" << rt.contract.stage_begin << "," << rt.contract.stage_end << ") of "
              << total_cfg.num_hidden_layers << " hidden=" << total_cfg.hidden_size
              << " resident_mb="
              << (static_cast<double>(stats.total_resident_weight_bytes) / (1024.0 * 1024.0))
              << " contract=" << std::hex;
    for (int i = 0; i < 4; ++i) std::cerr << static_cast<int>(rt.contract.model_digest[i]);
    std::cerr << std::dec << "\n";
    return true;
}

bool send_control(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk,
                  const udf::core::StageContract* contract, std::uint32_t epoch,
                  std::uint32_t seq, bool fin) {
    udf::core::WeftFrameHeader h{};
    h.frame_type = udf::core::FrameType::Control;
    h.session_epoch = epoch;
    h.seq_generation = seq;
    h.flags = fin ? 1U : 0U;
    std::vector<std::uint8_t> payload;
    if (contract) payload = udf::core::encode_stage_contract(*contract);
    h.payload_bytes = static_cast<std::uint32_t>(payload.size());
    const auto frame = udf::core::seal_frame(h, payload.data(), h.payload_bytes, psk);
    return t.send_frame(frame.data(), frame.size(), udf::pal::Deadline::after_ms(10000)).ok();
}

struct Received {
    udf::core::WeftFrameHeader header{};
    std::vector<std::uint8_t> bytes;
    const std::uint8_t* payload = nullptr;
};

bool recv_checked(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, Received& out,
                  std::uint32_t timeout_ms, std::string& err, double* open_ms = nullptr) {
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
    if (open_ms) *open_ms = ms_since(t_open0);
    if (rej != udf::core::FrameReject::Ok) {
        err = std::string("frame rejected: ") + udf::core::frame_reject_name(rej);
        return false;
    }
    out.header = opened.header;
    out.payload = opened.payload;
    return true;
}

bool handshake_head(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk,
                    udf::core::StageContract& local, std::string& err) {
    udf::core::ReplayGuard guard;
    if (!send_control(t, psk, &local, 1, 1, false)) {
        err = "failed to send the stage hello";
        return false;
    }
    Received rx;
    if (!recv_checked(t, psk, rx, 15000, err)) return false;
    if (rx.header.frame_type != udf::core::FrameType::Control) {
        err = "expected a control hello";
        return false;
    }
    udf::core::StageContract peer{};
    if (!udf::core::decode_stage_contract(rx.payload, rx.header.payload_bytes, peer)) {
        err = "malformed stage hello";
        return false;
    }
    if (guard.observe(rx.header.session_epoch, rx.header.seq_generation) !=
        udf::core::FrameReject::Ok) {
        err = "stale or replayed stage hello";
        return false;
    }
    if (auto st = udf::core::verify_stage_contract(local, peer); !st.ok()) {
        err = st.message();
        return false;
    }
    if (!send_control(t, psk, nullptr, 1, 2, false)) {
        err = "failed to acknowledge the stage hello";
        return false;
    }
    return true;
}

bool handshake_tail(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk,
                    udf::core::StageContract& local, std::string& err) {
    udf::core::ReplayGuard guard;
    Received rx;
    if (!recv_checked(t, psk, rx, 15000, err)) return false;
    udf::core::StageContract peer{};
    if (!udf::core::decode_stage_contract(rx.payload, rx.header.payload_bytes, peer)) {
        err = "malformed stage hello";
        return false;
    }
    if (guard.observe(rx.header.session_epoch, rx.header.seq_generation) !=
        udf::core::FrameReject::Ok) {
        err = "stale or replayed stage hello";
        return false;
    }
    if (auto st = udf::core::verify_stage_contract(peer, local); !st.ok()) {
        err = st.message();
        return false;
    }
    if (!send_control(t, psk, &local, 1, 1, false)) {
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

void print_summary(const char* role, std::uint32_t split, const std::string& backend,
                   const std::string& peer, std::uint32_t prompt_tokens,
                   std::uint32_t generated, double ttft_ms, const std::vector<double>& step_ms,
                   const std::vector<double>& head_ms, const std::vector<double>& net_ms,
                   const std::vector<double>& tail_ms, const std::vector<double>& seal_ms,
                   const std::vector<double>& open_ms, std::uint64_t prefill_bytes,
                   std::uint64_t decode_bytes, std::uint64_t token_bytes) {
    double sum_step = 0.0;
    for (double v : step_ms) sum_step += v;
    double sum_net = 0.0;
    for (double v : net_ms) sum_net += v;
    double sum_head = 0.0;
    for (double v : head_ms) sum_head += v;
    double sum_tail = 0.0;
    for (double v : tail_ms) sum_tail += v;
    double sum_seal = 0.0;
    for (double v : seal_ms) sum_seal += v;
    double sum_open = 0.0;
    for (double v : open_ms) sum_open += v;
    const double steps = static_cast<double>(step_ms.size());
    const double mean_step = steps > 0.0 ? sum_step / steps : 0.0;

    std::printf(
        "[pp] %s split=%u backend=%s peer=%s prompt_tokens=%u generated=%u\n"
        "[pp] ttft_ms=%.3f tpot_ms mean=%.3f p50=%.3f p95=%.3f\n"
        "[pp] per_step_ms head=%.3f net=%.3f tail=%.3f seal=%.3f open=%.3f "
        "net_share=%.1f%% tail_share=%.1f%%\n"
        "[pp] activation_bytes prefill=%llu decode=%llu decode_per_token=%llu\n"
        "[pp] json={\"role\":\"%s\",\"split\":%u,\"backend\":\"%s\",\"prompt_tokens\":%u,"
        "\"generated\":%u,\"ttft_ms\":%.3f,\"tpot_ms\":%.3f,\"tpot_p50_ms\":%.3f,"
        "\"tpot_p95_ms\":%.3f,\"head_ms\":%.3f,\"net_ms\":%.3f,\"tail_ms\":%.3f,"
        "\"seal_ms\":%.3f,\"open_ms\":%.3f,\"activation_prefill_bytes\":%llu,"
        "\"activation_decode_bytes\":%llu}\n",
        role, split, backend.c_str(), peer.c_str(), prompt_tokens, generated,
        ttft_ms,
        mean_step, percentile(step_ms, 0.50), percentile(step_ms, 0.95),
        steps > 0.0 ? sum_head / steps : 0.0,
        steps > 0.0 ? sum_net / steps : 0.0,
        steps > 0.0 ? sum_tail / steps : 0.0,
        steps > 0.0 ? sum_seal / steps : 0.0,
        steps > 0.0 ? sum_open / steps : 0.0,
        mean_step > 0.0 ? 100.0 * (sum_net / steps) / mean_step : 0.0,
        mean_step > 0.0 ? 100.0 * (sum_tail / steps) / mean_step : 0.0,
        static_cast<unsigned long long>(prefill_bytes),
        static_cast<unsigned long long>(decode_bytes),
        static_cast<unsigned long long>(token_bytes),
        role, split, backend.c_str(), prompt_tokens, generated, ttft_ms, mean_step,
        percentile(step_ms, 0.50), percentile(step_ms, 0.95),
        steps > 0.0 ? sum_head / steps : 0.0,
        steps > 0.0 ? sum_net / steps : 0.0,
        steps > 0.0 ? sum_tail / steps : 0.0,
        steps > 0.0 ? sum_seal / steps : 0.0,
        steps > 0.0 ? sum_open / steps : 0.0,
        static_cast<unsigned long long>(prefill_bytes),
        static_cast<unsigned long long>(decode_bytes));
}

int run_tail(const PpOptions& o, const udf::core::Psk& psk) {
    StageRuntime rt;
    if (!load_stage(o, udf::core::StageRole::Tail, rt)) return 1;

    std::string err;
    auto listener = udf::pal::create_async_listener(o.bind_host, static_cast<std::uint16_t>(o.port),
                                                   err);
    if (!listener.ok()) {
        std::cerr << "listen failed: " << err << " (" << listener.status().message() << ")\n";
        return 1;
    }
    std::cerr << "[pp] tail listening on " << o.bind_host << ":" << o.port << " (psk "
              << psk.size() << " bytes)\n";
    auto t = std::move(listener.value());
    if (!t->accept(udf::pal::Deadline::never()).ok()) {
        std::cerr << "accept failed\n";
        return 1;
    }
    if (!handshake_tail(*t, psk, rt.contract, err)) {
        std::cerr << "stage handshake failed: " << err << "\n";
        return 1;
    }
    std::cerr << "[pp] handshake ok, waiting for activations\n";

    const std::uint32_t hidden = rt.contract.hidden_size;
    const std::uint32_t capacity = std::max(o.max_batch_tokens, 8U);
    // Positions may run to the full context even though each frame is small.
    std::vector<std::int32_t> positions(o.max_seq_len);
    std::vector<std::int32_t> slots(capacity, 0);
    const std::int32_t seq_slot = 0;

    udf::core::SamplingParams sampling;
    sampling.temperature = o.temperature;
    sampling.top_k = o.top_k;
    sampling.top_p = o.top_p;
    sampling.repetition_penalty = o.rep_penalty;
    sampling.seed = o.seed;

    udf::core::ReplayGuard guard;
    Received rx;
    std::uint32_t accepted = 0;
    std::uint64_t bytes_in = 0;
    std::vector<std::uint8_t> reply(8);
    std::uint32_t seq = 2;
    const std::uint32_t frame_budget = o.max_tokens + 8U;

    while (true) {
        if (!recv_checked(*t, psk, rx, 120000, err)) {
            std::cerr << "recv failed: " << err << "\n";
            return 1;
        }
        if (guard.observe(rx.header.session_epoch, rx.header.seq_generation) !=
            udf::core::FrameReject::Ok) {
            std::cerr << "replayed or stale frame\n";
            return 1;
        }
        if (rx.header.frame_type == udf::core::FrameType::Control) {
            if ((rx.header.flags & 1U) != 0U) {
                send_control(*t, psk, nullptr, 1, ++seq, true);
                break;
            }
            std::cerr << "unexpected control frame\n";
            return 1;
        }
        const std::uint32_t rows = rx.header.rows;
        if (rows == 0U || rows > capacity) {
            std::cerr << "activation rows " << rows << " exceed capacity " << capacity << "\n";
            return 1;
        }
        if (rx.header.cols != hidden ||
            rx.header.payload_bytes != rows * hidden * sizeof(std::uint16_t) ||
            rx.payload == nullptr) {
            std::cerr << "malformed activation frame\n";
            return 1;
        }
        if (accepted >= frame_budget) {
            std::cerr << "activation budget exhausted (--max-tokens " << o.max_tokens << ")\n";
            return 1;
        }
        if (rx.header.model_digest != rt.contract.model_digest) {
            std::cerr << "activation frame carries a different model digest\n";
            return 1;
        }

        const std::uint32_t base = rx.header.token_begin;
        if (base + rows > o.max_seq_len) {
            std::cerr << "activating rows beyond the position capacity\n";
            return 1;
        }
        for (std::uint32_t i = 0; i < rows; ++i) {
            positions[i] = static_cast<std::int32_t>(base + i);
        }
        std::int32_t last_idx = static_cast<std::int32_t>(rows - 1);

        udf::core::StepBatchInput in{};
        in.positions = positions.data();
        in.token_seq_slots = slots.data();
        in.num_tokens = rows;
        in.last_token_indices = &last_idx;
        in.active_seq_slots = &seq_slot;
        in.num_seqs = 1;
        in.stage_activation = const_cast<std::uint8_t*>(rx.payload);
        in.stage_activation_bytes = rx.header.payload_bytes;

        std::int32_t token = 0;
        udf::core::StepBatchOutput out{};
        out.sampled_token_ids = &token;
        out.num_seqs = 1;
        const auto t0 = Clock::now();
        if (auto st = rt.engine.step(in, sampling, out); !st.ok()) {
            std::cerr << "tail step failed: " << st.message() << "\n";
            return 1;
        }
        const double step_ms = ms_since(t0);

        // Reply: int32 token + f32 tail compute time, both little-endian hosts.
        std::memcpy(reply.data(), &token, sizeof(token));
        const float f = static_cast<float>(step_ms);
        std::memcpy(reply.data() + sizeof(token), &f, sizeof(f));

        udf::core::WeftFrameHeader h{};
        h.frame_type = udf::core::FrameType::Data;
        h.codec = udf::core::FrameCodec::Raw;
        h.session_epoch = 1;
        h.seq_generation = ++seq;
        h.rows = 1;
        h.cols = 1;
        h.payload_bytes = static_cast<std::uint32_t>(reply.size());
        const auto frame = udf::core::seal_frame(h, reply.data(), h.payload_bytes, psk);
        if (!t->send_frame(frame.data(), frame.size(),
                           udf::pal::Deadline::after_ms(60000)).ok()) {
            std::cerr << "failed to send the sampled token\n";
            return 1;
        }
        bytes_in += rx.header.payload_bytes;
        ++accepted;
        std::fprintf(stderr, "[pp] step %u rows=%u tail_ms=%.3f\n", accepted, rows, step_ms);
    }

    std::printf("[pp] %s done steps=%u activation_bytes_in=%llu\n",
                "tail", accepted, static_cast<unsigned long long>(bytes_in));
    std::printf("[pp] json={\"role\":\"tail\",\"steps\":%u,\"activation_bytes_in\":%llu,"
                "\"backend\":\"%s\",\"split\":%u}\n",
                accepted, static_cast<unsigned long long>(bytes_in), rt.backend_name.c_str(),
                o.split);
    t->close();
    return 0;
}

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

    // Tokenizer lives on the head: it owns the prompt and streams the text. Encode
    // first so a long prompt can raise max_seq_len before the KV pool is sized.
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
    const std::string effective_prompt =
        o.chat ? tokenizer.format_qwen_chat_prompt(prompt, o.system_prompt) : prompt;
    auto enc = tokenizer.encode(effective_prompt, true);
    if (!enc.ok() || enc.value().empty()) {
        std::cerr << "Failed to encode the prompt\n";
        return 1;
    }
    std::vector<std::int32_t> prompt_tokens = std::move(enc.value());
    if (prompt_tokens.size() > o.max_batch_tokens) {
        std::cerr << "prompt has " << prompt_tokens.size() << " tokens but --max-batch-tokens is "
                  << o.max_batch_tokens << "\n";
        return 1;
    }
    PpOptions stage_opts = o;
    if (prompt_tokens.size() + o.max_tokens + 2 > o.max_seq_len) {
        stage_opts.max_seq_len =
            static_cast<std::uint32_t>(prompt_tokens.size() + o.max_tokens + 16);
        std::cerr << "[pp] raising max_seq_len to " << stage_opts.max_seq_len << "\n";
    }

    StageRuntime rt;
    if (!load_stage(stage_opts, udf::core::StageRole::Head, rt)) return 1;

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
    if (!handshake_head(*t, psk, rt.contract, err)) {
        std::cerr << "stage handshake failed: " << err << "\n";
        return 1;
    }
    std::cerr << "[pp] handshake ok, streaming activations to " << o.peer << "\n";

    const std::uint32_t hidden = rt.contract.hidden_size;
    const std::uint32_t capacity = std::max(o.max_batch_tokens, 8U);
    std::vector<std::int32_t> positions(capacity);
    std::vector<std::int32_t> slots(capacity, 0);
    std::vector<std::uint8_t> activation(static_cast<std::size_t>(capacity) * hidden *
                                         sizeof(std::uint16_t));
    udf::core::SamplingParams sampling;
    sampling.temperature = o.temperature;
    sampling.top_k = o.top_k;
    sampling.top_p = o.top_p;
    sampling.repetition_penalty = o.rep_penalty;
    sampling.seed = o.seed;
    sampling.vocab_limit = static_cast<std::uint32_t>(tokenizer.vocab_id_limit());

    auto is_stop = [&](std::int32_t id) {
        return (tokenizer.eos_token_id() >= 0 && id == tokenizer.eos_token_id()) ||
               (tokenizer.im_end_token_id() >= 0 && id == tokenizer.im_end_token_id());
    };

    udf::core::BpeTokenizer::StreamingDecoder decoder(&tokenizer, true);
    udf::core::ReplayGuard guard;
    Received rx;
    std::uint32_t seq = 2;
    std::uint32_t generated = 0;
    std::uint64_t prefill_bytes = 0;
    std::uint64_t decode_bytes = 0;
    std::vector<double> step_ms, head_ms, net_ms, tail_ms, seal_ms, open_ms;

    const auto exchange = [&](udf::core::StepBatchInput& in,
                              udf::core::StepBatchOutput& out,
                              std::uint32_t num_tokens, std::uint32_t token_begin,
                              bool prefill) -> bool {
        const auto t_step0 = Clock::now();
        if (auto st = rt.engine.step(in, sampling, out); !st.ok()) {
            std::cerr << "head step failed: " << st.message() << "\n";
            return false;
        }
        const double head_step_ms = ms_since(t_step0);

        const std::uint32_t act_bytes = out.stage_activation_bytes;
        udf::core::WeftFrameHeader h{};
        h.frame_type = udf::core::FrameType::Data;
        h.codec = udf::core::FrameCodec::Fp16;
        h.session_epoch = 1;
        h.seq_generation = ++seq;
        h.token_begin = token_begin;
        h.token_end = token_begin + num_tokens;
        h.stage_begin = rt.contract.stage_begin;
        h.stage_end = rt.contract.stage_end;
        h.rows = num_tokens;
        h.cols = hidden;
        h.payload_bytes = act_bytes;
        h.model_digest = rt.contract.model_digest;

        const auto t_seal0 = Clock::now();
        const auto frame = udf::core::seal_frame(
            h, static_cast<const std::uint8_t*>(out.stage_activation), act_bytes, psk);
        const double seal = ms_since(t_seal0);

        const auto t_send0 = Clock::now();
        if (!t->send_frame(frame.data(), frame.size(),
                           udf::pal::Deadline::after_ms(60000)).ok()) {
            std::cerr << "failed to send activations\n";
            return false;
        }
        const double send_ms = ms_since(t_send0);

        const auto t_recv0 = Clock::now();
        double open_this = 0.0;
        if (!recv_checked(*t, psk, rx, 120000, err, &open_this)) {
            std::cerr << "failed to receive the sampled token: " << err << "\n";
            return false;
        }
        const double recv_ms = ms_since(t_recv0);
        if (guard.observe(rx.header.session_epoch, rx.header.seq_generation) !=
            udf::core::FrameReject::Ok) {
            std::cerr << "replayed or stale reply frame\n";
            return false;
        }
        if (rx.header.payload_bytes < 4U || rx.payload == nullptr) {
            std::cerr << "malformed reply frame\n";
            return false;
        }
        std::int32_t token = 0;
        std::memcpy(&token, rx.payload, sizeof(token));
        float tail_step_ms = 0.0f;
        if (rx.header.payload_bytes >= 8U) {
            std::memcpy(&tail_step_ms, rx.payload + sizeof(token), sizeof(tail_step_ms));
        }
        out.sampled_token_ids[0] = token;

        const double total = ms_since(t_step0);
        step_ms.push_back(total);
        head_ms.push_back(head_step_ms);
        net_ms.push_back(send_ms + recv_ms);
        tail_ms.push_back(tail_step_ms);
        seal_ms.push_back(seal);
        open_ms.push_back(open_this);
        if (prefill) prefill_bytes += act_bytes;
        else decode_bytes += act_bytes;
        return true;
    };

    // Prefill + first token.
    std::int32_t last_idx = static_cast<std::int32_t>(prompt_tokens.size() - 1);
    const std::int32_t seq_slot = 0;
    for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
        positions[i] = static_cast<std::int32_t>(i);
    }
    udf::core::StepBatchInput in{};
    in.token_ids = prompt_tokens.data();
    in.positions = positions.data();
    in.token_seq_slots = slots.data();
    in.num_tokens = static_cast<std::uint32_t>(prompt_tokens.size());
    in.last_token_indices = &last_idx;
    in.active_seq_slots = &seq_slot;
    in.num_seqs = 1;
    std::int32_t next_token = 0;
    udf::core::StepBatchOutput out{};
    out.sampled_token_ids = &next_token;
    out.num_seqs = 1;
    out.stage_activation = activation.data();
    out.stage_activation_bytes = activation.size();

    const auto t_ttft0 = Clock::now();
    if (!exchange(in, out, static_cast<std::uint32_t>(prompt_tokens.size()), 0, true)) return 1;
    const double ttft_ms = ms_since(t_ttft0);

    std::uint32_t token_bytes = 0;
    if (!is_stop(next_token)) {
        std::cout << decoder.push_token(next_token) << std::flush;
        ++generated;
        token_bytes = static_cast<std::uint32_t>(hidden * sizeof(std::uint16_t));
    }

    std::vector<std::int32_t> history = prompt_tokens;
    while (generated < o.max_tokens && !is_stop(next_token)) {
        history.push_back(next_token);
        const std::int32_t pos = static_cast<std::int32_t>(history.size() - 1);
        std::int32_t zero = 0;
        udf::core::StepBatchInput din{};
        din.token_ids = &next_token;
        din.positions = &pos;
        din.token_seq_slots = &seq_slot;
        din.num_tokens = 1;
        din.last_token_indices = &zero;
        din.active_seq_slots = &seq_slot;
        din.num_seqs = 1;
        std::int32_t sampled = 0;
        udf::core::StepBatchOutput dout{};
        dout.sampled_token_ids = &sampled;
        dout.num_seqs = 1;
        dout.stage_activation = activation.data();
        dout.stage_activation_bytes = activation.size();
        if (!exchange(din, dout, 1, static_cast<std::uint32_t>(pos), false)) return 1;
        next_token = sampled;
        if (is_stop(next_token)) break;
        std::cout << decoder.push_token(next_token) << std::flush;
        ++generated;
    }
    std::cout << decoder.flush() << "\n";

    send_control(*t, psk, nullptr, 1, ++seq, true);
    t->close();

    print_summary("head", o.split, rt.backend_name, o.peer,
                  static_cast<std::uint32_t>(prompt_tokens.size()), generated, ttft_ms, step_ms,
                  head_ms, net_ms, tail_ms, seal_ms, open_ms, prefill_bytes, decode_bytes,
                  token_bytes);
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
    if (opts.model_dir.empty() || opts.split == 0) {
        std::cerr << "--model and --split are required\n";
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
    udf::core::Psk psk;
    if (!load_psk(opts, psk)) return 1;
    return opts.role == "tail" ? run_tail(opts, psk) : run_head(opts, psk);
}

}  // namespace weft
