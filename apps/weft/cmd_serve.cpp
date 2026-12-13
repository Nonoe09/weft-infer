#include "udf/core/chat_template.hpp"
#include "udf/core/model_advisor.hpp"
#include "serve_system_api.hpp"
#include "weft_commands.hpp"
#include "speculative_support.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "udf/backends/compute_backend.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/kv_tier_manager.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/scheduler.hpp"
#include "udf/core/tokenizer.hpp"
#include "udf/core/vram_arena.hpp"
#include "udf/pal/http_server.hpp"
#include "udf/pal/mapped_file.hpp"

namespace weft {

namespace {

udf::pal::IHttpServer* g_active_http_server = nullptr;

extern "C" void weft_serve_sig_handler(int) {
    if (g_active_http_server) {
        g_active_http_server->stop();
    }
}

struct ServeCliOptions {
    SpeculativeOptions speculative;
    std::string model_dir;
    std::string served_model_name;
    std::string host = "127.0.0.1";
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

void print_serve_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " --model <hf_model_dir> [options]\n"
              << speculative_usage
              << "  --model <dir>         HuggingFace model directory\n"
              << "  --served-model-name <n> Model ID reported in /v1/models (default: dir name)\n"
              << "  --host <ip>           Listen address (default: 127.0.0.1)\n"
              << "  --port <N>            Listen port (default: 8080)\n"
              << "  --max-concurrency <N> Max concurrent sequences 1..16 (default: 8)\n"
              << "  --max-seq-len <N>     Max KV tokens per sequence (default: 2048)\n"
              << "  --prefill-chunk <N>   Interleaved chunk size (default: 512)\n"
              << "  --backend <mode>      auto | cpu | metal | cuda (default: auto)\n"
              << "  --profile <json>      Optional profile.json (auto-probes & caches if omitted)\n"
              << "  --vram-budget <spec>  Hard GPU/unified memory ceiling (e.g. 6144MiB, 8G)\n"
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
        if (arg == "--model" && i + 1 < argc) { opts.model_dir = argv[++i]; continue; }
        if (arg == "--served-model-name" && i + 1 < argc) {
            opts.served_model_name = argv[++i];
            continue;
        }
        if (arg == "--host" && i + 1 < argc) { opts.host = argv[++i]; continue; }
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
            continue;
        }
        if (arg == "--prefill-chunk" && i + 1 < argc) {
            opts.prefill_chunk = std::max<std::uint32_t>(
                16U, static_cast<std::uint32_t>(std::stoul(argv[++i])));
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
    return true;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20U) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::size_t skip_ws(std::string_view j, std::size_t p) noexcept {
    while (p < j.size() &&
           (j[p] == ' ' || j[p] == '\t' || j[p] == '\n' || j[p] == '\r')) {
        ++p;
    }
    return p;
}

bool parse_json_string(std::string_view j, std::size_t& p, std::string& out) {
    if (p >= j.size() || j[p] != '"') {
        return false;
    }
    ++p;
    out.clear();
    while (p < j.size()) {
        const char c = j[p++];
        if (c == '"') {
            return true;
        }
        if (c == '\\' && p < j.size()) {
            const char e = j[p++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 <= j.size()) {
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char hc = j[p + k];
                            cp <<= 4;
                            if (hc >= '0' && hc <= '9') cp |= static_cast<unsigned>(hc - '0');
                            else if (hc >= 'a' && hc <= 'f') cp |= static_cast<unsigned>(hc - 'a' + 10);
                            else if (hc >= 'A' && hc <= 'F') cp |= static_cast<unsigned>(hc - 'A' + 10);
                        }
                        p += 4;
                        if (cp < 0x80U) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800U) {
                            out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
                        } else {
                            out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
                            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
                        }
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

std::size_t skip_json_value(std::string_view j, std::size_t p) noexcept {
    p = skip_ws(j, p);
    if (p >= j.size()) return j.size();
    if (j[p] == '"') {
        std::string dummy;
        (void)parse_json_string(j, p, dummy);
        return p;
    }
    if (j[p] == '{' || j[p] == '[') {
        const char open = j[p];
        const char close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (p < j.size()) {
            if (j[p] == '"') {
                std::string dummy;
                (void)parse_json_string(j, p, dummy);
                continue;
            }
            if (j[p] == open) ++depth;
            else if (j[p] == close) {
                --depth;
                ++p;
                if (depth == 0) return p;
                continue;
            }
            ++p;
        }
        return j.size();
    }
    while (p < j.size() && j[p] != ',' && j[p] != '}' && j[p] != ']' &&
           j[p] != ' ' && j[p] != '\n' && j[p] != '\r' && j[p] != '\t') {
        ++p;
    }
    return p;
}

struct ParsedOpenAiRequest {
    bool is_chat = false;
    bool stream = false;
    std::string prompt_text;
    std::uint32_t max_tokens = 128;
    float temperature = 0.0f;
    float top_p = 0.95f;
    std::uint32_t top_k = 40;
    float rep_penalty = 1.0f;
    std::uint64_t seed = 42;
    std::vector<std::string> stop_strings;
    std::string error_msg;
};

bool parse_openai_request(std::string_view body, bool is_chat,
                          udf::core::ChatTemplateKind chat_kind, ParsedOpenAiRequest& out) {
    out.is_chat = is_chat;
    std::size_t p = skip_ws(body, 0);
    if (p >= body.size() || body[p] != '{') {
        out.error_msg = "Request body must be a JSON object";
        return false;
    }
    ++p;

    struct ChatMsg {
        std::string role;
        std::string content;
    };
    std::vector<ChatMsg> messages;
    std::string completion_prompt;

    while (p < body.size()) {
        p = skip_ws(body, p);
        if (p < body.size() && body[p] == '}') break;
        if (p < body.size() && body[p] == ',') { ++p; continue; }

        std::string key;
        if (!parse_json_string(body, p, key)) {
            out.error_msg = "Malformed JSON key";
            return false;
        }
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') {
            out.error_msg = "Expected ':' after JSON key";
            return false;
        }
        p = skip_ws(body, p + 1);

        if (key == "prompt" && p < body.size() && body[p] == '"') {
            parse_json_string(body, p, completion_prompt);
        } else if (key == "stream" && p < body.size()) {
            if (body.substr(p, 4) == "true") { out.stream = true; p += 4; }
            else if (body.substr(p, 5) == "false") { out.stream = false; p += 5; }
            else { p = skip_json_value(body, p); }
        } else if ((key == "max_tokens" || key == "max_completion_tokens") && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.max_tokens = static_cast<std::uint32_t>(
                std::strtoul(std::string(body.substr(p, end_v - p)).c_str(), nullptr, 10));
            p = end_v;
        } else if (key == "temperature" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.temperature =
                std::strtof(std::string(body.substr(p, end_v - p)).c_str(), nullptr);
            p = end_v;
        } else if (key == "top_p" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.top_p = std::strtof(std::string(body.substr(p, end_v - p)).c_str(), nullptr);
            p = end_v;
        } else if (key == "top_k" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.top_k = static_cast<std::uint32_t>(
                std::strtoul(std::string(body.substr(p, end_v - p)).c_str(), nullptr, 10));
            p = end_v;
        } else if ((key == "repetition_penalty" || key == "rep_penalty") && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.rep_penalty =
                std::strtof(std::string(body.substr(p, end_v - p)).c_str(), nullptr);
            p = end_v;
        } else if (key == "seed" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.seed = std::strtoull(std::string(body.substr(p, end_v - p)).c_str(), nullptr, 10);
            p = end_v;
        } else if (key == "stop" && p < body.size()) {
            if (body[p] == '"') {
                std::string s;
                if (parse_json_string(body, p, s) && !s.empty()) {
                    out.stop_strings.push_back(std::move(s));
                }
            } else if (body[p] == '[') {
                ++p;
                while (p < body.size()) {
                    p = skip_ws(body, p);
                    if (p < body.size() && body[p] == ']') { ++p; break; }
                    if (p < body.size() && body[p] == ',') { ++p; continue; }
                    if (p < body.size() && body[p] == '"') {
                        std::string s;
                        if (parse_json_string(body, p, s) && !s.empty()) {
                            out.stop_strings.push_back(std::move(s));
                        }
                    } else {
                        p = skip_json_value(body, p);
                    }
                }
            } else {
                p = skip_json_value(body, p);
            }
        } else if (key == "messages" && p < body.size() && body[p] == '[') {
            ++p;
            while (p < body.size()) {
                p = skip_ws(body, p);
                if (p < body.size() && body[p] == ']') { ++p; break; }
                if (p < body.size() && body[p] == ',') { ++p; continue; }
                if (p >= body.size() || body[p] != '{') {
                    p = skip_json_value(body, p);
                    continue;
                }
                ++p;
                ChatMsg cm;
                while (p < body.size()) {
                    p = skip_ws(body, p);
                    if (p < body.size() && body[p] == '}') { ++p; break; }
                    if (p < body.size() && body[p] == ',') { ++p; continue; }
                    std::string mk;
                    if (!parse_json_string(body, p, mk)) break;
                    p = skip_ws(body, p);
                    if (p < body.size() && body[p] == ':') p = skip_ws(body, p + 1);
                    if (mk == "role" && p < body.size() && body[p] == '"') {
                        parse_json_string(body, p, cm.role);
                    } else if (mk == "content" && p < body.size() && body[p] == '"') {
                        parse_json_string(body, p, cm.content);
                    } else {
                        p = skip_json_value(body, p);
                    }
                }
                if (!cm.role.empty()) {
                    messages.push_back(std::move(cm));
                }
            }
        } else {
            p = skip_json_value(body, p);
        }
    }

    if (is_chat) {
        if (messages.empty()) {
            out.error_msg = "Missing or empty 'messages' array";
            return false;
        }
        std::vector<udf::core::ChatMessage> rendered;
        rendered.reserve(messages.size());
        for (const auto& m : messages) {
            rendered.push_back(udf::core::ChatMessage{m.role, m.content});
        }
        out.prompt_text = udf::core::render_chat_prompt(chat_kind, rendered,
                                                        "You are a helpful assistant.");
    } else {
        if (completion_prompt.empty()) {
            out.error_msg = "Missing or empty 'prompt'";
            return false;
        }
        out.prompt_text = std::move(completion_prompt);
    }
    return true;
}

std::string make_http_json_response(int code,
                                    std::string_view status_text,
                                    std::string_view json_body,
                                    bool keep_alive) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n"
        << json_body;
    return oss.str();
}

std::string make_http_response(int code, std::string_view status_text,
                               std::string_view content_type, std::string_view body,
                               bool keep_alive) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Cache-Control: no-store\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n"
        << body;
    return oss.str();
}

double now_ms() {
    using namespace std::chrono;
    static const auto t0 = steady_clock::now();
    return duration<double, std::milli>(steady_clock::now() - t0).count();
}

std::string make_http_sse_headers(bool keep_alive) {
    std::ostringstream oss;
    oss << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: text/event-stream; charset=utf-8\r\n"
        << "Cache-Control: no-cache\r\n"
        << "Transfer-Encoding: chunked\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n";
    return oss.str();
}

std::string wrap_http_chunk(std::string_view payload) {
    if (payload.empty()) {
        return "0\r\n\r\n";
    }
    char hdr[32];
    const int n = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    std::string out;
    out.reserve(static_cast<std::size_t>(n) + payload.size() + 2);
    out.append(hdr, static_cast<std::size_t>(n));
    out.append(payload);
    out.append("\r\n");
    return out;
}

enum class InboundCmdKind : std::uint8_t {
    Enqueue = 0,
    Abort = 1,
};

struct ServeInboundCmd {
    InboundCmdKind kind = InboundCmdKind::Enqueue;
    std::uint32_t pool_slot = 0;
    std::uint64_t request_id = 0;
};

struct InboundPayloadSlot {
    std::atomic<bool> in_use{false};
    udf::core::ScheduledRequestSpec spec;
};

struct ServeOutboundEv {
    udf::core::StepEventKind kind = udf::core::StepEventKind::Token;
    std::uint64_t request_id = 0;
    std::int32_t token_id = -1;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t prefix_cached_tokens = 0;
    std::uint32_t generated_tokens = 0;
    bool stopped_by_eos = false;
    char error_msg[96]{};
};

struct HealthSnapshot {
    std::mutex mu;
    std::string backend;
    std::string model;
    std::string chat_template;
    std::string device_name;
    std::string device_kind;
    double device_bw_gbps = 0.0;
    double active_step_mb = 0.0;
    double last_ttft_ms = 0.0;
    double last_tok_s = 0.0;
    double last_achieved_bw_gbps = 0.0;
    double last_eta_bw = 0.0;
    std::uint64_t ram_bytes = 0;
    std::uint64_t usable_ram_bytes = 0;
    double vram_used_mb = 0.0;
    double vram_budget_mb = 0.0;
    std::uint32_t kv_blocks_free = 0;
    std::uint32_t kv_blocks_total = 0;
    bool kv_tiering_active = false;
    bool kv_sparse_active = false;
    std::uint64_t kv_disk_read_bytes = 0;
    std::uint64_t kv_swaps_out = 0;
    std::uint64_t kv_swaps_in = 0;
    udf::core::SchedulerStats sched;
};

struct ActiveHttpConnRequest {
    std::uint64_t request_id = 0;
    std::uint64_t conn_id = 0;
    bool is_chat = false;
    bool stream = false;
    bool keep_alive = true;
    std::uint64_t created_ts = 0;
    double started_ms = 0.0;
    double first_token_ms = 0.0;
    std::uint32_t emitted = 0;
    std::vector<std::string> stop_strings;
    std::size_t max_stop_len = 0;
    udf::core::BpeTokenizer::StreamingDecoder decoder{nullptr, true};
    std::string stop_pending;
    std::string full_text;
    bool aborted = false;
};

class WeftServeHandler final : public udf::pal::IHttpServerHandler {
public:
    static constexpr std::size_t kPayloadSlots = 256;

    WeftServeHandler(const std::string& model_id,
                     const udf::core::BpeTokenizer& tokenizer,
                     udf::core::ChatTemplateKind chat_kind,
                     std::string profile_json,
                     udf::pal::IHttpServer* server,
                     HealthSnapshot& health,
                     udf::core::SpscRingBuffer<ServeInboundCmd, 256>& req_ring,
                     udf::core::SpscRingBuffer<ServeOutboundEv, 1024>& ev_ring,
                     std::vector<InboundPayloadSlot>& payload_pool,
                     std::mutex& engine_wake_mu,
                     std::condition_variable& engine_wake_cv)
        : model_id_(model_id),
          chat_kind_(chat_kind),
          profile_json_(std::move(profile_json)),
          tokenizer_(tokenizer),
          server_(server),
          health_(health),
          req_ring_(req_ring),
          ev_ring_(ev_ring),
          payload_pool_(payload_pool),
          engine_wake_mu_(engine_wake_mu),
          engine_wake_cv_(engine_wake_cv) {}

    void on_http_request(const udf::pal::HttpRequest& req) override {
        const std::string_view path =
            std::string_view(req.target).substr(0, req.target.find('?'));

        if (req.method == "GET" && path == "/health") {
            const std::string body = build_health_json(snapshot_telemetry());
            server_->send_response_bytes(
                req.conn_id,
                make_http_json_response(200, "OK", body, req.keep_alive),
                !req.keep_alive);
            return;
        }

        if (req.method == "GET" && path == "/v1/system/telemetry") {
            const std::string body = build_telemetry_json(snapshot_telemetry());
            server_->send_response_bytes(
                req.conn_id,
                make_http_json_response(200, "OK", body, req.keep_alive),
                !req.keep_alive);
            return;
        }

        // The dashboard ships inside the binary: a headless server needs no asset
        // directory and no network.
        if (req.method == "GET" && (path == "/" || path == "/index.html")) {
            std::string page = make_http_response(200, "OK", kHtmlContentType,
                                                  std::string_view(ui_index_html(),
                                                                   ui_index_html_size()),
                                                  req.keep_alive);
            server_->send_response_bytes(req.conn_id, page, !req.keep_alive);
            return;
        }

        if (req.method == "GET" && path == "/v1/models") {
            const std::string body =
                "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_id_) +
                "\",\"object\":\"model\",\"owned_by\":\"weft\"}]}";
            server_->send_response_bytes(
                req.conn_id,
                make_http_json_response(200, "OK", body, req.keep_alive),
                !req.keep_alive);
            return;
        }

        if (req.method == "GET" && path == "/v1/system/recommend") {
            const auto hw = udf::core::advisor_hardware_from_profile_json(profile_json_);
            const auto report = udf::core::advise(hw);
            server_->send_response_bytes(
                req.conn_id,
                make_http_json_response(200, "OK",
                                        udf::core::advisor_report_to_json(report, false),
                                        req.keep_alive),
                !req.keep_alive);
            return;
        }

        const bool is_chat = (req.method == "POST" && path == "/v1/chat/completions");
        const bool is_cmpl = (req.method == "POST" && path == "/v1/completions");
        if (!is_chat && !is_cmpl) {
            const std::string err = "{\"error\":{\"message\":\"Not found\",\"type\":\"not_found\"}}";
            server_->send_response_bytes(
                req.conn_id, make_http_json_response(404, "Not Found", err, req.keep_alive),
                !req.keep_alive);
            return;
        }

        ParsedOpenAiRequest parsed;
        if (!parse_openai_request(req.body, is_chat, chat_kind_, parsed)) {
            const std::string err =
                "{\"error\":{\"message\":\"" + json_escape(parsed.error_msg) +
                "\",\"type\":\"invalid_request_error\"}}";
            server_->send_response_bytes(
                req.conn_id, make_http_json_response(400, "Bad Request", err, req.keep_alive),
                !req.keep_alive);
            return;
        }

        auto enc = tokenizer_.encode(parsed.prompt_text, true);
        if (!enc.ok() || enc.value().empty()) {
            const std::string err =
                "{\"error\":{\"message\":\"Failed to tokenize prompt\",\"type\":\"invalid_request_error\"}}";
            server_->send_response_bytes(
                req.conn_id, make_http_json_response(400, "Bad Request", err, req.keep_alive),
                !req.keep_alive);
            return;
        }

        std::int32_t free_pool = -1;
        for (std::size_t i = 0; i < payload_pool_.size(); ++i) {
            if (!payload_pool_[i].in_use.load(std::memory_order_acquire)) {
                free_pool = static_cast<std::int32_t>(i);
                break;
            }
        }
        if (free_pool < 0) {
            const std::string err =
                "{\"error\":{\"message\":\"Server queue full\",\"type\":\"rate_limit_error\"}}";
            server_->send_response_bytes(
                req.conn_id,
                make_http_json_response(429, "Too Many Requests", err, req.keep_alive),
                !req.keep_alive);
            return;
        }

        const std::uint64_t rid = next_req_id_++;
        auto& slot = payload_pool_[static_cast<std::size_t>(free_pool)];
        slot.spec.request_id = rid;
        slot.spec.prompt_tokens = std::move(enc.value());
        slot.spec.max_new_tokens = parsed.max_tokens;
        slot.spec.sampling.temperature = parsed.temperature;
        slot.spec.sampling.top_k = parsed.top_k;
        slot.spec.sampling.top_p = parsed.top_p;
        slot.spec.sampling.repetition_penalty = parsed.rep_penalty;
        slot.spec.sampling.seed = parsed.seed;
        slot.spec.sampling.vocab_limit = static_cast<std::uint32_t>(tokenizer_.vocab_id_limit());
        slot.spec.stop_token_ids.clear();
        slot.in_use.store(true, std::memory_order_release);

        ServeInboundCmd cmd{
            InboundCmdKind::Enqueue, static_cast<std::uint32_t>(free_pool), rid};
        if (!req_ring_.try_push(cmd)) {
            slot.in_use.store(false, std::memory_order_release);
            const std::string err =
                "{\"error\":{\"message\":\"Engine ring full\",\"type\":\"server_error\"}}";
            server_->send_response_bytes(
                req.conn_id,
                make_http_json_response(503, "Service Unavailable", err, req.keep_alive),
                !req.keep_alive);
            return;
        }

        ActiveHttpConnRequest active;
        active.request_id = rid;
        active.conn_id = req.conn_id;
        active.is_chat = is_chat;
        active.stream = parsed.stream;
        active.keep_alive = req.keep_alive;
        active.created_ts = static_cast<std::uint64_t>(std::time(nullptr));
        active.stop_strings = std::move(parsed.stop_strings);
        for (const auto& st : active.stop_strings) {
            active.max_stop_len = std::max(active.max_stop_len, st.size());
        }
        active.decoder = udf::core::BpeTokenizer::StreamingDecoder(&tokenizer_, true);
        active_reqs_[rid] = std::move(active);
        active_reqs_[rid].started_ms = now_ms();
        conn_to_req_[req.conn_id] = rid;

        if (parsed.stream) {
            server_->send_response_bytes(req.conn_id, make_http_sse_headers(req.keep_alive), false);
            if (is_chat) {
                emit_sse_delta(active_reqs_[rid], "", /*role=*/true, nullptr);
            }
        }

        {
            std::lock_guard<std::mutex> lk(engine_wake_mu_);
        }
        engine_wake_cv_.notify_one();
    }

    void on_connection_closed(std::uint64_t conn_id) override {
        auto it = conn_to_req_.find(conn_id);
        if (it == conn_to_req_.end()) {
            return;
        }
        const std::uint64_t rid = it->second;
        conn_to_req_.erase(it);
        auto rit = active_reqs_.find(rid);
        if (rit != active_reqs_.end()) {
            rit->second.aborted = true;
            active_reqs_.erase(rit);
        }
        ServeInboundCmd cmd{InboundCmdKind::Abort, 0U, rid};
        (void)req_ring_.try_push(cmd);
        engine_wake_cv_.notify_one();
    }

    void on_reactor_tick() override {
        ServeOutboundEv ev;
        while (ev_ring_.try_pop(ev)) {
            auto rit = active_reqs_.find(ev.request_id);
            if (rit == active_reqs_.end()) {
                continue;
            }
            auto& ar = rit->second;
            if (ev.kind == udf::core::StepEventKind::Token) {
                if (ar.first_token_ms <= 0.0) ar.first_token_ms = now_ms();
                ++ar.emitted;
                const std::string piece = ar.decoder.push_token(ev.token_id);
                handle_text_piece(ar, piece);
                if (ar.aborted) {
                    finalize_connection(rit, "stop", ev);
                }
            } else if (ev.kind == udf::core::StepEventKind::Finished) {
                const std::string tail = ar.decoder.flush();
                handle_text_piece(ar, tail);
                if (!ar.stop_pending.empty() && !ar.aborted) {
                    emit_output_fragment(ar, ar.stop_pending);
                    ar.stop_pending.clear();
                }
                const char* reason = (ev.stopped_by_eos || ar.aborted) ? "stop" : "length";
                record_request_perf(ar);
                finalize_connection(rit, reason, ev);
            } else if (ev.kind == udf::core::StepEventKind::Aborted) {
                conn_to_req_.erase(ar.conn_id);
                active_reqs_.erase(rit);
            } else if (ev.kind == udf::core::StepEventKind::Error) {
                if (!ar.stream) {
                    const std::string err =
                        "{\"error\":{\"message\":\"" + json_escape(ev.error_msg) +
                        "\",\"type\":\"server_error\"}}";
                    server_->send_response_bytes(
                        ar.conn_id,
                        make_http_json_response(500, "Internal Server Error", err, false), true);
                } else {
                    server_->send_response_bytes(ar.conn_id, wrap_http_chunk("data: [DONE]\n\n") + "0\r\n\r\n", true);
                }
                conn_to_req_.erase(ar.conn_id);
                active_reqs_.erase(rit);
            }
        }
    }

private:
    [[nodiscard]] SystemTelemetry snapshot_telemetry() const {
        SystemTelemetry t;
        {
            std::lock_guard<std::mutex> lk(health_.mu);
            t.backend = health_.backend;
            t.model = health_.model;
            t.chat_template = health_.chat_template;
            t.device_name = health_.device_name;
            t.device_kind = health_.device_kind;
            t.device_bw_gbps = health_.device_bw_gbps;
            t.active_step_mb = health_.active_step_mb;
            t.vram_used_mb = health_.vram_used_mb;
            t.vram_budget_mb = health_.vram_budget_mb;
            t.kv_blocks_free = health_.kv_blocks_free;
            t.kv_blocks_total = health_.kv_blocks_total;
            t.kv_tiering_active = health_.kv_tiering_active;
            t.kv_sparse_active = health_.kv_sparse_active;
            t.kv_disk_read_bytes = health_.kv_disk_read_bytes;
            t.kv_swaps_out = health_.kv_swaps_out;
            t.kv_swaps_in = health_.kv_swaps_in;
            t.radix_cached_blocks = health_.sched.radix.cached_blocks;
            t.radix_prefix_hits = health_.sched.radix.prefix_hits;
            t.radix_tokens_reused = health_.sched.radix.cached_tokens_reused;
            t.radix_evictions = health_.sched.radix.evictions;
            t.scheduler_steps = health_.sched.total_steps;
            t.decode_steps = health_.sched.total_decode_steps;
            t.spec_mean_accepted = health_.sched.mean_accepted;
            t.spec_acceptance = health_.sched.acceptance;
            t.last_ttft_ms = health_.last_ttft_ms;
            t.last_tok_s = health_.last_tok_s;
            t.last_achieved_bw_gbps = health_.last_achieved_bw_gbps;
            t.last_eta_bw = health_.last_eta_bw;
            t.ram_bytes = health_.ram_bytes;
            t.usable_ram_bytes = health_.usable_ram_bytes;
        }
        return t;
    }

    // Records the completed request's latency and bandwidth efficiency so the
    // dashboard has live numbers without recomputing anything on the page.
    void record_request_perf(const ActiveHttpConnRequest& ar) {
        const double now = now_ms();
        if (ar.started_ms <= 0.0) return;
        std::lock_guard<std::mutex> lk(health_.mu);
        if (ar.first_token_ms > 0.0) health_.last_ttft_ms = ar.first_token_ms - ar.started_ms;
        const double decode_ms = now - (ar.first_token_ms > 0.0 ? ar.first_token_ms : ar.started_ms);
        if (ar.emitted > 0U && decode_ms > 1.0) {
            const double tps = static_cast<double>(ar.emitted) * 1000.0 / decode_ms;
            health_.last_tok_s = tps;
            // Per-token weight traffic approximates the achieved device bandwidth.
            const double step_gb = health_.active_step_mb / 1024.0;
            health_.last_achieved_bw_gbps = tps * step_gb;
            health_.last_eta_bw = health_.device_bw_gbps > 0.0
                                      ? std::min(1.0, health_.last_achieved_bw_gbps /
                                                          health_.device_bw_gbps)
                                      : 0.0;
        }
    }

    void emit_sse_delta(const ActiveHttpConnRequest& ar,
                        std::string_view text,
                        bool include_role,
                        const char* finish_reason) {
        std::ostringstream oss;
        oss << "data: {\"id\":\"weft-" << ar.request_id
            << "\",\"object\":\"" << (ar.is_chat ? "chat.completion.chunk" : "text_completion")
            << "\",\"created\":" << ar.created_ts
            << ",\"model\":\"" << json_escape(model_id_)
            << "\",\"choices\":[{\"index\":0,";
        if (ar.is_chat) {
            oss << "\"delta\":{";
            bool any = false;
            if (include_role) {
                oss << "\"role\":\"assistant\"";
                any = true;
            }
            if (!text.empty()) {
                if (any) oss << ",";
                oss << "\"content\":\"" << json_escape(text) << "\"";
            }
            oss << "}";
        } else {
            oss << "\"text\":\"" << json_escape(text) << "\"";
        }
        oss << ",\"finish_reason\":";
        if (finish_reason) {
            oss << "\"" << finish_reason << "\"";
        } else {
            oss << "null";
        }
        oss << "}]}\n\n";
        server_->send_response_bytes(ar.conn_id, wrap_http_chunk(oss.str()), false);
    }

    void emit_output_fragment(ActiveHttpConnRequest& ar, std::string_view frag) {
        if (frag.empty()) {
            return;
        }
        if (ar.stream) {
            emit_sse_delta(ar, frag, false, nullptr);
        } else {
            ar.full_text.append(frag);
        }
    }

    void handle_text_piece(ActiveHttpConnRequest& ar, const std::string& piece) {
        if (piece.empty() || ar.aborted) {
            return;
        }
        if (ar.stop_strings.empty()) {
            emit_output_fragment(ar, piece);
            return;
        }
        ar.stop_pending.append(piece);
        std::size_t best_pos = std::string::npos;
        for (const auto& s : ar.stop_strings) {
            const std::size_t pos = ar.stop_pending.find(s);
            if (pos != std::string::npos && pos < best_pos) {
                best_pos = pos;
            }
        }
        if (best_pos != std::string::npos) {
            emit_output_fragment(ar, std::string_view(ar.stop_pending.data(), best_pos));
            ar.stop_pending.clear();
            ar.aborted = true;
            ServeInboundCmd abort_cmd{InboundCmdKind::Abort, 0U, ar.request_id};
            (void)req_ring_.try_push(abort_cmd);
            engine_wake_cv_.notify_one();
            return;
        }
        const std::size_t hold = (ar.max_stop_len > 0) ? (ar.max_stop_len - 1U) : 0U;
        if (ar.stop_pending.size() > hold) {
            std::size_t safe = ar.stop_pending.size() - hold;
            // Do not split a multi-byte UTF-8 sequence when holding tail bytes.
            while (safe > 0 && (static_cast<unsigned char>(ar.stop_pending[safe]) & 0xC0U) == 0x80U) {
                --safe;
            }
            if (safe > 0) {
                emit_output_fragment(ar, std::string_view(ar.stop_pending.data(), safe));
                ar.stop_pending.erase(0, safe);
            }
        }
    }

    void finalize_connection(std::unordered_map<std::uint64_t, ActiveHttpConnRequest>::iterator rit,
                             const char* finish_reason,
                             const ServeOutboundEv& ev) {
        auto& ar = rit->second;
        if (ar.stream) {
            emit_sse_delta(ar, "", false, finish_reason);
            const std::string tail = wrap_http_chunk("data: [DONE]\n\n") + "0\r\n\r\n";
            server_->send_response_bytes(ar.conn_id, tail, !ar.keep_alive);
        } else {
            std::ostringstream oss;
            oss << "{\"id\":\"weft-" << ar.request_id
                << "\",\"object\":\"" << (ar.is_chat ? "chat.completion" : "text_completion")
                << "\",\"created\":" << ar.created_ts
                << ",\"model\":\"" << json_escape(model_id_)
                << "\",\"choices\":[{\"index\":0,";
            if (ar.is_chat) {
                oss << "\"message\":{\"role\":\"assistant\",\"content\":\""
                    << json_escape(ar.full_text) << "\"}";
            } else {
                oss << "\"text\":\"" << json_escape(ar.full_text) << "\"";
            }
            oss << ",\"finish_reason\":\"" << finish_reason << "\"}],"
                << "\"usage\":{\"prompt_tokens\":" << ev.prompt_tokens
                << ",\"completion_tokens\":" << ev.generated_tokens
                << ",\"cached_tokens\":" << ev.prefix_cached_tokens
                << ",\"total_tokens\":" << (ev.prompt_tokens + ev.generated_tokens) << "}}";
            server_->send_response_bytes(
                ar.conn_id,
                make_http_json_response(200, "OK", oss.str(), ar.keep_alive),
                !ar.keep_alive);
        }
        conn_to_req_.erase(ar.conn_id);
        active_reqs_.erase(rit);
    }

    std::string model_id_;
    udf::core::ChatTemplateKind chat_kind_ = udf::core::ChatTemplateKind::ChatML;
    std::string profile_json_;
    const udf::core::BpeTokenizer& tokenizer_;
    udf::pal::IHttpServer* server_ = nullptr;
    HealthSnapshot& health_;
    udf::core::SpscRingBuffer<ServeInboundCmd, 256>& req_ring_;
    udf::core::SpscRingBuffer<ServeOutboundEv, 1024>& ev_ring_;
    std::vector<InboundPayloadSlot>& payload_pool_;
    std::mutex& engine_wake_mu_;
    std::condition_variable& engine_wake_cv_;

    std::uint64_t next_req_id_ = 1;
    std::unordered_map<std::uint64_t, ActiveHttpConnRequest> active_reqs_;
    std::unordered_map<std::uint64_t, std::uint64_t> conn_to_req_;
};

} // namespace

int cmd_serve(int argc, char** argv) {
    ServeCliOptions opts;
    if (!parse_serve_cli(argc, argv, opts)) {
        print_serve_usage(argv[0]);
        return 1;
    }
    if (opts.show_help || opts.model_dir.empty()) {
        print_serve_usage(argv[0]);
        return opts.show_help ? 0 : 1;
    }

    opts.profile_path = resolve_or_auto_profile(opts.profile_path, true);

    const std::filesystem::path model_dir(opts.model_dir);
    std::string tok_json, tok_cfg_json;
    if (!read_text_file(model_dir / "tokenizer.json", tok_json)) {
        std::cerr << "Missing tokenizer.json in " << opts.model_dir << "\n";
        return 1;
    }
    read_text_file(model_dir / "tokenizer_config.json", tok_cfg_json);

    udf::core::BpeTokenizer tokenizer;
    if (auto st = tokenizer.load_from_json_bytes(tok_json, tok_cfg_json); !st.ok()) {
        std::cerr << "Failed to parse tokenizer.json: " << st.message() << "\n";
        return 1;
    }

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
    const std::uint32_t engine_max_seqs =
        (opts.max_concurrency < 8U) ? (opts.max_concurrency + 1U) : opts.max_concurrency;
    const std::uint32_t max_batch_tokens =
        std::max<std::uint32_t>({opts.prefill_chunk, engine_max_seqs, 7U});

    DraftRuntime draft;
    if (auto st = draft.load(opts.speculative, opts.model_dir, loader.config(), opts.backend,
                             opts.profile_path, opts.max_seq_len, engine_max_seqs,
                             max_batch_tokens, opts.vram_budget_bytes, opts.threads); !st.ok()) {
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
    auto init_cpu = [&]() -> bool {
        udf::backends::CpuSessionOptions copts;
        copts.profile_path = opts.profile_path;
        copts.threads_override = opts.threads;
        copts.max_seq_len = opts.max_seq_len;
        copts.max_seqs = engine_max_seqs;
        copts.kv_tier = kv_tier_opts;
        session = udf::backends::create_cpu_execution_session(copts);
        return session->load_from_safetensors(loader.config(), loader.weights(), max_batch_tokens).ok();
    };

    if (opts.backend == "cuda" ||
        (opts.backend == "auto" && udf::backends::is_cuda_device_available())) {
        udf::backends::CudaSessionOptions copts;
        copts.profile_path = opts.profile_path;
        copts.max_seq_len = opts.max_seq_len;
        copts.max_seqs = engine_max_seqs;
        // CUDA Graphs cannot currently be captured across the speculative verification
        // head; disable them only for speculative runs (plain decode keeps them).
        copts.enable_cuda_graphs = opts.enable_cuda_graphs && opts.speculative.draft_model.empty();
        copts.vram_budget_bytes = opts.vram_budget_bytes;
        copts.hetero_mode = opts.hetero_mode;
        copts.cpu_threads_override = opts.threads;
        copts.kv_tier = kv_tier_opts;
        session = udf::backends::create_cuda_execution_session(copts);
        auto st = session->load_from_safetensors(loader.config(), loader.weights(), max_batch_tokens);
        if (!st.ok()) {
            if (opts.backend == "cuda" || opts.vram_budget_bytes > 0) {
                std::cerr << "CUDA init failed: " << st.message() << "\n";
                return 1;
            }
            if (!init_cpu()) return 1;
        }
    } else if (opts.backend == "metal" ||
               (opts.backend == "auto" && udf::backends::is_metal_device_available())) {
        udf::backends::MetalSessionOptions mopts;
        mopts.profile_path = opts.profile_path;
        mopts.max_seq_len = opts.max_seq_len;
        mopts.max_seqs = engine_max_seqs;
        mopts.vram_budget_bytes = opts.vram_budget_bytes;
        mopts.kv_tier = kv_tier_opts;
        session = udf::backends::create_metal_execution_session(mopts);
        auto st = session->load_from_safetensors(loader.config(), loader.weights(), max_batch_tokens);
        if (!st.ok()) {
            if (opts.backend == "metal" || opts.vram_budget_bytes > 0) {
                std::cerr << "Metal init failed: " << st.message() << "\n";
                return 1;
            }
            if (!init_cpu()) return 1;
        }
    } else {
        if (!init_cpu()) {
            std::cerr << "CPU init failed\n";
            return 1;
        }
    }

    udf::core::MvpEngine engine;
    if (auto st = engine.initialize(loader.config(), session->model_weights(), session.get(),
                                    max_batch_tokens, engine_max_seqs, opts.max_seq_len);
        !st.ok()) {
        std::cerr << "MvpEngine init failed: " << st.message() << "\n";
        return 1;
    }

    const bool kv_tiered = session->arena_telemetry().kv_tiering_active;
    udf::core::SchedulerConfig scfg;
    scfg.max_active_seqs = opts.max_concurrency;
    scfg.engine_max_seqs = engine_max_seqs;
    scfg.max_waiting_requests = 128U;
    scfg.max_seq_len = opts.max_seq_len;
    scfg.prefill_chunk_size = opts.prefill_chunk;
    scfg.decode_steps_per_prefill_chunk = 4U;
    scfg.align_decode_buckets = (session->backend_name() == "cuda");
    scfg.enable_radix_cache = opts.enable_radix_cache && !kv_tiered;
    scfg.eos_token_id = tokenizer.eos_token_id();
    scfg.im_end_token_id = tokenizer.im_end_token_id();

    udf::core::ContinuousScheduler scheduler;
    if (auto st = scheduler.initialize(scfg, &engine); !st.ok()) {
        std::cerr << "Scheduler init failed: " << st.message() << "\n";
        return 1;
    }

    if (draft.session) {
        udf::core::SpeculativeConfig config;
        config.max_draft_tokens = opts.speculative.max_draft;
        config.confidence_threshold = opts.speculative.stop_prob;
        if (auto st = scheduler.enable_speculation(&draft.engine, config); !st.ok()) {
            std::cerr << "Speculative scheduler init failed: " << st.message() << "\n";
            return 1;
        }
    }
    auto http_server = udf::pal::create_http_server();
    if (!http_server) {
        std::cerr << "Failed to create HTTP server\n";
        return 1;
    }
    if (auto st = http_server->bind_and_listen(opts.host, opts.port); !st.ok()) {
        std::cerr << st.message() << "\n";
        return 1;
    }

    const std::string model_id =
        opts.served_model_name.empty() ? model_dir.filename().string() : opts.served_model_name;

    HealthSnapshot health;
    health.backend = session->backend_name();
    health.model = model_id;
    health.vram_used_mb =
        static_cast<double>(session->allocated_device_bytes() + draft.reserved_device_bytes) / (1024.0 * 1024.0);
    health.vram_budget_mb =
        static_cast<double>(draft.session && draft.joint_device_budget_bytes ? draft.joint_device_budget_bytes : session->wired_budget_bytes()) / (1024.0 * 1024.0);
    health.kv_blocks_free = engine.free_kv_block_count();
    health.kv_blocks_total = engine.total_kv_block_count();
    health.chat_template = udf::core::chat_template_name(
        udf::core::detect_chat_template(loader.config().model_name, tok_cfg_json));
    health.active_step_mb =
        static_cast<double>(session->weight_stats().active_decode_weight_bytes) / (1024.0 * 1024.0);
    health.device_bw_gbps = resolve_baseline_bw_gbps(opts.profile_path, health.backend);
    health.device_kind = health.backend;
    health.device_name = health.backend == "cuda" ? "CUDA device"
                         : health.backend == "metal" ? "Apple Metal GPU"
                                                     : "CPU";
    {
        std::string profile_text;
        read_text_file(opts.profile_path, profile_text);
        const auto hw = udf::core::advisor_hardware_from_profile_json(profile_text);
        health.ram_bytes = hw.ram_bytes;
        health.usable_ram_bytes = (hw.ram_bytes / 10U) * 8U;
        if (!hw.device_name.empty()) health.device_name = hw.device_name;
        if (hw.device_bw_gbps > 0.0) health.device_bw_gbps = hw.device_bw_gbps;
        if (!hw.backend.empty()) health.device_kind = hw.backend;
    }
    {
        const auto arena = session->arena_telemetry();
        health.kv_tiering_active = arena.kv_tiering_active;
        health.kv_sparse_active = arena.kv_sparse_active;
        health.kv_disk_read_bytes = arena.kv_disk_read_bytes;
        health.kv_swaps_out = arena.kv_tier_swaps_out;
        health.kv_swaps_in = arena.kv_tier_swaps_in;
    }

    udf::core::SpscRingBuffer<ServeInboundCmd, 256> req_ring;
    udf::core::SpscRingBuffer<ServeOutboundEv, 1024> ev_ring;
    std::vector<InboundPayloadSlot> payload_pool(WeftServeHandler::kPayloadSlots);

    std::atomic<bool> stop_engine{false};
    std::mutex wake_mu;
    std::condition_variable wake_cv;

    std::thread engine_thread([&]() {
        std::vector<udf::core::StepEvent> step_evs(engine_max_seqs * 8U + 16U);
        while (!stop_engine.load(std::memory_order_acquire)) {
            ServeInboundCmd cmd;
            while (req_ring.try_pop(cmd)) {
                if (cmd.kind == InboundCmdKind::Enqueue) {
                    auto& slot = payload_pool[cmd.pool_slot];
                    auto st = scheduler.enqueue_request(slot.spec);
                    slot.in_use.store(false, std::memory_order_release);
                    if (!st.ok()) {
                        ServeOutboundEv err{};
                        err.kind = udf::core::StepEventKind::Error;
                        err.request_id = cmd.request_id;
                        std::snprintf(err.error_msg, sizeof(err.error_msg), "%s",
                                      st.message().c_str());
                        while (!ev_ring.try_push(err) &&
                               !stop_engine.load(std::memory_order_acquire)) {
                            std::this_thread::yield();
                        }
                        http_server->wake();
                    }
                } else if (cmd.kind == InboundCmdKind::Abort) {
                    (void)scheduler.abort_request(cmd.request_id);
                }
            }

            if (!scheduler.has_pending_work()) {
                std::unique_lock<std::mutex> lk(wake_mu);
                wake_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return stop_engine.load(std::memory_order_acquire) || !req_ring.empty();
                });
                continue;
            }

            std::uint32_t ev_cnt = 0;
            (void)scheduler.step_once(
                step_evs.data(), static_cast<std::uint32_t>(step_evs.size()), ev_cnt);

            if (ev_cnt > 0U) {
                for (std::uint32_t i = 0; i < ev_cnt; ++i) {
                    const auto& se = step_evs[i];
                    ServeOutboundEv oe{};
                    oe.kind = se.kind;
                    oe.request_id = se.request_id;
                    oe.token_id = se.token_id;
                    oe.prompt_tokens = se.prompt_tokens_total;
                    oe.prefix_cached_tokens = se.prefix_cached_tokens;
                    oe.generated_tokens = se.generated_tokens;
                    oe.stopped_by_eos = se.stopped_by_eos;
                    if (!se.error_status.ok()) {
                        std::snprintf(oe.error_msg, sizeof(oe.error_msg), "%s",
                                      se.error_status.message().c_str());
                    }
                    while (!ev_ring.try_push(oe) && !stop_engine.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                }
                http_server->wake();
            }

            {
                std::lock_guard<std::mutex> lk(health.mu);
                health.kv_blocks_free = engine.free_kv_block_count();
                const auto arena = session->arena_telemetry();
                health.kv_tiering_active = arena.kv_tiering_active;
                health.kv_sparse_active = arena.kv_sparse_active;
                health.kv_disk_read_bytes = arena.kv_disk_read_bytes;
                health.kv_swaps_out = arena.kv_tier_swaps_out;
                health.kv_swaps_in = arena.kv_tier_swaps_in;
                health.sched = scheduler.stats();
            }
        }
    });

    std::cerr << "[weft serve] listening on http://" << opts.host << ":" << http_server->bound_port()
              << " backend=" << session->backend_name()
              << " model=" << model_id
              << " max_concurrency=" << opts.max_concurrency
              << " prefill_chunk=" << opts.prefill_chunk
              << " radix_cache=" << (scfg.enable_radix_cache ? "on" : "off")
              << "\n" << std::flush;

    g_active_http_server = http_server.get();
    std::signal(SIGINT, weft_serve_sig_handler);
    std::signal(SIGTERM, weft_serve_sig_handler);

    const auto chat_kind =
        udf::core::detect_chat_template(loader.config().model_name, tok_cfg_json);
    std::string serve_profile_json;
    read_text_file(opts.profile_path, serve_profile_json);
    WeftServeHandler handler(model_id, tokenizer, chat_kind, std::move(serve_profile_json),
                             http_server.get(), health, req_ring, ev_ring, payload_pool, wake_mu,
                             wake_cv);
    (void)http_server->run_loop(&handler);

    g_active_http_server = nullptr;
    stop_engine.store(true, std::memory_order_release);
    wake_cv.notify_all();
    if (engine_thread.joinable()) {
        engine_thread.join();
    }
    return 0;
}

} // namespace weft
