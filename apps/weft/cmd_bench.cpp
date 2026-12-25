#include "weft_commands.hpp"
#include "weft_version.hpp"
#include "speculative_support.hpp"
#include "bench/bench_http.hpp"
#include "bench/bench_options.hpp"
#include "bench/bench_suites.hpp"
#include "serve/http_handler.hpp"
#include "serve/json_util.hpp"
#include "serve/model_supervisor.hpp"
#include "serve/serve_options.hpp"

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "udf/backends/compute_backend.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/roofline.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/tokenizer.hpp"
#include "udf/pal/http_server.hpp"
#include "udf/pal/mapped_file.hpp"
#include "udf/pal/sys_probe.hpp"

namespace weft {

namespace {

void print_legacy_bench_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << speculative_usage
              << "  --vram-budget <spec> Joint draft + target GPU memory budget\n"
              << "  --model <dir>      Optional HuggingFace model dir for E2E decode benchmark\n"
              << "  --backend <mode>   auto | cpu | metal | cuda (default: auto)\n"
              << "  --steps <N>        Decode benchmark steps (default: 64)\n"
              << "  --profile <json>   Optional profile.json (auto-probes if omitted)\n"
              << "  --probe-verify     Measure target verify cost for 1..8 query rows\n"
              << "  --help             Show this help message\n";
}

std::string extract_first_model_id_from_list(const std::string& json) {
    const std::string pat = "\"id\"";
    const auto pos = json.find(pat);
    if (pos == std::string::npos) return {};
    std::size_t p = skip_ws(json, pos + pat.size());
    if (p >= json.size() || json[p] != ':') return {};
    p = skip_ws(json, p + 1);
    std::string out;
    if (p < json.size() && json[p] == '"' && parse_json_string(json, p, out)) {
        return out;
    }
    return {};
}

int run_standardized_bench(int argc, char** argv) {
    BenchOptions opts;
    std::string err;
    if (!parse_bench_cli(argc, argv, opts, err)) {
        std::cerr << "[weft bench] " << err << "\n\n";
        print_bench_usage(argv[0]);
        return 1;
    }
    if (opts.show_help) {
        print_bench_usage(argv[0]);
        return 0;
    }

    BenchReport report;
    report.weft_version = kWefVersion;
    report.gpus = opts.gpus;
    report.vram_budget = opts.vram_budget;
    report.kv_type = opts.kv_type;
    report.kv_tiered = opts.kv_tiered;
    report.hardware.backend = opts.backend;

    const std::string profile_path = resolve_or_auto_profile(opts.profile_path, true);
    std::string prof_txt;
    if (!profile_path.empty() && read_text_file(profile_path, prof_txt)) {
        report.hardware.host_stream_bw_gbps = extract_json_number_field(prof_txt, "effective_stream_bw_gbps");
        report.hardware.cpu_w4a8_bw_gbps = extract_json_number_field(prof_txt, "all_core_gemv_bw_gbps");
        const double cu_bw = extract_gpu_vram_bw_for_backend(prof_txt, "cuda");
        const double mt_bw = extract_gpu_vram_bw_for_backend(prof_txt, "metal");
        report.hardware.gpu_vram_bw_gbps = (cu_bw > 0.0) ? cu_bw : mt_bw;
    }

    bool ok = false;
    if (!opts.url.empty()) {
        report.mode = "external";
        report.target_url = opts.url;
        ParsedHttpUrl base;
        if (!parse_http_base_url(opts.url, base, err)) {
            std::cerr << "[weft bench] " << err << "\n";
            return 1;
        }
        std::string model_id = opts.model;
        if (model_id.empty()) {
            const auto models_resp = bench_http_get(base, "/v1/models", opts.api_key);
            if (models_resp.status_code >= 200 && models_resp.status_code < 300) {
                model_id = extract_first_model_id_from_list(models_resp.body);
            }
            if (model_id.empty()) {
                model_id = "default";
            }
        }
        ok = run_bench_suites(base, model_id, opts, report, err);
    } else {
        report.mode = "self-hosted";
        ServeCliOptions sopts;
        sopts.model_dir = opts.model;
        sopts.host = "127.0.0.1";
        sopts.port = 0; // dynamic port
        sopts.api_key = opts.api_key;
        sopts.profile_path = profile_path;
        sopts.backend = opts.backend;
        sopts.gpus = opts.gpus;
        sopts.tensor_split = opts.tensor_split;
        sopts.disable_p2p = opts.disable_p2p;
        sopts.kv_type = opts.kv_type;
        if (opts.kv_type == "q8_0") sopts.kv_quant = udf::core::KvCacheQuant::Q8_0;
        else if (opts.kv_type == "k8v4") sopts.kv_quant = udf::core::KvCacheQuant::K8V4;
        else if (opts.kv_type == "q4_0") sopts.kv_quant = udf::core::KvCacheQuant::Q4_0;
        else sopts.kv_quant = udf::core::KvCacheQuant::Fp16;
        sopts.kv_tiered = opts.kv_tiered;
        sopts.kv_cache_dir = opts.kv_cache_dir;
        sopts.max_seq_len = opts.max_seq_len;
        sopts.max_seq_len_set = opts.max_seq_len_set;
        sopts.max_concurrency =
            opts.max_concurrency > 0U
                ? opts.max_concurrency
                : (opts.run_concurrent ? std::max<std::uint32_t>(1U, opts.clients) : 1U);
        sopts.prefill_chunk = opts.prefill_chunk;
        sopts.gpu_layers = opts.gpu_layers;
        sopts.threads = opts.threads;
        sopts.thinking_mode = opts.thinking_mode;
        sopts.max_thinking_tokens = opts.max_thinking_tokens;
        if (!opts.vram_budget.empty()) {
            auto parsed = udf::core::parse_vram_budget_string(opts.vram_budget);
            if (!parsed.ok()) {
                std::cerr << "[weft bench] " << parsed.status().message() << "\n";
                return 1;
            }
            sopts.vram_budget_bytes = parsed.value();
        }

        auto http_server = udf::pal::create_http_server();
        if (!http_server) {
            std::cerr << "[weft bench] Failed to create HTTP server\n";
            return 1;
        }
        if (auto st = http_server->bind_and_listen("127.0.0.1", 0); !st.ok()) {
            std::cerr << "[weft bench] bind failed: " << st.message() << "\n";
            return 1;
        }

        ModelSupervisor supervisor(sopts, http_server.get());
        if (!supervisor.load(sopts.model_dir, err)) {
            std::cerr << "[weft bench] Model load failed: " << err << "\n";
            return 1;
        }

        WeftServeHandler handler(supervisor, http_server.get(), sopts.api_key);
        std::thread server_thread([&]() { (void)http_server->run_loop(&handler); });

        ParsedHttpUrl base;
        base.host = "127.0.0.1";
        base.port = std::to_string(http_server->bound_port());
        report.target_url = "http://" + base.host + ":" + base.port;
        const std::string model_id = supervisor.current_model_id();

        if (auto rt = supervisor.current()) {
            auto& h = rt->health();
            std::lock_guard<std::mutex> lk(h.mu);
            if (!h.backend.empty()) {
                report.hardware.backend = h.backend;
            }
            if (!h.kv_quant.empty()) {
                report.kv_type = h.kv_quant;
            }
            report.planner_summary = "backend=" + h.backend +
                                     " device=" + h.device_name +
                                     " kv=" + h.kv_quant +
                                     " max_seq_len=" + std::to_string(h.max_seq_len) +
                                     " max_concurrency=" + std::to_string(h.max_concurrency) +
                                     " vram_used_mb=" + std::to_string(static_cast<std::uint64_t>(h.vram_used_mb)) +
                                     " vram_budget_mb=" + std::to_string(static_cast<std::uint64_t>(h.vram_budget_mb)) +
                                     " kv_tiering=" + (h.kv_tiering_active ? "true" : "false");
        }

        ok = run_bench_suites(base, model_id, opts, report, err);

        http_server->stop();
        http_server->wake();
        server_thread.join();
        handler.shutdown();
        supervisor.join_background();
        std::string unload_err;
        (void)supervisor.unload(unload_err);
    }

    if (!ok) {
        std::cerr << "[weft bench] Failed: " << err << "\n";
        return 1;
    }

    std::cout << format_bench_markdown(report);

    if (!opts.output_path.empty()) {
        std::ofstream ofs(opts.output_path);
        if (!ofs) {
            std::cerr << "[weft bench] Failed to write output JSON: " << opts.output_path << "\n";
            return 1;
        }
        ofs << serialize_bench_json(report);
        std::cout << "\nSaved report to " << opts.output_path << "\n";
    }

    if (!opts.compare_path.empty()) {
        std::string baseline_json;
        if (!read_text_file(opts.compare_path, baseline_json)) {
            std::cerr << "[weft bench] Failed to read baseline JSON: " << opts.compare_path << "\n";
            return 1;
        }
        std::string cmp_table;
        const bool passed = compare_bench_reports(
            report, baseline_json,
            opts.max_decode_drop_pct, opts.max_ttft_regress_pct, opts.require_exact_hash,
            cmp_table, err);
        if (!err.empty()) {
            std::cerr << "[weft bench] Compare failed: " << err << "\n";
            return 1;
        }
        std::cout << cmp_table;
        if (!passed) {
            std::cerr << "[weft bench] REGRESSION GATE FAILED\n";
            return 1;
        }
    }

    return 0;
}

} // namespace

int cmd_bench(int argc, char** argv) {
    if (!is_legacy_bench_invocation(argc, argv)) {
        return run_standardized_bench(argc, argv);
    }

    SpeculativeOptions speculative;
    std::uint64_t vram_budget_bytes = 0;
    std::string model_dir;
    std::string backend = "auto";
    std::string profile_path;
    std::uint32_t steps = 64;
    bool probe_verify = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const int spec_arg = parse_speculative_option(i, argc, argv, speculative);
        if (spec_arg < 0) return 1;
        if (spec_arg > 0) continue;
        if (arg == "--vram-budget" && i + 1 < argc) {
            auto parsed = udf::core::parse_vram_budget_string(argv[++i]);
            if (!parsed.ok()) { std::cerr << parsed.status().message() << "\n"; return 1; }
            vram_budget_bytes = parsed.value();
            continue;
        }
        if (arg == "--help" || arg == "-h") {
            print_legacy_bench_usage(argv[0]);
            return 0;
        }
        if (arg == "--model" && i + 1 < argc) { model_dir = argv[++i]; continue; }
        if (arg == "--backend" && i + 1 < argc) { backend = argv[++i]; continue; }
        if (arg == "--profile" && i + 1 < argc) { profile_path = argv[++i]; continue; }
        if (arg == "--probe-verify") { probe_verify = true; continue; }
        if (arg == "--steps" && i + 1 < argc) {
            steps = std::max<std::uint32_t>(8U, static_cast<std::uint32_t>(std::stoul(argv[++i])));
            continue;
        }
        std::cerr << "Unknown argument: " << arg << "\n";
        print_legacy_bench_usage(argv[0]);
        return 1;
    }

    profile_path = resolve_or_auto_profile(profile_path, true);

    std::string prof_txt;
    double stream_bw = 0.0;
    double cpu_w4a8_bw = 0.0;
    double gpu_bw = 0.0;
    if (!profile_path.empty() && read_text_file(profile_path, prof_txt)) {
        stream_bw = extract_json_number_field(prof_txt, "effective_stream_bw_gbps");
        cpu_w4a8_bw = extract_json_number_field(prof_txt, "all_core_gemv_bw_gbps");
        const double cu_bw = extract_gpu_vram_bw_for_backend(prof_txt, "cuda");
        const double mt_bw = extract_gpu_vram_bw_for_backend(prof_txt, "metal");
        gpu_bw = (cu_bw > 0.0) ? cu_bw : mt_bw;
    }

    std::cout << std::fixed << std::setprecision(2)
              << "=== weft bench hardware summary ===\n"
              << "profile           : " << (profile_path.empty() ? "<inline>" : profile_path) << "\n"
              << "host_stream_bw    : " << stream_bw << " GB/s\n"
              << "cpu_w4a8_bw       : " << cpu_w4a8_bw << " GB/s\n"
              << "gpu_vram_bw       : " << gpu_bw << " GB/s\n";

    if (model_dir.empty()) {
        return 0;
    }

    auto opener = [](const std::string& path)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(path);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };
    udf::core::HfModelLoader loader(opener);
    if (auto st = loader.open(model_dir); !st.ok()) {
        std::cerr << "Model open failed: " << st.message() << "\n";
        return 1;
    }

    std::string tokenizer_json, tokenizer_config_json;
    if (!read_text_file(std::filesystem::path(model_dir) / "tokenizer.json", tokenizer_json)) {
        std::cerr << "Missing tokenizer.json for benchmark sampling vocabulary\n";
        return 1;
    }
    read_text_file(std::filesystem::path(model_dir) / "tokenizer_config.json", tokenizer_config_json);
    udf::core::BpeTokenizer tokenizer;
    if (auto st = tokenizer.load_from_json_bytes(tokenizer_json, tokenizer_config_json); !st.ok()) {
        std::cerr << "Tokenizer load failed: " << st.message() << "\n";
        return 1;
    }
    if (tokenizer.vocab_id_limit() > loader.config().vocab_size) {
        std::cerr << "Model logits do not cover tokenizer IDs\n";
        return 1;
    }
    const std::uint32_t max_seq_len = steps + 64U;
    DraftRuntime draft;
    if (auto st = draft.load(speculative, model_dir, loader.config(), backend, profile_path,
                             max_seq_len, 1U, 32U, vram_budget_bytes); !st.ok()) {
        std::cerr << "Draft load failed: " << st.message() << "\n";
        return 1;
    }
    std::unique_ptr<udf::backends::IExecutionSession> session;
    if (backend == "cuda" || (backend == "auto" && udf::backends::is_cuda_device_available())) {
        udf::backends::CudaSessionOptions opts;
        opts.profile_path = profile_path;
        opts.max_seq_len = max_seq_len;
        opts.max_seqs = 1;
        opts.vram_budget_bytes = vram_budget_bytes;
        opts.kv_tier.speculative_enabled = !speculative.draft_model.empty();
        session = udf::backends::create_cuda_execution_session(opts);
    } else if (backend == "metal" ||
               (backend == "auto" && udf::backends::is_metal_device_available())) {
        udf::backends::MetalSessionOptions opts;
        opts.profile_path = profile_path;
        opts.max_seq_len = max_seq_len;
        opts.max_seqs = 1;
        opts.vram_budget_bytes = vram_budget_bytes;
        opts.kv_tier.speculative_enabled = !speculative.draft_model.empty();
        session = udf::backends::create_metal_execution_session(opts);
    } else {
        udf::backends::CpuSessionOptions opts;
        opts.profile_path = profile_path;
        opts.max_seq_len = max_seq_len;
        opts.max_seqs = 1;
        session = udf::backends::create_cpu_execution_session(opts);
    }

    if (auto st = session->load_from_safetensors(loader.config(), loader.weights(), 32U); !st.ok()) {
        std::cerr << "Backend load failed: " << st.message() << "\n";
        return 1;
    }

    udf::core::MvpEngine engine;
    if (auto st = engine.initialize(loader.config(), session->model_weights(), session.get(), 32U,
                                    1U, max_seq_len);
        !st.ok()) {
        std::cerr << "Engine init failed: " << st.message() << "\n";
        return 1;
    }

    if (draft.session) {
        if (auto st = draft.bind(&engine, speculative); !st.ok()) {
            std::cerr << "Speculative initialization failed: " << st.message() << "\n";
            return 1;
        }
    }
    const std::vector<std::int32_t> prompt(16, 1);
    std::vector<std::int32_t> ppos(16);
    std::vector<std::int32_t> pseq(16, 0);
    for (std::uint32_t i = 0; i < 16U; ++i) ppos[i] = static_cast<std::int32_t>(i);
    const std::int32_t last_idx = 15, z = 0;
    std::int32_t next_tok = 1;
    udf::core::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.vocab_limit = static_cast<std::uint32_t>(tokenizer.vocab_id_limit());

    udf::core::StepBatchInput pin{
        prompt.data(), ppos.data(), pseq.data(), 16, &last_idx, &z, 1, nullptr, nullptr};
    udf::core::StepBatchOutput pout{&next_tok, 1};
    if (auto st = engine.step(pin, sp, pout); !st.ok()) {
        std::cerr << "Prefill failed: " << st.message() << "\n";
        return 1;
    }

    // Warm up 4 decode steps (captures CUDA Graph if active).
    std::vector<std::int32_t> warm_history = prompt;
    std::int32_t pos = 16;
    for (int w = 0; w < 4; ++w, ++pos) {
        warm_history.push_back(next_tok);
        udf::core::StepBatchInput din{&next_tok, &pos, &z, 1, &z, &z, 1, nullptr, nullptr};
        udf::core::StepBatchOutput dout{&next_tok, 1};
        if (auto st = engine.step(din, sp, dout); !st.ok()) {
            std::cerr << "Warmup failed: " << st.message() << "\n";
            return 1;
        }
    }

    const std::int32_t ar_pending = next_tok;
    std::vector<std::int32_t> ar_tokens;
    ar_tokens.reserve(steps);

    if (probe_verify) {
        // Same weights, same kernels: only the query row count changes, which is
        // exactly what a speculative verification window costs.
        std::vector<std::int32_t> vtok(8, ar_pending);
        std::vector<std::int32_t> vpos(8);
        std::vector<std::int32_t> vseq(8, 0);
        const std::int32_t li = 0;
        std::cout << "\n=== target verify scaling (return_all_logits, 1 sequence) ===\n";
        double base_ms = 0.0;
        for (std::uint32_t m = 1; m <= 8; ++m) {
            auto run_once = [&]() -> udf::core::Status {
                for (std::uint32_t j = 0; j < m; ++j) {
                    vpos[j] = pos + static_cast<std::int32_t>(j);
                }
                udf::core::StepBatchInput in{vtok.data(), vpos.data(), vseq.data(), m,
                                             &li, &z, 1, nullptr, nullptr};
                in.return_all_logits = true;
                udf::core::StepBatchOutput out{nullptr, 1};
                return engine.step(in, sp, out);
            };
            for (int w = 0; w < 3; ++w) {
                if (auto st = run_once(); !st.ok()) {
                    std::cerr << "Verify probe failed at M=" << m << ": " << st.message() << "\n";
                    return 1;
                }
            }
            (void)session->synchronize();
            const int reps = 20;
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                if (auto st = run_once(); !st.ok()) {
                    std::cerr << "Verify probe failed at M=" << m << ": " << st.message() << "\n";
                    return 1;
                }
            }
            (void)session->synchronize();
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count() /
                              reps;
            if (m == 1) base_ms = ms;
            std::cout << "  M=" << m << " rows : " << ms << " ms"
                      << "   x" << (base_ms > 0 ? ms / base_ms : 1.0) << " vs M=1\n";
        }
        std::cout << "graph_replays     : " << session->graph_replay_count() << "\n";
        return 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint32_t s = 0; s < steps; ++s, ++pos) {
        udf::core::StepBatchInput din{&next_tok, &pos, &z, 1, &z, &z, 1, nullptr, nullptr};
        udf::core::StepBatchOutput dout{&next_tok, 1};
        if (auto st = engine.step(din, sp, dout); !st.ok()) {
            std::cerr << "Decode failed: " << st.message() << "\n";
            return 1;
        }
        ar_tokens.push_back(next_tok);
    }
    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double speculative_ms = 0.0;
    std::uint64_t proposed = 0, accepted = 0, rounds = 0;
    double t_draft = 0.0, t_verify = 0.0, t_catchup = 0.0, t_rollback = 0.0;
    std::uint64_t catchup_rounds = 0, draft_steps_total = 0;
    if (draft.session) {
        // Replay the same 16-token prefill and four one-token warmup forwards.
        // Changing the prefill shape can change floating point accumulation paths.
        engine.release_sequence(0);
        draft.engine.release_sequence(0);
        std::int32_t replay_token = 0, ignored = 0;
        udf::core::StepBatchOutput target_replay{&replay_token, 1};
        udf::core::StepBatchOutput draft_replay{&ignored, 1};
        if (auto st = engine.step(pin, sp, target_replay); !st.ok()) {
            std::cerr << "Target comparison prefill failed: " << st.message() << "\n";
            return 1;
        }
        if (auto st = draft.engine.step(pin, sp, draft_replay); !st.ok()) {
            std::cerr << "Draft comparison prefill failed: " << st.message() << "\n";
            return 1;
        }
        for (std::uint32_t w = 0; w < 4; ++w) {
            const std::int32_t expected = warm_history[16U + w];
            if (replay_token != expected) {
                std::cerr << "Target warmup replay differs before step " << w
                          << ": expected=" << expected << " got=" << replay_token << "\n";
                return 1;
            }
            const std::int32_t replay_pos = static_cast<std::int32_t>(16U + w);
            udf::core::StepBatchInput replay_input{&expected, &replay_pos, &z, 1,
                &z, &z, 1, nullptr, nullptr};
            if (auto st = engine.step(replay_input, sp, target_replay); !st.ok()) {
                std::cerr << "Target comparison warmup failed: " << st.message() << "\n";
                return 1;
            }
            if (auto st = draft.engine.step(replay_input, sp, draft_replay); !st.ok()) {
                std::cerr << "Draft comparison warmup failed: " << st.message() << "\n";
                return 1;
            }
        }
        if (replay_token != ar_pending) {
            std::cerr << "Target warmup replay pending differs: expected=" << ar_pending
                      << " got=" << replay_token << "\n";
            return 1;
        }
        next_tok = ar_pending;
        auto history = warm_history;
        history.reserve(max_seq_len);
        std::uint32_t emitted = 0;
        const auto spec_start = std::chrono::steady_clock::now();
        while (emitted < steps) {
            history.push_back(next_tok);
            udf::core::SpeculativeRoundInput round_input;
            round_input.pending_token = next_tok;
            round_input.history = history.data();
            round_input.history_len = static_cast<std::uint32_t>(history.size());
            round_input.max_output_tokens = steps - emitted;
            udf::core::SpeculativeRoundOutput result;
            if (auto st = draft.controller.round(round_input, sp, result); !st.ok()) {
                std::cerr << "Speculative benchmark failed: " << st.message() << "\n";
                return 1;
            }
            if (result.num_tokens == 0) {
                std::cerr << "Speculative benchmark produced no tokens\n";
                return 1;
            }
            ++rounds; proposed += result.proposed; accepted += result.accepted;
            t_draft += result.timing.draft_ms; t_verify += result.timing.verify_ms;
            t_catchup += result.timing.catchup_ms; t_rollback += result.timing.rollback_ms;
            catchup_rounds += result.timing.catchup_calls;
            draft_steps_total += result.timing.draft_steps;
            for (std::uint32_t j = 0; j < result.num_tokens; ++j) {
                next_tok = result.token_ids[j];
                if (next_tok != ar_tokens[emitted + j]) {
                    std::cerr << "Greedy speculative output differs from measured AR baseline at token "
                              << emitted + j << ": expected=" << ar_tokens[emitted + j]
                              << " got=" << next_tok << " (round=" << rounds
                              << ", proposed=" << result.proposed << ", accepted=" << result.accepted
                              << ", offset=" << j << ")\n";
                    return 1;
                }
                if (j + 1 < result.num_tokens) history.push_back(next_tok);
            }
            emitted += result.num_tokens;
        }
        speculative_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - spec_start).count();
        std::cout << "spec_mean_accepted_len : " << (rounds ? double(accepted) / rounds : 0.0)
                  << "\nspec_acceptance_rate   : " << (proposed ? double(accepted) / proposed : 0.0)
                  << "\nspec_draft_steps       : " << proposed
                  << "\nspec_verify_steps      : " << rounds
                  << "\nar_decode_ms      : " << total_ms
                  << "\nspec_decode_ms    : " << speculative_ms
                  << "\nspec_tokens_per_s : " << (speculative_ms > 0 ? steps * 1000.0 / speculative_ms : 0)
                  << "\nspec_speedup_vs_ar     : " << (speculative_ms > 0 ? total_ms / speculative_ms : 0)
                  << "\nper_round_ms      : " << (rounds ? speculative_ms / rounds : 0)
                  << "\ndraft_ms          : " << (rounds ? t_draft / rounds : 0)
                  << "\nverify_ms         : " << (rounds ? t_verify / rounds : 0)
                  << "\ncatchup_ms        : " << (rounds ? t_catchup / rounds : 0)
                  << "\nrollback_ms       : " << (rounds ? t_rollback / rounds : 0)
                  << "\navg_draft_steps   : " << (rounds ? double(draft_steps_total) / rounds : 0)
                  << "\ncatchup_rounds    : " << catchup_rounds << " / " << rounds << "\n";
    }
    const double tpot_ms = total_ms / static_cast<double>(steps);
    const double tok_s = 1000.0 / tpot_ms;
    const double active_bytes = static_cast<double>(session->weight_stats().active_decode_weight_bytes);
    const double bw_gbps = (active_bytes / (tpot_ms * 1e-3)) / 1e9;
    const double base_bw = resolve_baseline_bw_gbps(profile_path, session->backend_name());
    const double eta_bw = (base_bw > 0.0) ? ((bw_gbps / base_bw) * 100.0) : 0.0;

    std::cout << "backend           : " << session->backend_name() << "\n"
              << "model             : " << loader.config().model_name << "\n"
              << "decode_tpot_ms    : " << tpot_ms << " ms/tok\n"
              << "decode_throughput : " << tok_s << " tok/s\n"
              << "achieved_bw_gbps  : " << bw_gbps << " GB/s\n"
              << "eta_bw            : " << eta_bw << " %\n"
              << "graph_replays     : " << session->graph_replay_count() << "\n"
              << "vram_footprint_mb : "
              << (static_cast<double>(session->allocated_device_bytes()) / (1024.0 * 1024.0))
              << " / "
              << (static_cast<double>(session->wired_budget_bytes()) / (1024.0 * 1024.0))
              << " MB\n";
    return 0;
}

} // namespace weft
