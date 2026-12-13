// Serve runtime: model/session construction, engine thread, HTTP lifecycle and shutdown.

#include "serve/server_app.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "serve/http_handler.hpp"
#include "serve/http_wire.hpp"
#include "serve/json_util.hpp"
#include "serve/protocol_openai.hpp"
#include "serve/serve_types.hpp"
#include "serve/sse_codec.hpp"
#include "serve_system_api.hpp"
#include "speculative_support.hpp"
#include "udf/backends/compute_backend.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/chat_template.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/kv_tier_manager.hpp"
#include "udf/core/model_advisor.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/scheduler.hpp"
#include "udf/core/tokenizer.hpp"
#include "udf/core/vram_arena.hpp"
#include "udf/pal/http_server.hpp"
#include "udf/pal/mapped_file.hpp"
#include "weft_commands.hpp"

namespace weft {

namespace {

udf::pal::IHttpServer* g_active_http_server = nullptr;

extern "C" void weft_serve_sig_handler(int) {
    if (g_active_http_server) {
        g_active_http_server->stop();
    }
}

}  // namespace

int run_serve(const ServeCliOptions& opts_in) {
    ServeCliOptions opts = opts_in;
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

}  // namespace weft
