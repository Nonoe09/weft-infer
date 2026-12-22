#include "serve/session_factory.hpp"

#include <iostream>
#include <utility>

#include "udf/backends/compute_backend.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/multi_gpu_topology.hpp"

namespace weft {

namespace {

bool build_cuda_session_options(const ServeCliOptions& opts,
                                const udf::backends::KvTierOptions& kv_tier,
                                std::uint32_t engine_max_seqs,
                                bool allow_speculative_graph_disable,
                                udf::backends::CudaSessionOptions& copts,
                                std::string& err) {
    copts = udf::backends::CudaSessionOptions{};
    copts.profile_path = opts.profile_path;
    copts.max_seq_len = opts.max_seq_len;
    copts.max_seqs = engine_max_seqs;
    copts.enable_cuda_graphs = allow_speculative_graph_disable
                                   ? (opts.enable_cuda_graphs && opts.speculative.draft_model.empty())
                                   : opts.enable_cuda_graphs;
    copts.vram_budget_bytes = opts.vram_budget_bytes;
    copts.hetero_mode = opts.hetero_mode;
    copts.cpu_threads_override = opts.threads;
    copts.gpu_layers = opts.gpu_layers;
    copts.kv_quant = opts.kv_quant;
    copts.gguf_moe_hybrid = opts.gguf_moe_hybrid;
    copts.hot_expert_slots = opts.hot_expert_slots;
    copts.kv_tier = kv_tier;

    auto pol_res = udf::core::parse_multi_gpu_cli_policy(
        opts.gpus, opts.tensor_split, opts.disable_p2p);
    if (!pol_res.ok()) {
        err = pol_res.status().message();
        return false;
    }
    copts.disable_p2p = pol_res.value().disable_p2p;
    auto sel_res = udf::backends::resolve_cuda_gpu_selection(pol_res.value());
    if (!sel_res.ok()) {
        err = sel_res.status().message();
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

void log_multi_gpu_plan_if_present(const std::unique_ptr<udf::backends::IExecutionSession>& session) {
    if (!session) return;
    const std::string summary = session->multi_gpu_plan_summary();
    if (!summary.empty()) {
        std::cerr << summary;
        if (summary.back() != '\n') std::cerr << "\n";
    }
}

}  // namespace

/// Loads `model_dir` into `session`, honouring the backend selection and its documented
/// fallbacks. Returns a status message in `err` on failure.
std::unique_ptr<udf::backends::IExecutionSession> create_session(
    const ServeCliOptions& opts,
    const udf::core::HfModelLoader& loader,
    const udf::core::ModelConfig& cfg,
    const udf::backends::KvTierOptions& kv_tier,
    std::uint32_t engine_max_seqs,
    std::uint32_t max_batch_tokens,
    std::string& err,
    const std::function<void(int)>& progress) {
    const bool use_cuda = opts.backend == "cuda" ||
                          (opts.backend == "auto" && udf::backends::is_cuda_device_available());
    if (opts.kv_quant == udf::core::KvCacheQuant::Q8_0 && !use_cuda) {
        err = "Q8_0 KV cache requires the CUDA backend";
        return nullptr;
    }
    std::unique_ptr<udf::backends::IExecutionSession> session;
    auto init_cpu = [&]() -> bool {
        udf::backends::CpuSessionOptions copts;
        copts.profile_path = opts.profile_path;
        copts.threads_override = opts.threads;
        copts.max_seq_len = opts.max_seq_len;
        copts.max_seqs = engine_max_seqs;
        copts.kv_quant = opts.kv_quant;
        copts.kv_tier = kv_tier;
        session = udf::backends::create_cpu_execution_session(copts);
        if (session) session->set_progress_callback(progress);
        return session && session->load_from_safetensors(cfg, loader.weights(), max_batch_tokens).ok();
    };

    if (opts.backend == "cuda" ||
        (opts.backend == "auto" && udf::backends::is_cuda_device_available())) {
        udf::backends::CudaSessionOptions copts;
        std::string sel_err;
        if (!build_cuda_session_options(opts, kv_tier, engine_max_seqs, true, copts, sel_err)) {
            if (opts.backend == "cuda" || opts.gpus != "auto" || !opts.tensor_split.empty()) {
                err = "CUDA multi-GPU selection failed: " + sel_err;
                return nullptr;
            }
            if (!init_cpu()) {
                err = "CPU fallback init failed";
                return nullptr;
            }
            return session;
        }
        session = udf::backends::create_cuda_execution_session(copts);
        if (session) session->set_progress_callback(progress);
        auto st =
            session
                ->load_from_safetensors(cfg, loader.weights(), max_batch_tokens);
        if (st.ok()) {
            log_multi_gpu_plan_if_present(session);
        } else {
            if (opts.backend == "cuda" || opts.vram_budget_bytes > 0 || opts.gpus != "auto" ||
                !opts.tensor_split.empty() || opts.disable_p2p ||
                st.code() == udf::core::StatusCode::ResourceExhausted) {
                err = "CUDA init failed: " + st.message();
                return nullptr;
            }
            if (!init_cpu()) {
                err = "CPU fallback init failed";
                return nullptr;
            }
        }
    } else if (opts.backend == "metal" ||
               (opts.backend == "auto" && udf::backends::is_metal_device_available())) {
        udf::backends::MetalSessionOptions mopts;
        mopts.profile_path = opts.profile_path;
        mopts.max_seq_len = opts.max_seq_len;
        mopts.max_seqs = engine_max_seqs;
        mopts.vram_budget_bytes = opts.vram_budget_bytes;
        mopts.kv_quant = opts.kv_quant;
        mopts.kv_tier = kv_tier;
        session = udf::backends::create_metal_execution_session(mopts);
        if (session) session->set_progress_callback(progress);
        auto st =
            session
                ->load_from_safetensors(cfg, loader.weights(), max_batch_tokens);
        if (!st.ok()) {
            if (opts.backend == "metal" || opts.vram_budget_bytes > 0) {
                err = "Metal init failed: " + st.message();
                return nullptr;
            }
            if (!init_cpu()) {
                err = "CPU fallback init failed";
                return nullptr;
            }
        }
    } else if (!init_cpu()) {
        err = "CPU init failed";
        return nullptr;
    }
    return session;
}

std::unique_ptr<udf::backends::IExecutionSession> create_gguf_session(
    const ServeCliOptions& opts,
    const udf::core::GgufModelLoader& loader,
    const udf::core::ModelConfig& cfg,
    const udf::backends::KvTierOptions& kv_tier,
    std::uint32_t engine_max_seqs,
    std::uint32_t max_batch_tokens,
    std::string& err,
    const std::function<void(int)>& progress) {
    const bool use_cuda = opts.backend == "cuda" ||
                          (opts.backend == "auto" && udf::backends::is_cuda_device_available());
    if (opts.kv_quant == udf::core::KvCacheQuant::Q8_0 && !use_cuda) {
        err = "Q8_0 KV cache requires the CUDA backend";
        return nullptr;
    }
    std::unique_ptr<udf::backends::IExecutionSession> session;
    auto init_cpu = [&]() -> bool {
        udf::backends::CpuSessionOptions copts;
        copts.profile_path = opts.profile_path;
        copts.threads_override = opts.threads;
        copts.max_seq_len = opts.max_seq_len;
        copts.max_seqs = engine_max_seqs;
        copts.kv_quant = opts.kv_quant;
        copts.kv_tier = kv_tier;
        session = udf::backends::create_cpu_execution_session(copts);
        if (session) session->set_progress_callback(progress);
        return session &&
               session->load_from_gguf(cfg, loader, max_batch_tokens).ok();
    };
    if (opts.backend == "cuda" ||
        (opts.backend == "auto" && udf::backends::is_cuda_device_available())) {
        udf::backends::CudaSessionOptions copts;
        std::string sel_err;
        if (!build_cuda_session_options(opts, kv_tier, engine_max_seqs, false, copts, sel_err)) {
            if (opts.backend == "cuda" || opts.gpus != "auto" || !opts.tensor_split.empty()) {
                err = "CUDA multi-GPU selection failed: " + sel_err;
                return nullptr;
            }
            if (!init_cpu()) {
                err = "CPU GGUF fallback init failed";
                return nullptr;
            }
            return session;
        }
        session = udf::backends::create_cuda_execution_session(copts);
        if (session) session->set_progress_callback(progress);
        auto st = session
                      ? session->load_from_gguf(cfg, loader, max_batch_tokens)
                      : udf::core::Status::NotSupported("CUDA unavailable");
        if (st.ok()) {
            log_multi_gpu_plan_if_present(session);
        } else {
            if (opts.backend == "cuda" || opts.vram_budget_bytes > 0 || opts.gpus != "auto" ||
                !opts.tensor_split.empty() || opts.disable_p2p ||
                st.code() == udf::core::StatusCode::ResourceExhausted) {
                err = "CUDA GGUF init failed: " + st.message();
                return nullptr;
            }
            if (!init_cpu()) {
                err = "CPU GGUF fallback init failed";
                return nullptr;
            }
        }
    } else if (opts.backend == "metal" ||
               (opts.backend == "auto" && udf::backends::is_metal_device_available())) {
        udf::backends::MetalSessionOptions mopts;
        mopts.profile_path = opts.profile_path;
        mopts.max_seq_len = opts.max_seq_len;
        mopts.max_seqs = engine_max_seqs;
        mopts.vram_budget_bytes = opts.vram_budget_bytes;
        mopts.kv_quant = opts.kv_quant;
        mopts.kv_tier = kv_tier;
        session = udf::backends::create_metal_execution_session(mopts);
        if (session) session->set_progress_callback(progress);
        auto st = session
                      ? session->load_from_gguf(cfg, loader, max_batch_tokens)
                      : udf::core::Status::NotSupported("Metal unavailable");
        if (!st.ok()) {
            if (opts.backend == "metal" || opts.vram_budget_bytes > 0) {
                err = "Metal GGUF init failed: " + st.message();
                return nullptr;
            }
            if (!init_cpu()) {
                err = "CPU GGUF fallback init failed";
                return nullptr;
            }
        }
    } else if (!init_cpu()) {
        err = "CPU GGUF init failed";
        return nullptr;
    }
    return session;
}

}  // namespace weft
