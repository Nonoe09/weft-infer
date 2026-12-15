#include "serve/session_factory.hpp"

#include <utility>

#include "udf/core/gguf_model.hpp"
#include "udf/core/hf_model_loader.hpp"

namespace weft {

/// Loads `model_dir` into `session`, honouring the backend selection and its documented
/// fallbacks. Returns a status message in `err` on failure.
std::unique_ptr<udf::backends::IExecutionSession> create_session(
    const ServeCliOptions& opts,
    const udf::core::HfModelLoader& loader,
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
        copts.kv_tier = kv_tier;
        session = udf::backends::create_cpu_execution_session(copts);
        if (session) session->set_progress_callback(progress);
        return session
            ->load_from_safetensors(loader.config(), loader.weights(), max_batch_tokens)
            .ok();
    };

    if (opts.backend == "cuda" ||
        (opts.backend == "auto" && udf::backends::is_cuda_device_available())) {
        udf::backends::CudaSessionOptions copts;
        copts.profile_path = opts.profile_path;
        copts.max_seq_len = opts.max_seq_len;
        copts.max_seqs = engine_max_seqs;
        // CUDA Graphs cannot be captured across the speculative verification head.
        copts.enable_cuda_graphs =
            opts.enable_cuda_graphs && opts.speculative.draft_model.empty();
        copts.vram_budget_bytes = opts.vram_budget_bytes;
        copts.hetero_mode = opts.hetero_mode;
        copts.cpu_threads_override = opts.threads;
        copts.gpu_layers = opts.gpu_layers;
        copts.kv_quant = opts.kv_quant;
        copts.gguf_moe_hybrid = opts.gguf_moe_hybrid;
        copts.hot_expert_slots = opts.hot_expert_slots;
        copts.kv_tier = kv_tier;
        session = udf::backends::create_cuda_execution_session(copts);
        if (session) session->set_progress_callback(progress);
        auto st =
            session
                ->load_from_safetensors(loader.config(), loader.weights(), max_batch_tokens);
        if (!st.ok()) {
            if (opts.backend == "cuda" || opts.vram_budget_bytes > 0) {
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
        mopts.kv_tier = kv_tier;
        session = udf::backends::create_metal_execution_session(mopts);
        if (session) session->set_progress_callback(progress);
        auto st =
            session
                ->load_from_safetensors(loader.config(), loader.weights(), max_batch_tokens);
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
        copts.kv_tier = kv_tier;
        session = udf::backends::create_cpu_execution_session(copts);
        if (session) session->set_progress_callback(progress);
        return session &&
               session->load_from_gguf(loader.config(), loader, max_batch_tokens).ok();
    };
    if (opts.backend == "cuda" ||
        (opts.backend == "auto" && udf::backends::is_cuda_device_available())) {
        udf::backends::CudaSessionOptions copts;
        copts.profile_path = opts.profile_path;
        copts.max_seq_len = opts.max_seq_len;
        copts.max_seqs = engine_max_seqs;
        copts.enable_cuda_graphs = opts.enable_cuda_graphs;
        copts.vram_budget_bytes = opts.vram_budget_bytes;
        copts.hetero_mode = opts.hetero_mode;
        copts.cpu_threads_override = opts.threads;
        copts.gpu_layers = opts.gpu_layers;
        copts.kv_quant = opts.kv_quant;
        copts.gguf_moe_hybrid = opts.gguf_moe_hybrid;
        copts.hot_expert_slots = opts.hot_expert_slots;
        copts.kv_tier = kv_tier;
        session = udf::backends::create_cuda_execution_session(copts);
        if (session) session->set_progress_callback(progress);
        auto st = session
                      ? session->load_from_gguf(loader.config(), loader, max_batch_tokens)
                      : udf::core::Status::NotSupported("CUDA unavailable");
        if (!st.ok()) {
            if (opts.backend == "cuda" || opts.vram_budget_bytes > 0) {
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
        mopts.kv_tier = kv_tier;
        session = udf::backends::create_metal_execution_session(mopts);
        if (session) session->set_progress_callback(progress);
        auto st = session
                      ? session->load_from_gguf(loader.config(), loader, max_batch_tokens)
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
