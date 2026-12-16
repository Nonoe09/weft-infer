#pragma once

// Backend selection for `weft serve`: builds the CPU/CUDA/Metal session for a
// HuggingFace checkpoint or a single-file GGUF and loads the weights into it.
// Split out of model_runtime.cpp so that file stays inside the 500-line budget.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "serve/serve_options.hpp"
#include "udf/backends/execution_context.hpp"

namespace udf::core {
class HfModelLoader;
class GgufModelLoader;
struct ModelConfig;
}

namespace weft {

/// Loads a HuggingFace checkpoint with the documented backend fallbacks.
[[nodiscard]] std::unique_ptr<udf::backends::IExecutionSession> create_session(
    const ServeCliOptions& opts, const udf::core::HfModelLoader& loader,
    const udf::core::ModelConfig& cfg, const udf::backends::KvTierOptions& kv_tier,
    std::uint32_t engine_max_seqs, std::uint32_t max_batch_tokens, std::string& err,
    const std::function<void(int)>& progress = {});

/// Loads a `.gguf` file (weights + embedded tokenizer already parsed by the caller).
[[nodiscard]] std::unique_ptr<udf::backends::IExecutionSession> create_gguf_session(
    const ServeCliOptions& opts, const udf::core::GgufModelLoader& loader,
    const udf::core::ModelConfig& cfg, const udf::backends::KvTierOptions& kv_tier,
    std::uint32_t engine_max_seqs, std::uint32_t max_batch_tokens, std::string& err,
    const std::function<void(int)>& progress = {});

}  // namespace weft
