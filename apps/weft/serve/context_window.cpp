#include "serve/context_window.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>

#include "udf/core/paged_kv_layout.hpp"

namespace weft {

std::string default_kv_cache_dir() {
    std::filesystem::path base;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        base = xdg;
    } else if (const char* home = std::getenv("HOME"); home && *home) {
        base = std::filesystem::path(home) / ".cache";
    } else {
        base = std::filesystem::path("/tmp");
    }
    return (base / "weft" / "kv").string();
}

namespace {

// Windows we are willing to pick automatically. Powers of two keep the CUDA Graph
// decode buckets and the paged KV arithmetic aligned.
constexpr std::uint32_t kLadder[] = {131072, 65536, 32768, 16384, 8192, 4096, 2048};
constexpr std::uint32_t kMinimumContext = 2048;

std::uint32_t clamp_to_model(std::uint64_t tokens, std::uint32_t model_max) noexcept {
    if (tokens < kMinimumContext) return std::min(kMinimumContext, model_max);
    for (const std::uint32_t step : kLadder) {
        if (tokens >= step) return std::min(step, model_max);
    }
    return std::min(kMinimumContext, model_max);
}

}  // namespace

std::uint64_t kv_bytes_per_token(const udf::core::ModelConfig& cfg) noexcept {
    const std::uint64_t layers = std::max<std::uint32_t>(1U, cfg.num_hidden_layers);
    const std::uint64_t kv_heads = std::max<std::uint32_t>(1U, cfg.num_key_value_heads);
    const std::uint64_t head_dim = std::max<std::uint32_t>(1U, cfg.head_dim);
    // K and V, FP16.
    return 2ULL * layers * kv_heads * head_dim * sizeof(std::uint16_t);
}

ContextWindowPlan plan_context_window(const udf::core::ModelConfig& cfg,
                                      std::uint32_t requested,
                                      std::uint64_t device_budget_bytes,
                                      std::uint64_t weight_bytes,
                                      bool tiered,
                                      std::uint64_t ram_kv_budget_bytes,
                                      std::uint32_t max_seqs) {
    ContextWindowPlan plan;
    plan.model_max_context = std::clamp<std::uint32_t>(cfg.max_position_embeddings, 512U,
                                                       1U << 20);
    const std::uint64_t per_token = kv_bytes_per_token(cfg);
    const std::uint64_t seqs = std::max<std::uint32_t>(1U, max_seqs);
    std::uint64_t usable_budget = device_budget_bytes;
    if (tiered) {
        usable_budget += ram_kv_budget_bytes;
    }
    usable_budget = (usable_budget / 5ULL) * 4ULL;
    const std::uint64_t spare =
        usable_budget > weight_bytes ? usable_budget - weight_bytes : 0ULL;
    const std::uint64_t tokens =
        per_token == 0 ? 0 : (spare / per_token) / seqs;
    // Hard ceiling the live budget can actually hold (0 when no budget was measured).
    const std::uint64_t fit_limit =
        device_budget_bytes == 0 ? 0
                                 : (tokens >= kMinimumContext
                                        ? clamp_to_model(tokens, plan.model_max_context)
                                        : std::min<std::uint64_t>(tokens, plan.model_max_context));
    if (requested >= 64U) {
        plan.max_seq_len = std::min(requested, plan.model_max_context);
        if (fit_limit > 0 && plan.max_seq_len > fit_limit) {
            // A pinned window that no longer fits the real free VRAM converges downward
            // instead of failing the arena allocation.
            plan.max_seq_len = static_cast<std::uint32_t>(std::max<std::uint64_t>(64ULL, fit_limit));
            plan.auto_selected = true;
        } else {
            plan.auto_selected = false;
        }
    } else {
        plan.auto_selected = true;
        // Without a measured budget stay conservative: 4K is safe nearly everywhere,
        // and tiering lets the plan ladder higher on small devices.
        const std::uint64_t candidate =
            device_budget_bytes == 0 ? 4096ULL : tokens;
        plan.max_seq_len = clamp_to_model(candidate, plan.model_max_context);
        if (!tiered && plan.max_seq_len > plan.model_max_context) {
            plan.max_seq_len = plan.model_max_context;
        }
    }

    if (tiered) {
        // Pin roughly a quarter of the resident pool; the rest spills to RAM/SSD so a
        // long context does not need the whole KV working set in VRAM.
        const std::uint32_t blocks_per_seq =
            (plan.max_seq_len + udf::core::kKvBlockTokens - 1U) / udf::core::kKvBlockTokens;
        const std::uint32_t total =
            std::max<std::uint32_t>(1U, blocks_per_seq * std::max<std::uint32_t>(1U, max_seqs));
        plan.kv_tier0_blocks = std::max<std::uint32_t>(32U, total / 4U);
    }
    return plan;
}

}  // namespace weft
