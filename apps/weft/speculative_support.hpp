#pragma once

#include "weft_commands.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/vram_arena.hpp"
#include "udf/core/speculative.hpp"
#include "udf/pal/mapped_file.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include "udf/core/tokenizer.hpp"
#include <filesystem>
#include <iostream>
#include <memory>

namespace weft {
struct SpeculativeOptions {
    std::string draft_model;
    std::uint32_t max_draft = 6;
    float stop_prob = 0.1f;
    /// auto | ngram | off (default: off; ngram scanning costs extra host work on
    /// non-repetitive text, so it must be opted into explicitly).
    std::string mode = "off";

    [[nodiscard]] bool ngram_enabled() const noexcept {
        return draft_model.empty() && mode != "off";
    }
};
// Return 1 when consumed, 0 for another option, -1 on invalid input.
inline int parse_speculative_option(int& i, int argc, char** argv, SpeculativeOptions& opts) {
    const std::string arg = argv[i];
    if (arg != "--draft-model" && arg != "--spec-max-draft" && arg != "--spec-stop-prob" &&
        arg != "--speculative") return 0;
    if (i + 1 >= argc) { std::cerr << "Missing value for " << arg << "\n"; return -1; }
    const std::string value = argv[++i];
    try {
        std::size_t end = 0;
        if (arg == "--draft-model") opts.draft_model = value;
        else if (arg == "--speculative") {
            if (value != "auto" && value != "off" && value != "ngram")
                throw std::invalid_argument("mode");
            opts.mode = value;
        }
        else if (arg == "--spec-max-draft") {
            const auto n = std::stoul(value, &end);
            if (end != value.size() || n < 1 || n > 6) throw std::invalid_argument("range");
            opts.max_draft = static_cast<std::uint32_t>(n);
        } else {
            opts.stop_prob = std::stof(value, &end);
            if (end != value.size() || !std::isfinite(opts.stop_prob) || opts.stop_prob < 0 || opts.stop_prob > 1)
                throw std::invalid_argument("range");
        }
    } catch (...) { std::cerr << "Invalid " << arg << " (mode: auto|off|ngram; max draft: 1..6; stop probability: 0..1)\n"; return -1; }
    return 1;
}
inline constexpr const char* speculative_usage =
    "  --speculative <mode>   Self-speculation mode: auto | off | ngram (default: off)\n"
    "  --draft-model <dir>   Independent draft model with the same tokenizer\n"
    "  --spec-max-draft <N>  Maximum proposals per round, 1..6 (default: 6)\n"
    "  --spec-stop-prob <P>  Draft confidence stopping threshold, 0..1 (default: 0.1)\n";

struct DraftRuntime {
    std::unique_ptr<udf::core::HfModelLoader> loader;
    std::unique_ptr<udf::backends::IExecutionSession> session;
    std::uint32_t token_id_extent = 0;
    std::uint64_t reserved_device_bytes = 0;
    std::uint64_t joint_device_budget_bytes = 0;
    udf::core::MvpEngine engine;
    udf::core::MvpDraftProposer proposer;
    udf::core::SpeculativeController controller;

    udf::core::Status load(const SpeculativeOptions& options, const std::string& target_dir,
                          const udf::core::ModelConfig& target, std::string& backend,
                          const std::string& profile, std::uint32_t max_seq_len,
                          std::uint32_t max_seqs, std::uint32_t max_batch_tokens,
                          std::uint64_t& joint_budget, std::uint32_t threads = 0) {
        using namespace udf;
        if (options.draft_model.empty()) return core::Status::Ok();
        std::string target_tok, draft_tok, target_cfg, draft_cfg;
        if (!read_text_file(std::filesystem::path(target_dir) / "tokenizer.json", target_tok) ||
            !read_text_file(std::filesystem::path(options.draft_model) / "tokenizer.json", draft_tok))
            return core::Status::InvalidArgument("Both draft and target require tokenizer.json");
        read_text_file(std::filesystem::path(target_dir) / "tokenizer_config.json", target_cfg);
        read_text_file(std::filesystem::path(options.draft_model) / "tokenizer_config.json", draft_cfg);
        core::BpeTokenizer target_tokenizer, draft_tokenizer;
        if (auto st = target_tokenizer.load_from_json_bytes(target_tok, target_cfg); !st.ok()) return st;
        if (auto st = draft_tokenizer.load_from_json_bytes(draft_tok, draft_cfg); !st.ok()) return st;
        if (!target_tokenizer.compatible_with(draft_tokenizer))
            return core::Status::InvalidArgument("Draft and target token vocabulary, merges, and special IDs must match");
        auto opener = [](const std::string& path) -> core::Result<std::unique_ptr<core::IByteRegion>> {
            auto r = pal::open_mapped_file_ro(path);
            if (!r.ok()) return r.status();
            return std::unique_ptr<core::IByteRegion>(std::move(r.value()));
        };
        loader = std::make_unique<core::HfModelLoader>(opener);
        if (auto st = loader->open(options.draft_model); !st.ok()) return st;
        token_id_extent = static_cast<std::uint32_t>(target_tokenizer.vocab_id_limit());
        if (token_id_extent == 0 || loader->config().vocab_size < token_id_extent ||
            target.vocab_size < token_id_extent)
            return core::Status::InvalidArgument("Draft and target model logits must cover every tokenizer ID");
        if (backend == "auto") backend = backends::is_cuda_device_available() ? "cuda" :
            (backends::is_metal_device_available() ? "metal" : "cpu");
        max_batch_tokens = std::max(max_batch_tokens, 7U);
        if (backend == "cuda") {
            backends::CudaSessionOptions o;
            o.profile_path = profile; o.max_seq_len = max_seq_len; o.max_seqs = max_seqs;
            o.vram_budget_bytes = joint_budget; o.enable_cuda_graphs = false;
            o.kv_tier.speculative_enabled = true;
            o.cpu_threads_override = threads;
            session = backends::create_cuda_execution_session(o);
        } else if (backend == "metal") {
            backends::MetalSessionOptions o;
            o.profile_path = profile; o.max_seq_len = max_seq_len; o.max_seqs = max_seqs;
            o.vram_budget_bytes = joint_budget;
            o.kv_tier.speculative_enabled = true;
            session = backends::create_metal_execution_session(o);
        } else {
            backends::CpuSessionOptions o;
            o.profile_path = profile; o.max_seq_len = max_seq_len; o.max_seqs = max_seqs;
            o.threads_override = threads;
            o.kv_tier.speculative_enabled = true;
            session = backends::create_cpu_execution_session(o);
        }
        if (!session) return core::Status::NotSupported("Draft backend is unavailable");
        if (auto st = session->load_from_safetensors(loader->config(), loader->weights(), max_batch_tokens); !st.ok()) return st;
        const auto arena = session->arena_telemetry();
        if (arena.hetero_offload_active || arena.kv_tiering_active || arena.kv_sparse_active)
            return core::Status::InvalidArgument("Draft model and KV must fit entirely in Tier 0");
        if (backend != "cpu") {
            const auto safe = session->wired_budget_bytes();
            const auto total = safe ? (joint_budget ? std::min(joint_budget, safe) : safe) : joint_budget;
            const auto reserved = session->allocated_device_bytes();
            reserved_device_bytes = reserved;
            joint_device_budget_bytes = total;
            if (total <= reserved) return core::Status::InvalidArgument("Joint VRAM budget has no room for target after draft reservation");
            joint_budget = total - reserved;
        }
        if (auto st = engine.initialize(loader->config(), session->model_weights(), session.get(),
                                       max_batch_tokens, max_seqs, max_seq_len); !st.ok()) return st;
        return proposer.initialize(&engine);
    }
    udf::core::Status bind(udf::core::MvpEngine* target, const SpeculativeOptions& options) {
        udf::core::SpeculativeConfig config;
        config.max_draft_tokens = options.max_draft;
        config.confidence_threshold = options.stop_prob;
        return controller.initialize(target, &proposer, config);
    }
};
} // namespace weft
