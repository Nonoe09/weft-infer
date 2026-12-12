#pragma once

// Narrow stage boundary for heterogeneous pipeline-parallel execution.
//
// A stage is either the head (embed + layers [0, split)), a tail (layers
// [split, L) + final norm + lm_head + sampling), or a full local model. The
// interface deliberately carries only logical payloads: token ids, an IEEE-754
// FP16 activation block, and a token id. No backend-private layout ever crosses
// this line, and core/ stays free of OS, socket and GPU headers.

#include <array>
#include <cstdint>
#include <string>

#include "udf/core/forward_graph.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

enum class StageRole : std::uint8_t {
    Local = 0,  // whole model on this node (zero behaviour change)
    Head = 1,   // embed + [0, split), exports FP16 activations
    Tail = 2,   // imports FP16 activations, runs [split, L) + head + sample
};

/// Logical identity of a model shard. Compared field by field; backend-private
/// RuntimeTensorLayout is intentionally absent so two nodes with different
/// kernels can still pair.
struct StageContract {
    std::array<std::uint8_t, 16> model_digest{};
    std::array<std::uint8_t, 16> tokenizer_digest{};
    std::string quant_method;  // "awq" | "gptq" | ""
    std::uint32_t bits = 4;
    std::uint32_t group_size = 128;
    std::uint32_t wire_codec = 1;  // 1 = raw FP16 row-major
    std::uint32_t hidden_size = 0;
    std::uint32_t total_layers = 0;
    std::uint32_t stage_begin = 0;
    std::uint32_t stage_end = 0;

    [[nodiscard]] std::uint32_t local_layers() const noexcept { return stage_end - stage_begin; }
};

/// Rejects a peer that would produce a numerically different model: mismatched
/// model/tokenizer digests, quantization parameters, wire codec, hidden size or
/// total depth. Layer ranges are allowed to differ (that is the point of a split).
[[nodiscard]] Status verify_stage_contract(const StageContract& local,
                                           const StageContract& peer);

/// Same checks as verify_stage_contract() without the cut comparison. Used during
/// auto-placement negotiation, where neither side knows its range yet.
[[nodiscard]] Status verify_stage_identity(const StageContract& local,
                                           const StageContract& peer);

struct StageInput {
    // Head/Local: token ids to embed. Tail: nullptr, activations are injected.
    const std::int32_t* token_ids = nullptr;
    // Tail: row-major FP16 [num_tokens, hidden_size] produced by the head stage.
    const void* activation_f16 = nullptr;
    const std::int32_t* positions = nullptr;
    const std::int32_t* token_seq_slots = nullptr;
    std::uint32_t num_tokens = 0;
    std::uint32_t num_seqs = 0;
    const std::int32_t* last_token_indices = nullptr;
    const std::int32_t* active_seq_slots = nullptr;
    const std::int32_t* const* history_ptrs = nullptr;
    const std::uint32_t* history_lens = nullptr;
};

struct StageOutput {
    // Head: residual stream after the last owned layer, row-major FP16
    // [num_tokens, hidden_size], valid until the next run_stage call.
    const void* activation_f16 = nullptr;
    std::uint32_t activation_bytes = 0;
    // Tail/Local: the sampled token.
    std::int32_t token_id = 0;
    bool produced_token = false;
};

class IStageExecutor {
public:
    virtual ~IStageExecutor() = default;

    [[nodiscard]] virtual StageRole role() const noexcept = 0;
    [[nodiscard]] virtual const StageContract& contract() const noexcept = 0;

    /// Runs one pipeline step: one decode token or one prefill chunk.
    [[nodiscard]] virtual Status run_stage(const StageInput& input,
                                           const SamplingParams& sampling,
                                           StageOutput& output) = 0;
};

/// Zero-behaviour-change wrapper around the existing single-node MvpEngine.
class LocalStageAdapter final : public IStageExecutor {
public:
    LocalStageAdapter(MvpEngine& engine, StageContract contract);

    [[nodiscard]] StageRole role() const noexcept override { return StageRole::Local; }
    [[nodiscard]] const StageContract& contract() const noexcept override { return contract_; }
    [[nodiscard]] Status run_stage(const StageInput& input, const SamplingParams& sampling,
                                   StageOutput& output) override;

private:
    MvpEngine& engine_;
    StageContract contract_;
};

}  // namespace udf::core
