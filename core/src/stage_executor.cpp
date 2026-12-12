#include "udf/core/stage_executor.hpp"

#include <cstring>

namespace udf::core {
namespace {

bool digests_equal(const std::array<std::uint8_t, 16>& a,
                   const std::array<std::uint8_t, 16>& b) noexcept {
    std::uint8_t acc = 0;
    for (std::size_t i = 0; i < a.size(); ++i) acc = static_cast<std::uint8_t>(acc | (a[i] ^ b[i]));
    return acc == 0;
}

}  // namespace

Status verify_stage_contract(const StageContract& local, const StageContract& peer) {
    if (!digests_equal(local.model_digest, peer.model_digest)) {
        return Status::InvalidArgument("Stage contract mismatch: model_digest");
    }
    if (!digests_equal(local.tokenizer_digest, peer.tokenizer_digest)) {
        return Status::InvalidArgument("Stage contract mismatch: tokenizer_digest");
    }
    if (local.quant_method != peer.quant_method) {
        return Status::InvalidArgument("Stage contract mismatch: quant_method");
    }
    if (local.bits != peer.bits) {
        return Status::InvalidArgument("Stage contract mismatch: quant bits");
    }
    if (local.group_size != peer.group_size) {
        return Status::InvalidArgument("Stage contract mismatch: quant group_size");
    }
    if (local.wire_codec != peer.wire_codec) {
        return Status::InvalidArgument("Stage contract mismatch: wire codec");
    }
    if (local.hidden_size != peer.hidden_size || local.hidden_size == 0U) {
        return Status::InvalidArgument("Stage contract mismatch: hidden_size");
    }
    if (local.total_layers != peer.total_layers) {
        return Status::InvalidArgument("Stage contract mismatch: total layer count");
    }
    // The cut itself must line up: the head must end exactly where the tail starts,
    // otherwise activations would be injected at the wrong depth.
    if (local.stage_end != peer.stage_begin) {
        return Status::InvalidArgument("Stage contract mismatch: layer cut");
    }
    return Status::Ok();
}

Status verify_stage_identity(const StageContract& local, const StageContract& peer) {
    if (!digests_equal(local.model_digest, peer.model_digest)) {
        return Status::InvalidArgument("Stage identity mismatch: model_digest");
    }
    if (!digests_equal(local.tokenizer_digest, peer.tokenizer_digest)) {
        return Status::InvalidArgument("Stage identity mismatch: tokenizer_digest");
    }
    if (local.quant_method != peer.quant_method) {
        return Status::InvalidArgument("Stage identity mismatch: quant_method");
    }
    if (local.bits != peer.bits) {
        return Status::InvalidArgument("Stage identity mismatch: quant bits");
    }
    if (local.group_size != peer.group_size) {
        return Status::InvalidArgument("Stage identity mismatch: quant group_size");
    }
    if (local.wire_codec != peer.wire_codec) {
        return Status::InvalidArgument("Stage identity mismatch: wire codec");
    }
    if (local.hidden_size != peer.hidden_size || local.hidden_size == 0U) {
        return Status::InvalidArgument("Stage identity mismatch: hidden_size");
    }
    if (local.total_layers != peer.total_layers) {
        return Status::InvalidArgument("Stage identity mismatch: total layer count");
    }
    return Status::Ok();
}

LocalStageAdapter::LocalStageAdapter(MvpEngine& engine, StageContract contract)
    : engine_(engine), contract_(contract) {}

Status LocalStageAdapter::run_stage(const StageInput& input, const SamplingParams& sampling,
                                    StageOutput& output) {
    if (input.num_tokens == 0U || input.token_ids == nullptr) {
        return Status::InvalidArgument("Local stage requires token ids");
    }
    StepBatchInput in{};
    in.token_ids = input.token_ids;
    in.positions = input.positions;
    in.token_seq_slots = input.token_seq_slots;
    in.num_tokens = input.num_tokens;
    in.last_token_indices = input.last_token_indices;
    in.active_seq_slots = input.active_seq_slots;
    in.num_seqs = input.num_seqs;
    in.history_ptrs = input.history_ptrs;
    in.history_lens = input.history_lens;

    std::int32_t token = 0;
    StepBatchOutput out{&token, input.num_seqs};
    const Status st = engine_.step(in, sampling, out);
    if (!st.ok()) return st;
    output.activation_f16 = nullptr;
    output.activation_bytes = 0;
    output.token_id = token;
    output.produced_token = true;
    return Status::Ok();
}

}  // namespace udf::core
