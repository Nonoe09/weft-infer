#pragma once

#include <cstdint>
#include <vector>

#include "udf/core/forward_graph.hpp"
#include "udf/core/radix_cache.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/status.hpp"
#include "udf/core/speculative.hpp"

namespace udf::core {

struct SchedulerConfig {
    std::uint32_t max_active_seqs = 8;
    std::uint32_t engine_max_seqs = 8; // >= max_active_seqs (+1 if dedicated CUDA pad slot needed)
    std::uint32_t max_waiting_requests = 128;
    std::uint32_t max_seq_len = 2048;
    std::uint32_t prefill_chunk_size = 512;
    std::uint32_t decode_steps_per_prefill_chunk = 4;
    bool align_decode_buckets = true;
    bool enable_radix_cache = true;
    std::int32_t eos_token_id = -1;
    std::int32_t im_end_token_id = -1;
};

/// Request classes for admission ordering (RFC-007 section 4). Lower value wins.
enum class RequestPriority : std::uint8_t {
    Interactive = 0,
    Agent = 1,
    Background = 2,
};

/// Waiting ticks after which a request is promoted one class (RFC-007 section 4).
inline constexpr std::uint64_t kPriorityAgeingTicks = 64U;

/// Effective admission rank: lower wins. Ageing promotes by one class, never past
/// Interactive, so Background work cannot starve but also never outranks live chat.
[[nodiscard]] std::uint32_t admission_rank(RequestPriority priority,
                                           std::uint64_t waited_ticks) noexcept;

struct ScheduledRequestSpec {
    std::uint64_t request_id = 0;
    std::vector<std::int32_t> prompt_tokens;
    std::uint32_t max_new_tokens = 128;
    SamplingParams sampling;
    std::vector<std::int32_t> stop_token_ids;
    // Appended last so existing positional aggregate initialisers stay valid.
    RequestPriority priority = RequestPriority::Agent;
    /// Optional salted token sequence used for Radix prefix matching/promotion
    /// (keeps different images with identical text markers from sharing KV).
    std::vector<std::int32_t> radix_tokens{};
    /// Vision embeddings to inject: row-major [vision_token_positions.size(), vision_feature_dim].
    std::vector<float> vision_features{};
    std::uint32_t vision_feature_dim = 0;
    std::vector<std::int32_t> vision_token_positions{};
    /// 3-D M-RoPE positions for every prompt token (size == prompt_tokens when enabled).
    std::vector<std::int32_t> mrope_t{};
    std::vector<std::int32_t> mrope_h{};
    std::vector<std::int32_t> mrope_w{};
    std::int32_t mrope_delta = 0;
};

enum class StepEventKind {
    Token,
    Finished,
    Aborted,
    Error,
};

struct StepEvent {
    StepEventKind kind = StepEventKind::Token;
    std::uint64_t request_id = 0;
    std::int32_t token_id = -1;
    std::uint32_t prompt_tokens_total = 0;
    std::uint32_t prefix_cached_tokens = 0;
    std::uint32_t generated_tokens = 0;
    bool stopped_by_eos = false;
    Status error_status;
};

struct SchedulerStats {
    std::uint32_t waiting_count = 0;
    std::uint32_t prefill_slots = 0;
    std::uint32_t decode_slots = 0;
    std::uint64_t total_steps = 0;
    std::uint64_t total_decode_steps = 0;
    std::uint64_t total_prefill_steps = 0;
    std::uint64_t total_bucket_padded_steps = 0;
    std::uint64_t spec_proposed = 0;
    std::uint64_t spec_accepted = 0;
    std::uint64_t spec_verify_steps = 0;
    std::uint64_t spec_bypassed_steps = 0;
    std::uint32_t waiting_interactive = 0;
    std::uint32_t waiting_agent = 0;
    std::uint32_t waiting_background = 0;
    double mean_accepted = 0.0;
    double acceptance = 0.0;
    RadixCacheStats radix;
};

/// Pure C++20 Decode-first Interleaved Chunked Prefill & Continuous Batching Scheduler
/// with immutable Block=16 Radix prefix sharing and CUDA Graph Decode bucket alignment.
/// Pre-allocates slot & batch scratch tables in initialize() for 0-malloc hot paths.
class ContinuousScheduler {
public:
    Status initialize(const SchedulerConfig& cfg, MvpEngine* engine);

    /// Optional Source B draft engine. Both engines use the same sequence slot IDs.
    Status enable_speculation(MvpEngine* draft_engine, const SpeculativeConfig& config = {});

    /// Enqueues a new request into the pre-allocated waiting queue.
    Status enqueue_request(const ScheduledRequestSpec& spec);

    /// Requests graceful cancellation of an in-flight or waiting request (frees KV/Radix on step).
    bool abort_request(std::uint64_t request_id);

    /// Executes one scheduler tick: admits waiting requests (with Radix prefix matching),
    /// runs either one pure Decode batch or one pure Prefill chunk, promotes full 16-token blocks,
    /// and emits token/completion events into `out_events`.
    Status step_once(StepEvent* out_events, std::uint32_t max_events, std::uint32_t& out_count);

    [[nodiscard]] bool has_pending_work() const noexcept;
    [[nodiscard]] SchedulerStats stats() const noexcept;

private:
    enum class SlotPhase {
        Idle,
        PrefillChunk,
        RunningDecode,
    };

    struct SeqSlotState {
        SlotPhase phase = SlotPhase::Idle;
        bool aborted = false;
        std::uint64_t request_id = 0;
        std::uint32_t prompt_len = 0;
        std::uint32_t prefill_cursor = 0;
        std::uint32_t prefix_cached_tokens = 0;
        std::uint32_t generated_count = 0;
        std::uint32_t max_new_tokens = 0;
        std::uint32_t promoted_blocks = 0;
        std::int32_t radix_tail_node = 0;
        std::int32_t pending_token = -1;
        SamplingParams sampling;
        std::vector<std::int32_t> stop_tokens;
        std::vector<std::int32_t> all_tokens;
        std::vector<std::int32_t> radix_tokens;
        std::vector<float> vision_features;
        std::uint32_t vision_feature_dim = 0;
        std::vector<std::int32_t> vision_token_positions;
        std::vector<std::int32_t> mrope_t;
        std::vector<std::int32_t> mrope_h;
        std::vector<std::int32_t> mrope_w;
        std::int32_t mrope_delta = 0;
    };

    struct WaitingEntry {
        bool occupied = false;
        bool aborted = false;
        std::uint64_t request_id = 0;
        RequestPriority priority = RequestPriority::Agent;
        std::uint64_t enqueue_tick = 0;
        std::uint32_t max_new_tokens = 128;
        SamplingParams sampling;
        std::vector<std::int32_t> prompt_tokens;
        std::vector<std::int32_t> stop_tokens;
        std::vector<std::int32_t> radix_tokens;
        std::vector<float> vision_features;
        std::uint32_t vision_feature_dim = 0;
        std::vector<std::int32_t> vision_token_positions;
        std::vector<std::int32_t> mrope_t;
        std::vector<std::int32_t> mrope_h;
        std::vector<std::int32_t> mrope_w;
        std::int32_t mrope_delta = 0;
    };

    bool is_stop_token(const SeqSlotState& slot, std::int32_t tok) const noexcept;
    bool ensure_kv_headroom(std::uint32_t needed_blocks) noexcept;
    void promote_completed_blocks(std::uint32_t seq_slot) noexcept;
    void release_slot_and_emit(std::uint32_t seq_slot,
                               StepEventKind kind,
                               bool stopped_by_eos,
                               const Status& err,
                               StepEvent* out_events,
                               std::uint32_t max_events,
                               std::uint32_t& out_count) noexcept;
    /// Index of the best occupied waiting entry for this tick, or -1.
    /// Highest priority wins; a request that has waited `kAgeingTicks` is promoted one
    /// class so Background can never starve.
    [[nodiscard]] std::int32_t pick_waiting() const noexcept;
    void admit_waiting_requests(StepEvent* out_events,
                                std::uint32_t max_events,
                                std::uint32_t& out_count) noexcept;
    Status sync_draft(std::uint32_t seq_slot);
    Status run_speculative_batch(StepEvent* out_events, std::uint32_t max_events,
                                 std::uint32_t& out_count);
    Status run_decode_batch(StepEvent* out_events,
                            std::uint32_t max_events,
                            std::uint32_t& out_count);
    Status run_prefill_chunk(std::uint32_t seq_slot,
                             StepEvent* out_events,
                             std::uint32_t max_events,
                             std::uint32_t& out_count);

    SchedulerConfig cfg_{};
    MvpEngine* engine_ = nullptr;
    MvpEngine* draft_engine_ = nullptr;
    MvpDraftProposer draft_proposer_;
    SpeculativeController speculative_controller_;
    std::uint64_t spec_proposed_ = 0, spec_accepted_ = 0, spec_verify_steps_ = 0;
    std::uint64_t spec_bypassed_steps_ = 0;
    RadixPrefixTree radix_;
    bool radix_enabled_ = false;
    bool initialized_ = false;
    std::int32_t dedicated_pad_slot_ = -1;
    std::uint32_t consecutive_decode_steps_ = 0;
    std::uint32_t rr_prefill_cursor_ = 0;

    std::vector<SeqSlotState> slots_;
    // Occupancy-flagged pool (not a ring): priority admission needs random access.
    std::vector<WaitingEntry> waiting_pool_;
    std::uint32_t wait_count_ = 0;
    std::uint64_t enqueue_counter_ = 0;

    // Pre-allocated scratch arrays for 0-malloc step_once().
    std::vector<std::int32_t> matched_phys_tmp_;
    std::vector<std::uint32_t> active_decode_slots_tmp_;
    std::vector<std::int32_t> batch_tokens_tmp_;
    std::vector<std::int32_t> batch_pos_tmp_;
    std::vector<std::int32_t> batch_pos_t_tmp_;
    std::vector<std::int32_t> batch_pos_h_tmp_;
    std::vector<std::int32_t> batch_pos_w_tmp_;
    std::vector<std::int32_t> batch_seq_slots_tmp_;
    std::vector<std::int32_t> batch_last_idx_tmp_;
    std::vector<std::int32_t> batch_active_slots_tmp_;
    std::vector<const std::int32_t*> batch_hist_ptrs_tmp_;
    std::vector<std::uint32_t> batch_hist_lens_tmp_;
    std::vector<std::int32_t> batch_sampled_tmp_;

    std::uint64_t total_steps_ = 0;
    std::uint64_t total_decode_steps_ = 0;
    std::uint64_t total_prefill_steps_ = 0;
    std::uint64_t total_bucket_padded_steps_ = 0;
};

} // namespace udf::core
