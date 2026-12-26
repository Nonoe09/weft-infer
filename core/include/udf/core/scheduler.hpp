#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "udf/core/forward_graph.hpp"
#include "udf/core/radix_cache.hpp"
#include "udf/core/recurrent_state.hpp"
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
    /// Token cap for a Prefill slice interleaved with active Decode. Keeps max ITL stall
    /// bounded under an incoming 4K-16K cold prompt while pure prefill keeps the full chunk.
    std::uint32_t interleave_prefill_tokens = 64;
    bool align_decode_buckets = true;
    bool enable_radix_cache = true;
    /// State-Aware HiRadix snapshots for hybrid models (`num_linear_recurrent_layers() > 0`).
    /// Ignored for pure Transformers (zero overhead).
    bool enable_state_snapshots = true;
    std::uint64_t state_snapshot_ram_budget_bytes = 0; // 0 = auto (1 GiB default)
    std::uint32_t state_snapshot_stride = 512U;
    /// Strata-style Delay Hit: hold a same-prefix waiter briefly while an active PrefillChunk
    /// predecessor computes the shared prefix, then reuse its promoted blocks.
    bool enable_delay_hit = true;
    std::uint32_t delay_hit_min_tokens = 64;
    std::uint32_t delay_hit_timeout_steps = 256;
    /// Agent-native thinking-aware KV: exclude generated thinking blocks from Radix and
    /// optionally shadow-prefill the compact visible suffix in the idle window.
    bool enable_thinking_kv = false;
    std::int32_t think_open_token_id = -1;
    std::int32_t think_close_token_id = -1;
    /// Default thinking-token budget when a request does not specify one (0 = unlimited).
    std::uint32_t default_max_thinking_tokens = 0;
    /// Preferred close tag sequence injected when thinking budget is reached (e.g. "\n</think>\n").
    /// Falls back to `{think_close_token_id}` when empty and `think_close_token_id >= 0`.
    std::vector<std::int32_t> think_close_token_ids{};
    bool enable_shadow_prefill = false;
    std::uint32_t shadow_max_visible_tokens = 512;
    std::uint32_t shadow_reserve_blocks = 32;
    std::int32_t eos_token_id = -1;
    std::int32_t im_end_token_id = -1;
    /// Zero-VRAM Prompt-Lookup n-gram self-speculation (low concurrency, greedy).
    bool enable_ngram_spec = false;
    std::uint32_t ngram_max_draft = 6;
    std::uint32_t ngram_min_match = 2;
    std::uint32_t ngram_window = 8192;
    std::uint32_t ngram_probe_cooldown = 16;
};

/// Tool-wait-aware KV parking hint classification.
enum class ToolRetentionHint : std::uint8_t {
    ProtectFast = 0,
    DemoteSlow = 1,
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

/// A lossless deterministic draft rule: when the recently generated token suffix matches
/// `trigger`, propose `draft` tokens for target verification (tool-schema jump-forward).
struct DeterministicDraftRule {
    std::vector<std::int32_t> trigger;
    std::vector<std::int32_t> draft;
};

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
    /// Per-request thinking budget (0 = unlimited when `max_thinking_tokens_set == true`,
    /// otherwise inherits `SchedulerConfig::default_max_thinking_tokens`).
    std::uint32_t max_thinking_tokens = 0;
    bool max_thinking_tokens_set = false;
    /// True when the rendered prompt ends inside an open `<think>` block.
    bool starts_in_thinking = false;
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
    bool thinking_clamped = false;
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
    std::uint64_t speculative_drafted_tokens = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::uint64_t ngram_spec_rounds = 0;
    double mean_accept_len = 0.0;
    std::uint32_t waiting_interactive = 0;
    std::uint32_t waiting_agent = 0;
    std::uint32_t waiting_background = 0;
    std::uint64_t delay_hit_waits = 0;
    std::uint64_t delay_hit_attaches = 0;
    std::uint64_t delay_hit_timeouts = 0;
    std::uint64_t delay_hit_reused_tokens = 0;
    std::uint64_t shadow_prefills_started = 0;
    std::uint64_t shadow_prefills_completed = 0;
    std::uint64_t shadow_prefills_aborted = 0;
    std::uint64_t thinking_blocks_withheld = 0;
    std::uint64_t state_snapshot_hits = 0;
    std::uint64_t state_snapshot_stores = 0;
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

    /// Registers optional token-only deterministic draft rules for an upcoming request
    /// (tool-schema jump-forward). Consumed by the next enqueue_request with this id.
    void set_request_drafts(std::uint64_t request_id,
                            std::vector<DeterministicDraftRule> rules);

    /// Enqueues a new request into the pre-allocated waiting queue.
    Status enqueue_request(const ScheduledRequestSpec& spec);

    /// Requests graceful cancellation of an in-flight or waiting request (frees KV/Radix on step).
    bool abort_request(std::uint64_t request_id);

    /// Applies a tool-wait-aware retention hint to a recently finished request's Radix tail.
    void apply_tool_retention_hint(std::uint64_t request_id, ToolRetentionHint hint) noexcept;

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
        RequestPriority priority = RequestPriority::Agent;
        std::uint64_t submit_tick = 0;
        std::uint32_t prefill_age_ticks = 0;
        bool is_shadow = false;
        bool track_thinking = false;
        std::uint8_t think_state = 0; // 0=pre/none, 1=inside think, 2=after close
        bool think_started = false;
        bool think_closed = false;
        bool thinking_clamped = false;
        bool state_dirty_think = false;
        SnapshotTriggerPolicy trigger_policy{};
        std::uint32_t max_thinking_tokens = 0;
        std::uint32_t thinking_tokens_generated = 0;
        std::vector<std::int32_t> forced_token_queue;
        std::size_t forced_token_head = 0;
        std::uint32_t think_start_pos = 0;
        std::uint32_t promotion_block_cap = 0xFFFFFFFFU;
        std::uint32_t withheld_counted = 0;
        std::int32_t last_stop_token = -1;
        SamplingParams sampling;
        std::vector<std::int32_t> stop_tokens;
        std::vector<std::int32_t> all_tokens;
        std::vector<std::int32_t> radix_tokens;
        std::vector<std::int32_t> visible_tokens;
        std::vector<float> vision_features;
        std::uint32_t vision_feature_dim = 0;
        std::vector<std::int32_t> vision_token_positions;
        std::vector<std::int32_t> mrope_t;
        std::vector<std::int32_t> mrope_h;
        std::vector<std::int32_t> mrope_w;
        std::int32_t mrope_delta = 0;
        std::uint32_t ngram_budget = 4;
        std::uint32_t ngram_cooldown = 0;
        std::vector<DeterministicDraftRule> deterministic_drafts;
    };

    struct WaitingEntry {
        bool occupied = false;
        bool aborted = false;
        bool delayed_once = false;
        std::uint64_t request_id = 0;
        RequestPriority priority = RequestPriority::Agent;
        std::uint64_t enqueue_tick = 0;
        std::uint64_t submit_tick = 0;
        std::uint32_t delay_wait_steps = 0;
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
        std::uint32_t max_thinking_tokens = 0;
        bool max_thinking_tokens_set = false;
        bool starts_in_thinking = false;
        std::vector<DeterministicDraftRule> deterministic_drafts;
    };

    struct ShadowJob {
        bool pending = false;
        std::uint64_t origin_request_id = 0;
        std::vector<std::int32_t> tokens;
    };

    struct FinishedRadixRecord {
        bool valid = false;
        std::uint64_t request_id = 0;
        std::int32_t tail_node = 0;
        std::uint64_t tail_serial = 0;
        std::uint32_t chain_blocks = 0;
    };

    bool is_stop_token(const SeqSlotState& slot, std::int32_t tok) const noexcept;
    void reset_slot(SeqSlotState& sl) noexcept;
    bool ensure_kv_headroom(std::uint32_t needed_blocks) noexcept;
    void promote_completed_blocks(std::uint32_t seq_slot) noexcept;
    void record_generated_token(std::uint32_t seq_slot, std::int32_t tok) noexcept;
    void queue_shadow_from_slot(std::uint32_t seq_slot) noexcept;
    bool try_start_shadow_slot() noexcept;
    void cancel_shadow_for_real_traffic() noexcept;
    bool waiting_should_delay(const WaitingEntry& w) const noexcept;
    std::int32_t pick_prefill_slot() const noexcept;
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
    bool try_ngram_speculative_slot(std::uint32_t seq_slot, StepEvent* out_events,
                                    std::uint32_t max_events, std::uint32_t& out_count);
    Status run_decode_batch(StepEvent* out_events,
                            std::uint32_t max_events,
                            std::uint32_t& out_count);
    Status run_prefill_chunk(std::uint32_t seq_slot,
                             std::uint32_t max_chunk_tokens,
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
    std::uint64_t ngram_rounds_ = 0;
    std::uint64_t ngram_drafted_tokens_ = 0;
    std::uint64_t ngram_accepted_tokens_ = 0;
    std::unordered_map<std::uint64_t, std::vector<DeterministicDraftRule>> pending_drafts_;
    RadixPrefixTree radix_;
    bool radix_enabled_ = false;
    /// True when the attached engine contains `LinearRecurrent` layers (enables
    /// Prefill Tail Split at `floor(L/16)*16` for exact irreversible state snapshots).
    bool has_recurrent_state_ = false;
    bool state_snapshots_active_ = false;
    StateSnapshotStore state_store_;
    std::vector<std::uint8_t> state_snap_tmp_;
    std::uint64_t state_snapshot_hits_ = 0;
    std::uint64_t state_snapshot_stores_ = 0;
    bool initialized_ = false;
    std::int32_t dedicated_pad_slot_ = -1;
    std::uint32_t consecutive_decode_steps_ = 0;
    std::uint32_t rr_prefill_cursor_ = 0;
    bool shadow_job_ever = false;

    std::vector<SeqSlotState> slots_;
    // Occupancy-flagged pool (not a ring): priority admission needs random access.
    std::vector<WaitingEntry> waiting_pool_;
    std::uint32_t wait_count_ = 0;
    std::uint64_t enqueue_counter_ = 0;
    std::vector<ShadowJob> shadow_pool_;
    std::uint32_t next_shadow_index_ = 0;
    std::vector<FinishedRadixRecord> finished_radix_;
    std::uint32_t next_finished_radix_ = 0;
    std::uint64_t delay_hit_waits_ = 0, delay_hit_attaches_ = 0, delay_hit_timeouts_ = 0;
    std::uint64_t delay_hit_reused_tokens_ = 0;
    std::uint64_t shadow_prefills_started_ = 0, shadow_prefills_completed_ = 0;
    std::uint64_t shadow_prefills_aborted_ = 0;
    std::uint64_t thinking_blocks_withheld_ = 0;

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
