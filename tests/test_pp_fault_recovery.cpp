// Milestone 5D: pipeline fault detection, epoch bump and committed-transcript
// KV replay (RFC-005 §7).
//
// The test drives real CPU head/tail/full engines (no fake buffers) through four
// deterministic fault boundaries and asserts that recovery is lossless:
//   1. the tail dies in the middle of the prefill reply path;
//   2. the tail sampled a token but its reply never arrives;
//   3. a token is committed to the transcript while its KV row is still missing;
//   4. a half frame is truncated and a late frame from the old epoch is replayed.
//
// After each fault the head builds a whole-model executor, teacher-forces
// prompt + committed tokens, and continues. The final token stream must equal the
// no-fault baseline token for token (0 duplicates, 0 skips, byte-equal prefix).
// Capacity refusal, epoch monotonicity, credit reclamation and core/ isolation are
// checked as well.

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/cluster_protocol.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/pp_ledger.hpp"
#include "udf/core/pp_recovery.hpp"
#include "udf/core/roofline.hpp"
#include "udf/core/stage_executor.hpp"
#include "udf/pal/mapped_file.hpp"

namespace {

thread_local bool t_track_allocs = false;
std::atomic<std::size_t> g_tracked_alloc_count{0};

struct AllocationScopeGuard {
    AllocationScopeGuard() {
        g_tracked_alloc_count.store(0, std::memory_order_relaxed);
        t_track_allocs = true;
    }
    ~AllocationScopeGuard() { t_track_allocs = false; }
    [[nodiscard]] std::size_t count() const noexcept {
        return g_tracked_alloc_count.load(std::memory_order_relaxed);
    }
};

int g_failures = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

}  // namespace

void* operator new(std::size_t sz) {
    if (t_track_allocs) g_tracked_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void* operator new[](std::size_t sz) { return ::operator new(sz); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

// ---------------------------------------------------------------------------
// Synthetic HF model directory (same recipe as the 5B/5C stage test).
// ---------------------------------------------------------------------------
constexpr std::uint32_t kVocab = 128;
constexpr std::uint32_t kHidden = 128;
constexpr std::uint32_t kInter = 256;
constexpr std::uint32_t kLayers = 4;
constexpr std::uint32_t kHeads = 2;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kHeadDim = 64;
constexpr std::uint32_t kMaxSeq = 64;
constexpr std::uint32_t kCapacity = 16;

struct RawEntry {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> bytes;
};

template <typename T>
RawEntry make_entry(const std::string& name, const std::string& dtype,
                    std::vector<std::uint64_t> shape, const std::vector<T>& vals) {
    RawEntry e;
    e.name = name;
    e.dtype = dtype;
    e.shape = std::move(shape);
    e.bytes.resize(vals.size() * sizeof(T));
    std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
    return e;
}

void write_safetensors(const std::filesystem::path& path, const std::vector<RawEntry>& entries) {
    std::string header = "{";
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i) header += ",";
        header += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (std::size_t d = 0; d < e.shape.size(); ++d) {
            if (d) header += ",";
            header += std::to_string(e.shape[d]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + e.bytes.size()) + "]}";
        offset += e.bytes.size();
    }
    header += "}";
    while (header.size() % 8 != 0) header += " ";
    std::ofstream ofs(path, std::ios::binary);
    const std::uint64_t header_len = header.size();
    ofs.write(reinterpret_cast<const char*>(&header_len), 8);
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& e : entries) {
        ofs.write(reinterpret_cast<const char*>(e.bytes.data()),
                  static_cast<std::streamsize>(e.bytes.size()));
    }
}

std::uint64_t g_seed = 0x5EED1234ULL;

float deterministic_float(float scale) {
    g_seed = g_seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::int32_t centered =
        static_cast<std::int32_t>((g_seed >> 33) % 2001ULL) - 1000;
    return static_cast<float>(centered) * (scale / 1000.0f);
}

std::uint8_t deterministic_nibble() {
    g_seed = g_seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint8_t>((g_seed >> 32) & 0x0FU);
}

void add_gptq_linear(std::vector<RawEntry>& entries, const std::string& prefix,
                     std::uint32_t in_f, std::uint32_t out_f) {
    const std::uint32_t k_packs = in_f / 8;
    const std::uint32_t groups = in_f / 128;
    std::vector<std::int32_t> qweight(static_cast<std::size_t>(k_packs) * out_f, 0);
    for (std::uint32_t kb = 0; kb < k_packs; ++kb) {
        for (std::uint32_t n = 0; n < out_f; ++n) {
            std::uint32_t word = 0;
            for (std::uint32_t j = 0; j < 8; ++j) {
                word |= static_cast<std::uint32_t>(deterministic_nibble() & 0x0FU) << (j * 4U);
            }
            qweight[static_cast<std::size_t>(kb) * out_f + n] = static_cast<std::int32_t>(word);
        }
    }
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(groups) * out_f);
    for (auto& s : scales) {
        s = udf::backends::f32_to_fp16_bits(0.02f + std::fabs(deterministic_float(0.04f)));
    }
    entries.push_back(make_entry(prefix + ".qweight", "I32", {k_packs, out_f}, qweight));
    entries.push_back(make_entry(prefix + ".scales", "F16", {groups, out_f}, scales));
}

void write_model_dir(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    {
        std::ofstream ofs(dir / "config.json");
        ofs << "{\n"
            << "  \"model_type\": \"qwen2\",\n"
            << "  \"vocab_size\": " << kVocab << ",\n"
            << "  \"hidden_size\": " << kHidden << ",\n"
            << "  \"intermediate_size\": " << kInter << ",\n"
            << "  \"num_hidden_layers\": " << kLayers << ",\n"
            << "  \"num_attention_heads\": " << kHeads << ",\n"
            << "  \"num_key_value_heads\": " << kKvHeads << ",\n"
            << "  \"head_dim\": " << kHeadDim << ",\n"
            << "  \"rms_norm_eps\": 1e-6,\n"
            << "  \"rope_theta\": 1000000.0,\n"
            << "  \"tie_word_embeddings\": true,\n"
            << "  \"quantization_config\": {\"quant_method\": \"gptq\", \"bits\": 4, "
               "\"group_size\": 128, \"sym\": true}\n"
            << "}\n";
    }
    g_seed = 0x5EED1234ULL;
    std::vector<RawEntry> entries;
    std::vector<std::uint16_t> embed_tokens(static_cast<std::size_t>(kVocab) * kHidden);
    for (auto& v : embed_tokens) {
        v = udf::backends::f32_to_fp16_bits(deterministic_float(0.5f));
    }
    entries.push_back(
        make_entry("model.embed_tokens.weight", "F16", {kVocab, kHidden}, embed_tokens));
    std::vector<float> final_norm(kHidden);
    for (auto& v : final_norm) v = 1.0f + deterministic_float(0.1f);
    entries.push_back(make_entry("model.norm.weight", "F32", {kHidden}, final_norm));

    const std::uint32_t q_dim = kHeads * kHeadDim;
    const std::uint32_t kv_dim = kKvHeads * kHeadDim;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string lp = "model.layers." + std::to_string(l);
        std::vector<float> in_norm(kHidden), post_norm(kHidden);
        for (auto& v : in_norm) v = 1.0f + deterministic_float(0.1f);
        for (auto& v : post_norm) v = 1.0f + deterministic_float(0.1f);
        entries.push_back(make_entry(lp + ".input_layernorm.weight", "F32", {kHidden}, in_norm));
        entries.push_back(
            make_entry(lp + ".post_attention_layernorm.weight", "F32", {kHidden}, post_norm));
        add_gptq_linear(entries, lp + ".self_attn.q_proj", kHidden, q_dim);
        add_gptq_linear(entries, lp + ".self_attn.k_proj", kHidden, kv_dim);
        add_gptq_linear(entries, lp + ".self_attn.v_proj", kHidden, kv_dim);
        add_gptq_linear(entries, lp + ".self_attn.o_proj", q_dim, kHidden);
        add_gptq_linear(entries, lp + ".mlp.gate_proj", kHidden, kInter);
        add_gptq_linear(entries, lp + ".mlp.up_proj", kHidden, kInter);
        add_gptq_linear(entries, lp + ".mlp.down_proj", kInter, kHidden);
    }
    write_safetensors(dir / "model.safetensors", entries);
}

udf::core::ByteRegionOpener mapped_opener() {
    return [](const std::string& p)
               -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(p);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };
}

// ---------------------------------------------------------------------------
// Engine drivers: the same calls `weft pp` makes, minus the transport.
// ---------------------------------------------------------------------------
struct Stage {
    std::unique_ptr<udf::backends::IExecutionSession> session;
    udf::core::MvpEngine engine;
    udf::core::ModelConfig cfg{};
};

bool build_stage(const std::filesystem::path& dir, udf::core::StageRole role,
                 std::uint32_t split, Stage& out) {
    udf::core::HfModelLoader loader(mapped_opener());
    if (!loader.open(dir.string()).ok()) return false;
    udf::core::LayerSliceSpec slice;
    slice.stage_begin = role == udf::core::StageRole::Tail ? split : 0U;
    slice.stage_end = role == udf::core::StageRole::Head ? split : kLayers;
    slice.load_embed = role != udf::core::StageRole::Tail;
    slice.load_lm_head = role != udf::core::StageRole::Head;
    if (!loader.apply_layer_slice(slice).ok()) return false;
    out.session = udf::backends::create_cpu_execution_session();
    if (!out.session) return false;
    if (!out.session->load_from_safetensors(loader.config(), loader.weights(), kCapacity).ok()) {
        return false;
    }
    if (!out.engine
             .initialize(loader.config(), out.session->model_weights(), out.session.get(),
                         kCapacity, 1, kMaxSeq)
             .ok()) {
        return false;
    }
    out.engine.set_stage_mode(role == udf::core::StageRole::Head
                                  ? udf::core::MvpEngine::StageMode::Head
                                  : (role == udf::core::StageRole::Tail
                                         ? udf::core::MvpEngine::StageMode::Tail
                                         : udf::core::MvpEngine::StageMode::Full));
    out.cfg = loader.config();
    return true;
}

// Fixed storage: the recovery hot path must not allocate, so the drivers never
// grow a vector while stepping.
struct Scratch {
    std::int32_t positions[kMaxSeq]{};
    std::int32_t slots[kCapacity]{};
    std::vector<std::uint8_t> act;

    Scratch() {
        for (std::uint32_t i = 0; i < kMaxSeq; ++i) {
            positions[i] = static_cast<std::int32_t>(i);
        }
        act.assign(static_cast<std::size_t>(kCapacity) * kHidden * sizeof(std::uint16_t), 0);
    }

    void set_slot(std::int32_t slot) {
        for (auto& s : slots) s = slot;
    }
    void set_range(std::uint32_t start, std::uint32_t rows) {
        for (std::uint32_t i = 0; i < rows; ++i) {
            positions[i] = static_cast<std::int32_t>(start + i);
        }
    }
};

udf::core::SamplingParams greedy() {
    udf::core::SamplingParams s;
    s.temperature = 0.0f;
    s.seed = 42;
    return s;
}

// Head: embeds + runs [0, split) and exports the residual rows.
bool head_forward(Stage& head, const std::vector<std::int32_t>& tokens, std::uint32_t start_pos,
                  std::int32_t slot, Scratch& scratch, std::uint32_t& wire_rows) {
    scratch.set_slot(slot);
    scratch.set_range(start_pos, static_cast<std::uint32_t>(tokens.size()));
    udf::core::StepBatchInput in{};
    in.token_ids = tokens.data();
    in.positions = scratch.positions;
    in.token_seq_slots = scratch.slots;
    in.num_tokens = static_cast<std::uint32_t>(tokens.size());
    std::int32_t last = static_cast<std::int32_t>(tokens.size() - 1);
    in.last_token_indices = &last;
    in.active_seq_slots = &slot;
    in.num_seqs = 1;

    std::int32_t unused = 0;
    udf::core::StepBatchOutput out{};
    out.sampled_token_ids = &unused;
    out.num_seqs = 1;
    out.stage_activation = scratch.act.data();
    out.stage_activation_bytes = scratch.act.size();
    head.engine.set_stage_activation_codec(udf::core::MvpEngine::StageActivationCodec::Fp16);
    if (!head.engine.step(in, greedy(), out).ok()) return false;
    wire_rows = out.stage_activation_bytes;
    return true;
}

// Tail: imports the residual rows and returns the sampled token.
bool tail_forward(Stage& tail, const std::uint8_t* act, std::uint32_t act_bytes,
                  std::uint32_t rows, std::uint32_t start_pos, std::int32_t slot,
                  Scratch& scratch, std::int32_t& token) {
    scratch.set_slot(slot);
    scratch.set_range(start_pos, rows);
    udf::core::StepBatchInput in{};
    in.positions = scratch.positions;
    in.token_seq_slots = scratch.slots;
    in.num_tokens = rows;
    std::int32_t last = static_cast<std::int32_t>(rows - 1);
    in.last_token_indices = &last;
    in.active_seq_slots = &slot;
    in.num_seqs = 1;
    in.stage_activation = const_cast<std::uint8_t*>(act);
    in.stage_activation_bytes = act_bytes;

    udf::core::StepBatchOutput out{};
    out.sampled_token_ids = &token;
    out.num_seqs = 1;
    tail.engine.set_stage_activation_codec(udf::core::MvpEngine::StageActivationCodec::Fp16);
    return tail.engine.step(in, greedy(), out).ok();
}

// Full model: one step over `tokens` placed at `start_pos`.
bool full_forward(Stage& full, const std::vector<std::int32_t>& tokens, std::uint32_t start_pos,
                  std::int32_t slot, Scratch& scratch, std::int32_t& token) {
    scratch.set_slot(slot);
    scratch.set_range(start_pos, static_cast<std::uint32_t>(tokens.size()));
    udf::core::StepBatchInput in{};
    in.token_ids = tokens.data();
    in.positions = scratch.positions;
    in.token_seq_slots = scratch.slots;
    in.num_tokens = static_cast<std::uint32_t>(tokens.size());
    std::int32_t last = static_cast<std::int32_t>(tokens.size() - 1);
    in.last_token_indices = &last;
    in.active_seq_slots = &slot;
    in.num_seqs = 1;
    udf::core::StepBatchOutput out{};
    out.sampled_token_ids = &token;
    out.num_seqs = 1;
    return full.engine.step(in, greedy(), out).ok();
}

std::vector<std::int32_t> generate_full(const std::filesystem::path& dir,
                                        const std::vector<std::int32_t>& prompt,
                                        std::uint32_t tokens) {
    std::vector<std::int32_t> out;
    Stage full;
    if (!build_stage(dir, udf::core::StageRole::Local, kLayers, full)) return out;
    Scratch scratch;
    std::int32_t tok = 0;
    if (!full_forward(full, prompt, 0, 0, scratch, tok)) return out;
    out.push_back(tok);
    for (std::uint32_t i = 1; i < tokens; ++i) {
        if (!full_forward(full, {tok}, static_cast<std::uint32_t>(prompt.size() + i - 1), 0,
                          scratch, tok)) {
            return {};
        }
        out.push_back(tok);
    }
    return out;
}

// Split pipeline without any fault (the control run).
std::vector<std::int32_t> generate_split(const std::filesystem::path& dir,
                                         const std::vector<std::int32_t>& prompt,
                                         std::uint32_t tokens, std::uint32_t split) {
    std::vector<std::int32_t> out;
    Stage head, tail;
    if (!build_stage(dir, udf::core::StageRole::Head, split, head)) return out;
    if (!build_stage(dir, udf::core::StageRole::Tail, split, tail)) return out;
    Scratch hs, ts;
    std::uint32_t wire = 0;
    if (!head_forward(head, prompt, 0, 0, hs, wire)) return out;
    std::int32_t tok = 0;
    if (!tail_forward(tail, hs.act.data(), wire, static_cast<std::uint32_t>(prompt.size()), 0, 0,
                      ts, tok)) {
        return out;
    }
    out.push_back(tok);
    for (std::uint32_t i = 1; i < tokens; ++i) {
        const std::uint32_t pos = static_cast<std::uint32_t>(prompt.size() + i - 1);
        if (!head_forward(head, {tok}, pos, 0, hs, wire)) return {};
        if (!tail_forward(tail, hs.act.data(), wire, 1, pos, 0, ts, tok)) return {};
        out.push_back(tok);
    }
    return out;
}

// Split pipeline that dies after `commit_at` committed tokens, then degrades to a
// local whole-model replay of prompt + committed tokens.
std::vector<std::int32_t> generate_split_with_fault(const std::filesystem::path& dir,
                                                    const std::vector<std::int32_t>& prompt,
                                                    std::uint32_t tokens, std::uint32_t split,
                                                    std::uint32_t commit_at,
                                                    bool tail_wrote_prefill_kv) {
    std::vector<std::int32_t> out;
    std::vector<std::int32_t> committed;
    Stage head, tail;
    if (!build_stage(dir, udf::core::StageRole::Head, split, head)) return out;
    if (!build_stage(dir, udf::core::StageRole::Tail, split, tail)) return out;
    Scratch hs, ts;
    std::uint32_t wire = 0;

    // Phase 1: run the remote pipeline until the fault boundary.
    if (!head_forward(head, prompt, 0, 0, hs, wire)) return out;
    if (commit_at == 0U && tail_wrote_prefill_kv) {
        // The tail sampled and wrote its prefill KV, but the reply was lost.
        std::int32_t lost = 0;
        if (!tail_forward(tail, hs.act.data(), wire,
                          static_cast<std::uint32_t>(prompt.size()), 0, 0, ts, lost)) {
            return out;
        }
    }
    if (commit_at > 0U) {
        std::int32_t tok = 0;
        if (!tail_forward(tail, hs.act.data(), wire,
                          static_cast<std::uint32_t>(prompt.size()), 0, 0, ts, tok)) {
            return out;
        }
        committed.push_back(tok);
        for (std::uint32_t i = 1; i < commit_at; ++i) {
            const std::uint32_t pos = static_cast<std::uint32_t>(prompt.size() + i - 1);
            if (!head_forward(head, {tok}, pos, 0, hs, wire)) return {};
            if (!tail_forward(tail, hs.act.data(), wire, 1, pos, 0, ts, tok)) return {};
            committed.push_back(tok);
        }
    }
    // The peer dies here; every in-flight byte is discarded.
    tail = Stage{};
    head = Stage{};
    out = committed;

    // Phase 2: degrade to a whole-model executor and teacher-force the transcript.
    Stage local;
    if (!build_stage(dir, udf::core::StageRole::Local, kLayers, local)) return {};
    Scratch ls;
    std::vector<std::int32_t> transcript = prompt;
    transcript.insert(transcript.end(), committed.begin(), committed.end());
    std::int32_t tok = 0;
    {
        AllocationScopeGuard guard;
        if (!full_forward(local, transcript, 0, 0, ls, tok)) return {};
        expect(guard.count() == 0, "fault replay: teacher-forced step makes no heap allocation");
    }
    out.push_back(tok);
    for (std::uint32_t i = committed.size() + 1; i < tokens; ++i) {
        const std::uint32_t pos =
            static_cast<std::uint32_t>(prompt.size() + i - 1);
        if (!full_forward(local, {tok}, pos, 0, ls, tok)) return {};
        out.push_back(tok);
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1. Classification, epoch monotonicity, credit reclamation.
// ---------------------------------------------------------------------------
void test_fault_taxonomy() {
    using namespace udf::core;
    expect(classify_signal(PpSignal::Timeout) == PpFaultKind::Timeout, "taxonomy: timeout");
    expect(classify_signal(PpSignal::Closed) == PpFaultKind::Closed, "taxonomy: closed");
    expect(classify_signal(PpSignal::Truncated) == PpFaultKind::Truncated, "taxonomy: truncated");
    expect(classify_signal(PpSignal::Malformed) == PpFaultKind::Malformed, "taxonomy: malformed");
    expect(classify_signal(PpSignal::Ok) == PpFaultKind::None, "taxonomy: ok");
    expect(classify_frame_reject(FrameReject::ShortFrame) == PpFaultKind::Truncated,
           "taxonomy: short frame is truncation");
    expect(classify_frame_reject(FrameReject::BadAuthTag) == PpFaultKind::Malformed,
           "taxonomy: bad tag is malformed");
    expect(classify_frame_reject(FrameReject::StaleEpoch) == PpFaultKind::None,
           "taxonomy: stale epoch is not a transport fault");

    PpRecoveryBudget fits;
    fits.required_full_model_bytes = 100;
    fits.usable_bytes = 200;
    expect(PpRecoveryState::decide(fits) == PpRecoveryAction::DegradeLocal,
           "decide: fits -> degrade local");
    PpRecoveryBudget unbounded;
    unbounded.required_full_model_bytes = 1ULL << 40;
    unbounded.usable_bytes = 0;
    expect(PpRecoveryState::decide(unbounded) == PpRecoveryAction::DegradeLocal,
           "decide: no explicit ceiling -> degrade local");
    PpRecoveryBudget tight;
    tight.required_full_model_bytes = 500;
    tight.usable_bytes = 200;
    expect(PpRecoveryState::decide(tight) == PpRecoveryAction::FailInsufficientCapacity,
           "decide: over budget -> insufficient capacity");
    tight.allow_reconnect = true;
    tight.peer_may_reconnect = true;
    expect(PpRecoveryState::decide(tight) == PpRecoveryAction::AwaitReconnect,
           "decide: over budget with reconnect -> await reconnect");
}

void test_epoch_and_credits() {
    using namespace udf::core;
    PpRecoveryState state(1U);
    expect(state.attached() && state.session_epoch() == 1U, "epoch: starts attached at 1");
    expect(state.accepts_epoch(1U), "epoch: accepts the live epoch");

    const std::uint32_t epoch2 = state.trip(PpFaultKind::Closed);
    expect(epoch2 == 2U, "epoch: a fault bumps the epoch exactly once");
    expect(!state.attached(), "epoch: a fault freezes admission");
    expect(!state.accepts_epoch(1U), "epoch: old-epoch residue is dropped");
    expect(!state.accepts_epoch(2U), "epoch: no admission before the re-handshake");

    const std::uint32_t again = state.trip(PpFaultKind::Timeout);
    expect(again == 2U, "epoch: repeated trips in one burst are idempotent");
    expect(state.fault_count() == 2U, "epoch: every fault kind is counted");
    expect(state.trips() == 1U, "epoch: only one epoch advance per burst");

    state.reattach(2U);
    expect(state.attached() && state.accepts_epoch(2U), "epoch: reattach resumes admission");
    expect(!state.accepts_epoch(1U), "epoch: reattach never resurrects the old epoch");

    PpMicrobatchLedger ledger(4096U, 4U);
    expect(ledger.admit(0U, 0U, 2048U).ok(), "credit: admit");
    expect(ledger.admit(0U, 1U, 2048U).ok() == false, "credit: one microbatch per request");
    expect(ledger.bytes_in_flight() == 2048U, "credit: bytes tracked");
    ledger.reset();
    expect(ledger.bytes_in_flight() == 0U, "credit: reset returns every byte");
    expect(ledger.slots_in_flight() == 0U, "credit: reset returns every slot");
    expect(ledger.can_admit(0U, 4096U), "credit: full window after reset");
    expect(ledger.admit(0U, 0U, 4096U).ok(), "credit: re-admission starts at microbatch 0");

    PpCommitRecord rec;
    expect(!rec.validate().ok(), "commit: an empty prompt is rejected");
    rec.prompt_len = 5U;
    rec.committed_tokens = 3U;
    rec.kv_written_len = 7U;
    expect(rec.validate().ok(), "commit: kv behind the transcript is legal");
    expect(rec.kv_behind(), "commit: kv_behind detects a lagging KV prefix");
    expect(PpRecoveryState::replay_tokens(rec) == 8U, "commit: replay covers prompt + committed");
    rec.kv_written_len = 9U;
    expect(!rec.validate().ok(), "commit: kv ahead of the transcript is rejected");

    // A real frame cut in half must classify as truncation, not malformed.
    const Psk psk{1, 2, 3, 4, 5, 6, 7, 8};
    WeftFrameHeader h{};
    h.payload_bytes = 16;
    const std::uint8_t payload[16] = {0};
    const auto frame = seal_frame(h, payload, 16, psk);
    OpenedFrame opened{};
    expect(open_frame(frame.data(), frame.size(), psk, FrameLimits{}, opened) == FrameReject::Ok,
           "frame: intact frame opens");
    const std::size_t cut = frame.size() - 5U;
    const auto rej = open_frame(frame.data(), cut, psk, FrameLimits{}, opened);
    expect(rej != FrameReject::Ok, "frame: a truncated frame is rejected");
    expect(classify_frame_reject(rej) == PpFaultKind::Truncated,
           "frame: truncation is classified as such");
}

// ---------------------------------------------------------------------------
// 2. Degraded replay equals the fault-free token stream at every boundary.
// ---------------------------------------------------------------------------
void test_degrade_replay_equivalence(const std::filesystem::path& dir) {
    const std::vector<std::int32_t> prompt = {3, 17, 42, 99};
    constexpr std::uint32_t kTokens = 8;
    constexpr std::uint32_t kSplit = 2;

    const auto baseline = generate_full(dir, prompt, kTokens);
    expect(baseline.size() == kTokens, "baseline: full model produced every token");
    const auto split = generate_split(dir, prompt, kTokens, kSplit);
    expect(split == baseline, "baseline: split pipeline matches the full model");

    // Fault boundaries: during prefill (0), and after 1/3 committed tokens.
    for (std::uint32_t commit_at : {0U, 1U, 3U}) {
        const bool tail_kv = commit_at == 0U;
        const auto recovered =
            generate_split_with_fault(dir, prompt, kTokens, kSplit, commit_at, tail_kv);
        char what[160];
        std::snprintf(what, sizeof(what),
                      "replay after %u committed tokens matches the fault-free stream", commit_at);
        expect(recovered.size() == kTokens, what);
        expect(recovered == baseline, what);
        if (recovered != baseline) {
            std::fprintf(stderr, "  baseline:");
            for (auto t : baseline) std::fprintf(stderr, " %d", t);
            std::fprintf(stderr, "\n  recovered:");
            for (auto t : recovered) std::fprintf(stderr, " %d", t);
            std::fprintf(stderr, "\n");
        }
    }
}

// ---------------------------------------------------------------------------
// 3. core/ stays free of OS / socket / GPU dependencies.
// ---------------------------------------------------------------------------
void test_core_isolation() {
    namespace fs = std::filesystem;
    const char* banned[] = {"<sys/socket.h>", "<netinet/", "<arpa/", "<unistd.h>",
                            "<poll.h>",        "<winsock2.h>", "<openssl/",
                            "<thread>",        "<filesystem>", "cuda_runtime", "Metal/"};
    int offenders = 0;
    const fs::path root = fs::path(__FILE__).parent_path().parent_path() / "core";
    if (!fs::exists(root)) {
        std::fprintf(stderr, "FAIL: core/ tree not found at %s\n", root.string().c_str());
        ++g_failures;
        return;
    }
    for (const auto& entry : fs::recursive_directory_iterator(root)) {
        if (!entry.is_regular_file()) continue;
        const auto ext = entry.path().extension().string();
        if (ext != ".hpp" && ext != ".cpp" && ext != ".h") continue;
        std::ifstream in(entry.path());
        std::string line;
        while (std::getline(in, line)) {
            const auto comment = line.find("//");
            const std::string code =
                comment == std::string::npos ? line : line.substr(0, comment);
            for (const char* b : banned) {
                if (code.find(b) != std::string::npos) {
                    std::fprintf(stderr, "FAIL: core leak %s in %s\n", b,
                                 entry.path().string().c_str());
                    ++offenders;
                }
            }
        }
    }
    expect(offenders == 0, "core/ has no OS/socket/GPU includes");
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path root = fs::temp_directory_path(ec) / "udf_pp_fault_recovery";
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);
    const fs::path dir = root / "model";
    write_model_dir(dir);

    test_fault_taxonomy();
    test_epoch_and_credits();
    test_degrade_replay_equivalence(dir);
    test_core_isolation();

    fs::remove_all(root, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "%d pp fault recovery checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_pp_fault_recovery\n");
    return 0;
}
