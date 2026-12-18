#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <new>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#include "udf/backends/execution_context.hpp"
#include "udf/core/speculative.hpp"
#include "udf/core/radix_cache.hpp"
#include "udf/core/scheduler.hpp"
#include "udf/pal/mapped_file.hpp"
#include "test_temp_dir.hpp"
namespace {

thread_local bool t_track_allocs = false;
std::atomic<std::size_t> g_tracked_allocs{0};
std::atomic<const void*> g_self_fbase{nullptr};

struct AllocationScopeGuard {
    AllocationScopeGuard() {
#if !defined(_WIN32)
        if (g_self_fbase.load(std::memory_order_acquire) == nullptr) {
            Dl_info info{};
            if (::dladdr(reinterpret_cast<const void*>(&g_tracked_allocs), &info) != 0) {
                const void* expected = nullptr;
                g_self_fbase.compare_exchange_strong(expected, info.dli_fbase,
                                                     std::memory_order_release,
                                                     std::memory_order_relaxed);
            }
        }
#endif
        g_tracked_allocs.store(0, std::memory_order_relaxed);
        t_track_allocs = true;
    }
    ~AllocationScopeGuard() { t_track_allocs = false; }
    std::size_t count() const noexcept {
        return g_tracked_allocs.load(std::memory_order_relaxed);
    }
};

} // namespace

void* operator new(std::size_t sz) {
    if (t_track_allocs) {
#if !defined(_WIN32)
        Dl_info info{};
        const void* self_fbase = g_self_fbase.load(std::memory_order_acquire);
        if (self_fbase && ::dladdr(__builtin_return_address(0), &info) != 0 &&
            info.dli_fbase == self_fbase) {
            g_tracked_allocs.fetch_add(1, std::memory_order_relaxed);
        } else if (!self_fbase) {
            g_tracked_allocs.fetch_add(1, std::memory_order_relaxed);
        }
#else
        g_tracked_allocs.fetch_add(1, std::memory_order_relaxed);
#endif
    }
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

std::uint16_t f32_to_fp16(float f) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000U;
    std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    std::uint32_t mant = bits & 0x7FFFFFU;
    if (exp <= 0) return static_cast<std::uint16_t>(sign);
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
}

void write_dense_awq_fixture(const std::filesystem::path& path, const udf::core::ModelConfig& cfg,
                             std::uint32_t lm_head_seed = 3) {
    struct TE {
        std::string name;
        std::string dtype;
        std::vector<std::uint64_t> shape;
        std::vector<std::uint8_t> data;
    };
    std::vector<TE> ents;
    auto add_f16 = [&](const std::string& n, std::uint64_t r, std::uint64_t c, float scale,
                       std::uint32_t seed) {
        TE e{n, "F16", c ? std::vector<std::uint64_t>{r, c} : std::vector<std::uint64_t>{r}, {}};
        const std::uint64_t cnt = c ? r * c : r;
        e.data.resize(cnt * 2ULL);
        auto* p = reinterpret_cast<std::uint16_t*>(e.data.data());
        for (std::uint64_t i = 0; i < cnt; ++i) {
            const std::uint32_t x = static_cast<std::uint32_t>(i * 2654435761ULL + seed * 1013904223ULL);
            const float v = (static_cast<float>(x & 1023U) / 512.0f - 1.0f) * scale;
            p[i] = f32_to_fp16(v);
        }
        ents.push_back(std::move(e));
    };
    auto add_awq = [&](const std::string& pfx, std::uint32_t out_f, std::uint32_t in_f,
                       std::uint32_t seed) {
        const std::uint32_t g = cfg.group_size;
        const std::uint32_t ng = in_f / g;
        {
            TE e{pfx + ".qweight", "I32", {in_f, out_f / 8U}, {}};
            e.data.resize(static_cast<std::size_t>(in_f) * (out_f / 8U) * 4ULL);
            auto* p = reinterpret_cast<std::uint32_t*>(e.data.data());
            for (std::size_t i = 0; i < e.data.size() / 4ULL; ++i) {
                const std::uint32_t x =
                    static_cast<std::uint32_t>(i * 2246822519ULL + seed * 3266489917ULL);
                p[i] = (x & 0x77777777U) | 0x80808080U;
            }
            ents.push_back(std::move(e));
        }
        {
            TE e{pfx + ".scales", "F16", {ng, out_f}, {}};
            e.data.resize(static_cast<std::size_t>(ng) * out_f * 2ULL);
            auto* p = reinterpret_cast<std::uint16_t*>(e.data.data());
            std::fill(p, p + e.data.size() / 2ULL, f32_to_fp16(0.03f));
            ents.push_back(std::move(e));
        }
        {
            TE e{pfx + ".qzeros", "I32", {ng, out_f / 8U}, {}};
            e.data.resize(static_cast<std::size_t>(ng) * (out_f / 8U) * 4ULL);
            auto* p = reinterpret_cast<std::uint32_t*>(e.data.data());
            std::fill(p, p + e.data.size() / 4ULL, 0x88888888U);
            ents.push_back(std::move(e));
        }
    };

    add_f16("model.embed_tokens.weight", cfg.vocab_size, cfg.hidden_size, 0.25f, 1);
    add_f16("lm_head.weight", cfg.vocab_size, cfg.hidden_size, 0.2f, lm_head_seed);
    TE final_norm{"model.norm.weight", "F16", {cfg.hidden_size}, {}};
    final_norm.data.resize(cfg.hidden_size * 2ULL);
    std::fill(reinterpret_cast<std::uint16_t*>(final_norm.data.data()),
              reinterpret_cast<std::uint16_t*>(final_norm.data.data()) + cfg.hidden_size,
              f32_to_fp16(1.0f));
    ents.push_back(final_norm);

    const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
    const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string lp = "model.layers." + std::to_string(l);
        TE ln1 = final_norm;
        ln1.name = lp + ".input_layernorm.weight";
        ents.push_back(ln1);
        TE ln2 = final_norm;
        ln2.name = lp + ".post_attention_layernorm.weight";
        ents.push_back(ln2);

        add_awq(lp + ".self_attn.q_proj", q_dim, cfg.hidden_size, l * 10 + 1);
        add_awq(lp + ".self_attn.k_proj", kv_dim, cfg.hidden_size, l * 10 + 2);
        add_awq(lp + ".self_attn.v_proj", kv_dim, cfg.hidden_size, l * 10 + 3);
        add_awq(lp + ".self_attn.o_proj", cfg.hidden_size, q_dim, l * 10 + 4);
        add_awq(lp + ".mlp.gate_proj", cfg.intermediate_size, cfg.hidden_size, l * 10 + 5);
        add_awq(lp + ".mlp.up_proj", cfg.intermediate_size, cfg.hidden_size, l * 10 + 6);
        add_awq(lp + ".mlp.down_proj", cfg.hidden_size, cfg.intermediate_size, l * 10 + 7);
    }

    std::string hdr = "{";
    std::uint64_t off = 0;
    for (std::size_t i = 0; i < ents.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + ents[i].name + "\":{\"dtype\":\"" + ents[i].dtype + "\",\"shape\":[";
        for (std::size_t j = 0; j < ents[i].shape.size(); ++j) {
            if (j) hdr += ",";
            hdr += std::to_string(ents[i].shape[j]);
        }
        const std::uint64_t sz = ents[i].data.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + sz) + "]}";
        off += sz;
    }
    hdr += "}";
    while ((hdr.size() % 8ULL) != 0ULL) hdr.push_back(' ');

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    assert(ofs.is_open());
    const std::uint64_t hsz = hdr.size();
    ofs.write(reinterpret_cast<const char*>(&hsz), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : ents) {
        ofs.write(reinterpret_cast<const char*>(e.data.data()), static_cast<std::streamsize>(e.data.size()));
    }
    ofs.flush();
    assert(ofs.good());
}

using namespace udf::core;

// Instrument the real proposer; every call still executes the actual model.
class ObservedDraft final : public IDraftProposer {
public:
    MvpDraftProposer real;
    std::uint32_t catchups = 0, rollbacks = 0;
    int perturb_at = -1;
    std::uint32_t vocab = 128;
    Status propose(std::int32_t pending, std::uint32_t position, std::uint32_t slot,
        const std::int32_t* history, std::uint32_t length, const SamplingParams& sampling,
        std::uint32_t snapshot, DeviceSlice& distribution, float& probability,
        std::int32_t& token, std::uint64_t& rng) override {
        auto st = real.propose(pending, position, slot, history, length, sampling,
                               snapshot, distribution, probability, token, rng);
        if (st.ok() && static_cast<int>(snapshot) == perturb_at)
            token = (token + 1) % static_cast<std::int32_t>(vocab);
        return st;
    }
    Status rollback(std::uint32_t slot, std::uint32_t length) override {
        ++rollbacks;
        return real.rollback(slot, length);
    }
    Status catch_up(const std::int32_t* tokens, std::uint32_t count,
        std::uint32_t position, std::uint32_t slot, const SamplingParams& sp) override {
        if (count == 2) ++catchups;
        return real.catch_up(tokens, count, position, slot, sp);
    }
};

std::int32_t ar_step(MvpEngine& engine, std::int32_t pending, std::uint32_t position,
                     const SamplingParams& sampling) {
    const std::int32_t pos = static_cast<std::int32_t>(position), slot = 0, last = 0;
    StepBatchInput in;
    in.token_ids = &pending; in.positions = &pos; in.token_seq_slots = &slot;
    in.num_tokens = 1; in.last_token_indices = &last; in.active_seq_slots = &slot;
    in.num_seqs = 1;
    std::int32_t sampled = -1;
    StepBatchOutput out{&sampled, 1};
    const Status st = engine.step(in, sampling, out);
    if (!st.ok()) std::cerr << "ar_step failed at position " << position << ": " << st.message() << '\n';
    assert(st.ok());
    return out.sampled_token_ids[0];
}

template<class Factory>
void engine_rounds(const char* label, const ModelConfig& cfg,
                   const SafetensorsWeightLoader& loader, Factory factory) {
    auto target_session = factory(), draft_session = factory(), ar_session = factory();
    assert(target_session && draft_session && ar_session);
    for (auto* s : {target_session.get(), draft_session.get(), ar_session.get()})
        assert(s->load_from_safetensors(cfg, loader, 8).ok());
    MvpEngine target, draft, ar;
    assert(target.initialize(cfg, target_session->model_weights(), target_session.get(), 8, 1, 512).ok());
    assert(draft.initialize(cfg, draft_session->model_weights(), draft_session.get(), 8, 1, 512).ok());
    assert(ar.initialize(cfg, ar_session->model_weights(), ar_session.get(), 8, 1, 512).ok());
    ObservedDraft proposer;
    assert(proposer.real.initialize(&draft).ok());
    SpeculativeController controller;
    SpeculativeConfig config;
    config.initial_acceptance_ema = 1;
    config.confidence_threshold = 0;
    assert(controller.initialize(&target, &proposer, config).ok());
    SamplingParams sampling;
    sampling.temperature = 0;
    std::vector<std::int32_t> history;
    history.reserve(512);
    history.push_back(3);
    std::uint32_t ar_position = 0;
    auto ar_pending = history.front();
    std::size_t allocations = 0;
    // Warm all backend pipelines before measuring steady state.
    for (std::uint32_t cycle = 0; cycle < 40; ++cycle) {
        SpeculativeRoundOutput out;
        SpeculativeRoundInput in{history.back(), 0, history.data(),
                                 static_cast<std::uint32_t>(history.size()), 7};
        if (cycle == 0) {
            assert(controller.round(in, sampling, out).ok());
        } else {
            AllocationScopeGuard guard;
            assert(controller.round(in, sampling, out).ok());
            allocations += guard.count();
        }
        assert(out.fully_accepted && out.accepted == 6 && out.proposed == 6);
        assert(out.num_tokens == 7);
        for (std::uint32_t i = 0; i < out.num_tokens; ++i) {
            ar_pending = ar_step(ar, ar_pending, ar_position++, sampling);
            assert(out.token_ids[i] == ar_pending);
            history.push_back(out.token_ids[i]);
        }
        assert(target.seq_len(0) == history.size() - 1);
        assert(draft.seq_len(0) == history.size());
    }
    assert(proposer.catchups == 40);
    assert(allocations == 0);
    // Reject at every possible position, including across physical block boundaries.
    for (int reject = 0; reject < 6; ++reject) {
        proposer.perturb_at = reject;
        SpeculativeRoundOutput out;
        const auto previous = history.size();
        SpeculativeRoundInput in{history.back(), 0, history.data(),
                                 static_cast<std::uint32_t>(history.size()), 7};
        assert(controller.round(in, sampling, out).ok());
        // EMA adapts the budget down after rejection.
        const auto expected = std::min(static_cast<std::uint32_t>(reject), out.proposed);
        assert(out.accepted == expected);
        for (std::uint32_t i = 0; i < out.num_tokens; ++i) {
            ar_pending = ar_step(ar, ar_pending, ar_position++, sampling);
            assert(out.token_ids[i] == ar_pending);
            history.push_back(out.token_ids[i]);
        }
        assert(target.seq_len(0) == previous + out.accepted);
        const auto blocks = (target.seq_len(0) + target.kv_plan().block_size - 1) /
                            target.kv_plan().block_size;
        assert(target.free_kv_block_count() + blocks == target.total_kv_block_count());
        if (!out.fully_accepted) assert(draft.seq_len(0) == target.seq_len(0));
    }
    target.release_sequence(0); draft.release_sequence(0); ar.release_sequence(0);
    assert(target.free_kv_block_count() == target.total_kv_block_count());
    assert(draft.free_kv_block_count() == draft.total_kv_block_count());
    std::cout << "[PASS] " << label << " actual engine: 40 full cycles, AR parity, two-token catchup, "
              << allocations << " hot allocations; rejection rollback/block reclamation\n";
}

template<class Factory>
void scheduler_rounds(const char* label, const ModelConfig& cfg,
                      const SafetensorsWeightLoader& loader, Factory factory) {
    auto ts = factory(), ds = factory(), os = factory();
    for (auto* session : {ts.get(), ds.get(), os.get()})
        assert(session->load_from_safetensors(cfg, loader, 8).ok());
    MvpEngine target, draft, oracle;
    assert(target.initialize(cfg, ts->model_weights(), ts.get(), 8, 4, 128).ok());
    assert(draft.initialize(cfg, ds->model_weights(), ds.get(), 8, 4, 128).ok());
    assert(oracle.initialize(cfg, os->model_weights(), os.get(), 8, 4, 128).ok());
    SamplingParams sp; sp.temperature = 0;
    std::vector<std::int32_t> prompt(35);
    for (std::size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = static_cast<std::int32_t>((i * 7 + 3) % cfg.vocab_size);
    std::vector<std::int32_t> expected;
    expected.reserve(25);
    std::int32_t pending = -1;
    for (std::uint32_t i = 0; i < prompt.size(); ++i)
        pending = ar_step(oracle, prompt[i], i, sp);
    expected.push_back(pending);
    for (std::uint32_t i = 1; i < 25; ++i) {
        pending = ar_step(oracle, pending, static_cast<std::uint32_t>(prompt.size()) + i - 1, sp);
        expected.push_back(pending);
    }
    SchedulerConfig sc;
    sc.max_active_seqs = 4; sc.engine_max_seqs = 4; sc.max_seq_len = 128;
    sc.prefill_chunk_size = 8; sc.align_decode_buckets = false;
    // Complete admission/prefill before decoding so all four requests actually
    // coexist in a decode batch; short requests then create the B=2 transition.
    sc.decode_steps_per_prefill_chunk = 0;
    ContinuousScheduler scheduler;
    assert(scheduler.initialize(sc, &target).ok());
    SpeculativeConfig config; config.confidence_threshold = 0;
    assert(scheduler.enable_speculation(&draft, config).ok());
    std::array<std::vector<std::int32_t>, 5> actual;
    for (auto& v : actual) v.reserve(25);
    // Four simultaneous requests exercise AR bypass; finishing the short pair
    // makes the same scheduler switch to B=2 speculation and slot switching.
    for (std::uint64_t id = 1; id <= 4; ++id)
        assert(scheduler.enqueue_request({id, prompt, id >= 3 ? 3U : 25U, sp, {}}).ok());
    std::array<StepEvent, 32> events;
    std::size_t allocations = 0;
    for (std::uint32_t ticks = 0; scheduler.has_pending_work(); ++ticks) {
        assert(ticks < 300);
        std::uint32_t count = 0;
        {
            AllocationScopeGuard guard;
            assert(scheduler.step_once(events.data(), 32, count).ok());
            allocations += guard.count();
        }
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto& event = events[i];
            assert(event.kind != StepEventKind::Error);
            if (event.kind == StepEventKind::Token)
                actual[event.request_id - 1].push_back(event.token_id);
        }
    }
    assert(actual[0] == expected && actual[1] == expected);
    assert(std::equal(actual[2].begin(), actual[2].end(), expected.begin()));
    assert(actual[2].size() == 3);
    assert(actual[3] == actual[2]);
    assert(scheduler.stats().spec_bypassed_steps > 0);
    assert(scheduler.stats().spec_verify_steps > 0);
    // Repeat admission reuses immutable full prompt blocks; generated speculative
    // suffixes must never become part of a reusable prompt match.
    assert(scheduler.enqueue_request({5, prompt, 25, sp, {}}).ok());
    std::uint32_t cached = 0;
    for (std::uint32_t ticks = 0; scheduler.has_pending_work(); ++ticks) {
        assert(ticks < 100);
        std::uint32_t count = 0;
        assert(scheduler.step_once(events.data(), 32, count).ok());
        for (std::uint32_t i = 0; i < count; ++i) {
            assert(events[i].kind != StepEventKind::Error);
            cached = events[i].prefix_cached_tokens;
            if (events[i].kind == StepEventKind::Token) actual[4].push_back(events[i].token_id);
        }
    }
    assert(actual[4] == expected);
    assert(cached == 32);
    assert(allocations == 0);
    assert(draft.free_kv_block_count() == draft.total_kv_block_count());
    std::cout << "[PASS] " << label << " scheduler B4 bypass to B2 speculation, Radix boundary/reuse, zero allocations\n";
}

void mode_b_multiquery(const ModelConfig& cfg, const SafetensorsWeightLoader& loader,
                       const std::filesystem::path& dir) {
    udf::backends::CpuSessionOptions opts;
    opts.max_seq_len = 512; opts.max_seqs = 1; opts.threads_override = 1;
    auto lossless = udf::backends::create_cpu_execution_session(opts);
    opts.kv_tier.kv_cache_dir = (dir / "mode_b").string();
    opts.kv_tier.ram_kv_budget_bytes = 1;
    opts.kv_tier.require_direct_io = false;
    opts.kv_tier.disk_policy_override = 0; // Test Tier-2 paging regardless of CI /tmp media
    opts.kv_tier.kv_sparse_offload = KvSparseOffloadMode::Int8;
    opts.kv_tier.kv_sparse_topk = 6;
    opts.kv_tier.sink_blocks = 1; opts.kv_tier.recent_window_blocks = 2;
    auto sparse = udf::backends::create_cpu_execution_session(opts);
    assert(lossless->load_from_safetensors(cfg, loader, 144).ok());
    assert(sparse->load_from_safetensors(cfg, loader, 144).ok());
    MvpEngine oracle, engine;
    assert(oracle.initialize(cfg, lossless->model_weights(), lossless.get(), 144, 1, 512).ok());
    assert(engine.initialize(cfg, sparse->model_weights(), sparse.get(), 144, 1, 512).ok());
    std::array<std::int32_t, 144> tokens{}, positions{}, slots{};
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>((i * 11 + 3) % cfg.vocab_size);
        positions[i] = static_cast<std::int32_t>(i);
    }
    const std::int32_t last = 143, zero = 0;
    StepBatchInput input;
    input.token_ids = tokens.data(); input.positions = positions.data();
    input.token_seq_slots = slots.data(); input.num_tokens = 144;
    input.last_token_indices = &last; input.active_seq_slots = &zero; input.num_seqs = 1;
    SamplingParams sp; sp.temperature = 0;
    std::int32_t sampled = -1;
    StepBatchOutput out{&sampled, 1};
    assert(oracle.step(input, sp, out).ok());
    assert(engine.step(input, sp, out).ok());
    assert(sparse->swap_out_kv_blocks(0, 1, 7).ok());
    for (std::size_t i = 0; i < 7; ++i) positions[i] = static_cast<std::int32_t>(144 + i);
    const std::int32_t last_verify = 6;
    input.num_tokens = 7; input.last_token_indices = &last_verify; input.return_all_logits = true;
    assert(oracle.step(input, sp, out).ok());
    std::vector<float> expected(out.logits, out.logits + 7 * cfg.vocab_size);
    assert(engine.step(input, sp, out).ok());
    assert(out.logits_rows == 7);
    for (std::size_t row = 0; row < 7; ++row) {
        double dot = 0, aa = 0, bb = 0;
        for (std::size_t col = 0; col < cfg.vocab_size; ++col) {
            const auto a = expected[row * cfg.vocab_size + col];
            const auto b = out.logits[row * cfg.vocab_size + col];
            dot += a * b; aa += a * a; bb += b * b;
        }
        assert(dot / std::sqrt(aa * bb) > .99);
    }
    const auto first = sparse->arena_telemetry();
    assert(first.kv_disk_read_bytes > 0);
    assert(engine.rollback_sequence(0, 144).ok());
    {
        AllocationScopeGuard guard;
        assert(engine.step(input, sp, out).ok());
        assert(guard.count() == 0);
    }
    const auto second = sparse->arena_telemetry();
    assert(second.kv_mode_b_resolve_calls - first.kv_mode_b_resolve_calls == cfg.num_hidden_layers);
    assert(second.kv_disk_read_bytes == first.kv_disk_read_bytes);
    assert(second.kv_vram_stage_hits > first.kv_vram_stage_hits);
    std::cout << "[PASS] actual CPU ModeB 7-query verify: causal lossless parity, staging reuse, no redundant disk reads\n";
}

void unequal_vocab(const ModelConfig& cfg, const SafetensorsWeightLoader& loader,
                   const std::filesystem::path& dir, bool perturb_weights = false) {
    ModelConfig padded = cfg;
    padded.vocab_size = perturb_weights ? cfg.vocab_size : 256;
    const auto path = dir / (perturb_weights ? "perturbed_draft.safetensors" : "padded_draft.safetensors");
    write_dense_awq_fixture(path, padded, perturb_weights ? 17U : 3U);
    SafetensorsWeightLoader draft_loader([](const std::string& p) {
        auto result = udf::pal::open_mapped_file_ro(p);
        return result.ok() ? Result<std::unique_ptr<IByteRegion>>(std::move(result.value()))
                           : Result<std::unique_ptr<IByteRegion>>(result.status());
    });
    assert(draft_loader.open(path.string()).ok());
    udf::backends::CpuSessionOptions opts;
    opts.max_seq_len = 128; opts.max_seqs = 1; opts.threads_override = 1;
    auto ts = udf::backends::create_cpu_execution_session(opts);
    auto ds = udf::backends::create_cpu_execution_session(opts);
    auto os = udf::backends::create_cpu_execution_session(opts);
    assert(ts->load_from_safetensors(cfg, loader, 8).ok());
    assert(ds->load_from_safetensors(padded, draft_loader, 8).ok());
    assert(os->load_from_safetensors(cfg, loader, 8).ok());
    MvpEngine target, draft, oracle;
    assert(target.initialize(cfg, ts->model_weights(), ts.get(), 8, 1, 128).ok());
    assert(draft.initialize(padded, ds->model_weights(), ds.get(), 8, 1, 128).ok());
    assert(oracle.initialize(cfg, os->model_weights(), os.get(), 8, 1, 128).ok());
    MvpDraftProposer proposer;
    assert(proposer.initialize(&draft).ok());
    SpeculativeConfig config; config.confidence_threshold = 0;
    SpeculativeController controller;
    assert(controller.initialize(&target, &proposer, config).ok());
    SamplingParams sp; sp.temperature = 0; sp.vocab_limit = 128;
    std::vector<std::int32_t> history{3}; history.reserve(128);
    std::int32_t pending = 3;
    std::uint32_t position = 0, rejected_rounds = 0;
    for (std::uint32_t cycle = 0; cycle < 8; ++cycle) {
        SpeculativeRoundOutput out;
        const SpeculativeRoundInput in{history.back(), 0, history.data(),
            static_cast<std::uint32_t>(history.size()), 7};
        assert(controller.round(in, sp, out).ok());
        if (!perturb_weights) assert(out.fully_accepted && out.accepted == 6);
        if (!out.fully_accepted) {
            ++rejected_rounds;
            assert(draft.seq_len(0) == target.seq_len(0));
        }
        const auto blocks = (target.seq_len(0) + target.kv_plan().block_size - 1) /
                            target.kv_plan().block_size;
        assert(target.free_kv_block_count() + blocks == target.total_kv_block_count());
        for (std::uint32_t i = 0; i < out.num_tokens; ++i) {
            pending = ar_step(oracle, pending, position++, sp);
            assert(out.token_ids[i] == pending && pending < 128);
            history.push_back(out.token_ids[i]);
        }
    }
    target.release_sequence(0); draft.release_sequence(0);
    assert(target.free_kv_block_count() == target.total_kv_block_count());
    assert(draft.free_kv_block_count() == draft.total_kv_block_count());
    if (perturb_weights) {
        assert(rejected_rounds > 0);
        std::cout << "[PASS] actual CPU perturbed draft lm_head WEIGHTS: rejection, AR parity, rollback and no block leaks\n";
    } else {
        std::cout << "[PASS] actual CPU unequal target128/draft256 padded vocab, effective128, full acceptance and AR parity\n";
    }
}

void max_query_bound_64k() {
    KvTierConfig cfg;
    cfg.num_layers = 1; cfg.num_kv_heads = 1; cfg.head_dim = 8;
    cfg.elem_bytes = sizeof(float); cfg.max_blocks_per_seq = 4096;
    cfg.tier0_capacity_blocks = 4; cfg.tier0_stage_slots_per_layer = 2;
    cfg.sparse_mode = KvSparseOffloadMode::Int8; cfg.sparse_topk_blocks = 1;
    cfg.sink_blocks = 1; cfg.recent_window_blocks = 1;
    KvTierManager manager;
    assert(manager.initialize(cfg).ok());
    std::array<float, 128> positive, negative, values;
    positive.fill(1); negative.fill(-2); values.fill(.5f);
    const void* vk[] = {values.data()};
    const void* pk[] = {positive.data()};
    const void* nk[] = {negative.data()};
    manager.register_tier0_block(0, 1, 1, 0);
    manager.register_tier0_block(0, 2, 2, 0);
    assert(manager.offload_block_from_tier0(0, 1, pk, vk, 1).ok());
    assert(manager.offload_block_from_tier0(0, 2, nk, vk, 1).ok());
    std::array<float, 16> query;
    std::fill_n(query.data(), 8, 10);
    std::fill_n(query.data() + 8, 8, -1);
    std::array<float, 128> k0{}, k1{}, v0{}, v1{};
    void* keys[] = {k0.data(), k1.data()};
    void* vals[] = {v0.data(), v1.data()};
    std::uint32_t selected[2]{}, dirty[2]{}, count = 0, dirty_count = 0;
    const auto before = manager.telemetry();
    {
        AllocationScopeGuard guard;
        assert(manager.resolve_mode_b_layer_cached(0, 0, 4096, query.data(), 1,
            keys, vals, selected, count, dirty, dirty_count, nullptr, 2).ok());
        assert(guard.count() == 0);
    }
    assert(count == 1);
    // Last-query-only scoring would select negative K. The max across both
    // queries must select positive K from the first query's much larger bound.
    assert(static_cast<float*>(keys[selected[0]])[0] > .9f);
    assert(manager.telemetry().mode_b_resolve_calls == before.mode_b_resolve_calls + 1);
    std::cout << "[PASS] 64K manager candidate scan: max-query bound selects first query, one resolve, zero allocations\n";
}

void tier_rollback() {
    KvTierConfig config;
    config.num_layers = 2; config.num_kv_heads = 1; config.head_dim = 8;
    config.max_seqs = 2; config.max_blocks_per_seq = 8;
    config.tier0_capacity_blocks = 16;
    KvTierManager manager;
    assert(manager.initialize(config).ok());
    for (std::uint32_t slot = 0; slot < 2; ++slot)
        for (std::uint32_t block = 0; block < 4; ++block)
            manager.register_tier0_block(slot, block, static_cast<std::int32_t>(slot * 4 + block), 1);
    const auto before = manager.telemetry();
    {
        AllocationScopeGuard guard;
        manager.rollback_seq_to(0, 17);
        assert(guard.count() == 0);
    }
    assert(manager.block_tier(0, 1) == KvResidencyTier::Tier0_Vram);
    assert(manager.block_tier(0, 2) == KvResidencyTier::Unallocated);
    assert(manager.block_tier(0, 3) == KvResidencyTier::Unallocated);
    assert(manager.block_tier(1, 3) == KvResidencyTier::Tier0_Vram);
    assert(manager.telemetry().tier0_resident_blocks == before.tier0_resident_blocks - 2);
    assert(manager.telemetry().disk_write_bytes == before.disk_write_bytes);
    manager.rollback_seq_to(0, 16);
    assert(manager.block_tier(0, 1) == KvResidencyTier::Unallocated);
    manager.free_sequence(0); manager.free_sequence(1);
    assert(manager.telemetry().tier0_resident_blocks == 0);
    std::cout << "[PASS] tier rollback retains partial block, releases suffix, isolates slots, no disk writes\n";
}

void stochastic_rejection(udf::backends::IExecutionSession& session) {
    // Production snapshots apply repetition penalties before top-k/top-p and preserve
    // their own probabilities when later logits overwrite the source buffer.
    {
        std::array<float, 128> logits;
        logits.fill(-100);
        logits[0] = 4; logits[1] = 3; logits[2] = 2;
        SamplingParams filtered;
        filtered.temperature = 1; filtered.top_k = 2; filtered.top_p = 1;
        filtered.repetition_penalty = 2;
        const std::int32_t repeated = 0;
        DeviceSlice distribution;
        float probability = 0;
        std::int32_t token = -1;
        std::uint64_t state = 17;
        assert(session.snapshot_distribution(logits.data(), 0, 128, &repeated, 1,
            filtered, 5, distribution, probability, token, state).ok());
        assert(token == 0 || token == 1);
        const float expected_probability = token == 1 ? 1.0f / (1.0f + std::exp(-1.0f))
                                                      : 1.0f / (1.0f + std::exp(1.0f));
        assert(std::abs(probability - expected_probability) < 1e-5f);
        filtered.top_k = 0;
        filtered.top_p = .5f;
        assert(session.snapshot_distribution(logits.data(), 0, 128, &repeated, 1,
            filtered, 5, distribution, probability, token, state).ok());
        // The existing AR sampler retains a minimum of two nucleus candidates.
        // The third equal-logit candidate must be removed and the first two renormalized.
        assert(token == 0 || token == 1);
        const float nucleus_probability = token == 1 ? 1.0f / (1.0f + std::exp(-1.0f))
                                                     : 1.0f / (1.0f + std::exp(1.0f));
        assert(std::abs(probability - nucleus_probability) < 1e-5f);
        filtered.temperature = 0;
        filtered.repetition_penalty = 1;
        assert(session.snapshot_distribution(logits.data(), 0, 128, nullptr, 0,
            filtered, 5, distribution, probability, token, state).ok());
        assert(token == 0);
        // Greedy confidence remains the actual softmax probability, not a one-hot 1.
        assert(probability > .65f && probability < .68f);
    }
    // Exercise the production CPU probability implementation with analytically known p and q.
    // p=[.1,.3,.6], q=[.7,.2,.1], so both acceptance and residual sampling matter.
    std::array<float, 128> q;
    std::array<float, 256> p;
    q.fill(-INFINITY); p.fill(-INFINITY);
    q[0] = std::log(.7f); q[1] = std::log(.2f); q[2] = std::log(.1f);
    for (std::size_t row = 0; row < 2; ++row) {
        p[row * 128] = std::log(.1f);
        p[row * 128 + 1] = std::log(.3f);
        p[row * 128 + 2] = std::log(.6f);
    }
    SamplingParams sp;
    sp.temperature = 1; sp.top_k = 0; sp.top_p = 1;
    std::uint64_t rng = 99813;
    std::array<std::uint32_t, 3> counts{};
    std::uint32_t rejections = 0;
    constexpr std::uint32_t samples = 40000;
    for (std::uint32_t i = 0; i < samples; ++i) {
        DeviceSlice distribution;
        float probability = 0;
        std::int32_t proposal = -1, correction = -1;
        assert(session.snapshot_distribution(q.data(), 0, 128, nullptr, 0, sp, 0,
                                              distribution, probability, proposal, rng).ok());
        std::uint32_t accepted = 0;
        assert(session.verify_speculative(p.data(), 2, 128, &distribution, &proposal, 1,
                                          nullptr, 0, sp, rng, accepted, correction).ok());
        assert(accepted <= 1);
        const auto token = accepted ? proposal : correction;
        assert(token >= 0 && token < 3);
        ++counts[static_cast<std::size_t>(token)];
        rejections += accepted == 0 ? 1U : 0U;
    }
    const std::array<double, 3> expected{.1, .3, .6};
    double chi_square = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        const double delta = counts[i] - samples * expected[i];
        chi_square += delta * delta / (samples * expected[i]);
    }
    // df=2: threshold 30 has a false-positive probability below 1e-6.
    assert(chi_square < 30);
    assert(rejections > 22000 && rejections < 26000);
    std::cout << "[PASS] unbiased stochastic rejection: n=" << samples
              << " chi-square=" << chi_square << " rejects=" << rejections << '\n';
}

} // namespace

int main() {
    std::cout << std::unitbuf;
    using namespace udf::core;
    ModelConfig cfg;
    cfg.arch = ModelArchKind::Dense;
    cfg.vocab_size = 128; cfg.hidden_size = 128; cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 2; cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2; cfg.head_dim = 32;
    cfg.max_position_embeddings = 512; cfg.group_size = 128;
    cfg.quant_zero_mode = QuantZeroMode::AsymmetricPerGroup;
    test_support::ScopedTempDir dir_guard("udf_speculative_tests");
    assert(dir_guard.ok());
    const auto& dir = dir_guard.path();
    const auto path = dir / "dense.safetensors";
    write_dense_awq_fixture(path, cfg);
    SafetensorsWeightLoader loader([](const std::string& p) {
        auto result = udf::pal::open_mapped_file_ro(p);
        return result.ok() ? Result<std::unique_ptr<IByteRegion>>(std::move(result.value()))
                           : Result<std::unique_ptr<IByteRegion>>(result.status());
    });
    assert(loader.open(path.string()).ok());
    const auto cpu_factory = [] {
        udf::backends::CpuSessionOptions opts;
        opts.max_seq_len = 512; opts.max_seqs = 4; opts.threads_override = 1;
        return udf::backends::create_cpu_execution_session(opts);
    };
    engine_rounds("CPU", cfg, loader, cpu_factory);
    scheduler_rounds("CPU", cfg, loader, cpu_factory);
    tier_rollback();
    max_query_bound_64k();
    unequal_vocab(cfg, loader, dir);
    unequal_vocab(cfg, loader, dir, true);
    mode_b_multiquery(cfg, loader, dir);
    auto cpu = cpu_factory();
    assert(cpu->load_from_safetensors(cfg, loader, 8).ok());
    stochastic_rejection(*cpu);
    if (udf::backends::is_metal_device_available()) {
        engine_rounds("Metal", cfg, loader, [] {
            udf::backends::MetalSessionOptions opts;
            opts.max_seq_len = 512; opts.max_seqs = 4;
            return udf::backends::create_metal_execution_session(opts);
        });
    } else std::cout << "[SKIP] Metal speculative engine (no device)\n";
    if (udf::backends::is_cuda_device_available()) {
        engine_rounds("CUDA", cfg, loader, [] {
            udf::backends::CudaSessionOptions opts;
            opts.max_seq_len = 512; opts.max_seqs = 4;
            // Verification reuses the capture boundary; graphs are covered by
            // test_cuda_execution, so keep this parity test on the eager path.
            opts.enable_cuda_graphs = false;
            return udf::backends::create_cuda_execution_session(opts);
        });
    } else std::cout << "[SKIP] CUDA speculative engine (no device)\n";
    std::cout << "All speculative decoding tests passed.\n";
    return 0;
}
