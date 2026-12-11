#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#else
#  include <arpa/inet.h>
#  include <dlfcn.h>
#  include <netinet/in.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/paged_kv_layout.hpp"
#include "udf/core/profile_schema.hpp"
#include "udf/core/radix_cache.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/core/scheduler.hpp"
#include "udf/pal/http_server.hpp"
#include "udf/pal/mapped_file.hpp"

namespace {

thread_local bool t_track_allocs = false;
std::atomic<std::size_t> g_tracked_allocs{0};
const void* g_self_fbase = nullptr;

struct AllocationScopeGuard {
    AllocationScopeGuard() {
#if !defined(_WIN32)
        if (!g_self_fbase) {
            Dl_info info{};
            if (::dladdr(reinterpret_cast<const void*>(&g_tracked_allocs), &info) != 0) {
                g_self_fbase = info.dli_fbase;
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
        if (g_self_fbase && ::dladdr(__builtin_return_address(0), &info) != 0 &&
            info.dli_fbase == g_self_fbase) {
            g_tracked_allocs.fetch_add(1, std::memory_order_relaxed);
        } else if (!g_self_fbase) {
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

void write_dense_awq_fixture(const std::filesystem::path& path, const udf::core::ModelConfig& cfg) {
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
    add_f16("lm_head.weight", cfg.vocab_size, cfg.hidden_size, 0.2f, 3);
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
    const std::uint64_t hsz = hdr.size();
    ofs.write(reinterpret_cast<const char*>(&hsz), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : ents) {
        ofs.write(reinterpret_cast<const char*>(e.data.data()), static_cast<std::streamsize>(e.data.size()));
    }
}

void test_profile_hardware_fingerprint() {
    using namespace udf::core;
    HardwareProfile p;
    p.schema_version = "1.0.0";
    p.generated_at_utc = "2026-12-11T00:00:00Z";
    p.host.os = "macos";
    p.host.arch = "arm64";
    p.host.memory_architecture = MemoryArchitecture::Unified;
    p.cpu_topology.model_name = "Apple M3";
    p.cpu_topology.physical_cores = 8;
    p.cpu_topology.logical_cores = 8;
    p.host_memory.total_ram_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    p.hardware_fingerprint = compute_hardware_fingerprint(p);
    assert(p.hardware_fingerprint.size() == 16U);

    const std::string json = serialize_profile_to_json(p, true);
    assert(extract_json_string_field(json, "hardware_fingerprint") == p.hardware_fingerprint);

    p.host_memory.total_ram_bytes *= 2ULL;
    assert(compute_hardware_fingerprint(p) != extract_json_string_field(json, "hardware_fingerprint"));
    std::cout << "[PASS] test_profile_hardware_fingerprint\n";
}

void test_radix_full_block_and_tail_isolation() {
    using namespace udf::core;
    RadixPrefixTree tree;
    assert(tree.initialize(16U).ok());

    std::vector<std::int32_t> blk0(16), blk1(16), prompt_partial(24), prompt_hit(35);
    for (int i = 0; i < 16; ++i) {
        blk0[i] = 100 + i;
        blk1[i] = 200 + i;
    }
    for (int i = 0; i < 16; ++i) {
        prompt_partial[i] = blk0[i];
        prompt_hit[i] = blk0[i];
        prompt_hit[16 + i] = blk1[i];
    }
    for (int i = 16; i < 24; ++i) prompt_partial[i] = 900 + i;
    for (int i = 32; i < 35; ++i) prompt_hit[i] = 700 + i;

    std::int32_t matched_phys[8] = {};
    std::int32_t tail = 0;
    std::size_t radix_allocs = 0;
    {
        AllocationScopeGuard guard;
        // Promote block 0 -> phys 10.
        std::int32_t n0 = 0, sh0 = -1;
        bool retain0 = false, dedup0 = false;
        assert(tree.promote_full_block(0, blk0.data(), 10, n0, sh0, retain0, dedup0).ok());
        assert(n0 > 0 && sh0 == 10 && retain0 && !dedup0);

        // Second sequence promoting identical block 0 with cand_phys=11 MUST dedup to phys 10!
        std::int32_t n0_dup = 0, sh0_dup = -1;
        bool retain0_dup = false, dedup0_dup = false;
        assert(tree.promote_full_block(0, blk0.data(), 11, n0_dup, sh0_dup, retain0_dup, dedup0_dup)
                   .ok());
        assert(n0_dup == n0 && sh0_dup == 10 && !retain0_dup && dedup0_dup);

        // Promote block 1 under n0 -> phys 12.
        std::int32_t n1 = 0, sh1 = -1;
        bool retain1 = false, dedup1 = false;
        assert(tree.promote_full_block(n0, blk1.data(), 12, n1, sh1, retain1, dedup1).ok());
        assert(n1 > 0 && n1 != n0 && sh1 == 12 && retain1 && !dedup1);

        // Match 24-token partial prompt: ONLY 1 full block matches (tail 8 tokens untouched!).
        const std::uint32_t m_partial = tree.match_prefix(
            prompt_partial.data(), 24U, matched_phys, 8U, tail);
        assert(m_partial == 1U && matched_phys[0] == 10 && tail == n0);
        tree.detach_sequence(tail);

        // Match exact 32-token boundary prompt: reserves >=1 token => matches only 1 block (16 toks).
        const std::uint32_t m_exact32 = tree.match_prefix(prompt_hit.data(), 32U, matched_phys, 8U, tail);
        assert(m_exact32 == 1U && tail == n0);
        tree.detach_sequence(tail);

        // Match 35-token prompt: matches BOTH immutable blocks (32 toks), leaves 3 trailing tokens.
        const std::uint32_t m_hit = tree.match_prefix(prompt_hit.data(), 35U, matched_phys, 8U, tail);
        assert(m_hit == 2U && matched_phys[0] == 10 && matched_phys[1] == 12 && tail == n1);

        // While active_seq_refcount > 0 on n1 / n0, evict_lru_one MUST NOT evict anything!
        std::int32_t evicted = -1;
        assert(!tree.evict_lru_one(evicted));

        // Release sequences holding n1 and duplicate n0:
        tree.detach_sequence(tail);   // drops n1 (1->0) and n0 (3->2)
        tree.detach_sequence(n1);     // drops n1's initial promoter? wait: promote n1 took ref=1
        tree.detach_sequence(n0);     // drops dup promo ref on n0 (now n0 has child n1 so NOT in LRU!)

        // First evict MUST pop leaf n1 (phys 12), making parent n0 an evictable leaf!
        assert(tree.evict_lru_one(evicted) && evicted == 12);
        assert(tree.evict_lru_one(evicted) && evicted == 10);
        assert(!tree.evict_lru_one(evicted));
        radix_allocs = guard.count();
    }
    assert(radix_allocs == 0U);
    assert(tree.stats().deduplications == 1U);
    std::cout << "[PASS] test_radix_full_block_and_tail_isolation (allocs=0)\n";
}

void run_scheduler_and_radix_on_backend(const char* label,
                                        const udf::core::ModelConfig& cfg,
                                        const udf::core::SafetensorsWeightLoader& loader,
                                        auto&& make_session_fn) {
    using namespace udf::core;

    constexpr std::uint32_t kMaxBatch = 32;
    constexpr std::uint32_t kMaxSeqLen = 192;
    constexpr std::uint32_t kMaxActive = 3;
    constexpr std::uint32_t kEngineSeqs = 4; // slot 3 reserved as dedicated bucket pad sink

    // Compute exact solo Oracle tokens for 3 distinct prompts sharing a 32-token system prefix.
    std::vector<std::int32_t> p1(40), p2(44), p3(20);
    for (int i = 0; i < 32; ++i) {
        const std::int32_t tok = static_cast<std::int32_t>(10 + (i * 7) % 100);
        p1[i] = tok;
        p2[i] = tok;
        if (i < 18) p3[i] = tok;
    }
    for (int i = 32; i < 40; ++i) p1[i] = static_cast<std::int32_t>(40 + i);
    for (int i = 32; i < 44; ++i) p2[i] = static_cast<std::int32_t>(60 + i);
    p3[18] = 91;
    p3[19] = 92;

    auto run_solo_oracle = [&](const std::vector<std::int32_t>& prompt,
                               std::uint32_t max_new) -> std::vector<std::int32_t> {
        auto sess = make_session_fn(128, 1);
        assert(sess && sess->load_from_safetensors(cfg, loader, static_cast<std::uint32_t>(prompt.size())).ok());
        MvpEngine eng;
        assert(eng.initialize(cfg, sess->model_weights(), sess.get(),
                              static_cast<std::uint32_t>(prompt.size()), 1, kMaxSeqLen).ok());
        SamplingParams sp;
        sp.temperature = 0.0f;
        auto res = eng.generate_tokens(prompt, max_new, sp, -1);
        assert(res.ok());
        return res.value();
    };

    const std::vector<std::int32_t> oracle1 = run_solo_oracle(p1, 10);
    const std::vector<std::int32_t> oracle2 = run_solo_oracle(p2, 10);
    const std::vector<std::int32_t> oracle3 = run_solo_oracle(p3, 10);

    // Run ContinuousScheduler + RadixPrefixTree across interleaved chunks & concurrent decode!
    auto sess = make_session_fn(kMaxBatch, kEngineSeqs);
    assert(sess && sess->load_from_safetensors(cfg, loader, kMaxBatch).ok());
    MvpEngine eng;
    assert(eng.initialize(cfg, sess->model_weights(), sess.get(), kMaxBatch, kEngineSeqs, kMaxSeqLen)
               .ok());

    SchedulerConfig scfg;
    scfg.max_active_seqs = kMaxActive;
    scfg.engine_max_seqs = kEngineSeqs;
    scfg.max_waiting_requests = 16;
    scfg.max_seq_len = kMaxSeqLen;
    scfg.prefill_chunk_size = 16; // force multi-chunk prefill interleaved with decode
    scfg.decode_steps_per_prefill_chunk = 2;
    scfg.align_decode_buckets = true;
    scfg.enable_radix_cache = true;

    ContinuousScheduler sched;
    assert(sched.initialize(scfg, &eng).ok());

    SamplingParams sp;
    sp.temperature = 0.0f;

    std::unordered_map<std::uint64_t, std::vector<std::int32_t>> got;
    std::unordered_map<std::uint64_t, std::uint32_t> cached_toks;
    std::vector<StepEvent> evs(32);

    got[1].reserve(16);
    got[2].reserve(16);
    got[3].reserve(16);
    // Submit p1 first so it populates immutable full blocks [0..31] in Radix cache, plus p3 concurrently!
    assert(sched.enqueue_request(ScheduledRequestSpec{1, p1, 10, sp, {}}).ok());
    assert(sched.enqueue_request(ScheduledRequestSpec{3, p3, 10, sp, {}}).ok());

    bool p2_submitted = false;
    std::size_t step_allocs = 0;
    for (int iter = 0; iter < 120 && sched.has_pending_work(); ++iter) {
        std::uint32_t cnt = 0;
        {
            AllocationScopeGuard guard;
            assert(sched.step_once(evs.data(), static_cast<std::uint32_t>(evs.size()), cnt).ok());
            step_allocs += guard.count();
        }
        for (std::uint32_t i = 0; i < cnt; ++i) {
            const auto& e = evs[i];
            if (e.kind == StepEventKind::Token) {
                got[e.request_id].push_back(e.token_id);
                cached_toks[e.request_id] = e.prefix_cached_tokens;
            } else if (e.kind == StepEventKind::Finished) {
                cached_toks[e.request_id] = e.prefix_cached_tokens;
            }
        }
        if (!p2_submitted && sched.stats().radix.cached_blocks >= 2U) {
            assert(sched.enqueue_request(ScheduledRequestSpec{2, p2, 10, sp, {}}).ok());
            p2_submitted = true;
        }
    }

    assert(step_allocs == 0U);
    assert(got[1] == oracle1);
    assert(got[2] == oracle2);
    assert(got[3] == oracle3);
    assert(cached_toks[2] == 32U); // p2 skipped prefill of shared [0..31]!

    const auto st = sched.stats();
    std::cout << "  [" << label << " Scheduler+Radix] step_allocs=" << step_allocs
              << " decode_steps=" << st.total_decode_steps
              << " prefill_steps=" << st.total_prefill_steps
              << " padded_steps=" << st.total_bucket_padded_steps
              << " radix_hits=" << st.radix.prefix_hits
              << " cached_toks_reused=" << st.radix.cached_tokens_reused << "\n";
    assert(st.total_decode_steps > 0U && st.total_prefill_steps > 0U);
    assert(st.radix.prefix_hits >= 1U && st.radix.cached_tokens_reused >= 32U);
}

void test_scheduler_and_radix_e2e(const std::filesystem::path& tmp_dir) {
    using namespace udf::core;
    ModelConfig cfg;
    cfg.arch = ModelArchKind::Dense;
    cfg.vocab_size = 128;
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;
    cfg.max_position_embeddings = 256;
    cfg.group_size = 128;
    cfg.quant_zero_mode = QuantZeroMode::AsymmetricPerGroup;

    const std::filesystem::path st_path = tmp_dir / "serve_radix_dense.safetensors";
    write_dense_awq_fixture(st_path, cfg);

    SafetensorsWeightLoader loader([](const std::string& p) {
        auto r = udf::pal::open_mapped_file_ro(p);
        return r.ok() ? Result<std::unique_ptr<IByteRegion>>(std::move(r.value()))
                      : Result<std::unique_ptr<IByteRegion>>(r.status());
    });
    assert(loader.open(st_path.string()).ok());

    run_scheduler_and_radix_on_backend(
        "CPU", cfg, loader, [](std::uint32_t /*max_batch*/, std::uint32_t max_seqs) {
            udf::backends::CpuSessionOptions opts;
            opts.max_seq_len = 192;
            opts.max_seqs = max_seqs;
            opts.threads_override = 2;
            return udf::backends::create_cpu_execution_session(opts);
        });

    if (udf::backends::is_metal_device_available()) {
        run_scheduler_and_radix_on_backend(
            "Metal", cfg, loader, [](std::uint32_t /*max_batch*/, std::uint32_t max_seqs) {
                udf::backends::MetalSessionOptions opts;
                opts.max_seq_len = 192;
                opts.max_seqs = max_seqs;
                return udf::backends::create_metal_execution_session(opts);
            });
    } else {
        std::cout << "  [SKIP] Metal Scheduler+Radix test (no Metal device)\n";
    }

    if (udf::backends::is_cuda_device_available()) {
        run_scheduler_and_radix_on_backend(
            "CUDA", cfg, loader, [](std::uint32_t /*max_batch*/, std::uint32_t max_seqs) {
                udf::backends::CudaSessionOptions opts;
                opts.max_seq_len = 192;
                opts.max_seqs = max_seqs;
                return udf::backends::create_cuda_execution_session(opts);
            });
    } else {
        std::cout << "  [SKIP] CUDA Scheduler+Radix test (no CUDA device)\n";
    }

    std::filesystem::remove(st_path);
    std::cout << "[PASS] test_scheduler_and_radix_e2e\n";
}

void test_http_sse_reactor_loopback() {
    class LoopbackHandler final : public udf::pal::IHttpServerHandler {
    public:
        udf::pal::IHttpServer* srv = nullptr;
        std::atomic<int> req_count{0};
        std::atomic<int> closed_count{0};
        std::atomic<std::uint64_t> last_sse_conn{0};

        void on_http_request(const udf::pal::HttpRequest& req) override {
            req_count.fetch_add(1, std::memory_order_relaxed);
            if (req.target == "/health") {
                const std::string resp =
                    "HTTP/1.1 200 OK\r\nContent-Length: 15\r\nConnection: keep-alive\r\n\r\n"
                    "{\"status\":\"ok\"}";
                srv->send_response_bytes(req.conn_id, resp, false);
            } else if (req.target == "/sse") {
                last_sse_conn.store(req.conn_id, std::memory_order_release);
                const std::string resp =
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    "Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
                    "10\r\ndata: {\"tok\":1}\n\r\n";
                srv->send_response_bytes(req.conn_id, resp, false);
            } else if (req.target == "/sse_open") {
                const std::string hdr =
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    "Transfer-Encoding: chunked\r\n\r\n";
                srv->send_response_bytes(req.conn_id, hdr, false);
            }
        }

        void on_connection_closed(std::uint64_t /*conn_id*/) override {
            closed_count.fetch_add(1, std::memory_order_release);
        }
    };

#if defined(_WIN32)
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif

    auto srv = udf::pal::create_http_server();
    assert(srv && srv->bind_and_listen("127.0.0.1", 0).ok());
    const std::uint16_t port = srv->bound_port();
    assert(port > 0);

    LoopbackHandler handler;
    handler.srv = srv.get();
    std::thread srv_thr([&]() { (void)srv->run_loop(&handler); });

    auto connect_loopback = [&]() {
        const auto s = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        assert(::connect(s, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
        return s;
    };

    // 1. Keep-alive GET /health + /sse chunked stream.
    {
        auto c1 = connect_loopback();
        const char* g = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
        assert(::send(c1, g, static_cast<int>(std::strlen(g)), 0) > 0);
        char buf[1024] = {};
        std::string acc;
        while (acc.find("{\"status\":\"ok\"}") == std::string::npos) {
            const int n = static_cast<int>(::recv(c1, buf, sizeof(buf), 0));
            assert(n > 0);
            acc.append(buf, static_cast<std::size_t>(n));
        }

        const char* p = "POST /sse HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}";
        assert(::send(c1, p, static_cast<int>(std::strlen(p)), 0) > 0);
        acc.clear();
        while (acc.find("data: {\"tok\":1}") == std::string::npos) {
            const int n = static_cast<int>(::recv(c1, buf, sizeof(buf), 0));
            assert(n > 0);
            acc.append(buf, static_cast<std::size_t>(n));
        }
        // Finish chunked stream from background wake call cleanly.
        srv->send_response_bytes(handler.last_sse_conn.load(), "0\r\n\r\n", true);
#if defined(_WIN32)
        ::closesocket(c1);
#else
        ::close(c1);
#endif
    }

    // 2. Abrupt client disconnect triggers on_connection_closed cleanly.
    {
        auto c2 = connect_loopback();
        const int before = handler.closed_count.load();
        const char* o = "POST /sse_open HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}";
        assert(::send(c2, o, static_cast<int>(std::strlen(o)), 0) > 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
#if defined(_WIN32)
        ::closesocket(c2);
#else
        ::close(c2);
#endif
        for (int w = 0; w < 50 && handler.closed_count.load() == before; ++w) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        assert(handler.closed_count.load() > before);
    }

    srv->stop();
    srv_thr.join();
#if defined(_WIN32)
    WSACleanup();
#endif
    std::cout << "[PASS] test_http_sse_reactor_loopback\n";
}

} // namespace

int main() {
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / "weft_test_serve_radix";
    std::filesystem::create_directories(tmp);

    test_profile_hardware_fingerprint();
    test_radix_full_block_and_tail_isolation();
    test_scheduler_and_radix_e2e(tmp);
    test_http_sse_reactor_loopback();

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::cout << "ALL test_serve_and_radix checks PASSED.\n";
    return 0;
}
