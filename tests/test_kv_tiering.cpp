#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#  include <dlfcn.h>
#endif

#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/backends/kv_disk_adapter.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/kv_tier_manager.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/profile_schema.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/core/vram_arena.hpp"
#include "udf/pal/async_block_store.hpp"
#include "udf/pal/mapped_file.hpp"

#include "test_temp_dir.hpp"

namespace {
thread_local bool t_track_allocs = false;
std::atomic<std::size_t> g_tracked_alloc_count{0};
std::atomic<const void*> g_self_fbase{nullptr};

struct AllocationScopeGuard {
    AllocationScopeGuard() {
#if defined(__unix__) || defined(__APPLE__)
        if (g_self_fbase.load(std::memory_order_acquire) == nullptr) {
            Dl_info info{};
            if (::dladdr(reinterpret_cast<const void*>(&g_tracked_alloc_count), &info) != 0) {
                const void* expected = nullptr;
                g_self_fbase.compare_exchange_strong(expected, info.dli_fbase,
                                                     std::memory_order_release,
                                                     std::memory_order_relaxed);
            }
        }
#endif
        g_tracked_alloc_count.store(0, std::memory_order_relaxed);
        t_track_allocs = true;
    }
    ~AllocationScopeGuard() { t_track_allocs = false; }
    [[nodiscard]] std::size_t count() const noexcept {
        return g_tracked_alloc_count.load(std::memory_order_relaxed);
    }
};
} // namespace

void* operator new(std::size_t sz) {
    if (t_track_allocs) {
#if defined(__unix__) || defined(__APPLE__)
        Dl_info info{};
        if (::dladdr(__builtin_return_address(0), &info) != 0 &&
            info.dli_fbase == g_self_fbase.load(std::memory_order_acquire)) {
            g_tracked_alloc_count.fetch_add(1, std::memory_order_relaxed);
        }
#else
        g_tracked_alloc_count.fetch_add(1, std::memory_order_relaxed);
#endif
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void* operator new[](std::size_t sz) { return ::operator new(sz); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

float deterministic_float(std::uint64_t& seed, float scale) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::int32_t centered = static_cast<std::int32_t>((seed >> 33) % 2001ULL) - 1000;
    return static_cast<float>(centered) * (scale / 1000.0f);
}

std::uint8_t deterministic_nibble(std::uint64_t& seed) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint8_t>((seed >> 32) & 0x0FU);
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size() && !a.empty());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void* alloc_4k_aligned(std::size_t bytes) {
    const std::size_t aligned = ((bytes + 4095ULL) / 4096ULL) * 4096ULL;
#if defined(_WIN32)
    return ::_aligned_malloc(aligned, 4096);
#else
    void* p = nullptr;
    if (::posix_memalign(&p, 4096, aligned) != 0) {
        return nullptr;
    }
    return p;
#endif
}

void free_4k_aligned(void* p) noexcept {
    if (!p) {
        return;
    }
#if defined(_WIN32)
    ::_aligned_free(p);
#else
    std::free(p);
#endif
}

class FixtureWriter {
public:
    struct TensorEntry {
        std::string name;
        std::string dtype;
        std::vector<std::uint64_t> shape;
        std::vector<std::uint8_t> bytes;
    };

    void add_f16(const std::string& name,
                 std::vector<std::uint64_t> shape,
                 const std::vector<std::uint16_t>& vals) {
        TensorEntry e{name, "F16", std::move(shape), {}};
        e.bytes.resize(vals.size() * sizeof(std::uint16_t));
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries_.push_back(std::move(e));
    }

    void add_f32(const std::string& name,
                 std::vector<std::uint64_t> shape,
                 const std::vector<float>& vals) {
        TensorEntry e{name, "F32", std::move(shape), {}};
        e.bytes.resize(vals.size() * sizeof(float));
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries_.push_back(std::move(e));
    }

    void add_i32(const std::string& name,
                 std::vector<std::uint64_t> shape,
                 const std::vector<std::int32_t>& vals) {
        TensorEntry e{name, "I32", std::move(shape), {}};
        e.bytes.resize(vals.size() * sizeof(std::int32_t));
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries_.push_back(std::move(e));
    }

    void write_file(const std::filesystem::path& path) const {
        std::ostringstream hdr;
        hdr << "{";
        std::uint64_t offset = 0;
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (i > 0) {
                hdr << ",";
            }
            const auto& e = entries_[i];
            hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
            for (std::size_t d = 0; d < e.shape.size(); ++d) {
                if (d > 0) {
                    hdr << ",";
                }
                hdr << e.shape[d];
            }
            const std::uint64_t end_off = offset + e.bytes.size();
            hdr << "],\"data_offsets\":[" << offset << "," << end_off << "]}";
            offset = end_off;
        }
        hdr << "}";
        std::string hdr_str = hdr.str();
        while ((hdr_str.size() % 8) != 0) {
            hdr_str.push_back(' ');
        }
        const std::uint64_t hdr_len = hdr_str.size();
        std::ofstream ofs(path, std::ios::binary);
        assert(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
        for (const auto& e : entries_) {
            ofs.write(reinterpret_cast<const char*>(e.bytes.data()),
                      static_cast<std::streamsize>(e.bytes.size()));
        }
        ofs.flush();
        assert(ofs.good());
    }

private:
    std::vector<TensorEntry> entries_;
};

void add_awq_linear(FixtureWriter& fw,
                    const std::string& prefix,
                    std::uint32_t in_f,
                    std::uint32_t out_f,
                    std::uint32_t group_size,
                    bool with_bias,
                    std::uint64_t& seed) {
    const std::uint32_t groups = in_f / group_size;
    std::vector<std::uint8_t> raw_q(static_cast<std::size_t>(out_f) * in_f);
    std::vector<std::uint16_t> scales_f16(static_cast<std::size_t>(groups) * out_f);
    std::vector<std::uint8_t> zeros(static_cast<std::size_t>(groups) * out_f);
    for (auto& v : raw_q) {
        v = deterministic_nibble(seed);
    }
    for (std::size_t i = 0; i < scales_f16.size(); ++i) {
        const float s = 0.02f + std::abs(deterministic_float(seed, 0.04f));
        scales_f16[i] = udf::backends::f32_to_fp16_bits(s);
        zeros[i] = static_cast<std::uint8_t>(4U + (deterministic_nibble(seed) % 9U));
    }

    constexpr std::uint32_t kAwqRev[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    const std::uint32_t n_packs = out_f / 8U;
    std::vector<std::int32_t> qweight(static_cast<std::size_t>(in_f) * n_packs, 0);
    for (std::uint32_t k = 0; k < in_f; ++k) {
        for (std::uint32_t nb = 0; nb < n_packs; ++nb) {
            std::uint32_t word = 0;
            for (std::uint32_t c = 0; c < 8U; ++c) {
                const std::uint8_t q = raw_q[static_cast<std::size_t>(nb * 8U + c) * in_f + k];
                word |= (static_cast<std::uint32_t>(q & 0x0FU) << (kAwqRev[c] * 4U));
            }
            qweight[static_cast<std::size_t>(k) * n_packs + nb] = static_cast<std::int32_t>(word);
        }
    }
    std::vector<std::int32_t> qzeros(static_cast<std::size_t>(groups) * n_packs, 0);
    for (std::uint32_t g = 0; g < groups; ++g) {
        for (std::uint32_t nb = 0; nb < n_packs; ++nb) {
            std::uint32_t word = 0;
            for (std::uint32_t c = 0; c < 8U; ++c) {
                const std::uint8_t zp = zeros[static_cast<std::size_t>(g) * out_f + nb * 8U + c];
                word |= (static_cast<std::uint32_t>(zp & 0x0FU) << (kAwqRev[c] * 4U));
            }
            qzeros[static_cast<std::size_t>(g) * n_packs + nb] = static_cast<std::int32_t>(word);
        }
    }
    fw.add_f16(prefix + ".scales", {groups, out_f}, scales_f16);
    fw.add_i32(prefix + ".qweight", {in_f, n_packs}, qweight);
    fw.add_i32(prefix + ".qzeros", {groups, n_packs}, qzeros);
    if (with_bias) {
        std::vector<float> bias(out_f);
        for (auto& b : bias) {
            b = deterministic_float(seed, 0.1f);
        }
        fw.add_f32(prefix + ".bias", {out_f}, bias);
    }
}

void write_dense_awq_fixture(const std::filesystem::path& path, const udf::core::ModelConfig& cfg) {
    FixtureWriter fw;
    std::uint64_t seed = 202612119ULL;

    std::vector<std::uint16_t> emb(static_cast<std::size_t>(cfg.vocab_size) * cfg.hidden_size);
    std::vector<std::uint16_t> head(static_cast<std::size_t>(cfg.vocab_size) * cfg.hidden_size);
    for (auto& v : emb) {
        v = udf::backends::f32_to_fp16_bits(deterministic_float(seed, 0.35f));
    }
    for (auto& v : head) {
        v = udf::backends::f32_to_fp16_bits(deterministic_float(seed, 0.25f));
    }
    fw.add_f16("model.embed_tokens.weight", {cfg.vocab_size, cfg.hidden_size}, emb);
    fw.add_f16("lm_head.weight", {cfg.vocab_size, cfg.hidden_size}, head);

    std::vector<float> fn(cfg.hidden_size);
    for (auto& v : fn) {
        v = 0.9f + deterministic_float(seed, 0.15f);
    }
    fw.add_f32("model.norm.weight", {cfg.hidden_size}, fn);

    const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
    const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string lp = "model.layers." + std::to_string(l);
        std::vector<float> in_n(cfg.hidden_size), post_n(cfg.hidden_size);
        for (std::uint32_t i = 0; i < cfg.hidden_size; ++i) {
            in_n[i] = 0.95f + deterministic_float(seed, 0.1f);
            post_n[i] = 0.95f + deterministic_float(seed, 0.1f);
        }
        fw.add_f32(lp + ".input_layernorm.weight", {cfg.hidden_size}, in_n);
        fw.add_f32(lp + ".post_attention_layernorm.weight", {cfg.hidden_size}, post_n);
        add_awq_linear(fw, lp + ".self_attn.q_proj", cfg.hidden_size, q_dim, cfg.group_size, true,
                       seed);
        add_awq_linear(fw, lp + ".self_attn.k_proj", cfg.hidden_size, kv_dim, cfg.group_size, true,
                       seed);
        add_awq_linear(fw, lp + ".self_attn.v_proj", cfg.hidden_size, kv_dim, cfg.group_size, true,
                       seed);
        add_awq_linear(fw, lp + ".self_attn.o_proj", q_dim, cfg.hidden_size, cfg.group_size, false,
                       seed);
        add_awq_linear(fw, lp + ".mlp.gate_proj", cfg.hidden_size, cfg.intermediate_size,
                       cfg.group_size, false, seed);
        add_awq_linear(fw, lp + ".mlp.up_proj", cfg.hidden_size, cfg.intermediate_size,
                       cfg.group_size, false, seed);
        add_awq_linear(fw, lp + ".mlp.down_proj", cfg.intermediate_size, cfg.hidden_size,
                       cfg.group_size, false, seed);
    }
    fw.write_file(path);
}

void write_moe_awq_fixture(const std::filesystem::path& path, const udf::core::ModelConfig& cfg) {
    FixtureWriter fw;
    std::uint64_t seed = 987654321ULL;

    std::vector<std::uint16_t> emb(static_cast<std::size_t>(cfg.vocab_size) * cfg.hidden_size);
    std::vector<std::uint16_t> head(static_cast<std::size_t>(cfg.vocab_size) * cfg.hidden_size);
    for (auto& v : emb) {
        v = udf::backends::f32_to_fp16_bits(deterministic_float(seed, 0.35f));
    }
    for (auto& v : head) {
        v = udf::backends::f32_to_fp16_bits(deterministic_float(seed, 0.25f));
    }
    fw.add_f16("model.embed_tokens.weight", {cfg.vocab_size, cfg.hidden_size}, emb);
    fw.add_f16("lm_head.weight", {cfg.vocab_size, cfg.hidden_size}, head);

    std::vector<float> fn(cfg.hidden_size, 1.0f);
    fw.add_f32("model.norm.weight", {cfg.hidden_size}, fn);

    const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
    const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string lp = "model.layers." + std::to_string(l);
        std::vector<float> in_n(cfg.hidden_size, 1.0f), post_n(cfg.hidden_size, 1.0f);
        fw.add_f32(lp + ".input_layernorm.weight", {cfg.hidden_size}, in_n);
        fw.add_f32(lp + ".post_attention_layernorm.weight", {cfg.hidden_size}, post_n);
        add_awq_linear(fw, lp + ".self_attn.q_proj", cfg.hidden_size, q_dim, cfg.group_size, true,
                       seed);
        add_awq_linear(fw, lp + ".self_attn.k_proj", cfg.hidden_size, kv_dim, cfg.group_size, true,
                       seed);
        add_awq_linear(fw, lp + ".self_attn.v_proj", cfg.hidden_size, kv_dim, cfg.group_size, true,
                       seed);
        add_awq_linear(fw, lp + ".self_attn.o_proj", q_dim, cfg.hidden_size, cfg.group_size, false,
                       seed);
        std::vector<float> router_w(static_cast<std::size_t>(cfg.num_experts) * cfg.hidden_size);
        for (auto& v : router_w) {
            v = deterministic_float(seed, 0.35f);
        }
        fw.add_f32(lp + ".mlp.gate.weight", {cfg.num_experts, cfg.hidden_size}, router_w);
        for (std::uint32_t e = 0; e < cfg.num_experts; ++e) {
            const std::string ep = lp + ".mlp.experts." + std::to_string(e);
            add_awq_linear(fw, ep + ".gate_proj", cfg.hidden_size, cfg.moe_intermediate_size,
                           cfg.group_size, false, seed);
            add_awq_linear(fw, ep + ".up_proj", cfg.hidden_size, cfg.moe_intermediate_size,
                           cfg.group_size, false, seed);
            add_awq_linear(fw, ep + ".down_proj", cfg.moe_intermediate_size, cfg.hidden_size,
                           cfg.group_size, false, seed);
        }
        const std::string sp = lp + ".mlp.shared_expert";
        add_awq_linear(fw, sp + ".gate_proj", cfg.hidden_size,
                       cfg.shared_expert_intermediate_size, cfg.group_size, false, seed);
        add_awq_linear(fw, sp + ".up_proj", cfg.hidden_size,
                       cfg.shared_expert_intermediate_size, cfg.group_size, false, seed);
        add_awq_linear(fw, sp + ".down_proj", cfg.shared_expert_intermediate_size,
                       cfg.hidden_size, cfg.group_size, false, seed);
    }
    fw.write_file(path);
}

// -----------------------------------------------------------------------------
// 1. PAL Batch Async QD=16 & 4 KiB Alignment Check
// -----------------------------------------------------------------------------
void test_pal_batch_async_qd16(const std::filesystem::path& tmp_dir) {
    using namespace udf::pal;
    const std::filesystem::path io_file = tmp_dir / "pal_batch_qd16.bin";
    test_support::remove_test_path(io_file);

    auto store = create_async_block_store();
    assert(store != nullptr);

    BlockStoreConfig cfg;
    cfg.target_file_path = io_file.string();
    cfg.create_if_missing = true;
    cfg.require_direct_io = false;
    cfg.queue_depth = 32;
    cfg.alignment_bytes = 4096;
    assert(store->open(cfg).ok());

    constexpr std::size_t kQd = 16;
    constexpr std::size_t kBlkBytes = 4096;
    std::vector<void*> wr_bufs(kQd, nullptr);
    std::vector<void*> rd_bufs(kQd, nullptr);
    std::vector<BlockIoRequest> wr_reqs(kQd);
    std::vector<BlockIoRequest> rd_reqs(kQd);

    for (std::size_t i = 0; i < kQd; ++i) {
        wr_bufs[i] = alloc_4k_aligned(kBlkBytes);
        rd_bufs[i] = alloc_4k_aligned(kBlkBytes);
        assert(wr_bufs[i] != nullptr && rd_bufs[i] != nullptr);
        std::memset(rd_bufs[i], 0, kBlkBytes);
        auto* bytes = static_cast<std::uint8_t*>(wr_bufs[i]);
        for (std::size_t b = 0; b < kBlkBytes; ++b) {
            bytes[b] = static_cast<std::uint8_t>((i * 37ULL + b * 13ULL) & 0xFFU);
        }
        wr_reqs[i] = BlockIoRequest{i + 1, BlockIoOp::Write, i * kBlkBytes, kBlkBytes, wr_bufs[i]};
        rd_reqs[i] =
            BlockIoRequest{100 + i + 1, BlockIoOp::Read, i * kBlkBytes, kBlkBytes, rd_bufs[i]};
    }

    // Virtualized CI disks can be heavily contended; keep the wait generous while
    // still asserting every request completes successfully with the full payload.
    constexpr std::uint32_t kBatchWaitTimeoutMs = 30000;
    auto wr_handle = store->submit_batch(wr_reqs);
    assert(wr_handle.ok());
    auto wr_comp = store->wait_batch(wr_handle.value(), kBatchWaitTimeoutMs);
    assert(wr_comp.ok() && wr_comp.value().size() == kQd);
    for (const auto& c : wr_comp.value()) {
        assert(c.status.ok() && c.bytes_transferred == kBlkBytes);
    }

    auto rd_handle = store->submit_batch(rd_reqs);
    assert(rd_handle.ok());
    auto rd_comp = store->wait_batch(rd_handle.value(), kBatchWaitTimeoutMs);
    assert(rd_comp.ok() && rd_comp.value().size() == kQd);
    for (const auto& c : rd_comp.value()) {
        assert(c.status.ok() && c.bytes_transferred == kBlkBytes);
    }
    for (std::size_t i = 0; i < kQd; ++i) {
        assert(std::memcmp(wr_bufs[i], rd_bufs[i], kBlkBytes) == 0);
        free_4k_aligned(wr_bufs[i]);
        free_4k_aligned(rd_bufs[i]);
    }

    // Verify invalid unaligned offset/length is rejected with InvalidArgument (not EINVAL crash).
    void* one_page = alloc_4k_aligned(4096);
    BlockIoRequest bad_req{999, BlockIoOp::Read, 512 /*unaligned*/, 4096, one_page};
    auto bad_res = store->submit_batch(std::span<const BlockIoRequest>(&bad_req, 1));
    assert(!bad_res.ok() && bad_res.status().code() == udf::core::StatusCode::InvalidArgument);
    free_4k_aligned(one_page);

    store->close();
    test_support::remove_test_path(io_file);
    std::cout << "[PASS] test_pal_batch_async_qd16\n";
}

// -----------------------------------------------------------------------------
// 2. Mode A Lossless Round-Trip (CPU + CUDA/Metal if available) & 0 Malloc
// -----------------------------------------------------------------------------
template <typename CreateSessionFn>
void verify_mode_a_on_backend(const char* label,
                              const udf::core::ModelConfig& cfg,
                              const udf::core::SafetensorsWeightLoader& loader,
                              const std::filesystem::path& cache_dir,
                              float max_tol,
                              CreateSessionFn&& create_fn) {
    const std::uint32_t max_batch = 32;
    const std::uint32_t max_seq_len = 128;
    const std::vector<std::int32_t> prompt = {
        2, 5, 9, 13, 19, 27, 31, 44, 51, 63, 71, 82, 95, 101, 111, 120, 17, 29, 43, 61}; // 20 toks
    std::vector<std::int32_t> cur_pos(prompt.size());
    for (std::uint32_t i = 0; i < prompt.size(); ++i) {
        cur_pos[i] = static_cast<std::int32_t>(i);
    }
    const std::vector<std::int32_t> cur_seq(prompt.size(), 0);
    const std::int32_t last_idx = static_cast<std::int32_t>(prompt.size() - 1);
    const std::int32_t active_slot = 0;

    // 1) Lossless untiered Oracle.
    std::vector<std::vector<float>> oracle_logits(3, std::vector<float>(cfg.vocab_size, 0.0f));
    std::vector<std::int32_t> oracle_toks(3, 0);
    {
        auto sess = create_fn(false, "");
        assert(sess && sess->load_from_safetensors(cfg, loader, max_batch).ok());
        udf::core::MvpEngine engine;
        assert(engine.initialize(cfg, sess->model_weights(), sess.get(), max_batch, 1, max_seq_len)
                   .ok());

        udf::core::SamplingParams sp;
        sp.temperature = 0.0f;
        std::int32_t sampled = -1;
        udf::core::StepBatchInput pin{prompt.data(), cur_pos.data(), cur_seq.data(),
                                      static_cast<std::uint32_t>(prompt.size()), &last_idx,
                                      &active_slot, 1, nullptr, nullptr};
        udf::core::StepBatchOutput pout{&sampled, 1};
        assert(engine.step(pin, sp, pout).ok());
        oracle_toks[0] = sampled;
        assert(sess->copy_last_step_logits(oracle_logits[0].data(), cfg.vocab_size).ok());

        std::int32_t next_pos = static_cast<std::int32_t>(prompt.size());
        const std::int32_t zero = 0;
        for (int s = 1; s < 3; ++s) {
            const std::int32_t in_tok = sampled;
            const std::int32_t dpos = next_pos++;
            udf::core::StepBatchInput din{&in_tok, &dpos, &zero, 1, &zero, &zero, 1, nullptr,
                                          nullptr};
            udf::core::StepBatchOutput dout{&sampled, 1};
            assert(engine.step(din, sp, dout).ok());
            oracle_toks[static_cast<std::size_t>(s)] = sampled;
            assert(sess->copy_last_step_logits(oracle_logits[static_cast<std::size_t>(s)].data(),
                                               cfg.vocab_size)
                       .ok());
        }
    }

    // 2) Mode A tiered execution: force prefix block 0 to Disk, then Decode 2 steps (0 malloc).
    assert(test_support::reset_empty_dir(cache_dir));
    {
        auto sess = create_fn(true, cache_dir.string());
        assert(sess && sess->load_from_safetensors(cfg, loader, max_batch).ok());
        udf::core::MvpEngine engine;
        assert(engine.initialize(cfg, sess->model_weights(), sess.get(), max_batch, 1, max_seq_len)
                   .ok());

        udf::core::SamplingParams sp;
        sp.temperature = 0.0f;
        std::int32_t sampled = -1;
        udf::core::StepBatchInput pin{prompt.data(), cur_pos.data(), cur_seq.data(),
                                      static_cast<std::uint32_t>(prompt.size()), &last_idx,
                                      &active_slot, 1, nullptr, nullptr};
        udf::core::StepBatchOutput pout{&sampled, 1};
        assert(engine.step(pin, sp, pout).ok());
        assert(sampled == oracle_toks[0]);

        // Swap prefix Block 0 directly out to Tier-2 Disk (RAM KV budget = 0).
        assert(sess->swap_out_kv_blocks(0, 0, 1).ok());

        std::vector<float> got_logits(cfg.vocab_size, 0.0f);
        std::size_t allocs = 0;
        {
            AllocationScopeGuard alloc_guard;
            std::int32_t next_pos = static_cast<std::int32_t>(prompt.size());
            const std::int32_t zero = 0;
            for (int s = 1; s < 3; ++s) {
                const std::int32_t in_tok = sampled;
                const std::int32_t dpos = next_pos++;
                udf::core::StepBatchInput din{&in_tok, &dpos, &zero, 1, &zero, &zero, 1, nullptr,
                                              nullptr};
                udf::core::StepBatchOutput dout{&sampled, 1};
                assert(engine.step(din, sp, dout).ok());
                assert(sampled == oracle_toks[static_cast<std::size_t>(s)]);
                assert(sess->copy_last_step_logits(got_logits.data(), cfg.vocab_size).ok());
                float max_err = 0.0f;
                for (std::uint32_t v = 0; v < cfg.vocab_size; ++v) {
                    max_err = std::max(
                        max_err,
                        std::abs(got_logits[v] - oracle_logits[static_cast<std::size_t>(s)][v]));
                }
                assert(max_err < max_tol);
            }
            allocs = alloc_guard.count();
        }
        const auto tel = sess->arena_telemetry();
        std::cout << "  [" << label << "] Mode A swaps_out=" << tel.kv_tier_swaps_out
                  << " swaps_in=" << tel.kv_tier_swaps_in
                  << " disk_read_bytes=" << tel.kv_disk_read_bytes << " step_mallocs=" << allocs
                  << "\n";
        assert(allocs == 0);
        assert(tel.kv_tier_swaps_out >= 1);
        assert(tel.kv_tier_swaps_in >= 1);
        assert(tel.kv_disk_read_bytes > 0);
    }
    test_support::remove_test_path(cache_dir);
}

void test_mode_a_lossless_roundtrip(const std::filesystem::path& tmp_dir) {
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
    cfg.use_qkv_bias = true;

    const std::filesystem::path st_path = tmp_dir / "mode_a_dense.safetensors";
    write_dense_awq_fixture(st_path, cfg);

    {
        SafetensorsWeightLoader loader([](const std::string& p) {
            auto r = udf::pal::open_mapped_file_ro(p);
            if (!r.ok()) {
                return Result<std::unique_ptr<IByteRegion>>(r.status());
            }
            return Result<std::unique_ptr<IByteRegion>>(std::move(r.value()));
        });
        assert(loader.open(st_path.string()).ok());

        verify_mode_a_on_backend(
            "CPU", cfg, loader, tmp_dir / "kv_mode_a_cpu", 1e-4f,
            [](bool tiered, const std::string& dir) {
                udf::backends::CpuSessionOptions opts;
                opts.max_seq_len = 128;
                opts.max_seqs = 1;
                opts.threads_override = 2;
                if (tiered) {
                    opts.kv_tier.kv_cache_dir = dir;
                    opts.kv_tier.ram_kv_budget_bytes = 1; // <1 block -> force Tier-2 Disk spill directly
                    opts.kv_tier.require_direct_io = false;
                    opts.kv_tier.disk_policy_override = 0; // Test Tier-2 paging regardless of CI /tmp media
                    opts.kv_tier.kv_sparse_offload = KvSparseOffloadMode::Off;
                }
                return udf::backends::create_cpu_execution_session(opts);
            });

        if (udf::backends::is_cuda_device_available()) {
            verify_mode_a_on_backend(
                "CUDA", cfg, loader, tmp_dir / "kv_mode_a_cuda", 1e-3f,
                [](bool tiered, const std::string& dir) {
                    udf::backends::CudaSessionOptions opts;
                    opts.max_seq_len = 128;
                    opts.max_seqs = 1;
                    opts.enable_cuda_graphs = !tiered;
                    if (tiered) {
                        opts.kv_tier.kv_cache_dir = dir;
                        opts.kv_tier.ram_kv_budget_bytes = 1;
                        opts.kv_tier.require_direct_io = false;
                        opts.kv_tier.disk_policy_override = 0;
                        opts.kv_tier.kv_sparse_offload = KvSparseOffloadMode::Off;
                    }
                    return udf::backends::create_cuda_execution_session(opts);
                });
        } else {
            std::cout << "  [SKIP] CUDA Mode A engine test (no CUDA device)\n";
        }

        if (udf::backends::is_metal_device_available()) {
            verify_mode_a_on_backend(
                "Metal", cfg, loader, tmp_dir / "kv_mode_a_metal", 1e-3f,
                [](bool tiered, const std::string& dir) {
                    udf::backends::MetalSessionOptions opts;
                    opts.max_seq_len = 128;
                    opts.max_seqs = 1;
                    if (tiered) {
                        opts.kv_tier.kv_cache_dir = dir;
                        opts.kv_tier.ram_kv_budget_bytes = 1;
                        opts.kv_tier.require_direct_io = false;
                        opts.kv_tier.disk_policy_override = 0;
                        opts.kv_tier.kv_sparse_offload = KvSparseOffloadMode::Off;
                    }
                    return udf::backends::create_metal_execution_session(opts);
                });
        } else {
            std::cout << "  [SKIP] Metal Mode A engine test (no Metal device)\n";
        }
    }

    test_support::remove_test_path(st_path);
    std::cout << "[PASS] test_mode_a_lossless_roundtrip\n";
}

// -----------------------------------------------------------------------------
// 3. Expert <-> KV Closed-Loop Eviction & Zero-Leak Arena Return (0 Malloc)
// -----------------------------------------------------------------------------
void test_arena_expert_kv_closed_loop_zero_alloc(const std::filesystem::path& tmp_dir) {
    using namespace udf::core;

    // Part A: Pure C++20 UnifiedVramArena + KvTierManager closed loop (all platforms).
    {
        constexpr std::uint32_t kTotalPages = 6;
        constexpr std::uint64_t kPageBytes = 256ULL * 1024ULL;
        constexpr std::uint64_t kKvBlkBytes = 64ULL * 1024ULL; // 4 KV blocks/page

        UnifiedVramArena arena;
        assert(arena.initialize(kTotalPages, kPageBytes, kKvBlkBytes).ok());

        // Populate 5 hot experts (leave 1 page free = 4 KV blocks).
        for (std::int32_t e = 0; e < 5; ++e) {
            bool hit = false;
            auto pid = arena.acquire_expert_slot(e, static_cast<std::uint64_t>(e + 1), hit);
            assert(pid.ok() && !hit);
            arena.set_promoting(pid.value(), false);
        }
        assert(arena.stats().hot_expert_pages == 5);
        assert(arena.stats().free_pages == 1);

        const std::filesystem::path dir = tmp_dir / "kv_closed_loop_core";
        assert(test_support::reset_empty_dir(dir));
        udf::backends::PalKvDiskAdapter disk;
        assert(disk.open_for_directory(dir.string(), false, 0 /*HotKvAllowed*/).ok());

        KvTierManager tier;
        KvTierConfig tcfg;
        tcfg.num_layers = 2;
        tcfg.num_kv_heads = 2;
        tcfg.head_dim = 32;
        tcfg.max_seqs = 2;
        tcfg.max_blocks_per_seq = 32;
        tcfg.elem_bytes = sizeof(std::uint16_t);
        tcfg.tier0_capacity_blocks = 12; // 3 Arena pages max
        tcfg.ram_kv_budget_bytes = 1;
        tcfg.sparse_mode = KvSparseOffloadMode::Off;
        tcfg.sink_blocks = 1;
        tcfg.recent_window_blocks = 2;
        assert(tier.initialize(tcfg, &disk).ok());

        const std::size_t half_bytes = tier.raw_k_or_v_block_bytes();
        std::vector<std::uint8_t> raw_k(half_bytes, 1), raw_v(half_bytes, 2);
        const void* layer_k[2] = {raw_k.data(), raw_k.data()};
        const void* layer_v[2] = {raw_v.data(), raw_v.data()};
        std::vector<std::int32_t> handles(16, -1);

        std::size_t loop_allocs = 0;
        {
            AllocationScopeGuard guard;
            // Allocate 12 KV blocks -> consumes free page + evicts 2 LRU-2 hot experts!
            for (std::uint32_t lb = 0; lb < 12; ++lb) {
                auto h = arena.alloc_kv_block();
                assert(h.ok());
                handles[lb] = static_cast<std::int32_t>(h.value());
                tier.register_tier0_block(0, lb, handles[lb], lb + 1);
            }
            assert(arena.stats().evictions >= 2);
            assert(arena.stats().kv_slab_pages == 3);

            // Next blocks hit Tier-0 cap -> evict middle block to Tier-2 Disk & recycle handle!
            for (std::uint32_t lb = 12; lb < 16; ++lb) {
                const std::int32_t victim = tier.select_eviction_victim_block(0, lb + 1);
                assert(victim >= 0);
                const std::int32_t recycled_h =
                    tier.tier0_phys_slot(0, static_cast<std::uint32_t>(victim));
                assert(recycled_h >= 0);
                assert(tier.offload_block_from_tier0(0, static_cast<std::uint32_t>(victim), layer_k,
                                                     layer_v, lb + 1)
                           .ok());
                handles[static_cast<std::size_t>(victim)] = -1;
                handles[lb] = recycled_h;
                tier.register_tier0_block(0, lb, recycled_h, lb + 1);
            }
            // Free sequence cleanly -> 0 KV slab pages leaked!
            for (std::int32_t h : handles) {
                if (h >= 0) {
                    assert(arena.free_kv_block(static_cast<std::uint32_t>(h)).ok());
                }
            }
            tier.free_sequence(0);
            loop_allocs = guard.count();
        }
        assert(loop_allocs == 0);
        assert(arena.stats().kv_slab_pages == 0);
        assert(arena.stats().active_kv_blocks == 0);
        assert(arena.stats().external_fragmentation_bytes == 0);
        tier.reset();
        disk.close_and_cleanup();
        test_support::remove_test_path(dir);
    }

    // Part B: Real GPU SparseMoE tight `--vram-budget` + KV Tier closed loop on CUDA if present.
    if (udf::backends::is_cuda_device_available()) {
        ModelConfig cfg;
        cfg.arch = ModelArchKind::SparseMoE;
        cfg.vocab_size = 128;
        cfg.hidden_size = 256;
        cfg.intermediate_size = 256;
        cfg.moe_intermediate_size = 128;
        cfg.shared_expert_intermediate_size = 128;
        cfg.num_hidden_layers = 2;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 64;
        cfg.max_position_embeddings = 256;
        cfg.group_size = 128;
        cfg.num_experts = 16;
        cfg.num_experts_per_tok = 2;
        cfg.use_qkv_bias = true;
        cfg.quant_zero_mode = QuantZeroMode::AsymmetricPerGroup;

        const std::filesystem::path st_path = tmp_dir / "closed_loop_moe.safetensors";
        write_moe_awq_fixture(st_path, cfg);
        const std::filesystem::path dir = tmp_dir / "kv_closed_loop_cuda";
        assert(test_support::reset_empty_dir(dir));

        {
        SafetensorsWeightLoader loader([](const std::string& p) {
            auto r = udf::pal::open_mapped_file_ro(p);
            if (!r.ok()) {
                return Result<std::unique_ptr<IByteRegion>>(r.status());
            }
            return Result<std::unique_ptr<IByteRegion>>(std::move(r.value()));
        });
        assert(loader.open(st_path.string()).ok());

        udf::backends::CudaSessionOptions opts;
        opts.max_seq_len = 96;
        opts.max_seqs = 1;
        opts.enable_cuda_graphs = false;
        opts.vram_budget_bytes = 20ULL * 1024ULL * 1024ULL; // Force tiny Arena shared with experts!
        opts.kv_tier.kv_cache_dir = dir.string();
        opts.kv_tier.ram_kv_budget_bytes = 1;
        opts.kv_tier.require_direct_io = false;
        opts.kv_tier.disk_policy_override = 0;
        opts.kv_tier.sink_blocks = 1;
        opts.kv_tier.recent_window_blocks = 1;

        auto sess = udf::backends::create_cuda_execution_session(opts);
        assert(sess && sess->load_from_safetensors(cfg, loader, 32).ok());
        const auto tel_baseline = sess->arena_telemetry();
        MvpEngine engine;
        assert(engine.initialize(cfg, sess->model_weights(), sess.get(), 32, 1, 96).ok());

        SamplingParams sp;
        sp.temperature = 0.0f;
        std::vector<std::int32_t> prompt(24, 5);
        std::vector<std::int32_t> ppos(24);
        for (std::uint32_t i = 0; i < 24; ++i) {
            ppos[i] = static_cast<std::int32_t>(i);
        }
        std::vector<std::int32_t> pseq(24, 0);
        const std::int32_t last_idx = 23;
        const std::int32_t zero = 0;
        std::int32_t sampled = -1;
        StepBatchInput pin{prompt.data(), ppos.data(), pseq.data(), 24, &last_idx, &zero, 1,
                           nullptr, nullptr};
        StepBatchOutput pout{&sampled, 1};
        assert(engine.step(pin, sp, pout).ok());

        std::size_t allocs = 0;
        {
            AllocationScopeGuard guard;
            for (std::uint32_t step = 0; step < 36; ++step) {
                const std::int32_t tok = sampled;
                const std::int32_t pos = static_cast<std::int32_t>(24U + step);
                StepBatchInput din{&tok, &pos, &zero, 1, &zero, &zero, 1, nullptr, nullptr};
                StepBatchOutput dout{&sampled, 1};
                assert(engine.step(din, sp, dout).ok());
            }
            allocs = guard.count();
        }
        const auto tel = sess->arena_telemetry();
        std::cout << "  [CUDA MoE Closed-Loop] kv_slabs=" << tel.kv_slab_pages
                  << " active_kv_blks=" << tel.active_kv_blocks
                  << " arena_evictions=" << tel.arena_evictions
                  << " kv_swaps_out=" << tel.kv_tier_swaps_out << " step_mallocs=" << allocs
                  << "\n";
        assert(allocs == 0);
        assert(tel.total_pages > 0);
        assert(tel.kv_slab_pages > 0);

        // Reset seq slot 0 by starting a new sequence at pos=0 -> verify clean KV return!
        const std::int32_t reset_tok = 7;
        const std::int32_t reset_pos = 0;
        StepBatchInput rin{&reset_tok, &reset_pos, &zero, 1, &zero, &zero, 1, nullptr, nullptr};
        StepBatchOutput rout{&sampled, 1};
        assert(engine.step(rin, sp, rout).ok());
        const auto tel_after = sess->arena_telemetry();
        std::cout << "  [CUDA MoE Closed-Loop Reset] baseline_blks="
                  << tel_baseline.active_kv_blocks << " peak_step_blks=" << tel.active_kv_blocks
                  << " after_reset_blks=" << tel_after.active_kv_blocks << "\n";
        assert(tel_after.active_kv_blocks ==
               tel_baseline.active_kv_blocks + cfg.num_hidden_layers);
        }
        test_support::remove_test_path(dir);
        test_support::remove_test_path(st_path);
    }

    std::cout << "[PASS] test_arena_expert_kv_closed_loop_zero_alloc\n";
}

// -----------------------------------------------------------------------------
// 4. Mode B Sparse INT8 Prefetch, k_min/k_max Upper Bound & Sink Protection
// -----------------------------------------------------------------------------
void test_mode_b_sparse_prefetch_and_sink_protection(const std::filesystem::path& tmp_dir) {
    using namespace udf::core;

    // Part A: Direct KvTierManager algorithmic check (Sink/Recent pin, exact S_upper, prefetch hit,
    // sparse disk reads, and 0 malloc).
    {
        const std::filesystem::path dir = tmp_dir / "kv_mode_b_algo";
        assert(test_support::reset_empty_dir(dir));
        udf::backends::PalKvDiskAdapter disk;
        assert(disk.open_for_directory(dir.string(), false, 0 /*HotKvAllowed*/).ok());

        KvTierManager mgr;
        KvTierConfig cfg;
        cfg.num_layers = 2;
        cfg.num_kv_heads = 2;
        cfg.head_dim = 32;
        cfg.max_seqs = 1;
        cfg.max_blocks_per_seq = 32;
        cfg.elem_bytes = sizeof(std::uint16_t);
        cfg.tier0_capacity_blocks = 8;
        cfg.ram_kv_budget_bytes = 1; // force all evicted middle blocks to Tier-2 Disk
        cfg.sparse_mode = KvSparseOffloadMode::Int8;
        cfg.sparse_topk_blocks = 3;
        cfg.sink_blocks = 2;
        cfg.recent_window_blocks = 4;
        assert(mgr.initialize(cfg, &disk).ok());

        constexpr std::uint32_t kNumBlocks = 20;
        constexpr std::uint32_t kKvDim = 2 * 32;
        constexpr std::uint32_t kVecElems = kKvBlockTokens * kKvDim;
        std::vector<std::vector<std::uint16_t>> orig_k(
            2 * kNumBlocks, std::vector<std::uint16_t>(kVecElems, 0));
        std::vector<std::vector<std::uint16_t>> orig_v(
            2 * kNumBlocks, std::vector<std::uint16_t>(kVecElems, 0));

        std::uint64_t seed = 424242ULL;
        for (std::uint32_t lb = 0; lb < kNumBlocks; ++lb) {
            for (std::uint32_t l = 0; l < 2; ++l) {
                for (std::uint32_t i = 0; i < kVecElems; ++i) {
                    const float bias = (lb == 7) ? 1.5f : 0.0f; // make block 7 hot!
                    orig_k[l * kNumBlocks + lb][i] =
                        udf::backends::f32_to_fp16_bits(deterministic_float(seed, 0.8f) + bias);
                    orig_v[l * kNumBlocks + lb][i] =
                        udf::backends::f32_to_fp16_bits(deterministic_float(seed, 0.8f));
                }
            }
            mgr.register_tier0_block(0, lb, static_cast<std::int32_t>(lb), lb + 1);
        }

        // Evict all eligible cold middle blocks [2..15] while Sink [0,1] + Recent [16..19] stay
        // pinned.
        for (int iter = 0; iter < 14; ++iter) {
            const std::int32_t victim = mgr.select_eviction_victim_block(0, kNumBlocks);
            assert(victim >= 2 && victim <= 15);
            const std::uint32_t vlb = static_cast<std::uint32_t>(victim);
            const void* lk[2] = {orig_k[vlb].data(), orig_k[kNumBlocks + vlb].data()};
            const void* lv[2] = {orig_v[vlb].data(), orig_v[kNumBlocks + vlb].data()};
            assert(mgr.offload_block_from_tier0(0, vlb, lk, lv, 100 + iter).ok());
        }
        // No more victims allowed because [0,1] and [16..19] are all pinned!
        assert(mgr.select_eviction_victim_block(0, kNumBlocks) == -1);
        for (std::uint32_t lb = 0; lb < 2; ++lb) {
            assert(mgr.block_tier(0, lb) == KvResidencyTier::Tier0_Vram);
            assert(mgr.is_block_pinned_in_tier0(0, lb, kNumBlocks));
        }
        for (std::uint32_t lb = 16; lb < 20; ++lb) {
            assert(mgr.block_tier(0, lb) == KvResidencyTier::Tier0_Vram);
            assert(mgr.is_block_pinned_in_tier0(0, lb, kNumBlocks));
        }
        for (std::uint32_t lb = 2; lb <= 15; ++lb) {
            assert(mgr.block_tier(0, lb) == KvResidencyTier::Tier2_Disk);
            assert(!mgr.is_block_pinned_in_tier0(0, lb, kNumBlocks));
        }

        // Verify exact mathematical upper-bound property: S_upper(b) >= true max token dot product!
        std::vector<float> q_heads(4 * 32, 0.0f);
        for (auto& qv : q_heads) {
            qv = deterministic_float(seed, 1.0f);
        }
        for (std::uint32_t lb = 2; lb <= 15; ++lb) {
            for (std::uint32_t l = 0; l < 2; ++l) {
                const float s_upper = mgr.score_block_upper_bound(0, lb, l, q_heads.data(), 4);
                float true_max = -1e30f;
                const auto& kb = orig_k[l * kNumBlocks + lb];
                for (std::uint32_t qh = 0; qh < 4; ++qh) {
                    const std::uint32_t kvh = qh / 2U;
                    const float* qp = q_heads.data() + qh * 32U;
                    for (std::uint32_t t = 0; t < kKvBlockTokens; ++t) {
                        float dot = 0.0f;
                        for (std::uint32_t d = 0; d < 32; ++d) {
                            dot += qp[d] * udf::backends::fp16_bits_to_f32(
                                               kb[t * kKvDim + kvh * 32U + d]);
                        }
                        true_max = std::max(true_max, dot);
                    }
                }
                assert(s_upper + 1e-3f >= true_max);
            }
        }

        // Run 4 decode steps inside AllocationScopeGuard (speculative layer-ahead prefetch!).
        std::vector<std::vector<std::uint16_t>> dst_k(
            cfg.sparse_topk_blocks, std::vector<std::uint16_t>(kVecElems, 0));
        std::vector<std::vector<std::uint16_t>> dst_v(
            cfg.sparse_topk_blocks, std::vector<std::uint16_t>(kVecElems, 0));
        std::vector<void*> dst_k_ptrs(cfg.sparse_topk_blocks);
        std::vector<void*> dst_v_ptrs(cfg.sparse_topk_blocks);
        for (std::uint32_t i = 0; i < cfg.sparse_topk_blocks; ++i) {
            dst_k_ptrs[i] = dst_k[i].data();
            dst_v_ptrs[i] = dst_v[i].data();
        }
        std::vector<std::uint32_t> topk_lbs(cfg.sparse_topk_blocks, 0);

        std::size_t mode_b_allocs = 0;
        {
            AllocationScopeGuard guard;
            for (int step = 0; step < 4; ++step) {
                assert(mgr.submit_mode_b_speculative_prefetch(0, 0).ok());
                for (std::uint32_t l = 0; l < 2; ++l) {
                    std::uint32_t got = 0;
                    assert(mgr.resolve_mode_b_layer(0, l, kNumBlocks, q_heads.data(), 4,
                                                    dst_k_ptrs.data(), dst_v_ptrs.data(),
                                                    topk_lbs.data(), got)
                               .ok());
                    assert(got == cfg.sparse_topk_blocks);
                }
            }
            mode_b_allocs = guard.count();
        }
        const auto tel = mgr.telemetry();
        const std::uint64_t full_scan_bytes =
            4ULL * 2ULL * 14ULL * mgr.disk_slot_bytes(); // 4 steps * 2 layers * 14 middle blocks
        std::cout << "  [Mode B Algo] hit_rate=" << tel.prefetch_hit_rate_pct()
                  << "% disk_read_bytes=" << tel.disk_read_bytes
                  << " (vs full_scan=" << full_scan_bytes << ") step_mallocs=" << mode_b_allocs
                  << "\n";
        assert(mode_b_allocs == 0);
        assert(tel.prefetch_hit_rate_pct() > 50.0);
        assert(tel.disk_read_bytes < full_scan_bytes);
        mgr.reset();
        disk.close_and_cleanup();
        test_support::remove_test_path(dir);
    }

    // Part B: End-to-end MvpEngine Mode B Parity vs Lossless Oracle + 0 Malloc.
    {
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
        cfg.use_qkv_bias = true;

        const std::filesystem::path st_path = tmp_dir / "mode_b_dense.safetensors";
        write_dense_awq_fixture(st_path, cfg);

        {
        SafetensorsWeightLoader loader([](const std::string& p) {
            auto r = udf::pal::open_mapped_file_ro(p);
            if (!r.ok()) {
                return Result<std::unique_ptr<IByteRegion>>(r.status());
            }
            return Result<std::unique_ptr<IByteRegion>>(std::move(r.value()));
        });
        assert(loader.open(st_path.string()).ok());

        // 144-token prompt = 9 blocks. Keep Sink=1 + Recent=2 + TopK=6 -> verifies INT8
        // quantization + cross-layer speculative prefetch parity!
        std::vector<std::int32_t> prompt(144);
        std::vector<std::int32_t> ppos(144);
        std::vector<std::int32_t> pseq(144, 0);
        for (std::uint32_t i = 0; i < 144; ++i) {
            prompt[i] = static_cast<std::int32_t>((i * 11U + 3U) % cfg.vocab_size);
            ppos[i] = static_cast<std::int32_t>(i);
        }
        const std::int32_t last_idx = 143;
        const std::int32_t zero = 0;

        std::vector<float> oracle_logits(cfg.vocab_size, 0.0f);
        {
            udf::backends::CpuSessionOptions opts;
            opts.max_seq_len = 256;
            opts.max_seqs = 1;
            opts.threads_override = 2;
            auto sess = udf::backends::create_cpu_execution_session(opts);
            assert(sess && sess->load_from_safetensors(cfg, loader, 144).ok());
            MvpEngine engine;
            assert(engine.initialize(cfg, sess->model_weights(), sess.get(), 144, 1, 256).ok());

            SamplingParams sp;
            sp.temperature = 0.0f;
            std::int32_t sampled = -1;
            StepBatchInput pin{prompt.data(), ppos.data(), pseq.data(), 144, &last_idx, &zero, 1,
                               nullptr, nullptr};
            StepBatchOutput pout{&sampled, 1};
            assert(engine.step(pin, sp, pout).ok());
            const std::int32_t tok = sampled;
            const std::int32_t dpos = 144;
            StepBatchInput din{&tok, &dpos, &zero, 1, &zero, &zero, 1, nullptr, nullptr};
            StepBatchOutput dout{&sampled, 1};
            assert(engine.step(din, sp, dout).ok());
            assert(sess->copy_last_step_logits(oracle_logits.data(), cfg.vocab_size).ok());
        }

        auto verify_mode_b_e2e = [&](const char* label, const std::string& cache_subdir,
                                     auto&& make_session_fn) {
            const std::filesystem::path dir = tmp_dir / cache_subdir;
            assert(test_support::reset_empty_dir(dir));
            {
            auto sess = make_session_fn(dir.string());
            assert(sess && sess->load_from_safetensors(cfg, loader, 144).ok());
            MvpEngine engine;
            assert(engine.initialize(cfg, sess->model_weights(), sess.get(), 144, 1, 256).ok());

            SamplingParams sp;
            sp.temperature = 0.0f;
            std::int32_t sampled = -1;
            StepBatchInput pin{prompt.data(), ppos.data(), pseq.data(), 144, &last_idx, &zero, 1,
                               nullptr, nullptr};
            StepBatchOutput pout{&sampled, 1};
            assert(engine.step(pin, sp, pout).ok());
            // Swap middle blocks [1..6] out to INT8 Tier-2 Disk!
            assert(sess->swap_out_kv_blocks(0, 1, 7).ok());

            std::vector<float> got_logits(cfg.vocab_size, 0.0f);
            std::size_t allocs = 0;
            std::uint64_t disk_after_step0 = 0;
            {
                AllocationScopeGuard guard;
                for (int step = 0; step < 3; ++step) {
                    const std::int32_t tok = sampled;
                    const std::int32_t dpos = static_cast<std::int32_t>(144 + step);
                    StepBatchInput din{&tok, &dpos, &zero, 1, &zero, &zero, 1, nullptr, nullptr};
                    StepBatchOutput dout{&sampled, 1};
                    assert(engine.step(din, sp, dout).ok());
                    if (step == 0) {
                        assert(sess->copy_last_step_logits(got_logits.data(), cfg.vocab_size).ok());
                        disk_after_step0 = sess->arena_telemetry().kv_disk_read_bytes;
                    }
                }
                allocs = guard.count();
            }
            const double cos_sim = cosine_similarity(got_logits, oracle_logits);
            const auto tel = sess->arena_telemetry();
            std::cout << "  [" << label << " Mode B E2E] cos_sim=" << cos_sim
                      << " prefetch_hit_rate=" << tel.kv_prefetch_hit_rate_pct << "%"
                      << " vram_stage_hits=" << tel.kv_vram_stage_hits
                      << " swaps_out=" << tel.kv_tier_swaps_out
                      << " disk_read_bytes=" << tel.kv_disk_read_bytes
                      << " (step0=" << disk_after_step0 << ")"
                      << " step_mallocs=" << allocs << "\n";
            assert(allocs == 0);
            assert(cos_sim > 0.99);
            assert(tel.kv_tier_swaps_out >= 1);
            assert(tel.kv_prefetch_hit_rate_pct > 0.0);
            assert(tel.kv_vram_stage_hits > 0);
            assert(tel.kv_disk_read_bytes > 0);
            // Warm Tier-0 Staging LRU must prevent redundant SSD reads on steps 1 & 2!
            assert(tel.kv_disk_read_bytes == disk_after_step0);
            }
            test_support::remove_test_path(dir);
        };

        verify_mode_b_e2e("CPU", "kv_mode_b_e2e_cpu", [&](const std::string& dir) {
            udf::backends::CpuSessionOptions opts;
            opts.max_seq_len = 256;
            opts.max_seqs = 1;
            opts.threads_override = 2;
            opts.kv_tier.kv_cache_dir = dir;
            opts.kv_tier.ram_kv_budget_bytes = 1;
            opts.kv_tier.require_direct_io = false;
            opts.kv_tier.disk_policy_override = 0;
            opts.kv_tier.kv_sparse_offload = KvSparseOffloadMode::Int8;
            opts.kv_tier.kv_sparse_topk = 6;
            opts.kv_tier.sink_blocks = 1;
            opts.kv_tier.recent_window_blocks = 2;
            return udf::backends::create_cpu_execution_session(opts);
        });

        if (udf::backends::is_cuda_device_available()) {
            verify_mode_b_e2e("CUDA", "kv_mode_b_e2e_cuda", [&](const std::string& dir) {
                udf::backends::CudaSessionOptions opts;
                opts.max_seq_len = 256;
                opts.max_seqs = 1;
                opts.kv_tier.kv_cache_dir = dir;
                opts.kv_tier.ram_kv_budget_bytes = 1;
                opts.kv_tier.require_direct_io = false;
                opts.kv_tier.disk_policy_override = 0;
                opts.kv_tier.kv_sparse_offload = KvSparseOffloadMode::Int8;
                opts.kv_tier.kv_sparse_topk = 6;
                opts.kv_tier.sink_blocks = 1;
                opts.kv_tier.recent_window_blocks = 2;
                return udf::backends::create_cuda_execution_session(opts);
            });
        } else {
            std::cout << "  [SKIP] CUDA Mode B E2E test (no CUDA device)\n";
        }

        if (udf::backends::is_metal_device_available()) {
            verify_mode_b_e2e("Metal", "kv_mode_b_e2e_metal", [&](const std::string& dir) {
                udf::backends::MetalSessionOptions opts;
                opts.max_seq_len = 256;
                opts.max_seqs = 1;
                opts.kv_tier.kv_cache_dir = dir;
                opts.kv_tier.ram_kv_budget_bytes = 1;
                opts.kv_tier.require_direct_io = false;
                opts.kv_tier.disk_policy_override = 0;
                opts.kv_tier.kv_sparse_offload = KvSparseOffloadMode::Int8;
                opts.kv_tier.kv_sparse_topk = 6;
                opts.kv_tier.sink_blocks = 1;
                opts.kv_tier.recent_window_blocks = 2;
                return udf::backends::create_metal_execution_session(opts);
            });
        } else {
            std::cout << "  [SKIP] Metal Mode B E2E test (no Metal device)\n";
        }
        }
        test_support::remove_test_path(st_path);
    }

    std::cout << "[PASS] test_mode_b_sparse_prefetch_and_sink_protection\n";
}

// -----------------------------------------------------------------------------
// 5. HDD Rotational Policy Isolation & Sequential Snapshot Cost Model
// -----------------------------------------------------------------------------
void test_hdd_isolation_and_snapshot_cost_model(const std::filesystem::path& tmp_dir) {
    using namespace udf::core;

    const std::filesystem::path hdd_dir = tmp_dir / "hdd_sim";
    assert(test_support::reset_empty_dir(hdd_dir));
    udf::backends::PalKvDiskAdapter disk;
    assert(disk.open_for_directory(hdd_dir.string(), false, 1 /*SequentialSnapshotOnly*/).ok());
    assert(disk.disk_tier_policy() == TierPolicy::SequentialSnapshotOnly);

    KvTierManager mgr;
    KvTierConfig cfg;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.max_seqs = 1;
    cfg.max_blocks_per_seq = 16;
    cfg.elem_bytes = sizeof(std::uint16_t);
    cfg.tier0_capacity_blocks = 4;
    cfg.ram_kv_budget_bytes = 1; // force any offload to attempt Disk
    cfg.sparse_mode = KvSparseOffloadMode::Int8;
    cfg.sparse_topk_blocks = 2;
    cfg.sink_blocks = 1;
    cfg.recent_window_blocks = 1;
    cfg.disk_tier_policy = TierPolicy::SequentialSnapshotOnly;
    assert(mgr.initialize(cfg, &disk).ok());

    const std::size_t half_bytes = mgr.raw_k_or_v_block_bytes();
    std::vector<std::uint8_t> raw_k(half_bytes, 3), raw_v(half_bytes, 4);
    const void* lk[2] = {raw_k.data(), raw_k.data()};
    const void* lv[2] = {raw_v.data(), raw_v.data()};

    // Random Block=16 paging MUST be hard-rejected on rotational HDD!
    mgr.register_tier0_block(0, 2, 2, 10);
    auto st_offload = mgr.offload_block_from_tier0(0, 2, lk, lv, 11);
    assert(!st_offload.ok() && st_offload.code() == StatusCode::NotSupported);

    const std::uint32_t lb = 2;
    auto st_prefetch_a = mgr.submit_layer_restore_prefetch(0, 0, &lb, 1, 0);
    assert(!st_prefetch_a.ok() && st_prefetch_a.code() == StatusCode::NotSupported);

    auto st_prefetch_b = mgr.submit_mode_b_speculative_prefetch(0, 0);
    assert(!st_prefetch_b.ok() && st_prefetch_b.code() == StatusCode::NotSupported);

    // Reject snapshots smaller than 4 MiB in cost model (even if sequential IO pads to >= 4 MiB).
    {
        SnapshotCostInput small_in;
        small_in.prefix_tokens = 128;
        small_in.prefix_kv_bytes = 1024ULL * 1024ULL;
        small_in.disk_seq_read_mbps = 160.0;
        small_in.measured_prefill_tps = 160.0;
        small_in.tier_policy = TierPolicy::SequentialSnapshotOnly;
        const auto small_dec = evaluate_snapshot_restore_cost(small_in);
        assert(!small_dec.meets_min_archive_size);
        assert(small_dec.action == SnapshotAction::RecomputePrefill);
    }

    // >= 4 MiB contiguous sequential prefix snapshot MUST succeed bit-exact!
    constexpr std::size_t kSnapBytes = 4ULL * 1024ULL * 1024ULL;
    void* snap_wr = alloc_4k_aligned(kSnapBytes);
    void* snap_rd = alloc_4k_aligned(kSnapBytes);
    assert(snap_wr != nullptr && snap_rd != nullptr);
    auto* wr_u8 = static_cast<std::uint8_t*>(snap_wr);
    for (std::size_t i = 0; i < kSnapBytes; ++i) {
        wr_u8[i] = static_cast<std::uint8_t>((i * 29ULL + 7ULL) & 0xFFU);
    }
    std::memset(snap_rd, 0, kSnapBytes);
    assert(mgr.write_sequential_snapshot(snap_wr, kSnapBytes, 0).ok());
    assert(mgr.read_sequential_snapshot(snap_rd, kSnapBytes, 0).ok());
    assert(std::memcmp(snap_wr, snap_rd, kSnapBytes) == 0);
    free_4k_aligned(snap_wr);
    free_4k_aligned(snap_rd);

    // Cost model verification:
    // Case 1: 2K short prefix on fast RTX 3090 -> RecomputePrefill!
    {
        SnapshotCostInput in;
        in.prefix_tokens = 2048;
        in.prefix_kv_bytes = 256ULL * 1024ULL * 1024ULL; // 256 MiB
        in.disk_seq_read_mbps = 140.0;
        in.h2d_pinned_gbps = 12.0;
        in.open_seek_latency_ms = 10.0;
        in.measured_prefill_tps = 12000.0;
        in.tier_policy = TierPolicy::SequentialSnapshotOnly;
        const auto dec = evaluate_snapshot_restore_cost(in);
        std::cout << "  [HDD Cost 3090 2K] action=" << snapshot_action_name(dec.action)
                  << " t_restore=" << dec.t_restore_ms << "ms t_recompute=" << dec.t_recompute_ms
                  << "ms\n";
        assert(dec.meets_min_archive_size);
        assert(dec.action == SnapshotAction::RecomputePrefill);
    }
    // Case 2: 64K long prefix on slower CPU -> RestoreSnapshot!
    {
        SnapshotCostInput in;
        in.prefix_tokens = 65536;
        in.prefix_kv_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL; // 2 GiB
        in.disk_seq_read_mbps = 160.0;
        in.h2d_pinned_gbps = 0.0; // Unified / host CPU
        in.open_seek_latency_ms = 10.0;
        in.measured_prefill_tps = 160.0;
        in.tier_policy = TierPolicy::SequentialSnapshotOnly;
        const auto dec = evaluate_snapshot_restore_cost(in);
        std::cout << "  [HDD Cost CPU 64K] action=" << snapshot_action_name(dec.action)
                  << " t_restore=" << dec.t_restore_ms << "ms t_recompute=" << dec.t_recompute_ms
                  << "ms\n";
        assert(dec.meets_min_archive_size);
        assert(dec.action == SnapshotAction::RestoreSnapshot);
    }

    mgr.reset();
    disk.close_and_cleanup();
    test_support::remove_test_path(hdd_dir);
    std::cout << "[PASS] test_hdd_isolation_and_snapshot_cost_model\n";
}

void test_q8_hiradix_global_roundtrip(const std::filesystem::path& tmp_dir) {
    using namespace udf::core;
    const std::filesystem::path dir = tmp_dir / "q8_hiradix_global";
    assert(test_support::reset_empty_dir(dir));
    udf::backends::PalKvDiskAdapter disk;
    assert(disk.open_for_directory(dir.string(), false, 0 /*HotKvAllowed*/).ok());

    KvTierConfig cfg;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.block_size = kKvBlockTokens;
    cfg.max_seqs = 1;
    cfg.max_blocks_per_seq = 8;
    cfg.elem_bytes = sizeof(std::uint16_t);
    cfg.kv_quant = KvCacheQuant::Q8_0;
    cfg.global_ids = true;
    cfg.tier0_capacity_blocks = 8;
    const std::size_t half = kv_block_half_bytes(cfg.block_size, cfg.num_kv_heads,
                                                 cfg.head_dim, cfg.elem_bytes,
                                                 KvCacheQuant::Q8_0);
    const std::size_t disk_slot =
        ((2 * half + KvTierManager::kDiskAlignBytes - 1) /
         KvTierManager::kDiskAlignBytes) *
        KvTierManager::kDiskAlignBytes;
    cfg.ram_kv_budget_bytes = 2ULL * cfg.num_layers * disk_slot;

    KvTierManager mgr;
    assert(mgr.initialize(cfg, &disk).ok());
    assert(mgr.raw_k_or_v_block_bytes() == half);
    std::vector<std::uint8_t> k(cfg.num_layers * half), v(cfg.num_layers * half);
    for (std::size_t i = 0; i < k.size(); ++i) {
        k[i] = static_cast<std::uint8_t>((i * 37 + 11) & 0xFF);
        v[i] = static_cast<std::uint8_t>((i * 53 + 7) & 0xFF);
    }
    std::vector<const void*> kp(cfg.num_layers), vp(cfg.num_layers);
    std::vector<void*> okp(cfg.num_layers), ovp(cfg.num_layers);
    std::vector<std::uint8_t> out_k(cfg.num_layers * half), out_v(cfg.num_layers * half);
    for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
        kp[l] = k.data() + l * half;
        vp[l] = v.data() + l * half;
        okp[l] = out_k.data() + l * half;
        ovp[l] = out_v.data() + l * half;
    }
    // Fill Tier-1 RAM (2 slots), then the third demotion spills the oldest to Tier-2.
    for (std::uint32_t uid = 0; uid < 3; ++uid) {
        mgr.register_tier0_block_global(uid, static_cast<std::int32_t>(uid), 10 + uid);
        assert(mgr.offload_block_global(uid, kp.data(), vp.data(), 20 + uid).ok());
    }
    assert(mgr.block_tier_global(0) == KvResidencyTier::Tier2_Disk);
    assert(mgr.block_tier_global(1) == KvResidencyTier::Tier1_Ram);
    assert(mgr.block_tier_global(2) == KvResidencyTier::Tier1_Ram);
    // Restore both RAM and NVMe blocks and compare byte-exact.
    for (std::uint32_t uid = 0; uid < 3; ++uid) {
        std::fill(out_k.begin(), out_k.end(), 0);
        std::fill(out_v.begin(), out_v.end(), 0);
        assert(mgr.restore_block_global(uid, okp.data(), ovp.data()).ok());
        assert(out_k == k && out_v == v);
        mgr.register_tier0_block_global(uid, static_cast<std::int32_t>(uid), 30 + uid);
        assert(mgr.block_tier_global(uid) == KvResidencyTier::Tier0_Vram);
    }
    auto tel = mgr.telemetry();
    assert(tel.hiradix_ram_promotions >= 2);
    assert(tel.hiradix_disk_promotions >= 1);
    for (std::uint32_t uid = 0; uid < 3; ++uid) {
        mgr.release_block_global(uid);
        assert(mgr.block_tier_global(uid) == KvResidencyTier::Unallocated);
    }
    mgr.reset();
    disk.close_and_cleanup();
    test_support::remove_test_path(dir);
    std::cout << "[PASS] test_q8_hiradix_global_roundtrip\n";
}

void test_q8_hiradix_batch_roundtrip(const std::filesystem::path& tmp_dir) {
    using namespace udf::core;
    const std::filesystem::path dir = tmp_dir / "q8_hiradix_batch";
    assert(test_support::reset_empty_dir(dir));
    udf::backends::PalKvDiskAdapter disk;
    assert(disk.open_for_directory(dir.string(), false, 0 /*HotKvAllowed*/).ok());

    KvTierConfig cfg;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.block_size = kKvBlockTokens;
    cfg.max_seqs = 1;
    cfg.max_blocks_per_seq = 8;
    cfg.elem_bytes = sizeof(std::uint16_t);
    cfg.kv_quant = KvCacheQuant::Q8_0;
    cfg.global_ids = true;
    cfg.tier0_capacity_blocks = 8;
    const std::size_t half = kv_block_half_bytes(cfg.block_size, cfg.num_kv_heads,
                                                 cfg.head_dim, cfg.elem_bytes,
                                                 KvCacheQuant::Q8_0);
    const std::size_t disk_slot =
        ((2 * half + KvTierManager::kDiskAlignBytes - 1) /
         KvTierManager::kDiskAlignBytes) *
        KvTierManager::kDiskAlignBytes;
    // Two RAM slots, so a 4-block batch spills the two oldest to NVMe.
    cfg.ram_kv_budget_bytes = 2ULL * cfg.num_layers * disk_slot;
    KvTierManager mgr;
    assert(mgr.initialize(cfg, &disk).ok());
    assert(mgr.raw_k_or_v_block_bytes() == half);

    constexpr std::uint32_t kBlocks = 4;
    std::vector<std::vector<std::uint8_t>> ks(kBlocks), vs(kBlocks);
    for (std::uint32_t u = 0; u < kBlocks; ++u) {
        ks[u].resize(cfg.num_layers * half);
        vs[u].resize(cfg.num_layers * half);
        for (std::size_t i = 0; i < ks[u].size(); ++i) {
            ks[u][i] = static_cast<std::uint8_t>((i * 37 + 11 + u * 17) & 0xFF);
            vs[u][i] = static_cast<std::uint8_t>((i * 53 + 7 + u * 29) & 0xFF);
        }
        mgr.register_tier0_block_global(u, static_cast<std::int32_t>(u), 10 + u);
    }
    for (std::uint32_t u = 0; u < kBlocks; ++u) {
        for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
            std::uint8_t* dst = mgr.offload_global_stage_ptr(u, l);
            assert(dst != nullptr);
            std::memcpy(dst, ks[u].data() + l * half, half);
            std::memcpy(dst + half, vs[u].data() + l * half, half);
        }
    }
    const std::uint32_t uids[kBlocks] = {0, 1, 2, 3};
    assert(mgr.offload_blocks_global_batch(uids, kBlocks, 50).ok());
    auto tel_mid = mgr.telemetry();
    assert(tel_mid.tier1_ram_blocks == 2U);
    assert(tel_mid.tier2_disk_blocks == 2U);
    assert(tel_mid.disk_write_bytes > 0U);
    // Restore in two batches of two; both RAM and NVMe blocks must be byte-exact.
    for (std::uint32_t base = 0; base < kBlocks; base += 2) {
        const std::uint32_t ids[2] = {base, base + 1};
        assert(mgr.restore_blocks_global_batch(ids, 2).ok());
        for (std::uint32_t i = 0; i < 2; ++i) {
            const std::uint32_t u = base + i;
            for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
                const std::uint8_t* src = mgr.restored_global_layer_ptr(i, l);
                assert(src != nullptr);
                assert(std::memcmp(src, ks[u].data() + l * half, half) == 0);
                assert(std::memcmp(src + half, vs[u].data() + l * half, half) == 0);
            }
            mgr.register_tier0_block_global(u, static_cast<std::int32_t>(u), 60 + u);
            assert(mgr.block_tier_global(u) == KvResidencyTier::Tier0_Vram);
        }
    }
    auto tel = mgr.telemetry();
    assert(tel.hiradix_ram_promotions + tel.hiradix_disk_promotions == kBlocks);
    assert(tel.hiradix_disk_promotions >= 1U);
    for (std::uint32_t u = 0; u < kBlocks; ++u) {
        mgr.release_block_global(u);
        assert(mgr.block_tier_global(u) == KvResidencyTier::Unallocated);
    }
    mgr.reset();
    disk.close_and_cleanup();
    test_support::remove_test_path(dir);
    std::cout << "[PASS] test_q8_hiradix_batch_roundtrip\n";
}

} // namespace

int main() {
    test_support::ScopedTempDir tmp_guard("weft_test_kv_tiering");
    assert(tmp_guard.ok());
    assert(test_support::reset_empty_dir(tmp_guard.path()));
    const std::filesystem::path tmp_dir = tmp_guard.path();

    test_pal_batch_async_qd16(tmp_dir);
    test_mode_a_lossless_roundtrip(tmp_dir);
    test_arena_expert_kv_closed_loop_zero_alloc(tmp_dir);
    test_mode_b_sparse_prefetch_and_sink_protection(tmp_dir);
    test_hdd_isolation_and_snapshot_cost_model(tmp_dir);
    test_q8_hiradix_global_roundtrip(tmp_dir);
    test_q8_hiradix_batch_roundtrip(tmp_dir);

    std::cout << "ALL test_kv_tiering checks PASSED.\n";
    return 0;
}
