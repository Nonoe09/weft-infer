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
#include "udf/core/forward_graph.hpp"
#include "udf/core/hetero_planner.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/core/vram_arena.hpp"
#include "udf/pal/mapped_file.hpp"

namespace {
thread_local bool t_track_allocs = false;
std::atomic<std::size_t> g_tracked_alloc_count{0};
const void* g_self_fbase = nullptr;

struct AllocationScopeGuard {
    AllocationScopeGuard() {
#if defined(__unix__) || defined(__APPLE__)
        if (!g_self_fbase) {
            Dl_info info{};
            if (::dladdr(reinterpret_cast<const void*>(&g_tracked_alloc_count), &info) != 0) {
                g_self_fbase = info.dli_fbase;
            }
        }
#endif
        g_tracked_alloc_count.store(0, std::memory_order_relaxed);
        t_track_allocs = true;
    }
    ~AllocationScopeGuard() { t_track_allocs = false; }
    std::size_t count() const noexcept {
        return g_tracked_alloc_count.load(std::memory_order_relaxed);
    }
};
} // namespace

void* operator new(std::size_t sz) {
    if (t_track_allocs) {
#if defined(__unix__) || defined(__APPLE__)
        Dl_info info{};
        if (::dladdr(__builtin_return_address(0), &info) != 0 && info.dli_fbase == g_self_fbase) {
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

struct TensorEntry {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> bytes;
};

class FixtureWriter {
public:
    void add_f32(const std::string& name,
                 const std::vector<std::uint64_t>& shape,
                 const std::vector<float>& vals) {
        TensorEntry e;
        e.name = name;
        e.dtype = "F32";
        e.shape = shape;
        e.bytes.resize(vals.size() * sizeof(float));
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries_.push_back(std::move(e));
    }
    void add_f16(const std::string& name,
                 const std::vector<std::uint64_t>& shape,
                 const std::vector<std::uint16_t>& vals) {
        TensorEntry e;
        e.name = name;
        e.dtype = "F16";
        e.shape = shape;
        e.bytes.resize(vals.size() * sizeof(std::uint16_t));
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries_.push_back(std::move(e));
    }
    void add_i32(const std::string& name,
                 const std::vector<std::uint64_t>& shape,
                 const std::vector<std::int32_t>& vals) {
        TensorEntry e;
        e.name = name;
        e.dtype = "I32";
        e.shape = shape;
        e.bytes.resize(vals.size() * sizeof(std::int32_t));
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries_.push_back(std::move(e));
    }
    void write_file(const std::filesystem::path& path) const {
        std::ostringstream hdr;
        hdr << "{";
        std::uint64_t offset = 0;
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (i > 0) {
                hdr << ",";
            }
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

void test_hetero_planner() {
    using namespace udf::core;

    // 1. Unified memory (Apple Silicon) automatically disables CPU cold-expert offload.
    {
        HeteroPlannerInput in;
        in.memory_arch = MemoryArchitecture::Unified;
        in.model_arch = ModelArchKind::SparseMoE;
        in.policy = HeteroModePolicy::Auto;
        in.effective_vram_budget_bytes = 512ULL * 1024ULL * 1024ULL;
        in.resident_skeleton_bytes = 64ULL * 1024ULL * 1024ULL;
        in.required_kv_bytes = 16ULL * 1024ULL * 1024ULL;
        in.kv_block_bytes = 64ULL * 1024ULL;
        in.expert_slot_bytes = 2ULL * 1024ULL * 1024ULL;
        in.total_moe_experts = 64;
        in.crossover_batch_size = 4;

        auto res = HeteroPlan::build(in);
        assert(res.ok());
        assert(!res.value().cpu_cold_expert_offload);
        assert(res.value().full_gpu_resident);
        assert(res.value().select_step_track(1, false) == HeteroStepTrack::FullGpuResident);
    }

    // 2. Discrete SparseMoE fitting 100% in VRAM stays full GPU resident (CUDA Graph fast path).
    {
        HeteroPlannerInput in;
        in.memory_arch = MemoryArchitecture::Discrete;
        in.model_arch = ModelArchKind::SparseMoE;
        in.policy = HeteroModePolicy::Auto;
        in.effective_vram_budget_bytes = 512ULL * 1024ULL * 1024ULL;
        in.resident_skeleton_bytes = 64ULL * 1024ULL * 1024ULL;
        in.required_kv_bytes = 8ULL * 1024ULL * 1024ULL;
        in.kv_block_bytes = 64ULL * 1024ULL;
        in.expert_slot_bytes = 900ULL * 1024ULL;
        in.total_moe_experts = 32;
        in.crossover_batch_size = 4;

        auto res = HeteroPlan::build(in);
        assert(res.ok());
        assert(res.value().arena_page_bytes == 1024ULL * 1024ULL); // aligned up to 256 KiB
        assert(!res.value().cpu_cold_expert_offload);
        assert(res.value().full_gpu_resident);
    }

    // 3. Discrete SparseMoE spilling under tight budget enables dual-track routing.
    {
        HeteroPlannerInput in;
        in.memory_arch = MemoryArchitecture::Discrete;
        in.model_arch = ModelArchKind::SparseMoE;
        in.policy = HeteroModePolicy::Auto;
        in.resident_skeleton_bytes = 10ULL * 1024ULL * 1024ULL;
        in.required_kv_bytes = 2ULL * 1024ULL * 1024ULL;
        in.kv_block_bytes = 64ULL * 1024ULL;
        in.expert_slot_bytes = 900ULL * 1024ULL; // rounds to 1 MiB page
        in.total_moe_experts = 32;
        in.crossover_batch_size = 4;
        // Budget = 10 MiB skeleton + 2 MiB KV + 2 MiB TrackB + 8 MiB hot experts = 22 MiB.
        in.effective_vram_budget_bytes = 22ULL * 1024ULL * 1024ULL;

        auto res = HeteroPlan::build(in);
        assert(res.ok());
        const auto& p = res.value();
        assert(p.cpu_cold_expert_offload);
        assert(!p.full_gpu_resident);
        assert(p.arena_page_bytes == 1024ULL * 1024ULL);
        assert(p.min_kv_pages == 2U);
        assert(p.trackb_staging_pages == 2U);
        assert(p.hot_expert_slots == 8U);
        assert(p.arena_pages == 10U);

        assert(p.select_step_track(1, false) == HeteroStepTrack::TrackA_CpuInPlace);
        assert(p.select_step_track(3, false) == HeteroStepTrack::TrackA_CpuInPlace);
        assert(p.select_step_track(4, false) == HeteroStepTrack::TrackB_DoubleBufDma);
        assert(p.select_step_track(16, false) == HeteroStepTrack::TrackB_DoubleBufDma);
        assert(p.select_step_track(1, true) == HeteroStepTrack::FullGpuResident);

        in.policy = HeteroModePolicy::PcieOnly;
        auto pcie = HeteroPlan::build(in);
        assert(pcie.ok());
        assert(pcie.value().select_step_track(1, false) == HeteroStepTrack::TrackB_DoubleBufDma);

        in.policy = HeteroModePolicy::CpuCold;
        auto cpuc = HeteroPlan::build(in);
        assert(cpuc.ok());
        assert(cpuc.value().trackb_staging_pages == 0U);
        assert(cpuc.value().hot_expert_slots == 10U);
        assert(cpuc.value().select_step_track(8, false) == HeteroStepTrack::TrackA_CpuInPlace);
    }

    assert(parse_hetero_mode_string("auto").value() == HeteroModePolicy::Auto);
    assert(parse_hetero_mode_string("cpu_cold").value() == HeteroModePolicy::CpuCold);
    assert(parse_hetero_mode_string("pcie_only").value() == HeteroModePolicy::PcieOnly);
    assert(!parse_hetero_mode_string("invalid_mode").ok());

    std::cout << "[PASS] test_hetero_planner\n";
}

void test_single_copy_expert_blob_equivalence() {
    using namespace udf::core;
    using namespace udf::backends;

    const std::uint32_t H = 256;
    const std::uint32_t I = 256;
    const std::uint32_t G = 128;
    const auto layout = ExpertBlobLayout::compute(H, I, G, QuantZeroMode::AsymmetricPerGroup);

    std::vector<std::uint8_t> raw_buf(layout.total_bytes + 256ULL, 0U);
    auto* blob = reinterpret_cast<std::uint8_t*>(
        (reinterpret_cast<std::uintptr_t>(raw_buf.data()) + 255ULL) & ~255ULL);

    std::uint64_t seed = 918273645ULL;
    auto fill_proj = [&](std::uint32_t in_f, std::uint32_t out_f, std::size_t w_off,
                         std::size_t s_off, std::size_t qz_off, std::vector<float>& oracle_w) {
        const std::uint32_t ng = in_f / G;
        oracle_w.resize(static_cast<std::size_t>(out_f) * in_f);
        auto* w_dst = blob + w_off;
        auto* s_dst = reinterpret_cast<std::uint16_t*>(blob + s_off);
        auto* qz_dst = blob + qz_off;
        for (std::uint32_t n = 0; n < out_f; ++n) {
            for (std::uint32_t g = 0; g < ng; ++g) {
                const float sc = 0.02f + std::abs(deterministic_float(seed, 0.05f));
                const std::uint8_t zp = static_cast<std::uint8_t>(4U + (deterministic_nibble(seed) % 8U));
                const std::uint16_t sc_h = f32_to_fp16_bits(sc);
                const float sc_q = fp16_bits_to_f32(sc_h);
                s_dst[static_cast<std::size_t>(n) * ng + g] = sc_h;
                qz_dst[static_cast<std::size_t>(n) * ng + g] = zp;
                for (std::uint32_t k0 = 0; k0 < G; k0 += 2U) {
                    const std::uint32_t col = g * G + k0;
                    const std::uint8_t q0 = deterministic_nibble(seed);
                    const std::uint8_t q1 = deterministic_nibble(seed);
                    w_dst[static_cast<std::size_t>(n) * (in_f / 2U) + (col / 2U)] =
                        static_cast<std::uint8_t>((q1 << 4) | q0);
                    oracle_w[static_cast<std::size_t>(n) * in_f + col] =
                        (static_cast<float>(q0) - static_cast<float>(zp)) * sc_q;
                    oracle_w[static_cast<std::size_t>(n) * in_f + col + 1U] =
                        (static_cast<float>(q1) - static_cast<float>(zp)) * sc_q;
                }
            }
        }
    };

    std::vector<float> gw_f, uw_f, dw_f;
    fill_proj(H, I, layout.gate_w_off, layout.gate_s_off, layout.gate_qz_off, gw_f);
    fill_proj(H, I, layout.up_w_off, layout.up_s_off, layout.up_qz_off, uw_f);
    fill_proj(I, H, layout.down_w_off, layout.down_s_off, layout.down_qz_off, dw_f);

    const std::uint32_t B = 2;
    std::vector<std::uint16_t> x_f16(static_cast<std::size_t>(B) * H);
    std::vector<float> x_f32(static_cast<std::size_t>(B) * H);
    for (std::size_t i = 0; i < x_f16.size(); ++i) {
        x_f16[i] = f32_to_fp16_bits(deterministic_float(seed, 0.75f));
        x_f32[i] = fp16_bits_to_f32(x_f16[i]);
    }

    CpuColdExpertRunner runner;
    assert(runner.initialize(4, H, I, 2, G, "", 2).ok());
    std::vector<CpuColdSlotSpec> slots = {
        {0, 0.7f, blob},
        {1, 0.35f, blob},
    };
    std::vector<std::uint16_t> out_f16(static_cast<std::size_t>(B) * H, 0);

    std::size_t eval_allocs = 0;
    {
        AllocationScopeGuard guard;
        runner.evaluate_cold_experts_f16(x_f16.data(), B, slots.data(),
                                         static_cast<std::uint32_t>(slots.size()), layout,
                                         out_f16.data());
        eval_allocs = guard.count();
    }
    assert(eval_allocs == 0);

    std::vector<float> actual_f32(static_cast<std::size_t>(B) * H);
    std::vector<float> oracle_f32(static_cast<std::size_t>(B) * H, 0.0f);
    for (std::uint32_t b = 0; b < B; ++b) {
        std::vector<float> h_silu(I, 0.0f);
        for (std::uint32_t i = 0; i < I; ++i) {
            float gs = 0.0f, us = 0.0f;
            for (std::uint32_t k = 0; k < H; ++k) {
                gs += x_f32[b * H + k] * gw_f[i * H + k];
                us += x_f32[b * H + k] * uw_f[i * H + k];
            }
            const float sig = 1.0f / (1.0f + std::exp(-gs));
            h_silu[i] = (gs * sig) * us;
        }
        const float w = slots[b].weight;
        for (std::uint32_t c = 0; c < H; ++c) {
            float ds = 0.0f;
            for (std::uint32_t i = 0; i < I; ++i) {
                ds += h_silu[i] * dw_f[c * I + i];
            }
            oracle_f32[b * H + c] = w * ds;
            actual_f32[b * H + c] = fp16_bits_to_f32(out_f16[b * H + c]);
        }
    }

    const double cos = cosine_similarity(actual_f32, oracle_f32);
    assert(cos > 0.999);
    std::cout << "[PASS] test_single_copy_expert_blob_equivalence (cos_sim=" << cos
              << ", allocs=0)\n";
}

void test_25pct_vram_moe_dual_track_parity_and_zero_alloc() {
    if (!udf::backends::is_cuda_device_available()) {
        std::cout << "[SKIP] test_25pct_vram_moe_dual_track_parity_and_zero_alloc (no CUDA GPU device)\n";
        return;
    }

    const auto tmp_dir = std::filesystem::temp_directory_path() / "weft_test_hetero_dual_track";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    const auto st_path = tmp_dir / "model.safetensors";

    udf::core::ModelConfig cfg;
    cfg.arch = udf::core::ModelArchKind::SparseMoE;
    cfg.quant_zero_mode = udf::core::QuantZeroMode::AsymmetricPerGroup;
    cfg.hidden_size = 512;
    cfg.intermediate_size = 512;
    cfg.moe_intermediate_size = 512;
    cfg.shared_expert_intermediate_size = 512;
    cfg.num_experts = 16;
    cfg.num_experts_per_tok = 2;
    cfg.norm_topk_prob = true;
    cfg.num_attention_heads = 8;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 64;
    cfg.num_hidden_layers = 4;
    cfg.vocab_size = 64;
    cfg.max_position_embeddings = 128;
    cfg.group_size = 128;
    cfg.use_qkv_bias = true;
    cfg.tie_word_embeddings = false;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;

    FixtureWriter fw;
    std::uint64_t seed = 20261211ULL;
    {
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
            v = 0.9f + deterministic_float(seed, 0.2f);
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
            add_awq_linear(fw, lp + ".self_attn.q_proj", cfg.hidden_size, q_dim, cfg.group_size,
                           true, seed);
            add_awq_linear(fw, lp + ".self_attn.k_proj", cfg.hidden_size, kv_dim, cfg.group_size,
                           true, seed);
            add_awq_linear(fw, lp + ".self_attn.v_proj", cfg.hidden_size, kv_dim, cfg.group_size,
                           true, seed);
            add_awq_linear(fw, lp + ".self_attn.o_proj", q_dim, cfg.hidden_size, cfg.group_size,
                           false, seed);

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
        fw.write_file(st_path);
    }

    udf::core::SafetensorsWeightLoader loader([](const std::string& p) {
        auto r = udf::pal::open_mapped_file_ro(p);
        if (!r.ok()) {
            return udf::core::Result<std::unique_ptr<udf::core::IByteRegion>>(r.status());
        }
        return udf::core::Result<std::unique_ptr<udf::core::IByteRegion>>(std::move(r.value()));
    });
    assert(loader.open(st_path.string()).ok());

    const std::uint32_t max_batch = 16;
    const std::uint32_t max_seqs = 1;
    const std::uint32_t max_seq_len = 64;
    const std::vector<std::int32_t> prompt = {3, 17, 29, 41}; // length = 4 == default B_cross!

    auto run_sequence = [&](std::uint64_t vram_budget,
                            udf::core::HeteroModePolicy policy,
                            std::vector<float>& prefill_logits,
                            std::vector<std::vector<float>>& decode_logits,
                            std::vector<std::int32_t>& generated_tokens,
                            udf::backends::ArenaTelemetry& prefill_tel,
                            udf::backends::ArenaTelemetry& decode_tel,
                            std::uint64_t& alloc_bytes_out,
                            std::size_t& step_allocs_out) {
        udf::backends::CudaSessionOptions opts;
        opts.max_seq_len = max_seq_len;
        opts.max_seqs = max_seqs;
        opts.enable_cuda_graphs = true;
        opts.fuse_qkv_gate_up = true;
        opts.vram_budget_bytes = vram_budget;
        opts.hetero_mode = policy;
        opts.cpu_threads_override = 4;

        auto sess = udf::backends::create_cuda_execution_session(opts);
        assert(sess != nullptr);
        assert(sess->load_from_safetensors(cfg, loader, max_batch).ok());
        alloc_bytes_out = sess->allocated_device_bytes();
        if (vram_budget > 0) {
            assert(alloc_bytes_out <= vram_budget);
        }

        udf::core::MvpEngine engine;
        assert(engine.initialize(cfg, sess->model_weights(), sess.get(), max_batch, max_seqs,
                                 max_seq_len)
                   .ok());
        udf::core::SamplingParams greedy;
        greedy.temperature = 0.0f;

        std::vector<std::int32_t> pos = {0, 1, 2, 3};
        std::vector<std::int32_t> seq_slots(4, 0);
        const std::int32_t last_idx = 3;
        const std::int32_t active_slot = 0;
        std::int32_t tok_out = -1;
        udf::core::StepBatchInput pin{
            prompt.data(), pos.data(), seq_slots.data(), 4, &last_idx, &active_slot, 1, nullptr,
            nullptr};
        udf::core::StepBatchOutput pout{&tok_out, 1};
        assert(engine.step(pin, greedy, pout).ok());
        prefill_logits.resize(cfg.vocab_size);
        assert(sess->copy_last_step_logits(prefill_logits.data(), cfg.vocab_size).ok());
        prefill_tel = sess->arena_telemetry();
        generated_tokens.clear();
        generated_tokens.push_back(tok_out);

        decode_logits.assign(4U, std::vector<float>(cfg.vocab_size, 0.0f));
        generated_tokens.reserve(8U);
        {
            AllocationScopeGuard guard;
            for (std::uint32_t step_i = 0; step_i < 4U; ++step_i) {
                const std::int32_t d_pos = static_cast<std::int32_t>(4U + step_i);
                const std::int32_t d_slot = 0;
                const std::int32_t d_last = 0;
                std::int32_t d_out = -1;
                udf::core::StepBatchInput din{
                    &tok_out, &d_pos, &d_slot, 1, &d_last, &d_slot, 1, nullptr, nullptr};
                udf::core::StepBatchOutput dout{&d_out, 1};
                assert(engine.step(din, greedy, dout).ok());
                assert(sess->copy_last_step_logits(decode_logits[step_i].data(), cfg.vocab_size).ok());
                generated_tokens.push_back(d_out);
                tok_out = d_out;
            }
            step_allocs_out = guard.count();
        }
        decode_tel = sess->arena_telemetry();
    };

    // 1. Baseline 100% resident GPU Oracle (unconstrained).
    std::vector<float> oracle_prefill;
    std::vector<std::vector<float>> oracle_decode;
    std::vector<std::int32_t> oracle_toks;
    udf::backends::ArenaTelemetry oracle_ptel, oracle_dtel;
    std::uint64_t oracle_bytes = 0;
    std::size_t oracle_allocs = 0;
    run_sequence(0, udf::core::HeteroModePolicy::Auto, oracle_prefill, oracle_decode, oracle_toks,
                 oracle_ptel, oracle_dtel, oracle_bytes, oracle_allocs);
    assert(!oracle_dtel.hetero_offload_active);
    assert(oracle_allocs == 0);

    // Measure skeleton footprint under tight hetero budget (total=32 experts -> clamp ~8 hot slots = 25%).
    const auto exp_layout = udf::core::ExpertBlobLayout::compute(
        cfg.hidden_size, cfg.moe_intermediate_size, cfg.group_size, cfg.quant_zero_mode);
    const std::uint64_t p_arena =
        std::max<std::uint64_t>(udf::core::kArenaExpertAlignBytes,
                                ((exp_layout.total_bytes + udf::core::kArenaExpertAlignBytes - 1ULL) /
                                 udf::core::kArenaExpertAlignBytes) *
                                    udf::core::kArenaExpertAlignBytes);
    // Estimate skeleton+KV pages by finding smallest budget fitting CpuCold cleanly, then add
    // (2 TrackB staging + 16 HotExpert = 25% of 64 experts) pages.
    std::uint64_t base_budget = 4ULL * 1024ULL * 1024ULL;
    while (base_budget < oracle_bytes) {
        udf::backends::CudaSessionOptions probe;
        probe.max_seq_len = max_seq_len;
        probe.max_seqs = max_seqs;
        probe.vram_budget_bytes = base_budget;
        probe.hetero_mode = udf::core::HeteroModePolicy::CpuCold;
        auto ps = udf::backends::create_cuda_execution_session(probe);
        if (ps && ps->load_from_safetensors(cfg, loader, max_batch).ok()) {
            break;
        }
        base_budget += 1024ULL * 1024ULL;
    }
    const std::uint32_t target_hot = (cfg.num_hidden_layers * cfg.num_experts) / 4U; // 16 = 25%
    const std::uint64_t clamped_25pct_budget = base_budget + (target_hot + 2ULL) * p_arena;

    // 2. Run Auto (Prefill B=4 hits Track B DMA, Decode B=1 hits Track A CPU with 0 MB PCIe weight H2D).
    std::vector<float> auto_prefill;
    std::vector<std::vector<float>> auto_decode;
    std::vector<std::int32_t> auto_toks;
    udf::backends::ArenaTelemetry auto_ptel, auto_dtel;
    std::uint64_t auto_bytes = 0;
    std::size_t auto_allocs = 0;
    run_sequence(clamped_25pct_budget, udf::core::HeteroModePolicy::Auto, auto_prefill, auto_decode,
                 auto_toks, auto_ptel, auto_dtel, auto_bytes, auto_allocs);

    assert(auto_ptel.hetero_offload_active);
    assert(auto_dtel.hot_expert_capacity_slots < cfg.num_hidden_layers * cfg.num_experts);
    assert(auto_dtel.hot_expert_capacity_slots <= target_hot + 4U);
    assert(auto_allocs == 0);
    // B=4 prefill triggered Track B DMA on misses; B=1 decode did ZERO cold weight PCIe H2D!
    assert(auto_dtel.pcie_cold_weight_h2d_bytes == auto_ptel.pcie_cold_weight_h2d_bytes);
    if (auto_dtel.hot_expert_misses > auto_ptel.hot_expert_misses) {
        assert(auto_dtel.cpu_cold_expert_evals > 0);
    }

    const double cos_prefill = cosine_similarity(auto_prefill, oracle_prefill);
    assert(cos_prefill > 0.995);
    assert(auto_toks[0] == oracle_toks[0]);
    double min_dec_cos = 1.0;
    for (std::size_t s = 0; s < oracle_decode.size(); ++s) {
        const double c = cosine_similarity(auto_decode[s], oracle_decode[s]);
        min_dec_cos = std::min(min_dec_cos, c);
        assert(c > 0.995);
        assert(auto_toks[s + 1] == oracle_toks[s + 1]);
    }

    // 3. Run PcieOnly under same budget -> B=1 uses Track B double-buffered DMA + exact parity.
    std::vector<float> pcie_prefill;
    std::vector<std::vector<float>> pcie_decode;
    std::vector<std::int32_t> pcie_toks;
    udf::backends::ArenaTelemetry pcie_ptel, pcie_dtel;
    std::uint64_t pcie_bytes = 0;
    std::size_t pcie_allocs = 0;
    run_sequence(clamped_25pct_budget, udf::core::HeteroModePolicy::PcieOnly, pcie_prefill,
                 pcie_decode, pcie_toks, pcie_ptel, pcie_dtel, pcie_bytes, pcie_allocs);
    assert(pcie_dtel.hetero_offload_active);
    assert(pcie_allocs == 0);
    assert(pcie_dtel.cpu_cold_expert_evals == 0);
    assert(pcie_dtel.pcie_cold_weight_h2d_bytes > pcie_ptel.pcie_cold_weight_h2d_bytes);
    for (std::size_t s = 0; s < oracle_decode.size(); ++s) {
        assert(cosine_similarity(pcie_decode[s], oracle_decode[s]) > 0.995);
        assert(pcie_toks[s + 1] == oracle_toks[s + 1]);
    }

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_25pct_vram_moe_dual_track_parity_and_zero_alloc ("
              << "hot_slots=" << auto_dtel.hot_expert_capacity_slots << "/"
              << (cfg.num_hidden_layers * cfg.num_experts) << ", prefill_cos=" << cos_prefill
              << ", min_decode_cos=" << min_dec_cos
              << ", b1_cpu_evals=" << auto_dtel.cpu_cold_expert_evals
              << ", b1_pcie_delta="
              << (auto_dtel.pcie_cold_weight_h2d_bytes - auto_ptel.pcie_cold_weight_h2d_bytes)
              << ", step_allocs=0)\n";
}

} // namespace

int main() {
    test_hetero_planner();
    test_single_copy_expert_blob_equivalence();
    test_25pct_vram_moe_dual_track_parity_and_zero_alloc();
    return 0;
}
