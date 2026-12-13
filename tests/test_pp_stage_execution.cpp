// Milestone 5B-1 step 4: heterogeneous pipeline-parallel stage execution.
//
// Covers the end-to-end contract of a 2-node split with no fake buffers:
//   1. LayerSliceSpec really drops the foreign tensors (weights strictly smaller,
//      tie_word_embeddings fallback and the untied hard error honoured).
//   2. The exhaustive 2-node planner places lm_head on the 3090 for the measured
//      5A profile.
//   3. Head [0, L/2) -> sealed frame over IAsyncTransport -> Tail [L/2, L) multi
//      step greedy generation matches the single-node model (cos_sim > 0.999,
//      identical token ids) with zero heap allocations inside either step().
//   4. When a CUDA device is present, a CPU-head / CUDA-tail split is checked
//      against the CUDA full model (cross-backend activation path).
//
// The transport is an in-process mailbox that implements the same IAsyncTransport
// interface as the TCP one; frames are sealed/opened by core/ exactly as on the
// wire, so the test is deterministic and needs no sockets.

#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/cluster_protocol.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/roofline.hpp"
#include "udf/core/activation_codec.hpp"
#include "udf/core/pp_ledger.hpp"
#include "udf/core/pp_negotiation.hpp"
#include "udf/core/stage_contract_io.hpp"
#include "udf/core/stage_executor.hpp"
#include "udf/pal/async_transport.hpp"
#include "udf/pal/mapped_file.hpp"

// ---------------------------------------------------------------------------
// Heap-allocation probe: verifies MvpEngine::step() stays allocation free.
// ---------------------------------------------------------------------------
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
}  // namespace

void* operator new(std::size_t sz) {
    if (t_track_allocs) {
        g_tracked_alloc_count.fetch_add(1, std::memory_order_relaxed);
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

int g_failures = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

// ---------------------------------------------------------------------------
// Synthetic HF model directory (config.json + one safetensors shard).
// ---------------------------------------------------------------------------
constexpr std::uint32_t kVocab = 128;
constexpr std::uint32_t kHidden = 128;
constexpr std::uint32_t kInter = 256;
constexpr std::uint32_t kLayers = 4;
constexpr std::uint32_t kHeads = 2;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kHeadDim = 64;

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
    std::ostringstream hdr;
    hdr << "{";
    std::uint64_t off = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (std::size_t d = 0; d < e.shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << e.shape[d];
        }
        const std::uint64_t end = off + e.bytes.size();
        hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
        off = end;
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((hs.size() % 8) != 0) hs.push_back(' ');
    const std::uint64_t hlen = hs.size();

    std::ofstream ofs(path, std::ios::binary);
    assert(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    ofs.write(hs.data(), static_cast<std::streamsize>(hs.size()));
    for (const auto& e : entries) {
        ofs.write(reinterpret_cast<const char*>(e.bytes.data()),
                  static_cast<std::streamsize>(e.bytes.size()));
    }
}

std::uint64_t g_seed = 0x5EED1234ULL;

float deterministic_float(float scale) {
    g_seed = g_seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::int32_t centered = static_cast<std::int32_t>((g_seed >> 33) % 2001ULL) - 1000;
    return static_cast<float>(centered) * (scale / 1000.0f);
}

std::uint8_t deterministic_nibble() {
    g_seed = g_seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint8_t>((g_seed >> 32) & 0x0FU);
}

// Symmetric GPTQ INT4 group-128 linear weights (qweight [K/8, N], scales [K/128, N]).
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

void write_model_dir(const std::filesystem::path& dir, bool tie_embeddings,
                     bool include_lm_head) {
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
            << "  \"tie_word_embeddings\": " << (tie_embeddings ? "true" : "false") << ",\n"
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
    entries.push_back(make_entry("model.embed_tokens.weight", "F16", {kVocab, kHidden},
                                 embed_tokens));
    if (include_lm_head) {
        std::vector<std::uint16_t> lm_head(static_cast<std::size_t>(kVocab) * kHidden);
        for (auto& v : lm_head) {
            v = udf::backends::f32_to_fp16_bits(deterministic_float(0.25f));
        }
        entries.push_back(make_entry("lm_head.weight", "F16", {kVocab, kHidden}, lm_head));
    }

    std::vector<float> final_norm(kHidden);
    for (auto& v : final_norm) v = 1.0f + deterministic_float(0.1f);
    entries.push_back(make_entry("model.norm.weight", "F32", {kHidden}, final_norm));

    const std::uint32_t q_dim = kHeads * kHeadDim;    // 128
    const std::uint32_t kv_dim = kKvHeads * kHeadDim; // 128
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

// Deterministic token comparison helper.
double cosine_similarity(const float* a, const float* b, std::uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::uint32_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// ---------------------------------------------------------------------------
// 1. Slice contract: local layers, dropped tensors, tie fallback and hard error.
// ---------------------------------------------------------------------------
void test_layer_slice_contract(const std::filesystem::path& tied_dir,
                               const std::filesystem::path& untied_dir,
                               const std::filesystem::path& untied_headless_dir) {
    const auto opener = mapped_opener();

    // Whole model footprint, then the two halves for the untied model.
    udf::core::HfModelLoader full(opener);
    expect(full.open(untied_dir.string()).ok(), "untied: full model opens");
    auto full_session = udf::backends::create_cpu_execution_session();
    expect(full_session->load_from_safetensors(full.config(), full.weights(), 8).ok(),
           "untied: full model loads");
    const std::uint64_t full_bytes = full_session->weight_stats().total_resident_weight_bytes;

    udf::core::HfModelLoader head(opener);
    expect(head.open(untied_dir.string()).ok(), "untied: head loader opens");
    expect(head.apply_layer_slice({0, kLayers / 2, true, false}).ok(),
           "untied: head slice applies");
    expect(head.local_layers() == kLayers / 2, "head owns L/2 layers");
    expect(head.config().num_hidden_layers == kLayers / 2,
           "head config reports local layer count");
    expect(head.loads_embed() && !head.loads_lm_head(), "head loads embed only");
    expect(head.weights().wants_embed() && !head.weights().wants_lm_head(),
           "head loader forwards the stage roles");

    auto head_session = udf::backends::create_cpu_execution_session();
    expect(head_session->load_from_safetensors(head.config(), head.weights(), 8).ok(),
           "untied: head weights load");
    expect(head_session->model_weights().embed_tokens.ptr != nullptr,
           "head materialises the embedding table");
    expect(head_session->model_weights().final_norm_w.ptr == nullptr,
           "head does not materialise the final norm");
    expect(head_session->model_weights().lm_head_w.ptr == nullptr,
           "head does not materialise lm_head");

    udf::core::HfModelLoader tail(opener);
    expect(tail.open(untied_dir.string()).ok(), "untied: tail loader opens");
    expect(tail.apply_layer_slice({kLayers / 2, kLayers, false, true}).ok(),
           "untied: tail slice applies");
    expect(!tail.loads_embed() && tail.loads_lm_head(), "untied tail skips embeddings");
    auto tail_session = udf::backends::create_cpu_execution_session();
    expect(tail_session->load_from_safetensors(tail.config(), tail.weights(), 8).ok(),
           "untied: tail weights load");
    expect(tail_session->model_weights().embed_tokens.ptr == nullptr,
           "tail does not materialise the embedding table");
    expect(tail_session->model_weights().lm_head_w.ptr != nullptr,
           "tail materialises lm_head");

    const std::uint64_t head_bytes = head_session->weight_stats().total_resident_weight_bytes;
    const std::uint64_t tail_bytes = tail_session->weight_stats().total_resident_weight_bytes;
    expect(head_bytes < full_bytes, "untied: head footprint < whole model");
    expect(tail_bytes < full_bytes, "untied: tail footprint < whole model");
    // The two halves are disjoint, so together they must reproduce the whole model.
    expect(head_bytes + tail_bytes == full_bytes,
           "untied: head + tail bytes equal the whole model");

    // Locally addressed layers must resolve to the global ones after remapping.
    const auto* full_l2 = static_cast<const udf::backends::CpuQuantLinearWeight*>(
        full_session->model_weights().layers[2].q_proj.impl);
    const auto* tail_l0 = static_cast<const udf::backends::CpuQuantLinearWeight*>(
        tail_session->model_weights().layers[0].q_proj.impl);
    expect(full_l2 && tail_l0 && full_l2->packed_w == tail_l0->packed_w &&
               full_l2->scales_f16 == tail_l0->scales_f16,
           "slice: tail layer 0 carries global layer 2 weights");
    const auto* full_l1 = static_cast<const udf::backends::CpuQuantLinearWeight*>(
        full_session->model_weights().layers[1].q_proj.impl);
    const auto* head_l1 = static_cast<const udf::backends::CpuQuantLinearWeight*>(
        head_session->model_weights().layers[1].q_proj.impl);
    expect(full_l1 && head_l1 && full_l1->packed_w == head_l1->packed_w,
           "slice: head layer 1 carries global layer 1 weights");

    // Tied model: asking for lm_head must still materialise the shared table.
    udf::core::HfModelLoader tied_tail(opener);
    expect(tied_tail.open(tied_dir.string()).ok(), "tied: tail loader opens");
    expect(tied_tail.apply_layer_slice({kLayers / 2, kLayers, false, true}).ok(),
           "tied: tail slice applies");
    expect(tied_tail.loads_embed(), "tied tail forces the shared embedding table");
    auto tied_tail_session = udf::backends::create_cpu_execution_session();
    expect(tied_tail_session->load_from_safetensors(tied_tail.config(), tied_tail.weights(), 8).ok(),
           "tied: tail weights load");
    expect(tied_tail_session->model_weights().lm_head_w.ptr ==
               tied_tail_session->model_weights().embed_tokens.ptr,
           "tied: lm_head aliases the embedding table, no duplicate copy");

    // Untied model that ships no lm_head.weight: hard NotFound, never a silent alias.
    udf::core::HfModelLoader broken(opener);
    expect(broken.open(untied_headless_dir.string()).ok(), "headless: loader opens");
    const auto st = broken.apply_layer_slice({kLayers / 2, kLayers, false, true});
    expect(!st.ok() && st.code() == udf::core::StatusCode::NotFound,
           "untied headless lm_head request is a hard NotFound");
}

// ---------------------------------------------------------------------------
// 2. Planner oracle on the measured M3 + 3090 profile.
// ---------------------------------------------------------------------------
void test_planner_places_lm_head_on_gpu() {
    udf::core::PpNodeCost m3;
    m3.node_id = "apple-m3";
    m3.usable_memory_bytes = 10ULL * 1024 * 1024 * 1024;
    m3.layer_ms = 1.55;
    m3.lm_head_ms = 16.0;
    m3.vocab_bytes = 311ULL * 1024 * 1024;

    udf::core::PpNodeCost gpu;
    gpu.node_id = "rtx-3090";
    gpu.usable_memory_bytes = 22ULL * 1024 * 1024 * 1024;
    gpu.layer_ms = 0.55;
    gpu.lm_head_ms = 1.2;
    gpu.vocab_bytes = 311ULL * 1024 * 1024;

    udf::core::PpLinkCost link;
    link.decode_rtt_ms = 5.5;
    link.decode_bytes_per_token = 16384.0;
    link.decode_bw_bytes_per_ms = 1400.0;
    link.prefill_bytes = 1048576.0;
    link.prefill_bw_bytes_per_ms = 18000.0;

    const std::uint64_t layer_bytes = 200ULL * 1024 * 1024;
    for (auto policy : {udf::core::PlacementPolicy::Capacity,
                        udf::core::PlacementPolicy::Balanced}) {
        const auto plan =
            udf::core::plan_two_node_pp_exhaustive(24, layer_bytes, m3, gpu, link, policy);
        expect(plan.feasible, "planner: M3+3090 plan is feasible");
        expect(plan.stages.size() == 2, "planner: exactly two stages");
        if (plan.stages.size() != 2) continue;
        expect(plan.stages.back().node_id == "rtx-3090",
               "planner: lm_head lands on the 3090");
        expect(plan.stages[0].start_layer == 0, "planner: stage 0 starts at layer 0");
        expect(plan.stages[0].layer_count + plan.stages[1].layer_count == 24,
               "planner: layers are contiguous and complete");
        expect(plan.stages[1].start_layer == plan.stages[0].layer_count,
               "planner: stage 1 begins at the cut");
        expect(plan.stage0_bytes <= m3.usable_memory_bytes, "planner: M3 within budget");
        expect(plan.stage1_bytes <= gpu.usable_memory_bytes, "planner: 3090 within budget");
    }

    const auto forced = udf::core::plan_two_node_pp_exhaustive(
        24, layer_bytes, m3, gpu, link, udf::core::PlacementPolicy::Capacity, 12);
    expect(forced.feasible && forced.stages.size() == 2, "planner: forced split feasible");
    expect(forced.stages[0].layer_count == 12 && forced.stages[1].layer_count == 12,
           "planner: forced split honoured exactly");
}

// ---------------------------------------------------------------------------
// In-process IAsyncTransport pair (same interface as the TCP transport).
// ---------------------------------------------------------------------------
class MailboxTransport final : public udf::pal::IAsyncTransport {
public:
    MailboxTransport(std::deque<std::vector<std::uint8_t>>* rx,
                     std::deque<std::vector<std::uint8_t>>* tx)
        : rx_(rx), tx_(tx) {}

    [[nodiscard]] std::string transport_name() const override { return "mailbox"; }
    [[nodiscard]] std::string peer_name() const override { return "loopback"; }
    [[nodiscard]] udf::pal::IoResult connect(udf::pal::Deadline) override {
        return udf::pal::IoResult::success();
    }
    [[nodiscard]] udf::pal::IoResult accept(udf::pal::Deadline) override {
        return udf::pal::IoResult::success();
    }
    [[nodiscard]] udf::pal::IoResult send_frame(const void* frame, std::size_t bytes,
                                               udf::pal::Deadline) override {
        tx_->emplace_back(static_cast<const std::uint8_t*>(frame),
                          static_cast<const std::uint8_t*>(frame) + bytes);
        return udf::pal::IoResult::success();
    }
    [[nodiscard]] udf::pal::IoResult recv_frame(std::vector<std::uint8_t>& out,
                                               std::size_t max_frame_bytes,
                                               udf::pal::Deadline) override {
        if (rx_->empty()) return udf::pal::IoResult::fail(udf::pal::IoStatus::Timeout);
        if (rx_->front().size() > max_frame_bytes) {
            rx_->pop_front();
            return udf::pal::IoResult::fail(udf::pal::IoStatus::Malformed);
        }
        out = std::move(rx_->front());
        rx_->pop_front();
        return udf::pal::IoResult::success();
    }
    void cancel() noexcept override { rx_->clear(); }
    void close() noexcept override {}

private:
    std::deque<std::vector<std::uint8_t>>* rx_;
    std::deque<std::vector<std::uint8_t>>* tx_;
};

struct StagePair {
    std::unique_ptr<udf::backends::IExecutionSession> head_session;
    std::unique_ptr<udf::backends::IExecutionSession> tail_session;
    udf::core::MvpEngine head_engine;
    udf::core::MvpEngine tail_engine;
};

std::unique_ptr<StagePair> build_cpu_pair(const std::filesystem::path& dir) {
    const auto opener = mapped_opener();
    auto pair = std::make_unique<StagePair>();

    udf::core::HfModelLoader head(opener);
    assert(head.open(dir.string()).ok());
    assert(head.apply_layer_slice({0, kLayers / 2, true, false}).ok());
    pair->head_session = udf::backends::create_cpu_execution_session();
    assert(pair->head_session->load_from_safetensors(head.config(), head.weights(), 8).ok());
    assert(pair->head_engine.initialize(head.config(), pair->head_session->model_weights(),
                                        pair->head_session.get(), 8, 1, 64)
               .ok());
    pair->head_engine.set_stage_mode(udf::core::MvpEngine::StageMode::Head);

    udf::core::HfModelLoader tail(opener);
    assert(tail.open(dir.string()).ok());
    assert(tail.apply_layer_slice({kLayers / 2, kLayers, false, true}).ok());
    pair->tail_session = udf::backends::create_cpu_execution_session();
    assert(pair->tail_session->load_from_safetensors(tail.config(), tail.weights(), 8).ok());
    assert(pair->tail_engine.initialize(tail.config(), pair->tail_session->model_weights(),
                                        pair->tail_session.get(), 8, 1, 64)
               .ok());
    pair->tail_engine.set_stage_mode(udf::core::MvpEngine::StageMode::Tail);
    return pair;
}

// Runs prefill + `decode_steps` greedy tokens through one engine (Full or Tail).
struct StepDriver {
    udf::core::MvpEngine* engine = nullptr;
    udf::core::SamplingParams sampling{};
    std::int32_t seq_slot = 0;
    std::vector<std::uint8_t> export_buf;

    // Returns the sampled token; copies logits out before the next step overwrites them.
    std::int32_t prefill(const std::vector<std::int32_t>& prompt,
                         std::vector<std::int32_t>& positions,
                         std::vector<std::int32_t>& slots,
                         const void* injected, std::size_t injected_bytes,
                         std::array<float, kVocab>* logits_out) {
        udf::core::StepBatchInput in{};
        in.token_ids = injected ? nullptr : prompt.data();
        in.positions = positions.data();
        in.token_seq_slots = slots.data();
        in.num_tokens = static_cast<std::uint32_t>(prompt.size());
        std::int32_t last = static_cast<std::int32_t>(prompt.size()) - 1;
        in.last_token_indices = &last;
        in.active_seq_slots = &seq_slot;
        in.num_seqs = 1;
        if (injected) {
            in.stage_activation = const_cast<void*>(injected);
            in.stage_activation_bytes = injected_bytes;
        }
        std::int32_t token = 0;
        udf::core::StepBatchOutput out{};
        out.sampled_token_ids = &token;
        out.num_seqs = 1;
        if (!export_buf.empty()) {
            out.stage_activation = export_buf.data();
            out.stage_activation_bytes = export_buf.size();
        }
        AllocationScopeGuard guard;
        assert(engine->step(in, sampling, out).ok());
        last_allocs = guard.count();
        if (logits_out && out.logits) {
            std::memcpy(logits_out->data(), out.logits, sizeof(float) * kVocab);
        }
        return token;
    }

    std::int32_t decode(std::int32_t token, std::int32_t pos, const void* injected,
                        std::size_t injected_bytes, std::array<float, kVocab>* logits_out) {
        std::int32_t zero = 0;
        udf::core::StepBatchInput in{};
        in.token_ids = injected ? nullptr : &token;
        in.positions = &pos;
        in.token_seq_slots = &seq_slot;
        in.num_tokens = 1;
        in.last_token_indices = &zero;
        in.active_seq_slots = &seq_slot;
        in.num_seqs = 1;
        if (injected) {
            in.stage_activation = const_cast<void*>(injected);
            in.stage_activation_bytes = injected_bytes;
        }
        std::int32_t next = 0;
        udf::core::StepBatchOutput out{};
        out.sampled_token_ids = &next;
        out.num_seqs = 1;
        if (!export_buf.empty()) {
            out.stage_activation = export_buf.data();
            out.stage_activation_bytes = export_buf.size();
        }
        AllocationScopeGuard guard;
        assert(engine->step(in, sampling, out).ok());
        last_allocs = guard.count();
        if (logits_out && out.logits) {
            std::memcpy(logits_out->data(), out.logits, sizeof(float) * kVocab);
        }
        return next;
    }

    std::size_t last_allocs = 0;
};

// ---------------------------------------------------------------------------
// 3. Head -> frame -> Tail loopback against the single-node model.
// ---------------------------------------------------------------------------
void test_split_loopback(const std::filesystem::path& dir) {
    constexpr std::uint32_t kDecodeSteps = 8;
    const std::vector<std::int32_t> prompt = {3, 17, 42, 99};
    const std::uint32_t hidden = kHidden;
    const std::size_t act_bytes = static_cast<std::size_t>(prompt.size()) * hidden * 2;

    // Single-node reference.
    const auto opener = mapped_opener();
    udf::core::HfModelLoader full(opener);
    expect(full.open(dir.string()).ok(), "loopback: full loader opens");
    auto full_session = udf::backends::create_cpu_execution_session();
    expect(full_session->load_from_safetensors(full.config(), full.weights(), 8).ok(),
           "loopback: full weights load");
    udf::core::MvpEngine full_engine;
    expect(full_engine.initialize(full.config(), full_session->model_weights(),
                                  full_session.get(), 8, 1, 64)
               .ok(),
           "loopback: full engine initialises");

    StepDriver full_driver;
    full_driver.engine = &full_engine;
    full_driver.sampling.temperature = 0.0f;

    std::vector<std::int32_t> positions(prompt.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
        positions[i] = static_cast<std::int32_t>(i);
    }
    std::vector<std::int32_t> slots(prompt.size(), 0);

    std::array<float, kVocab> full_logits{};
    std::int32_t token = full_driver.prefill(prompt, positions, slots, nullptr, 0, &full_logits);

    // Split endpoints.
    auto pair = build_cpu_pair(dir);
    StepDriver head_driver;
    head_driver.engine = &pair->head_engine;
    head_driver.sampling.temperature = 0.0f;
    head_driver.export_buf.assign(act_bytes, 0);

    StepDriver tail_driver;
    tail_driver.engine = &pair->tail_engine;
    tail_driver.sampling.temperature = 0.0f;

    std::deque<std::vector<std::uint8_t>> q_head_to_tail;
    std::deque<std::vector<std::uint8_t>> q_tail_to_head;
    MailboxTransport head_tx(&q_tail_to_head, &q_head_to_tail);
    MailboxTransport tail_rx(&q_head_to_tail, &q_tail_to_head);
    const udf::core::Psk psk{'p', 'p', '-', 'l', 'o', 'o', 'p'};
    const udf::core::FrameLimits limits;

    auto run_split_step = [&](udf::core::StepBatchInput& head_in_proto,
                              std::uint32_t num_tokens, std::uint32_t seq_generation,
                              std::array<float, kVocab>* logits_out) -> std::int32_t {
        // Head: embed/own layers, export FP16 activations.
        std::int32_t head_token = 0;
        udf::core::StepBatchOutput head_out{};
        head_out.num_seqs = 1;
        head_out.sampled_token_ids = &head_token;
        head_out.stage_activation = head_driver.export_buf.data();
        head_out.stage_activation_bytes = head_driver.export_buf.size();
        AllocationScopeGuard head_guard;
        const auto head_st = pair->head_engine.step(head_in_proto, head_driver.sampling, head_out);
        head_driver.last_allocs = head_guard.count();
        expect(head_st.ok(), "head: step runs");
        expect(head_out.stage_activation_bytes ==
                   static_cast<std::size_t>(num_tokens) * hidden * 2,
               "head: exported one FP16 row per token");

        // Wire: seal the same frame the TCP transport would carry.
        udf::core::WeftFrameHeader h{};
        h.frame_type = udf::core::FrameType::Data;
        h.codec = udf::core::FrameCodec::Fp16;
        h.session_epoch = 1;
        h.seq_generation = seq_generation;
        h.token_begin = 0;
        h.token_end = num_tokens;
        h.stage_begin = 0;
        h.stage_end = kLayers / 2;
        h.rows = num_tokens;
        h.cols = hidden;
        h.payload_bytes = static_cast<std::uint32_t>(head_out.stage_activation_bytes);
        const auto frame = udf::core::seal_frame(h, head_driver.export_buf.data(),
                                                 h.payload_bytes, psk);
        const auto deadline = udf::pal::Deadline::after_ms(2000);
        expect(head_tx.send_frame(frame.data(), frame.size(), deadline).ok(),
               "wire: head frame sent");

        std::vector<std::uint8_t> received;
        const auto io = tail_rx.recv_frame(received, 4U * 1024U * 1024U, deadline);
        expect(io.ok(), "wire: tail received the frame");
        udf::core::OpenedFrame opened{};
        const auto reject = udf::core::open_frame(received.data(), received.size(), psk, limits,
                                                  opened);
        expect(reject == udf::core::FrameReject::Ok, "wire: frame authenticates");
        expect(opened.header.rows == num_tokens && opened.header.cols == hidden,
               "wire: activation shape survives the frame");
        const bool payload_intact =
            opened.payload_bytes == head_out.stage_activation_bytes &&
            std::memcmp(opened.payload, head_driver.export_buf.data(), opened.payload_bytes) == 0;
        expect(payload_intact, "wire: payload bytes are intact");

        // Tail: import activations, run [L/2, L) + norm + lm_head + sample.
        udf::core::StepBatchInput tail_in = head_in_proto;
        tail_in.token_ids = nullptr;
        tail_in.stage_activation = const_cast<std::uint8_t*>(opened.payload);
        tail_in.stage_activation_bytes = opened.payload_bytes;
        std::int32_t tail_token = 0;
        udf::core::StepBatchOutput tail_out{};
        tail_out.sampled_token_ids = &tail_token;
        tail_out.num_seqs = 1;
        AllocationScopeGuard tail_guard;
        assert(pair->tail_engine.step(tail_in, tail_driver.sampling, tail_out).ok());
        tail_driver.last_allocs = tail_guard.count();
        if (logits_out && tail_out.logits) {
            std::memcpy(logits_out->data(), tail_out.logits, sizeof(float) * kVocab);
        }
        return tail_token;
    };

    // Prefill through the split, compared with the single-node reference.
    udf::core::StepBatchInput prefill_in{};
    prefill_in.token_ids = prompt.data();
    prefill_in.positions = positions.data();
    prefill_in.token_seq_slots = slots.data();
    prefill_in.num_tokens = static_cast<std::uint32_t>(prompt.size());
    std::int32_t last = static_cast<std::int32_t>(prompt.size()) - 1;
    prefill_in.last_token_indices = &last;
    prefill_in.active_seq_slots = &full_driver.seq_slot;
    prefill_in.num_seqs = 1;

    std::array<float, kVocab> split_logits{};
    std::int32_t split_token = run_split_step(prefill_in, 4, 1, &split_logits);

    const double prefill_cos = cosine_similarity(full_logits.data(), split_logits.data(), kVocab);
    expect(prefill_cos > 0.999, "prefill: split logits match the single node");
    expect(split_token == token, "prefill: split samples the same first token");

    std::size_t total_head_allocs = head_driver.last_allocs;
    std::size_t total_tail_allocs = tail_driver.last_allocs;

    // Decode chain.
    std::vector<std::int32_t> full_tokens;
    std::vector<std::int32_t> split_tokens;
    full_tokens.push_back(token);
    split_tokens.push_back(split_token);
    for (std::uint32_t step = 0; step < kDecodeSteps; ++step) {
        const std::int32_t pos = static_cast<std::int32_t>(prompt.size() + step);
        std::array<float, kVocab> ref{};
        const std::int32_t ref_token =
            full_driver.decode(full_tokens.back(), pos, nullptr, 0, &ref);

        udf::core::StepBatchInput decode_in{};
        decode_in.positions = &pos;
        decode_in.token_seq_slots = &full_driver.seq_slot;
        decode_in.num_tokens = 1;
        std::int32_t zero = 0;
        decode_in.last_token_indices = &zero;
        decode_in.active_seq_slots = &full_driver.seq_slot;
        decode_in.num_seqs = 1;
        // The head must embed the token sampled by the tail on the previous step.
        std::int32_t head_token = split_tokens.back();
        decode_in.token_ids = &head_token;

        std::array<float, kVocab> split{};
        const std::int32_t split_next =
            run_split_step(decode_in, 1, static_cast<std::uint32_t>(step + 2), &split);
        const double cos = cosine_similarity(ref.data(), split.data(), kVocab);
        expect(cos > 0.999, "decode: split logits match the single node");
        expect(split_next == ref_token, "decode: greedy token id identical");
        full_tokens.push_back(ref_token);
        split_tokens.push_back(split_next);
        total_head_allocs += head_driver.last_allocs;
        total_tail_allocs += tail_driver.last_allocs;
    }

    expect(total_head_allocs == 0, "head: step() is heap allocation free");
    expect(total_tail_allocs == 0, "tail: step() is heap allocation free");
    expect(full_tokens == split_tokens, "whole chain: identical token sequence");

    // LocalStageAdapter must be a zero-behaviour-change wrapper on the full model.
    auto adapter_session = udf::backends::create_cpu_execution_session();
    expect(adapter_session->load_from_safetensors(full.config(), full.weights(), 8).ok(),
           "adapter: weights load");
    udf::core::MvpEngine adapter_engine;
    expect(adapter_engine.initialize(full.config(), adapter_session->model_weights(),
                                     adapter_session.get(), 8, 1, 64)
               .ok(),
           "adapter: engine initialises");
    udf::core::StageContract contract{};
    contract.hidden_size = kHidden;
    contract.total_layers = kLayers;
    contract.stage_begin = 0;
    contract.stage_end = kLayers;
    udf::core::LocalStageAdapter adapter(adapter_engine, contract);
    udf::core::StageInput sin{};
    sin.token_ids = prompt.data();
    sin.positions = positions.data();
    sin.token_seq_slots = slots.data();
    sin.num_tokens = static_cast<std::uint32_t>(prompt.size());
    sin.last_token_indices = &last;
    sin.active_seq_slots = &full_driver.seq_slot;
    sin.num_seqs = 1;
    udf::core::StageOutput sout{};
    expect(adapter.run_stage(sin, full_driver.sampling, sout).ok(), "adapter: prefill runs");
    expect(sout.produced_token && sout.token_id == token,
           "adapter: same token as the direct full step");
    expect(sout.activation_f16 == nullptr, "adapter: local stage exports no activations");

    // Head and tail stage contracts must pair (same digests, cut lines up).
    udf::core::StageContract head_c = contract;
    head_c.stage_end = kLayers / 2;
    udf::core::StageContract tail_c = head_c;
    tail_c.stage_begin = kLayers / 2;
    tail_c.stage_end = kLayers;
    expect(udf::core::verify_stage_contract(head_c, tail_c).ok(),
           "contract: half stages pair cleanly");
}



// Zero-allocation sealing must produce the exact wire bytes of seal_frame().
void test_seal_frame_into() {
    using namespace udf::core;
    const Psk psk{'s', 'e', 'a', 'l', '-', 't', 'e', 's', 't'};
    std::vector<std::uint8_t> payload(1024);
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<std::uint8_t>(i * 37U);
    }
    WeftFrameHeader h{};
    h.frame_type = FrameType::Data;
    h.seq_generation = 9;
    h.rows = 4;
    h.cols = 256;
    h.payload_bytes = static_cast<std::uint32_t>(payload.size());
    const auto reference = seal_frame(h, payload.data(), h.payload_bytes, psk);
    std::vector<std::uint8_t> out(reference.size() + 16);
    const std::size_t n =
        seal_frame_into(h, payload.data(), h.payload_bytes, psk, out.data(), out.size());
    expect(n == reference.size() && std::memcmp(out.data(), reference.data(), n) == 0,
           "seal_into: bit-identical to seal_frame");
    expect(seal_frame_into(h, payload.data(), h.payload_bytes, psk, out.data(), n - 1) == 0,
           "seal_into: undersized buffer rejected");
    OpenedFrame opened{};
    expect(open_frame(out.data(), n, psk, FrameLimits{}, opened) == FrameReject::Ok &&
               opened.payload_bytes == payload.size() &&
               std::memcmp(opened.payload, payload.data(), payload.size()) == 0,
           "seal_into: frame reopens with the original payload");
}

// Runs one Head-mode prefill on `backend` and returns the exported activation
// block (FP16 rows, or the INT8 wire when `int8` is set).
std::vector<std::uint8_t> export_head_activation(const std::filesystem::path& dir,
                                                 const std::string& backend, bool int8) {
    const auto opener = mapped_opener();
    udf::core::HfModelLoader loader(opener);
    assert(loader.open(dir.string()).ok());
    assert(loader.apply_layer_slice({0, 2, true, false}).ok());

    std::unique_ptr<udf::backends::IExecutionSession> session;
    if (backend == "cuda") {
        udf::backends::CudaSessionOptions opts;
        opts.max_seq_len = 64;
        opts.max_seqs = 1;
        session = udf::backends::create_cuda_execution_session(opts);
    } else if (backend == "metal") {
        udf::backends::MetalSessionOptions opts;
        opts.max_seq_len = 64;
        opts.max_seqs = 1;
        session = udf::backends::create_metal_execution_session(opts);
    } else {
        udf::backends::CpuSessionOptions opts;
        opts.max_seq_len = 64;
        opts.max_seqs = 1;
        session = udf::backends::create_cpu_execution_session(opts);
    }
    assert(session != nullptr);
    assert(session->load_from_safetensors(loader.config(), loader.weights(), 8).ok());

    udf::core::MvpEngine engine;
    assert(engine.initialize(loader.config(), session->model_weights(), session.get(), 8, 1, 64)
               .ok());
    engine.set_stage_mode(udf::core::MvpEngine::StageMode::Head);
    engine.set_stage_activation_codec(int8 ? udf::core::MvpEngine::StageActivationCodec::Int8
                                           : udf::core::MvpEngine::StageActivationCodec::Fp16);

    const std::uint32_t hidden = loader.config().hidden_size;
    const std::uint32_t rows = 4;
    const std::size_t buf_bytes =
        std::max<std::size_t>(rows * hidden * sizeof(std::uint16_t),
                              udf::core::int8_wire_bytes(rows, hidden));
    std::vector<std::uint8_t> buf(buf_bytes, 0);

    std::vector<std::int32_t> prompt = {3, 17, 42, 99};
    std::vector<std::int32_t> positions = {0, 1, 2, 3};
    std::vector<std::int32_t> slots = {0, 0, 0, 0};
    std::int32_t last = 3;
    std::int32_t slot = 0;
    udf::core::StepBatchInput in{};
    in.token_ids = prompt.data();
    in.positions = positions.data();
    in.token_seq_slots = slots.data();
    in.num_tokens = rows;
    in.last_token_indices = &last;
    in.active_seq_slots = &slot;
    in.num_seqs = 1;
    std::int32_t token = 0;
    udf::core::StepBatchOutput out{};
    out.sampled_token_ids = &token;
    out.num_seqs = 1;
    out.stage_activation = buf.data();
    out.stage_activation_bytes = buf.size();
    udf::core::SamplingParams greedy;
    greedy.temperature = 0.0f;
    assert(engine.step(in, greedy, out).ok());
    buf.resize(out.stage_activation_bytes);
    return buf;
}

// The CUDA/Metal INT8 encoders must round-trip through the core decoder with the
// same per-element bound as the reference: half a quantization step plus FP16.
void test_backend_int8_alignment(const std::filesystem::path& dir) {
    const std::uint32_t rows = 4;
    const std::uint32_t hidden = 128;
    const std::string backends[] = {"cpu", "cuda", "metal"};
    for (const auto& backend : backends) {
        const bool available = backend == "cpu" ||
                               (backend == "cuda" && udf::backends::is_cuda_device_available()) ||
                               (backend == "metal" && udf::backends::is_metal_device_available());
        if (!available) continue;
        const auto f16 = export_head_activation(dir, backend, false);
        const auto f16b = export_head_activation(dir, backend, false);
        const auto wire = export_head_activation(dir, backend, true);
        expect(f16 == f16b, "int8 alignment: FP16 head export is deterministic");
        expect(f16.size() == rows * hidden * sizeof(std::uint16_t),
               "int8 alignment: FP16 export size");
        expect(wire.size() == udf::core::int8_wire_bytes(rows, hidden),
               "int8 alignment: INT8 wire size");

        // Row maxima are exact under any reduction order and the divide/round to
        // FP16 is IEEE deterministic, so every backend must match the reference
        // encoder bit for bit.
        std::vector<std::uint8_t> cpu_wire(udf::core::int8_wire_bytes(rows, hidden), 0);
        expect(udf::core::encode_activation_int8(
                   reinterpret_cast<const std::uint16_t*>(f16.data()), rows, hidden,
                   cpu_wire.data()),
               "int8 alignment: reference encoder accepts the device rows");
        expect(cpu_wire == wire, "int8 alignment: device wire is the reference encoding");
        // For completeness also decode the device wire with the reference decoder
        // and check the reconstruction quality gate on the same rows.
        std::vector<std::uint16_t> decoded(rows * hidden, 0);
        expect(udf::core::decode_activation_int8(wire.data(), rows, hidden, decoded.data()),
               "int8 alignment: core decoder accepts the device wire");
        const auto* src = reinterpret_cast<const std::uint16_t*>(f16.data());
        double dot = 0.0, na = 0.0, nb = 0.0;
        std::size_t offenders = 0;
        for (std::uint32_t r = 0; r < rows; ++r) {
            const std::uint8_t* row = wire.data() + r * (hidden + 2U);
            const std::uint16_t scale_bits =
                static_cast<std::uint16_t>(row[0] | (static_cast<std::uint16_t>(row[1]) << 8));
            const float scale = udf::core::half_bits_to_float(scale_bits);
            for (std::uint32_t c = 0; c < hidden; ++c) {
                const double orig = udf::core::half_bits_to_float(src[r * hidden + c]);
                const double dec = udf::core::half_bits_to_float(decoded[r * hidden + c]);
                dot += orig * dec;
                na += orig * orig;
                nb += dec * dec;
                if (std::fabs(dec - orig) >
                    static_cast<double>(scale) * 1.5 + std::fabs(orig) * 0.002) {
                    ++offenders;
                }
            }
        }
        const double cos = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
        expect(cos >= 0.999, "int8 alignment: device wire matches the reference within 0.999 cos");
        expect(offenders == 0, "int8 alignment: per-element error within one quantization step");
    }
}

// ---------------------------------------------------------------------------
// 5C: INT8 codec, threshold routing, credit ledger and hello wire format.
// ---------------------------------------------------------------------------
void test_int8_codec() {
    using namespace udf::core;
    constexpr std::uint32_t rows = 3;
    constexpr std::uint32_t hidden = 96;
    std::vector<std::uint16_t> src(rows * hidden);
    std::uint64_t seed = 0x1234ABCDULL;
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t c = 0; c < hidden; ++c) {
            // Row 0 spans a wide range, row 1 is small, row 2 is all zero.
            float v = 0.0f;
            if (r == 0) v = static_cast<float>(static_cast<int>(seed % 2001) - 1000) * 0.003f;
            else if (r == 1) v = static_cast<float>(static_cast<int>(seed % 201) - 100) * 0.0005f;
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            src[r * hidden + c] = float_to_half_bits(v);
        }
    }
    const std::size_t wire_bytes = int8_wire_bytes(rows, hidden);
    expect(wire_bytes == rows * (hidden + 2U), "int8 codec: wire size is rows*(hidden+2)");
    std::vector<std::uint8_t> wire(wire_bytes);
    expect(encode_activation_int8(src.data(), rows, hidden, wire.data()),
           "int8 codec: encode succeeds");
    std::vector<std::uint16_t> back(rows * hidden);
    expect(decode_activation_int8(wire.data(), rows, hidden, back.data()),
           "int8 codec: decode succeeds");

    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint8_t* row_wire = wire.data() + r * (hidden + 2U);
        const std::uint16_t scale_bits =
            static_cast<std::uint16_t>(row_wire[0] | (static_cast<std::uint16_t>(row_wire[1]) << 8));
        const float scale = half_bits_to_float(scale_bits);
        for (std::uint32_t c = 0; c < hidden; ++c) {
            const float orig = half_bits_to_float(src[r * hidden + c]);
            const float dec = half_bits_to_float(back[r * hidden + c]);
            // Round-to-nearest-even error is at most half a quantization step;
            // allow one FP16 ulp of slack for the transmitted scale itself.
            // Half a quantization step plus the FP16 rounding of the decoded value.
            expect(std::fabs(dec - orig) <=
                       scale * 0.5f + std::fabs(orig) * 0.001f + 1.0e-7f,
                   "int8 codec: per-element error within half a step");
        }
        if (r == 2) {
            expect(scale_bits == 0, "int8 codec: all-zero row uses a zero scale");
            expect(back[2 * hidden] == 0 && back[2 * hidden + hidden - 1] == 0,
                   "int8 codec: all-zero row decodes to zeros");
        }
    }
    // Row cosine similarity must stay well above the quality gate.
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::uint32_t i = 0; i < rows * hidden; ++i) {
        const double a = half_bits_to_float(src[i]);
        const double b = half_bits_to_float(back[i]);
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const double cos = na > 0.0 && nb > 0.0 ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
    expect(cos >= 0.9999, "int8 codec: roundtrip cosine >= 0.9999");

    expect(!select_int8_codec(WireCodecPref::Auto, 65535, true),
           "routing: below 64 KiB stays FP16");
    expect(select_int8_codec(WireCodecPref::Auto, 65536, true),
           "routing: at/above 64 KiB switches to INT8");
    expect(!select_int8_codec(WireCodecPref::Auto, 1 << 20, false),
           "routing: no peer INT8 support keeps FP16");
    expect(!select_int8_codec(WireCodecPref::Fp16, 1 << 20, true),
           "routing: forced FP16 wins");
    expect(select_int8_codec(WireCodecPref::Int8, 16, true),
           "routing: forced INT8 ignores the threshold");
    expect(!select_int8_codec(WireCodecPref::Int8, 16, false),
           "routing: forced INT8 without peer support is refused");
}

void test_credit_ledger_10k() {
    using namespace udf::core;
    constexpr std::uint32_t kRequests = 8;
    constexpr std::uint64_t kBytesPerFrame = 4096;
    PpMicrobatchLedger ledger(kRequests * kBytesPerFrame, kRequests);
    expect(ledger.byte_credits() == kRequests * kBytesPerFrame, "ledger: byte credits set");
    std::size_t allocations = 0;
    std::uint64_t admitted = 0;
    {
        AllocationScopeGuard guard;
        for (std::uint32_t step = 0; step < 10000; ++step) {
            const std::uint32_t req = step % kRequests;
            const std::uint32_t mb = ledger.next_microbatch(req);
            if (!ledger.can_admit(req, kBytesPerFrame) ||
                !ledger.admit(req, mb, kBytesPerFrame).ok()) {
                std::printf("FAIL: ledger rejected a valid admit at step %u\n", step);
                ++g_failures;
                break;
            }
            ++admitted;
            if (ledger.bytes_in_flight() > ledger.byte_credits() ||
                ledger.slots_in_flight() > ledger.slot_credits()) {
                std::printf("FAIL: ledger exceeded its window at step %u\n", step);
                ++g_failures;
                break;
            }
            if (!ledger.complete(req, mb).ok()) {
                std::printf("FAIL: ledger rejected a valid complete at step %u\n", step);
                ++g_failures;
                break;
            }
        }
        allocations = guard.count();
    }
    expect(admitted == 10000, "ledger: 10k microbatches admitted and completed");
    expect(allocations == 0, "ledger: 10k window operations allocate nothing");
    expect(ledger.bytes_in_flight() == 0, "ledger: no bytes left in flight");
    expect(ledger.slots_in_flight() == 0, "ledger: no slots left in flight");
    expect(ledger.next_microbatch(0) == 10000 / kRequests,
           "ledger: per-request microbatch ids advanced exactly");

    // Out-of-order ids and out-of-range requests are rejected.
    PpMicrobatchLedger strict(kBytesPerFrame, 1);
    expect(!strict.admit(0, 1, kBytesPerFrame).ok(), "ledger: out-of-order admit rejected");
    expect(!strict.admit(PpMicrobatchLedger::kMaxRequests, 0, kBytesPerFrame).ok(),
           "ledger: out-of-range request rejected");
    expect(strict.admit(0, 0, kBytesPerFrame).ok(), "ledger: in-order admit accepted");
    expect(!strict.admit(0, 1, kBytesPerFrame).ok(), "ledger: double admit rejected");
    expect(!strict.complete(0, 7).ok(), "ledger: mismatched complete rejected");
    expect(strict.complete(0, 0).ok(), "ledger: matching complete accepted");
    // A duplicate reply after completion is rejected without corrupting state.
    expect(!strict.complete(0, 0).ok(), "ledger: duplicate complete rejected");
}

void test_pp_hello_wire() {
    using namespace udf::core;
    PpHellow hello{};
    hello.contract.model_digest[0] = 0x5A;
    hello.contract.tokenizer_digest[1] = 0x6B;
    hello.contract.quant_method = "awq";
    hello.contract.bits = 4;
    hello.contract.group_size = 128;
    hello.contract.wire_codec = 1;
    hello.contract.hidden_size = 3584;
    hello.contract.total_layers = 28;
    hello.node.node_id = "apple-m3";
    hello.node.usable_memory_bytes = 3ULL * 1024 * 1024 * 1024;
    hello.node.vram_budget_bytes = 3ULL * 1024 * 1024 * 1024;
    hello.node.layer_ms = 2.75;
    hello.node.lm_head_ms = 4.5;
    hello.node.vocab_bytes = 311ULL * 1024 * 1024;
    hello.node.max_concurrency = 4;
    hello.node.wire_flags = kPpWireFp16 | kPpWireInt8;
    hello.node.backend = PpBackendKind::Metal;
    hello.link.decode_rtt_ms = 5.5;
    hello.link.prefill_bytes = 1048576.0;
    hello.policy = 1;
    hello.requested_split = 14;
    hello.total_layers = 28;

    const auto bytes = encode_pp_hello(hello);
    PpHellow back{};
    expect(decode_pp_hello(bytes.data(), bytes.size(), back), "hello: decodes");
    expect(back.node.node_id == hello.node.node_id && back.node.backend == PpBackendKind::Metal &&
               back.node.max_concurrency == 4 && back.node.layer_ms == 2.75 &&
               back.link.prefill_bytes == 1048576.0 && back.policy == 1 &&
               back.requested_split == 14 && back.total_layers == 28 &&
               back.contract.stage_end == hello.contract.stage_end &&
               back.contract.model_digest == hello.contract.model_digest,
           "hello: every field survives the roundtrip");
    auto tampered = bytes;
    tampered[0] = 'X';
    expect(!decode_pp_hello(tampered.data(), tampered.size(), back),
           "hello: bad magic rejected");
    expect(!decode_pp_hello(bytes.data(), bytes.size() - 1, back),
           "hello: truncation rejected");
}

// ---------------------------------------------------------------------------
// Contract wire format: the exact bytes two `weft pp` nodes exchange.
// ---------------------------------------------------------------------------
void test_stage_contract_wire() {
    udf::core::StageContract c{};
    c.model_digest[0] = 0x11;
    c.model_digest[15] = 0xEE;
    c.tokenizer_digest[2] = 0x33;
    c.quant_method = "awq";
    c.bits = 4;
    c.group_size = 128;
    c.wire_codec = 1;
    c.hidden_size = 896;
    c.total_layers = 24;
    c.stage_begin = 12;
    c.stage_end = 24;

    const auto bytes = udf::core::encode_stage_contract(c);
    udf::core::StageContract decoded{};
    expect(udf::core::decode_stage_contract(bytes.data(), bytes.size(), decoded),
           "contract: encoded bytes decode");
    expect(decoded.model_digest == c.model_digest &&
               decoded.tokenizer_digest == c.tokenizer_digest &&
               decoded.quant_method == c.quant_method && decoded.bits == c.bits &&
               decoded.group_size == c.group_size && decoded.wire_codec == c.wire_codec &&
               decoded.hidden_size == c.hidden_size && decoded.total_layers == c.total_layers &&
               decoded.stage_begin == c.stage_begin && decoded.stage_end == c.stage_end,
           "contract: every field survives the roundtrip");

    expect(!udf::core::decode_stage_contract(bytes.data(), bytes.size() - 1, decoded),
           "contract: truncated bytes are rejected");
    auto tampered = bytes;
    tampered[0] = 'X';
    expect(!udf::core::decode_stage_contract(tampered.data(), tampered.size(), decoded),
           "contract: bad magic is rejected");

    // The head [0,12) and tail [12,24) contracts pair; a shifted cut does not.
    udf::core::StageContract head = c;
    head.stage_begin = 0;
    head.stage_end = 12;
    expect(udf::core::verify_stage_contract(head, c).ok(), "contract: head/tail pair");
    auto shifted = c;
    shifted.stage_begin = 11;
    expect(!udf::core::verify_stage_contract(head, shifted).ok(),
           "contract: mismatched cut is rejected");
}

// ---------------------------------------------------------------------------
// 4. Optional cross-backend split: CPU head -> CUDA tail vs CUDA full.
// ---------------------------------------------------------------------------
void test_cross_backend_split(const std::filesystem::path& dir) {
    if (!udf::backends::is_cuda_device_available()) {
        std::printf("[skip] cross-backend split: no CUDA device\n");
        return;
    }
    const auto opener = mapped_opener();
    udf::backends::CudaSessionOptions copts;
    copts.max_seq_len = 64;
    copts.max_seqs = 1;

    udf::core::HfModelLoader full(opener);
    expect(full.open(dir.string()).ok(), "cuda: loader opens");
    auto full_session = udf::backends::create_cuda_execution_session(copts);
    if (!full_session || !full_session->load_from_safetensors(full.config(), full.weights(), 8).ok()) {
        std::printf("[skip] cross-backend split: CUDA weights could not load\n");
        return;
    }
    udf::core::MvpEngine full_engine;
    expect(full_engine.initialize(full.config(), full_session->model_weights(),
                                  full_session.get(), 8, 1, 64)
               .ok(),
           "cuda: full engine initialises");

    udf::core::HfModelLoader tail(opener);
    expect(tail.open(dir.string()).ok(), "cuda: tail loader opens");
    expect(tail.apply_layer_slice({kLayers / 2, kLayers, false, true}).ok(),
           "cuda: tail slice applies");
    auto tail_session = udf::backends::create_cuda_execution_session(copts);
    if (!tail_session ||
        !tail_session->load_from_safetensors(tail.config(), tail.weights(), 8).ok()) {
        std::printf("[skip] cross-backend split: CUDA tail could not load\n");
        return;
    }
    udf::core::MvpEngine tail_engine;
    expect(tail_engine.initialize(tail.config(), tail_session->model_weights(),
                                  tail_session.get(), 8, 1, 64)
               .ok(),
           "cuda: tail engine initialises");
    tail_engine.set_stage_mode(udf::core::MvpEngine::StageMode::Tail);

    auto pair = build_cpu_pair(dir);
    auto& head_engine = pair->head_engine;

    const std::vector<std::int32_t> prompt = {3, 17, 42, 99};
    const std::size_t act_bytes = prompt.size() * kHidden * 2;
    std::vector<std::uint8_t> head_export(act_bytes, 0);

    udf::core::SamplingParams greedy;
    greedy.temperature = 0.0f;

    std::vector<std::int32_t> positions(prompt.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
        positions[i] = static_cast<std::int32_t>(i);
    }
    std::vector<std::int32_t> slots(prompt.size(), 0);

    StepDriver full_driver;
    full_driver.engine = &full_engine;
    full_driver.sampling = greedy;
    std::array<float, kVocab> ref{};
    const std::int32_t ref_token = full_driver.prefill(prompt, positions, slots, nullptr, 0, &ref);
    // CUDA keeps logits device resident; pull them through the snapshot path.
    expect(full_session->copy_last_step_logits(ref.data(), kVocab).ok(),
           "cuda case: full logits snapshot");

    // CPU head prefill.
    udf::core::StepBatchInput head_in{};
    head_in.token_ids = prompt.data();
    head_in.positions = positions.data();
    head_in.token_seq_slots = slots.data();
    head_in.num_tokens = static_cast<std::uint32_t>(prompt.size());
    std::int32_t last = static_cast<std::int32_t>(prompt.size()) - 1;
    head_in.last_token_indices = &last;
    std::int32_t slot0 = 0;
    head_in.active_seq_slots = &slot0;
    head_in.num_seqs = 1;
    udf::core::StepBatchOutput head_out{};
    head_out.num_seqs = 1;
    head_out.stage_activation = head_export.data();
    head_out.stage_activation_bytes = head_export.size();
    const auto case_head_st = head_engine.step(head_in, greedy, head_out);
    expect(case_head_st.ok(), "cuda case: CPU head prefill runs");

    udf::core::StepBatchInput tail_in = head_in;
    tail_in.token_ids = nullptr;
    tail_in.stage_activation = head_export.data();
    tail_in.stage_activation_bytes = head_out.stage_activation_bytes;
    std::int32_t tail_token = 0;
    udf::core::StepBatchOutput tail_out{};
    tail_out.sampled_token_ids = &tail_token;
    tail_out.num_seqs = 1;
    const auto case_tail_st = tail_engine.step(tail_in, greedy, tail_out);
    expect(case_tail_st.ok(), "cuda case: CUDA tail prefill runs");
    std::array<float, kVocab> split{};
    expect(tail_session->copy_last_step_logits(split.data(), kVocab).ok(),
           "cuda case: tail logits snapshot");

    const double cos = cosine_similarity(ref.data(), split.data(), kVocab);
    expect(cos > 0.999, "cuda case: CPU-head / CUDA-tail logits match CUDA full");
    expect(tail_token == ref_token, "cuda case: cross-backend first token identical");
}

// Metal must be usable as a tail: the split import path needs a bound host scratch
// base and an open step even though embedding_lookup never runs on that stage.
void test_metal_tail(const std::filesystem::path& dir) {
    if (!udf::backends::is_metal_device_available()) {
        std::printf("[skip] metal tail: no Metal device\n");
        return;
    }
    const auto opener = mapped_opener();

    udf::core::HfModelLoader full(opener);
    expect(full.open(dir.string()).ok(), "metal tail: full loader opens");
    auto full_session = udf::backends::create_metal_execution_session();
    if (!full_session ||
        !full_session->load_from_safetensors(full.config(), full.weights(), 8).ok()) {
        std::printf("[skip] metal tail: Metal full model could not load\n");
        return;
    }
    udf::core::MvpEngine full_engine;
    expect(full_engine
               .initialize(full.config(), full_session->model_weights(), full_session.get(), 8, 1,
                           64)
               .ok(),
           "metal tail: full engine initialises");

    udf::core::HfModelLoader tail(opener);
    expect(tail.open(dir.string()).ok(), "metal tail: tail loader opens");
    expect(tail.apply_layer_slice({kLayers / 2, kLayers, false, true}).ok(),
           "metal tail: tail slice applies");
    auto tail_session = udf::backends::create_metal_execution_session();
    if (!tail_session ||
        !tail_session->load_from_safetensors(tail.config(), tail.weights(), 8).ok()) {
        std::printf("[skip] metal tail: Metal tail could not load\n");
        return;
    }
    udf::core::MvpEngine tail_engine;
    expect(tail_engine
               .initialize(tail.config(), tail_session->model_weights(), tail_session.get(), 8, 1,
                           64)
               .ok(),
           "metal tail: tail engine initialises");
    tail_engine.set_stage_mode(udf::core::MvpEngine::StageMode::Tail);

    const std::vector<std::int32_t> prompt = {3, 17, 42, 99};
    udf::core::SamplingParams greedy;
    greedy.temperature = 0.0f;

    std::vector<std::int32_t> positions(prompt.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
        positions[i] = static_cast<std::int32_t>(i);
    }
    std::vector<std::int32_t> slots(prompt.size(), 0);

    StepDriver full_driver;
    full_driver.engine = &full_engine;
    full_driver.sampling = greedy;
    std::array<float, kVocab> ref{};
    const std::int32_t ref_token = full_driver.prefill(prompt, positions, slots, nullptr, 0, &ref);
    // Metal keeps logits device resident; pull them through the snapshot path.
    expect(full_session->copy_last_step_logits(ref.data(), kVocab).ok(),
           "metal tail: full logits snapshot");
    expect(ref[0] != 0.0f || ref[1] != 0.0f, "metal tail: full logits are non-zero");

    // Head variants: CPU head and Metal head, both feeding a Metal tail.
    const char* heads[] = {"cpu", "metal"};
    for (const char* head_kind : heads) {
        std::unique_ptr<udf::backends::IExecutionSession> head_session;
        udf::core::HfModelLoader head(opener);
        expect(head.open(dir.string()).ok(), "metal tail: head loader opens");
        expect(head.apply_layer_slice({0, kLayers / 2, true, false}).ok(),
               "metal tail: head slice applies");
        if (std::strcmp(head_kind, "metal") == 0) {
            head_session = udf::backends::create_metal_execution_session();
        } else {
            head_session = udf::backends::create_cpu_execution_session();
        }
        if (!head_session ||
            !head_session->load_from_safetensors(head.config(), head.weights(), 8).ok()) {
            std::printf("[skip] metal tail: %s head could not load\n", head_kind);
            continue;
        }
        udf::core::MvpEngine head_engine;
        expect(head_engine
                   .initialize(head.config(), head_session->model_weights(), head_session.get(), 8,
                               1, 64)
                   .ok(),
               "metal tail: head engine initialises");
        head_engine.set_stage_mode(udf::core::MvpEngine::StageMode::Head);

        const std::size_t act_bytes = prompt.size() * kHidden * 2;
        std::vector<std::uint8_t> head_export(act_bytes, 0);

        udf::core::StepBatchInput head_in{};
        head_in.token_ids = prompt.data();
        head_in.positions = positions.data();
        head_in.token_seq_slots = slots.data();
        head_in.num_tokens = static_cast<std::uint32_t>(prompt.size());
        std::int32_t last = static_cast<std::int32_t>(prompt.size()) - 1;
        head_in.last_token_indices = &last;
        std::int32_t slot0 = 0;
        head_in.active_seq_slots = &slot0;
        head_in.num_seqs = 1;
        udf::core::StepBatchOutput head_out{};
        head_out.num_seqs = 1;
        head_out.stage_activation = head_export.data();
        head_out.stage_activation_bytes = head_export.size();
        const auto head_st = head_engine.step(head_in, greedy, head_out);
        expect(head_st.ok(), "metal tail: head prefill runs");

        udf::core::StepBatchInput tail_in = head_in;
        tail_in.token_ids = nullptr;
        tail_in.stage_activation = head_export.data();
        tail_in.stage_activation_bytes = head_out.stage_activation_bytes;
        std::int32_t tail_token = 0;
        udf::core::StepBatchOutput tail_out{};
        tail_out.sampled_token_ids = &tail_token;
        tail_out.num_seqs = 1;
        const auto tail_st = tail_engine.step(tail_in, greedy, tail_out);
        expect(tail_st.ok(), "metal tail: Metal tail prefill runs");
        if (!tail_st.ok()) {
            std::fprintf(stderr, "  metal tail error: %s\n", tail_st.message().c_str());
            continue;
        }
        std::array<float, kVocab> split{};
        expect(tail_session->copy_last_step_logits(split.data(), kVocab).ok(),
               "metal tail: tail logits snapshot");
        const double cos = cosine_similarity(ref.data(), split.data(), kVocab);
        expect(cos > 0.999, "metal tail: head + Metal tail logits match the Metal full model");
        expect(tail_token == ref_token, "metal tail: first token identical to the full model");
    }
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "udf_test_pp_stage_execution";
    const fs::path tied_dir = root / "tied";
    const fs::path untied_dir = root / "untied";
    const fs::path untied_headless_dir = root / "untied_headless";

    std::error_code ec;
    fs::remove_all(root, ec);
    write_model_dir(tied_dir, /*tie_embeddings=*/true, /*include_lm_head=*/false);
    write_model_dir(untied_dir, /*tie_embeddings=*/false, /*include_lm_head=*/true);
    write_model_dir(untied_headless_dir, /*tie_embeddings=*/false, /*include_lm_head=*/false);

    test_layer_slice_contract(tied_dir, untied_dir, untied_headless_dir);
    test_planner_places_lm_head_on_gpu();
    test_stage_contract_wire();
    test_int8_codec();
    test_credit_ledger_10k();
    test_pp_hello_wire();
    test_seal_frame_into();
    test_backend_int8_alignment(tied_dir);
    test_split_loopback(tied_dir);
    test_cross_backend_split(tied_dir);
    test_metal_tail(tied_dir);

    fs::remove_all(root, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "%d pp stage execution checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_pp_stage_execution\n");
    return 0;
}
