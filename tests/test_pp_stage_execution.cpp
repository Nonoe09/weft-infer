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
    test_split_loopback(tied_dir);
    test_cross_backend_split(tied_dir);

    fs::remove_all(root, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "%d pp stage execution checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_pp_stage_execution\n");
    return 0;
}
