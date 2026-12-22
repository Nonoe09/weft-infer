// Cross-platform unit test for Split-GGUF multi-shard loading, directory
// aggregation helpers, and safe skipping of non-LM auxiliary tensors (v.*/mm.*/vision.*).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "gguf_split_support.hpp"
#include "gguf_test_support.hpp"
#include "test_temp_dir.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/gguf.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/pal/mapped_file.hpp"

namespace {

using namespace udf;
namespace fs = std::filesystem;

void expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void write_bytes(const fs::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    expect(static_cast<bool>(f), "open for write: " + path.string());
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    expect(static_cast<bool>(f), "write bytes: " + path.string());
}

struct TinyTensorSpec {
    std::string name;
    std::uint32_t type = 0; // GgmlType
    std::vector<std::uint64_t> dims;
    std::vector<std::uint8_t> bytes;
};

struct TinyModelData {
    std::vector<TinyTensorSpec> tensors;
    std::uint32_t hidden = 64;
    std::uint32_t intermediate = 64;
    std::uint32_t n_heads = 2;
    std::uint32_t n_kv_heads = 2;
    std::uint32_t n_layers = 2;
    std::uint32_t vocab = 32;
};

std::vector<float> make_det(std::size_t n, std::uint32_t seed, float scale = 0.08f) {
    std::vector<float> v(n);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < n; ++i) {
        s = s * 1664525U + 1013904223U;
        const float u = static_cast<float>(static_cast<std::int32_t>(s >> 8) - (1 << 23)) /
                        static_cast<float>(1 << 23);
        v[i] = u * scale;
    }
    return v;
}

TinyModelData make_tiny_model(std::uint32_t hidden = 64, std::uint32_t n_layers = 2) {
    TinyModelData m;
    m.hidden = hidden;
    m.intermediate = hidden;
    m.n_heads = 2;
    m.n_kv_heads = 2;
    m.n_layers = n_layers;
    m.vocab = 32;

    auto add_f16 = [&](const std::string& name, std::uint64_t cols, std::uint64_t rows,
                       std::uint32_t seed) {
        const auto vals = make_det(static_cast<std::size_t>(cols * rows), seed);
        m.tensors.push_back({name, static_cast<std::uint32_t>(core::GgmlType::F16),
                             {cols, rows}, gguf_test::f16_bytes(vals)});
    };
    auto add_f32_ones = [&](const std::string& name, std::uint64_t n) {
        std::vector<float> ones(static_cast<std::size_t>(n), 1.0f);
        std::vector<std::uint8_t> bytes(ones.size() * sizeof(float));
        std::memcpy(bytes.data(), ones.data(), bytes.size());
        m.tensors.push_back({name, static_cast<std::uint32_t>(core::GgmlType::F32),
                             {n}, std::move(bytes)});
    };

    add_f16("token_embd.weight", m.hidden, m.vocab, 1U);
    add_f32_ones("output_norm.weight", m.hidden);
    add_f16("output.weight", m.hidden, m.vocab, 2U);
    for (std::uint32_t l = 0; l < m.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const std::uint32_t base_seed = 100U + l * 31U;
        add_f32_ones(p + "attn_norm.weight", m.hidden);
        add_f32_ones(p + "ffn_norm.weight", m.hidden);
        add_f16(p + "attn_q.weight", m.hidden, m.hidden, base_seed + 1U);
        add_f16(p + "attn_k.weight", m.hidden, m.hidden, base_seed + 2U);
        add_f16(p + "attn_v.weight", m.hidden, m.hidden, base_seed + 3U);
        add_f16(p + "attn_output.weight", m.hidden, m.hidden, base_seed + 4U);
        add_f16(p + "ffn_gate.weight", m.hidden, m.intermediate, base_seed + 5U);
        add_f16(p + "ffn_up.weight", m.hidden, m.intermediate, base_seed + 6U);
        add_f16(p + "ffn_down.weight", m.intermediate, m.hidden, base_seed + 7U);
    }
    return m;
}

void add_model_meta(gguf_test::Builder& b, const TinyModelData& m) {
    b.kv_string("general.architecture", "qwen2");
    b.kv_u32("qwen2.block_count", m.n_layers);
    b.kv_u32("qwen2.embedding_length", m.hidden);
    b.kv_u32("qwen2.attention.head_count", m.n_heads);
    b.kv_u32("qwen2.attention.head_count_kv", m.n_kv_heads);
    b.kv_u32("qwen2.feed_forward_length", m.intermediate);
    b.kv_u32("qwen2.context_length", 128U);
    b.kv_f32("qwen2.rope.freq_base", 10000.0f);
    b.kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    b.kv_string("tokenizer.ggml.model", "gpt2");
    std::vector<std::string> vocab(m.vocab);
    for (std::uint32_t i = 0; i < m.vocab; ++i) {
        vocab[i] = "t" + std::to_string(i);
    }
    b.kv_array_string("tokenizer.ggml.tokens", vocab);
    b.kv_u32("tokenizer.ggml.bos_token_id", 0U);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1U);
}

void add_tensors(gguf_test::Builder& b, const std::vector<TinyTensorSpec>& ts) {
    for (const auto& t : ts) {
        b.tensor(t.name, t.type, t.dims, t.bytes);
    }
}

void test_filename_parsing() {
    core::GgufSplitFilename sf;
    expect(core::parse_gguf_split_filename("Qwen3-30B-Q4_K_M-00001-of-00003.gguf", sf),
           "parse valid shard 1 filename");
    expect(sf.prefix == "Qwen3-30B-Q4_K_M", "split prefix");
    expect(sf.index_1based == 1U && sf.count == 3U && sf.suffix == ".gguf", "split fields");
    expect(core::format_gguf_split_filename(sf, 2U) == "Qwen3-30B-Q4_K_M-00002-of-00003.gguf",
           "format shard 2 filename");
    expect(!core::parse_gguf_split_filename("model.gguf", sf), "single file not split");
    expect(!core::parse_gguf_split_filename("model-00001-of-00001.gguf", sf),
           "count=1 rejected");
    expect(!core::parse_gguf_split_filename("model-00004-of-00003.gguf", sf),
           "index > count rejected");
    expect(!core::parse_gguf_split_filename("model-00000-of-00003.gguf", sf),
           "index == 0 rejected");
}

std::vector<float> run_forward_logits(const core::GgufModelLoader& loader,
                                      const std::vector<std::int32_t>& prompt) {
    const auto& cfg = loader.config();
    backends::CpuSessionOptions opts;
    opts.max_seq_len = 64U;
    opts.max_seqs = 1U;
    auto session = backends::create_cpu_execution_session(opts);
    expect(session != nullptr, "create CPU session");
    auto lst = session->load_from_gguf(cfg, loader, 16U);
    expect(lst.ok(), "load_from_gguf CPU: " + lst.message());

    core::MvpEngine engine;
    auto est = engine.initialize(cfg, session->model_weights(), session.get(), 16U, 1U, 64U);
    expect(est.ok(), "engine initialize: " + est.message());

    std::vector<std::int32_t> positions(prompt.size());
    for (std::size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<std::int32_t>(i);
    std::vector<std::int32_t> slots(prompt.size(), 0);
    const std::int32_t last = static_cast<std::int32_t>(prompt.size() - 1);
    const std::int32_t slot = 0;
    const std::int32_t* hist = prompt.data();
    const std::uint32_t hist_len = static_cast<std::uint32_t>(prompt.size());
    core::StepBatchInput in;
    in.token_ids = prompt.data();
    in.positions = positions.data();
    in.token_seq_slots = slots.data();
    in.num_tokens = static_cast<std::uint32_t>(prompt.size());
    in.last_token_indices = &last;
    in.active_seq_slots = &slot;
    in.num_seqs = 1;
    in.history_ptrs = &hist;
    in.history_lens = &hist_len;
    in.return_all_logits = true;
    core::SamplingParams sampling;
    sampling.temperature = 0.0f;
    core::StepBatchOutput out;
    auto sq = engine.step(in, sampling, out);
    expect(sq.ok(), "engine.step: " + sq.message());

    const std::size_t offset = (prompt.size() - 1U) * cfg.vocab_size;
    return std::vector<float>(out.logits + offset, out.logits + offset + cfg.vocab_size);
}

void test_three_shard_parity_and_errors() {
    const fs::path dir = test_support::make_unique_temp_dir("split_gguf");
    expect(!dir.empty(), "create temp dir");

    const TinyModelData m = make_tiny_model(64, 2);

    // Single-file reference
    gguf_test::Builder single_b;
    add_model_meta(single_b, m);
    add_tensors(single_b, m.tensors);
    const auto single_bytes = single_b.build();
    const fs::path single_path = dir / "single.gguf";
    write_bytes(single_path, single_bytes);

    // 3 shards
    std::vector<TinyTensorSpec> s_tensors[3];
    for (std::size_t i = 0; i < m.tensors.size(); ++i) {
        s_tensors[i % 3U].push_back(m.tensors[i]);
    }
    std::uint64_t expected_total_bytes = 0;
    for (std::uint32_t s = 0; s < 3U; ++s) {
        gguf_test::Builder sb;
        if (s == 0U) {
            add_model_meta(sb, m);
            sb.kv_u64("split.tensors.count", static_cast<std::uint64_t>(m.tensors.size()));
        }
        sb.kv_u32("split.no", s);
        sb.kv_u32("split.count", 3U);
        add_tensors(sb, s_tensors[s]);
        const auto bytes = sb.build();
        expected_total_bytes += static_cast<std::uint64_t>(bytes.size());
        char fname[64];
        std::snprintf(fname, sizeof(fname), "model-%05u-of-00003.gguf", s + 1U);
        write_bytes(dir / fname, bytes);
    }

    const fs::path shard1 = dir / "model-00001-of-00003.gguf";
    const fs::path shard2 = dir / "model-00002-of-00003.gguf";

    // Directory aggregation sizing check
    const auto plan = weft::resolve_gguf_shard_paths(shard2.string());
    expect(plan.is_split && plan.redirected_to_shard1 && plan.expected_count == 3U,
           "shard 2 resolves to split set");
    expect(plan.primary_path == shard1.string(), "primary_path points to shard 1");
    expect(plan.missing_paths.empty(), "no missing shards");
    expect(weft::gguf_shard_plan_total_bytes(plan) == expected_total_bytes,
           "total size equals sum of 3 shards");

    // Load single-file reference
    weft::MappedGgufSet single_set;
    expect(weft::map_gguf_set_ro(single_path.string(), single_set, false).ok(), "map single");
    core::GgufModelLoader single_loader;
    expect(weft::open_gguf_model_from_set(single_set, single_loader, false).ok(), "open single");

    // Load split set from shard 1
    weft::MappedGgufSet split1_set;
    expect(weft::map_gguf_set_ro(shard1.string(), split1_set, false).ok(), "map split1");
    core::GgufModelLoader split1_loader;
    expect(weft::open_gguf_model_from_set(split1_set, split1_loader, false).ok(), "open split1");
    expect(split1_loader.reader().shards().size() == 3U, "reader has 3 shards");
    expect(split1_loader.reader().total_file_bytes() == expected_total_bytes,
           "reader total_file_bytes matches sum");

    // Load split set from shard 2 (auto-redirect)
    weft::MappedGgufSet split2_set;
    expect(weft::map_gguf_set_ro(shard2.string(), split2_set, false).ok(), "map split2");
    core::GgufModelLoader split2_loader;
    expect(weft::open_gguf_model_from_set(split2_set, split2_loader, false).ok(), "open split2");

    const std::vector<std::int32_t> prompt = {1, 2, 3, 4};
    const auto logits_single = run_forward_logits(single_loader, prompt);
    const auto logits_split1 = run_forward_logits(split1_loader, prompt);
    const auto logits_split2 = run_forward_logits(split2_loader, prompt);
    expect(logits_single.size() == logits_split1.size(), "logits size match");
    for (std::size_t i = 0; i < logits_single.size(); ++i) {
        expect(logits_single[i] == logits_split1[i], "single vs split1 exact parity");
        expect(logits_single[i] == logits_split2[i], "single vs split2 exact parity");
    }

    // Error test 1: split.count mismatch
    {
        gguf_test::Builder bad_b;
        add_model_meta(bad_b, m);
        bad_b.kv_u32("split.no", 0U);
        bad_b.kv_u32("split.count", 4U);
        add_tensors(bad_b, s_tensors[0]);
        const auto bad_bytes = bad_b.build();
        core::GgufReader bad_reader;
        const std::vector<core::GgufShardView> views = {
            {bad_bytes.data(), bad_bytes.size()},
            {split1_set.views[1].data, split1_set.views[1].size},
            {split1_set.views[2].data, split1_set.views[2].size},
        };
        auto st = bad_reader.open_sharded(views);
        expect(!st.ok(), "split.count mismatch must fail");
    }

    // Error test 2: missing shard
    {
        const fs::path shard3 = dir / "model-00003-of-00003.gguf";
        fs::remove(shard3);
        weft::MappedGgufSet miss_set;
        auto st = weft::map_gguf_set_ro(shard1.string(), miss_set, false);
        expect(!st.ok(), "missing shard must fail");
        expect(st.message().find("00003-of-00003") != std::string::npos,
               "error message names missing shard");
    }
}

void test_auxiliary_tensor_skip() {
    const TinyModelData m = make_tiny_model(64, 1);

    std::vector<std::uint8_t> zeros(64 * sizeof(float), 0U);
    gguf_test::Builder aux_b;
    add_model_meta(aux_b, m);
    add_tensors(aux_b, m.tensors);
    aux_b.tensor("v.blk.0.attn_out.bias", static_cast<std::uint32_t>(core::GgmlType::F32), {64}, zeros);
    aux_b.tensor("mm.0.bias", static_cast<std::uint32_t>(core::GgmlType::F32), {64}, zeros);
    aux_b.tensor("vision.proj.bias", static_cast<std::uint32_t>(core::GgmlType::F32), {64}, zeros);
    const auto bytes_aux = aux_b.build();

    core::GgufModelLoader loader;
    auto st = loader.open(bytes_aux.data(), bytes_aux.size());
    expect(st.ok(), "auxiliary tensors skipped safely: " + st.message());
    expect(loader.skipped_auxiliary_tensor_count() == 3U, "skipped count == 3");

    const auto logits = run_forward_logits(loader, {1, 2, 3});
    expect(!logits.empty() && std::isfinite(logits[0]), "forward succeeds after skip");

    // Genuine unknown LM tensor must still fail loudly.
    gguf_test::Builder bad_b;
    add_model_meta(bad_b, m);
    add_tensors(bad_b, m.tensors);
    bad_b.tensor("blk.0.unknown_lm_tensor.weight", static_cast<std::uint32_t>(core::GgmlType::F32), {64}, zeros);
    const auto bytes_bad = bad_b.build();
    core::GgufModelLoader bad_loader;
    expect(!bad_loader.open(bytes_bad.data(), bytes_bad.size()).ok(),
           "unknown LM tensor must still be rejected");
}

} // namespace

int main() {
    test_filename_parsing();
    test_three_shard_parity_and_errors();
    test_auxiliary_tensor_skip();
    std::cout << "test_split_gguf: all checks passed\n";
    return 0;
}
