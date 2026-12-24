// v0.2.2 Step 2: End-to-end tests for `weft bench` standardized suites and `--compare` gate.

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "bench/bench_suites.hpp"
#include "gguf_test_support.hpp"
#include "test_temp_dir.hpp"
#include "weft_commands.hpp"

#include "udf/core/gguf_quant.hpp"

namespace {

using udf::core::GgmlType;

float det_float(std::uint64_t& seed, float scale) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::int32_t c = static_cast<std::int32_t>((seed >> 33) % 2001ULL) - 1000;
    return static_cast<float>(c) * (scale / 1000.0f);
}

std::vector<std::uint8_t> build_tiny_gguf() {
    const std::vector<std::string> tokens = {
        "<s>", "</s>", "<|im_start|>", "<|im_end|>", "h", "e", "l", "o", "he",
        "hel", "hell", "hello", "\xC4\xA0", "w", "orld", "world", "\xC4\xA0world",
        "a", "b", "c", "d", "f", "g", "i", "j", "k", "m", "n", "p", "q", "r",
        "s", "t", "u", "v", "x", "y", "z", ".", ",", "!", "?", ":", ";", "-",
        "+", "=", "/", "or", "orl", "\n", " ", "0", "1", "2", "3", "4", "5",
        "6", "7", "8", "9", "{", "}", "(", ")", "_", "*", "int", "return",
    };
    std::vector<std::int32_t> types(tokens.size(), 1);
    types[0] = types[1] = types[2] = types[3] = 3;
    const std::vector<std::string> merges = {"h e", "he l", "hel l", "hell o"};

    const std::uint32_t hidden = 256;
    const std::uint32_t heads = 8;
    const std::uint32_t kv_heads = 4;
    const std::uint32_t head_dim = 32;
    const std::uint32_t inter = 512;
    const std::uint32_t vocab = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t q_dim = heads * head_dim;
    const std::uint32_t kv_dim = kv_heads * head_dim;

    std::uint64_t seed = 0xB34C4001ULL;
    auto fill = [&](std::size_t n, float scale, float bias = 0.0f) {
        std::vector<float> v(n);
        for (auto& x : v) x = bias + det_float(seed, scale);
        return v;
    };

    gguf_test::Builder b(3);
    b.kv_string("general.architecture", "qwen2");
    b.kv_u32("qwen2.block_count", 1);
    b.kv_u32("qwen2.embedding_length", hidden);
    b.kv_u32("qwen2.attention.head_count", heads);
    b.kv_u32("qwen2.attention.head_count_kv", kv_heads);
    b.kv_u32("qwen2.feed_forward_length", inter);
    b.kv_u32("qwen2.context_length", 4096);
    b.kv_f32("qwen2.rope.freq_base", 10000.0f);
    b.kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    b.kv_string("tokenizer.ggml.model", "gpt2");
    b.kv_array_string("tokenizer.ggml.tokens", tokens);
    b.kv_array_i32("tokenizer.ggml.token_type", types);
    b.kv_array_string("tokenizer.ggml.merges", merges);
    b.kv_u32("tokenizer.ggml.bos_token_id", 0);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);

    auto add = [&](const std::string& name, GgmlType type, std::size_t in, std::size_t out,
                   const std::vector<float>& values) {
        b.tensor(name, static_cast<std::uint32_t>(type), {in, out},
                 gguf_test::pack_rows(type, values, out, in));
    };

    b.tensor("token_embd.weight", static_cast<std::uint32_t>(GgmlType::F16),
             {hidden, vocab}, gguf_test::f16_bytes(fill(static_cast<std::size_t>(vocab) * hidden, 0.1f)));
    b.tensor("blk.0.attn_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
             {hidden}, gguf_test::f16_bytes(fill(hidden, 0.02f, 1.0f)));
    add("blk.0.attn_q.weight", GgmlType::Q8_0, hidden, q_dim, fill(static_cast<std::size_t>(q_dim) * hidden, 0.12f));
    add("blk.0.attn_k.weight", GgmlType::Q8_0, hidden, kv_dim, fill(static_cast<std::size_t>(kv_dim) * hidden, 0.12f));
    add("blk.0.attn_v.weight", GgmlType::Q8_0, hidden, kv_dim, fill(static_cast<std::size_t>(kv_dim) * hidden, 0.12f));
    add("blk.0.attn_o.weight", GgmlType::Q8_0, q_dim, hidden, fill(static_cast<std::size_t>(hidden) * q_dim, 0.12f));
    b.tensor("blk.0.ffn_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
             {hidden}, gguf_test::f16_bytes(fill(hidden, 0.02f, 1.0f)));
    add("blk.0.ffn_gate.weight", GgmlType::Q4_K, hidden, inter, fill(static_cast<std::size_t>(inter) * hidden, 0.12f));
    add("blk.0.ffn_up.weight", GgmlType::Q4_K, hidden, inter, fill(static_cast<std::size_t>(inter) * hidden, 0.12f));
    add("blk.0.ffn_down.weight", GgmlType::Q4_K, inter, hidden, fill(static_cast<std::size_t>(hidden) * inter, 0.12f));
    b.tensor("output_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
             {hidden}, gguf_test::f16_bytes(fill(hidden, 0.02f, 1.0f)));
    add("output.weight", GgmlType::Q6_K, hidden, vocab, fill(static_cast<std::size_t>(vocab) * hidden, 0.2f));
    return b.build();
}

int run_cmd(std::vector<std::string> args) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (auto& s : args) argv.push_back(s.data());
    return weft::cmd_bench(static_cast<int>(argv.size()), argv.data());
}

std::string read_file(const std::filesystem::path& p) {
    std::ifstream ifs(p);
    assert(ifs.good());
    return std::string((std::istreambuf_iterator<char>(ifs)),
                       std::istreambuf_iterator<char>());
}

void write_file(const std::filesystem::path& p, const std::string& content) {
    std::ofstream ofs(p);
    assert(ofs.good());
    ofs << content;
}

std::string extract_first_sha256(const std::string& json) {
    const std::string key = "\"output_sha256\": \"";
    const auto pos = json.find(key);
    assert(pos != std::string::npos);
    const auto start = pos + key.size();
    const auto end = json.find('"', start);
    assert(end != std::string::npos);
    return json.substr(start, end - start);
}

void replace_first(std::string& s, const std::string& from, const std::string& to) {
    const auto pos = s.find(from);
    assert(pos != std::string::npos);
    s.replace(pos, from.size(), to);
}

void test_deterministic_compare_gates() {
    const std::string h_ok(64, 'a');
    const std::string h_bad(64, 'b');

    weft::BenchReport base;
    base.has_single = true;
    weft::BenchSingleResult bs;
    bs.target_prompt_tokens = 512;
    bs.decode_tok_s = 100.0;
    bs.ttft_ms = 100.0;
    bs.output_sha256 = h_ok;
    base.single.push_back(bs);
    const std::string base_json = weft::serialize_bench_json(base);

    std::string table;
    std::string err;

    // 1. decode_tok_s drop 2.5% (<= 3.0%) and ttft increase 5.0% (<= 10.0%) -> PASS
    {
        weft::BenchReport cur = base;
        cur.single[0].decode_tok_s = 97.5;
        cur.single[0].ttft_ms = 105.0;
        const bool ok = weft::compare_bench_reports(cur, base_json, 3.0, 10.0, true, table, err);
        assert(err.empty());
        assert(ok);
    }
    // 2. decode_tok_s drop 4.0% (> 3.0%) -> FAIL
    {
        weft::BenchReport cur = base;
        cur.single[0].decode_tok_s = 96.0;
        cur.single[0].ttft_ms = 100.0;
        const bool ok = weft::compare_bench_reports(cur, base_json, 3.0, 10.0, true, table, err);
        assert(err.empty());
        assert(!ok);
    }
    // 3. ttft_ms increase 15.0% (> 10.0%) -> FAIL
    {
        weft::BenchReport cur = base;
        cur.single[0].decode_tok_s = 100.0;
        cur.single[0].ttft_ms = 115.0;
        const bool ok = weft::compare_bench_reports(cur, base_json, 3.0, 10.0, true, table, err);
        assert(err.empty());
        assert(!ok);
    }
    // 4. output_sha256 mismatch with require_exact_hash=true -> FAIL
    {
        weft::BenchReport cur = base;
        cur.single[0].output_sha256 = h_bad;
        const bool ok = weft::compare_bench_reports(cur, base_json, 3.0, 10.0, true, table, err);
        assert(err.empty());
        assert(!ok);
    }
    std::cout << "[PASS] deterministic compare_bench_reports gates\n";
}

} // namespace

int main() {
    test_deterministic_compare_gates();
    test_support::ScopedTempDir tmp("weft_test_bench");
    assert(tmp.ok());
    const auto model_path = tmp.path() / "tiny.gguf";
    const auto bytes = build_tiny_gguf();
    {
        std::ofstream ofs(model_path, std::ios::binary);
        assert(ofs.good());
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }

    const auto report1 = tmp.path() / "report1.json";
    const auto report2 = tmp.path() / "report2.json";
    const auto bad_dec = tmp.path() / "bad_decode.json";
    const auto bad_hash = tmp.path() / "bad_hash.json";

    // Run 1: self-hosted all suites (single + agent + concurrent).
    const int rc1 = run_cmd({
        "bench",
        "--model", model_path.string(),
        "--backend", "cpu",
        "--suite", "all",
        "--prompt-tokens", "16",
        "--gen-tokens", "8",
        "--agent-prefix-tokens", "16",
        "--agent-turns", "3",
        "--clients", "2",
        "--warmup", "1",
        "--max-seq-len", "4096",
        "--output", report1.string(),
    });
    assert(rc1 == 0);

    const std::string j1 = read_file(report1);
    assert(j1.find("\"schema_version\": 1") != std::string::npos);
    assert(j1.find("\"weft_version\":") != std::string::npos);
    assert(j1.find("\"hardware\":") != std::string::npos);
    assert(j1.find("\"planner_summary\":") != std::string::npos);
    assert(j1.find("\"errors\": 0") != std::string::npos);
    const std::string hash1 = extract_first_sha256(j1);
    assert(hash1.size() == 64U);

    // Run 2: compare against report1 with --require-exact-hash (allow generous timing jitter on CI).
    const int rc2 = run_cmd({
        "bench",
        "--model", model_path.string(),
        "--backend", "cpu",
        "--suite", "single",
        "--prompt-tokens", "16",
        "--gen-tokens", "8",
        "--warmup", "1",
        "--max-seq-len", "4096",
        "--output", report2.string(),
        "--compare", report1.string(),
        "--max-decode-drop-pct", "100.0",
        "--max-ttft-regress-pct", "100000.0",
        "--require-exact-hash",
    });
    assert(rc2 == 0);

    const std::string j2 = read_file(report2);
    const std::string hash2 = extract_first_sha256(j2);
    assert(hash1 == hash2);

    // Negative gate 1: simulate a >3% decode_tok_s drop by inflating baseline decode_tok_s.
    std::string j_bad_dec = j2;
    const std::string dec_key = "\"decode_tok_s\": ";
    const auto dpos = j_bad_dec.find(dec_key);
    assert(dpos != std::string::npos);
    const auto dstart = dpos + dec_key.size();
    const auto dend = j_bad_dec.find(',', dstart);
    assert(dend != std::string::npos);
    j_bad_dec.replace(dstart, dend - dstart, "999999.0000");
    write_file(bad_dec, j_bad_dec);

    const int rc_bad_dec = run_cmd({
        "bench",
        "--model", model_path.string(),
        "--backend", "cpu",
        "--suite", "single",
        "--prompt-tokens", "16",
        "--gen-tokens", "8",
        "--warmup", "0",
        "--max-seq-len", "4096",
        "--compare", bad_dec.string(),
        "--max-decode-drop-pct", "3.0",
        "--max-ttft-regress-pct", "100000.0",
    });
    assert(rc_bad_dec != 0);

    // Negative gate 2: simulate output_sha256 mismatch with --require-exact-hash.
    std::string j_bad_hash = j2;
    replace_first(j_bad_hash, hash2, std::string(64, '0'));
    write_file(bad_hash, j_bad_hash);

    const int rc_bad_hash = run_cmd({
        "bench",
        "--model", model_path.string(),
        "--backend", "cpu",
        "--suite", "single",
        "--prompt-tokens", "16",
        "--gen-tokens", "8",
        "--warmup", "0",
        "--max-seq-len", "4096",
        "--compare", bad_hash.string(),
        "--max-decode-drop-pct", "100.0",
        "--max-ttft-regress-pct", "100000.0",
        "--require-exact-hash",
    });
    assert(rc_bad_hash != 0);

    std::cout << "test_bench PASSED\n";
    return 0;
}
