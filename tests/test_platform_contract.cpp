// Platform contract tests (RFC-007): streaming tool/reasoning split, auditable
// fidelity and priority admission policy.
//
// These are the pure-core primitives the serve layer will be built on, so they are
// tested here without sockets, models or threads.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "udf/core/fidelity.hpp"
#include "udf/core/json_canonical.hpp"
#include "udf/core/kv_q8.hpp"
#include "udf/core/reasoning_stream.hpp"
#include "udf/core/scheduler.hpp"
#include "udf/core/tool_call_stream.hpp"
#include "udf/core/tool_wait_policy.hpp"

namespace {

int g_failures = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

bool has(const std::string& s, const char* needle) {
    return s.find(needle) != std::string::npos;
}

// Feeds `text` in fixed-size pieces to simulate token boundaries landing anywhere.
void feed(udf::core::ToolCallStream& p, const std::string& text, std::size_t chunk, std::string& content,
          std::string& args) {
    for (std::size_t i = 0; i < text.size(); i += chunk) {
        p.push(std::string_view(text).substr(i, chunk), content, args);
    }
    p.finish(content, args);
}

void test_tool_stream_qwen() {
    using namespace udf::core;
    using udf::core::ToolCallStream;
    const std::string stream =
        "Sure, checking the weather.\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":"
        "{\"city\":\"Paris\"}}\n</tool_call>\nDone.";

    for (std::size_t chunk : {1U, 2U, 3U, 5U, 7U, 64U}) {
        ToolCallStream p;
        p.reset(ToolMarkerKind::QwenToolCall);
        std::string content, args;
        feed(p, stream, chunk, content, args);
        expect(p.saw_call(), "qwen: a call was found");
        expect(p.call_closed(), "qwen: the call closed");
        expect(p.malformed_count() == 0U, "qwen: valid JSON is not flagged");
        expect(p.last_call_valid(), "qwen: last call validates");
        expect(has(args, "\"get_weather\""), "qwen: arguments carry the call body");
        expect(has(content, "Sure, checking the weather."), "qwen: prose before the call");
        expect(has(content, "Done."), "qwen: prose after the call");
        expect(!has(content, "<tool_call>"), "qwen: the open marker never leaks to prose");
        expect(!has(content, "</tool_call>"), "qwen: the close marker never leaks to prose");
    }
}

void test_tool_stream_malformed() {
    using namespace udf::core;
    ToolCallStream p;
    p.reset(ToolMarkerKind::QwenToolCall);
    std::string content, args;
    // Truncated JSON object.
    feed(p, "ok <tool_call>{\"name\":\"x\",\"arguments\":{</tool_call> tail", 3, content, args);
    expect(p.saw_call(), "malformed: call detected");
    expect(p.malformed_count() == 1U, "malformed: counted once");
    expect(!p.last_call_valid(), "malformed: flagged invalid");
    expect(has(content, "<tool_call_malformed>"), "malformed: surfaced, not silently dropped");
    expect(has(content, "tail"), "malformed: following prose still streams");

    // Unterminated call at end of stream.
    ToolCallStream q;
    q.reset(ToolMarkerKind::QwenToolCall);
    std::string c2, a2;
    q.push("<tool_call>{\"a\":1}", c2, a2);
    q.finish(c2, a2);
    expect(q.call_closed(), "malformed: finish() closes an open call");
    expect(q.last_call_valid(), "malformed: complete JSON at EOS is valid");
}

void test_tool_stream_llama() {
    using namespace udf::core;
    ToolCallStream p;
    p.reset(ToolMarkerKind::LlamaPythonTag);
    std::string content, args;
    feed(p, "Let me check.<|python_tag|>{\"name\":\"f\",\"parameters\":{\"k\":[1,2]}} rest", 4,
         content, args);
    expect(p.saw_call(), "llama: python tag triggers a call");
    expect(p.call_closed(), "llama: braces terminate the call");
    expect(has(args, "\"parameters\""), "llama: body captured");
    expect(has(content, " rest"), "llama: text after the call is prose");
    expect(!has(content, "<|python_tag|>"), "llama: marker stripped");

    // Disabled parser is a pure pass-through.
    ToolCallStream off;
    off.reset(ToolMarkerKind::None);
    std::string c, a;
    off.push("<tool_call>{\"x\":1}</tool_call>", c, a);
    expect(c == "<tool_call>{\"x\":1}</tool_call>", "none: pass-through is byte-exact");
    expect(a.empty(), "none: no arguments channel");
}

void test_json_validator() {
    using udf::core::tool_json_looks_valid;
    expect(tool_json_looks_valid("{}"), "json: empty object");
    expect(tool_json_looks_valid("  {\"a\":[1,{\"b\":\"c]\"}]}  "), "json: nesting + strings");
    expect(!tool_json_looks_valid("{\"a\":1} trailing"), "json: rejects trailing garbage");
    expect(!tool_json_looks_valid("{\"a\":1"), "json: rejects truncation");
    expect(!tool_json_looks_valid("plain text"), "json: rejects non-JSON");
    expect(tool_json_looks_valid("[1,2,3]"), "json: arrays are valid");
}

void test_reasoning_stream() {
    using namespace udf::core;
    const std::string stream = "<think>step one\nstep two</think>The answer is 42.";

    for (std::size_t chunk : {1U, 3U, 6U, 128U}) {
        ReasoningStream p;
        p.reset(ReasoningMarkers::ThinkTag);
        std::string content, reasoning;
        for (std::size_t i = 0; i < stream.size(); i += chunk) {
            p.push(std::string_view(stream).substr(i, chunk), content, reasoning);
        }
        p.finish(content, reasoning);
        expect(p.saw_reasoning(), "reasoning: detected");
        expect(has(reasoning, "step one"), "reasoning: body captured");
        expect(has(reasoning, "step two"), "reasoning: body complete");
        expect(!has(reasoning, "<think>"), "reasoning: markers stripped");
        expect(content == "The answer is 42.", "reasoning: content is exactly the answer");
    }

    // Disabled model: single append, nothing routed to reasoning.
    ReasoningStream off;
    off.reset(ReasoningMarkers::None);
    std::string c, r;
    off.push("plain answer", c, r);
    expect(!off.enabled(), "reasoning: disabled for non-thinking models");
    expect(c == "plain answer" && r.empty(), "reasoning: zero-overhead pass-through");
}

void test_reasoning_truncated_and_tail_flush() {
    using namespace udf::core;
    {
        ReasoningStream p;
        p.reset(ReasoningMarkers::ThinkTag);
        std::string content, reasoning;
        p.push("<think>only reasoning that hits max_tokens", content, reasoning);
        expect(p.in_reasoning(), "reasoning truncated: still inside think block");
        expect(reasoning == "only reasoning that hits max_tokens" && content.empty(),
               "reasoning truncated: visible content stays empty");
        p.finish(content, reasoning);
        expect(p.in_reasoning(), "reasoning truncated: finish preserves open state");
        expect(content.empty() && has(reasoning, "only reasoning"),
               "reasoning truncated: finish does not invent content");
    }
    {
        ReasoningStream p;
        p.reset(ReasoningMarkers::ThinkTag);
        std::string content, reasoning;
        p.push("<think>ok</think>answer <thi", content, reasoning);
        p.finish(content, reasoning);
        expect(content == "answer <thi" && reasoning == "ok",
               "reasoning tail: held-back marker bytes flushed to content");
    }
    {
        ReasoningStream p;
        p.reset(ReasoningMarkers::ThinkTag);
        std::string content, reasoning;
        p.push("<think>draft</thi", content, reasoning);
        p.finish(content, reasoning);
        expect(reasoning == "draft</thi" && content.empty(),
               "reasoning tail: held-back close marker stays in reasoning");
    }
}

void test_think_then_tool_call_across_chunks() {
    using namespace udf::core;
    const std::string stream =
        "<think>two plus two <tool_call>not</think>Answer ready.<tool_call>\n"
        "{\"name\":\"calc\",\"arguments\":{\"x\":4}}\n</tool_call>";
    for (std::size_t chunk : {1U, 2U, 3U, 5U, 17U}) {
        ReasoningStream r;
        r.reset(ReasoningMarkers::ThinkTag);
        ToolCallStream t;
        t.reset(ToolMarkerKind::QwenToolCall);
        std::string reasoning, prose, tool_args;
        for (std::size_t i = 0; i < stream.size(); i += chunk) {
            std::string content;
            std::string part_reason;
            r.push(std::string_view(stream).substr(i, chunk), content, part_reason);
            expect(!has(content, "<think") && !has(content, "</think") &&
                       !has(part_reason, "<think") && !has(part_reason, "</think"),
                   "think+tool: partial markers never leak in a chunk");
            reasoning += part_reason;
            std::string visible;
            std::string call_part;
            t.push(content, visible, call_part);
            prose += visible;
            tool_args += call_part;
        }
        std::string tail_content, tail_reason;
        r.finish(tail_content, tail_reason);
        reasoning += tail_reason;
        std::string visible, call_part;
        t.push(tail_content, visible, call_part);
        prose += visible;
        tool_args += call_part;
        t.finish(visible, call_part);
        prose += visible;
        tool_args += call_part;
        expect(r.saw_reasoning(), "think+tool: reasoning detected across chunks");
        expect(has(reasoning, "two plus two"), "think+tool: reasoning body captured");
        expect(has(prose, "Answer ready."), "think+tool: content after </think> survives");
        expect(!has(prose, "<think>") && !has(prose, "</think>"),
               "think+tool: no think markers leak into content");
        expect(!has(prose, "<think") && !has(prose, "</think") && !has(prose, "<tool_call>"),
               "think+tool: no partial markers or tool tags leak");
        expect(t.saw_call(), "think+tool: tool call after </think> detected");
        expect(has(tool_args, "calc") && has(tool_args, "\"x\":4"),
               "think+tool: tool call arguments captured");
    }
}

void test_fidelity() {
    using namespace udf::core;
    FidelityState s;
    expect(s.exact(), "fidelity: default is exact");
    expect(s.reasons == kFidelityNone, "fidelity: no reasons by default");
    expect(std::strcmp(fidelity_mode_name(s.mode), "exact") == 0, "fidelity: header says exact");

    s.set_reason(kFidelityColdKvInt8);
    expect(!s.exact(), "fidelity: a lossy reason flips the mode");
    expect(std::strcmp(fidelity_mode_name(s.mode), "approx") == 0, "fidelity: header says approx");

    s.set_reason(kFidelityColdExpert);
    const std::string names = fidelity_reason_names(s.reasons);
    expect(names == "cold_kv_int8,cold_expert", "fidelity: reasons are named deterministically");

    const auto rt = fidelity_from_names("approx", "cold_kv_int8,cold_expert");
    expect(rt.reasons == s.reasons, "fidelity: telemetry round-trip preserves the mask");

    FidelityState forced;
    forced.mode = FidelityMode::Exact;
    const auto repaired = fidelity_from_names("exact", "sparse_attention");
    expect(repaired.mode == FidelityMode::Approx,
           "fidelity: reasons cannot coexist with an exact claim");
    (void)forced;
}

void test_priority_policy() {
    using namespace udf::core;
    expect(admission_rank(RequestPriority::Interactive, 0) == 0U, "priority: interactive rank 0");
    expect(admission_rank(RequestPriority::Agent, 0) == 1U, "priority: agent rank 1");
    expect(admission_rank(RequestPriority::Background, 0) == 2U, "priority: background rank 2");

    // Ageing promotes one class, never below 0.
    expect(admission_rank(RequestPriority::Background, kPriorityAgeingTicks) == 1U,
           "priority: aged background becomes agent-rank");
    expect(admission_rank(RequestPriority::Agent, kPriorityAgeingTicks) == 0U,
           "priority: aged agent becomes interactive-rank");
    expect(admission_rank(RequestPriority::Interactive, kPriorityAgeingTicks * 4) == 0U,
           "priority: interactive never ages above rank 0");
    expect(admission_rank(RequestPriority::Background, kPriorityAgeingTicks - 1U) == 2U,
           "priority: ageing requires the full threshold");

    // Ordering: a fresh interactive request outranks a fresh background one.
    expect(admission_rank(RequestPriority::Interactive, 0) <
               admission_rank(RequestPriority::Background, 0),
           "priority: interactive outranks background");
}

void test_sprint6i_core() {
    using namespace udf::core;
    // Q8_0 KV layout: 2x capacity reduction plus per-vector quantization accuracy.
    const std::uint32_t block = kKvBlockTokens;
    const std::uint32_t kvh = 8;
    const std::uint32_t dim = 128;
    const std::size_t fp16_half = kv_block_half_bytes(block, kvh, dim, 2, KvCacheQuant::Fp16);
    const std::size_t q8_half = kv_block_half_bytes(block, kvh, dim, 2, KvCacheQuant::Q8_0);
    expect(fp16_half == static_cast<std::size_t>(block) * kvh * dim * 2, "q8: fp16 half size");
    expect(q8_half <= fp16_half * 55 / 100, "q8: aligned Q8_0 half is about half FP16 bytes");
    expect(kv_q8_scale_region_bytes(block, kvh) % kKvQ8ScaleAlignBytes == 0U,
           "q8: scale region 256-byte aligned");

    const std::size_t elems = static_cast<std::size_t>(block) * kvh * dim;
    std::vector<float> src(elems);
    std::uint32_t state = 12345U;
    for (std::size_t i = 0; i < elems; ++i) {
        state = state * 1664525U + 1013904223U;
        const float base = (static_cast<float>(state & 0xFFFFU) / 32768.0f) - 1.0f;
        src[i] = base * static_cast<float>(dim + 1U);
    }
    std::vector<std::uint8_t> half(q8_half, 0);
    kv_q8_quantize_half_block(src.data(), block, kvh, dim, half.data());
    std::vector<float> dst(elems, 0.0f);
    kv_q8_dequantize_half_block(half.data(), block, kvh, dim, dst.data());
    float max_abs = 0.0f;
    double sq_err = 0.0, sq_ref = 0.0;
    for (std::size_t i = 0; i < elems; ++i) {
        const float e = dst[i] - src[i];
        max_abs = std::max(max_abs, std::fabs(e));
        sq_err += static_cast<double>(e) * e;
        sq_ref += static_cast<double>(src[i]) * src[i];
    }
    expect(max_abs <= 2.1f, "q8: per-vector abs error bounded by scale step");
    expect(sq_ref > 0.0 && sq_err / sq_ref < 1e-4, "q8: relative quantization energy < 1e-4");

    // Canonical JSON key ordering is byte-identical regardless of input key order.
    const std::string j1 = R"({ "b": 2, "a": { "z": [1, {"y":true,"x":null}], "m":"s" } })";
    const std::string j2 = R"({"a":{"m":"s","z":[1,{"x":null,"y":true}]},"b":2})";
    const std::string c1 = canonicalize_json_keys(j1);
    const std::string c2 = canonicalize_json_keys(j2);
    expect(c1 == c2, "json canonical: key-shuffled schemas render identically");
    expect(c1 == R"({"a":{"m":"s","z":[1,{"x":null,"y":true}]},"b":2})",
           "json canonical: sorted compact output");
    expect(canonicalize_tool_schema("   ") == "{}", "json canonical: empty tool schema is {}");

    // Tool wait policy heuristic + EMA.
    ToolWaitPolicy policy;
    expect(policy.looks_slow("bash") && policy.looks_slow("pytest") &&
               policy.looks_slow("run_command"),
           "tool wait: slow tools classified");
    expect(!policy.looks_slow("read_file") && !policy.looks_slow("list_dir"),
           "tool wait: fast tools classified");
    for (int i = 0; i < 4; ++i) policy.record("my_tool", 3000.0);
    expect(policy.is_slow("my_tool"), "tool wait: slow EMA learned");
    for (int i = 0; i < 12; ++i) policy.record("my_tool", 5.0);
    expect(!policy.is_slow("my_tool"), "tool wait: fast EMA converges");
}

}  // namespace

int main() {
    test_tool_stream_qwen();
    test_tool_stream_malformed();
    test_tool_stream_llama();
    test_json_validator();
    test_reasoning_stream();
    test_reasoning_truncated_and_tail_flush();
    test_think_then_tool_call_across_chunks();
    test_fidelity();
    test_priority_policy();
    test_sprint6i_core();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d platform contract checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_platform_contract\n");
    return 0;
}
