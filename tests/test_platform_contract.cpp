// Platform contract tests (RFC-007): streaming tool/reasoning split, auditable
// fidelity and priority admission policy.
//
// These are the pure-core primitives the serve layer will be built on, so they are
// tested here without sockets, models or threads.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "udf/core/fidelity.hpp"
#include "udf/core/reasoning_stream.hpp"
#include "udf/core/scheduler.hpp"
#include "udf/core/tool_call_stream.hpp"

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

}  // namespace

int main() {
    test_tool_stream_qwen();
    test_tool_stream_malformed();
    test_tool_stream_llama();
    test_json_validator();
    test_reasoning_stream();
    test_think_then_tool_call_across_chunks();
    test_fidelity();
    test_priority_policy();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d platform contract checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_platform_contract\n");
    return 0;
}
