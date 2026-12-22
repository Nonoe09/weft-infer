// Cross-platform unit test for universal thinking budget control and auto-close </think>:
// - OpenAI Chat, Anthropic Messages (incl. thinking.budget_tokens), OpenAI Responses parsing
// - ReasoningStream transition from reasoning to content on forced </think>
// - Unspecified budget inherits server default (nullopt)

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "serve/api_anthropic.hpp"
#include "serve/api_responses.hpp"
#include "serve/protocol_openai.hpp"
#include "udf/core/reasoning_stream.hpp"

namespace {

void expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_protocol_parsing() {
    // OpenAI Chat: max_thinking_tokens
    {
        weft::ParsedOpenAiRequest req;
        const std::string body =
            R"({"model":"qwen3","messages":[{"role":"user","content":"hi"}],"max_tokens":512,"max_thinking_tokens":128})";
        expect(weft::parse_openai_request(body, true, udf::core::ChatTemplateKind::ChatML, req,
                                          true, std::nullopt),
               "parse OpenAI chat with max_thinking_tokens");
        expect(req.max_thinking_tokens.has_value() && req.max_thinking_tokens.value() == 128U,
               "OpenAI max_thinking_tokens == 128");
    }
    // OpenAI Chat alias: thinking_budget
    {
        weft::ParsedOpenAiRequest req;
        const std::string body =
            R"({"model":"qwen3","messages":[{"role":"user","content":"hi"}],"max_tokens":256,"thinking_budget":64})";
        expect(weft::parse_openai_request(body, true, udf::core::ChatTemplateKind::ChatML, req,
                                          true, std::nullopt),
               "parse OpenAI chat with thinking_budget");
        expect(req.max_thinking_tokens.has_value() && req.max_thinking_tokens.value() == 64U,
               "OpenAI thinking_budget == 64");
    }
    // Anthropic Messages: thinking.budget_tokens
    {
        weft::ParsedOpenAiRequest req;
        const std::string body =
            R"({"model":"qwen3","max_tokens":512,"thinking":{"type":"enabled","budget_tokens":96},"messages":[{"role":"user","content":"hi"}]})";
        expect(weft::parse_anthropic_request(body, udf::core::ChatTemplateKind::ChatML, req,
                                             true, std::nullopt),
               "parse Anthropic with thinking.budget_tokens");
        expect(req.max_thinking_tokens.has_value() && req.max_thinking_tokens.value() == 96U,
               "Anthropic budget_tokens == 96");
    }
    // OpenAI Responses: max_thinking_tokens
    {
        weft::ParsedOpenAiRequest req;
        const std::string body =
            R"({"model":"qwen3","input":"hi","max_output_tokens":512,"max_thinking_tokens":80})";
        expect(weft::parse_responses_request(body, udf::core::ChatTemplateKind::ChatML, req,
                                             true, std::nullopt),
               "parse Responses with max_thinking_tokens");
        expect(req.max_thinking_tokens.has_value() && req.max_thinking_tokens.value() == 80U,
               "Responses max_thinking_tokens == 80");
    }
    // Unspecified inherits server default (nullopt)
    {
        weft::ParsedOpenAiRequest req;
        const std::string body =
            R"({"model":"qwen3","messages":[{"role":"user","content":"hi"}],"max_tokens":128})";
        expect(weft::parse_openai_request(body, true, udf::core::ChatTemplateKind::ChatML, req,
                                          true, std::nullopt),
               "parse OpenAI without budget");
        expect(!req.max_thinking_tokens.has_value(), "unspecified budget is nullopt");
    }
}

void test_reasoning_stream_forced_close_transition() {
    udf::core::ReasoningStream stream;
    stream.reset(udf::core::ReasoningMarkers::ThinkTag);
    std::string content, reasoning;
    stream.push("<think>analyzing step 1...", content, reasoning);
    stream.push("\n</think>\n", content, reasoning);
    stream.push("Here is the final answer.", content, reasoning);
    stream.finish(content, reasoning);
    expect(reasoning.find("analyzing") != std::string::npos, "reasoning captured");
    expect(content.find("Here is the final answer.") != std::string::npos, "content captured");
    expect(!stream.in_reasoning(), "stream exited reasoning state after forced close");
}

} // namespace

int main() {
    test_protocol_parsing();
    test_reasoning_stream_forced_close_transition();
    std::cout << "test_thinking_budget: all checks passed\n";
    return 0;
}
