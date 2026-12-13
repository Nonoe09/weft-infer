#pragma once

// `tool_choice` parsing for the OpenAI chat protocol.
//
// Split from protocol_openai.cpp so that file stays inside the 500-line budget. The
// accepted forms are `"none"`, `"auto"`, `"required"` (alias `"any"`), or a function
// object `{"type":"function","function":{"name":"..."}}`; anything else is a 400.

#include <cstddef>
#include <string_view>

#include "serve/protocol_openai.hpp"

namespace weft {

/// Parses the value of `tool_choice` starting at `p` and advances `p`. On malformed
/// input sets `out.error_msg` and returns false (the caller answers 400).
[[nodiscard]] bool parse_tool_choice(std::string_view body, std::size_t& p,
                                    ParsedOpenAiRequest& out);

/// Verifies that a `Named` choice references one of the declared tools.
[[nodiscard]] bool validate_tool_choice(const ParsedOpenAiRequest& request,
                                        std::string& error_msg);

}  // namespace weft
