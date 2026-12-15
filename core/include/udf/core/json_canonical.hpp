#pragma once

// Deterministic JSON canonicalization for tool schemas. Object keys are sorted
// lexicographically at every depth and insignificant whitespace is removed so
// equivalent tool definitions from different clients render byte-identically
// into the chat prompt (stable Radix KV prefixes).

#include <string>
#include <string_view>

namespace udf::core {

/// Returns a compact canonical JSON encoding with recursively sorted object keys.
/// Invalid or empty input is returned unchanged (trimmed).
[[nodiscard]] std::string canonicalize_json_keys(std::string_view raw);

/// Convenience wrapper for parameter schemas: empty input becomes "{}".
[[nodiscard]] std::string canonicalize_tool_schema(std::string_view raw);

} // namespace udf::core
