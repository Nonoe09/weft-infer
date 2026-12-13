#pragma once

// Minimal JSON reader/writer helpers for the serve layer.
//
// The engine deliberately ships no JSON dependency (core/ stays header-clean and the
// binary stays self-contained), so the HTTP layer uses this small, allocation-bounded
// scanner. It is permissive on input shape but strict about boundaries: every helper
// either advances a cursor past a complete value or reports failure.

#include <cstddef>
#include <string>
#include <string_view>

namespace weft {

/// Escapes `s` for inclusion between double quotes.
[[nodiscard]] std::string json_escape(std::string_view s);

/// Advances `p` past spaces, tabs, CR and LF.
[[nodiscard]] std::size_t skip_ws(std::string_view j, std::size_t p) noexcept;

/// Parses a JSON string literal at `p` (which must be `"`), decoding escapes.
/// Returns false without advancing past an unterminated literal.
[[nodiscard]] bool parse_json_string(std::string_view j, std::size_t& p, std::string& out);

/// Skips one JSON value (string, object, array, number, literal) starting at `p`.
[[nodiscard]] std::size_t skip_json_value(std::string_view j, std::size_t p) noexcept;

/// True when `body` is a JSON object at the top level (cheap structural gate).
[[nodiscard]] bool json_body_is_object(std::string_view body) noexcept;

}  // namespace weft
