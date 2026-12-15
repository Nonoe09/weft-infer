#include "udf/core/json_canonical.hpp"

#include <algorithm>
#include <cctype>
#include <utility>
#include <vector>

namespace udf::core {

namespace {

struct CanonParser {
    std::string_view s;
    std::size_t p = 0;
    std::uint32_t depth = 0;
    bool ok = true;

    void skip_ws() noexcept {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) {
            ++p;
        }
    }

    bool parse_string_raw(std::string& out) {
        if (p >= s.size() || s[p] != '"') return false;
        const std::size_t start = p;
        ++p;
        while (p < s.size()) {
            const char c = s[p];
            if (c == '\\') {
                p += 2;
                continue;
            }
            if (c == '"') {
                ++p;
                out.assign(s.substr(start, p - start));
                return true;
            }
            ++p;
        }
        return false;
    }

    bool parse_value(std::string& out) {
        if (!ok) return false;
        if (depth > 64U) {
            ok = false;
            return false;
        }
        skip_ws();
        if (p >= s.size()) {
            ok = false;
            return false;
        }
        const char c = s[p];
        if (c == '{') {
            ++p;
            ++depth;
            std::vector<std::pair<std::string, std::string>> items;
            skip_ws();
            if (p < s.size() && s[p] == '}') {
                ++p;
                --depth;
                out = "{}";
                return true;
            }
            while (p < s.size()) {
                skip_ws();
                std::string key;
                if (!parse_string_raw(key)) {
                    ok = false;
                    return false;
                }
                skip_ws();
                if (p >= s.size() || s[p] != ':') {
                    ok = false;
                    return false;
                }
                ++p;
                std::string val;
                if (!parse_value(val)) {
                    ok = false;
                    return false;
                }
                items.emplace_back(std::move(key), std::move(val));
                skip_ws();
                if (p < s.size() && s[p] == ',') {
                    ++p;
                    continue;
                }
                if (p < s.size() && s[p] == '}') {
                    ++p;
                    break;
                }
                ok = false;
                return false;
            }
            if (p == 0 || s[p - 1] != '}') {
                ok = false;
                return false;
            }
            std::stable_sort(items.begin(), items.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            out.clear();
            out.push_back('{');
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i) out.push_back(',');
                out += items[i].first;
                out.push_back(':');
                out += items[i].second;
            }
            out.push_back('}');
            --depth;
            return true;
        }
        if (c == '[') {
            ++p;
            ++depth;
            skip_ws();
            if (p < s.size() && s[p] == ']') {
                ++p;
                --depth;
                out = "[]";
                return true;
            }
            out = "[";
            bool first = true;
            while (p < s.size()) {
                std::string val;
                if (!parse_value(val)) {
                    ok = false;
                    return false;
                }
                if (!first) out.push_back(',');
                first = false;
                out += val;
                skip_ws();
                if (p < s.size() && s[p] == ',') {
                    ++p;
                    continue;
                }
                if (p < s.size() && s[p] == ']') {
                    ++p;
                    break;
                }
                ok = false;
                return false;
            }
            if (p == 0 || s[p - 1] != ']') {
                ok = false;
                return false;
            }
            out.push_back(']');
            --depth;
            return true;
        }
        if (c == '"') {
            if (!parse_string_raw(out)) {
                ok = false;
                return false;
            }
            return true;
        }
        if (s.substr(p, 4) == "true") {
            out = "true";
            p += 4;
            return true;
        }
        if (s.substr(p, 5) == "false") {
            out = "false";
            p += 5;
            return true;
        }
        if (s.substr(p, 4) == "null") {
            out = "null";
            p += 4;
            return true;
        }
        // Number token: validate roughly but preserve exact lexeme for stability.
        const std::size_t start = p;
        if (s[p] == '-') ++p;
        if (p >= s.size() || !std::isdigit(static_cast<unsigned char>(s[p]))) {
            ok = false;
            return false;
        }
        while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
        if (p < s.size() && s[p] == '.') {
            ++p;
            while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
        }
        if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
            ++p;
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
            while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
        }
        out.assign(s.substr(start, p - start));
        return true;
    }
};

} // namespace

std::string canonicalize_json_keys(std::string_view raw) {
    CanonParser parser;
    parser.s = raw;
    std::string out;
    if (!parser.parse_value(out)) return std::string(raw);
    parser.skip_ws();
    if (parser.p != raw.size()) return std::string(raw);
    return out;
}

std::string canonicalize_tool_schema(std::string_view raw) {
    std::size_t b = 0, e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    if (b == e) return "{}";
    return canonicalize_json_keys(raw.substr(b, e - b));
}

} // namespace udf::core
