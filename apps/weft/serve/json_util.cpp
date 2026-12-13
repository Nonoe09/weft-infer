#include "serve/json_util.hpp"

#include <cstdio>

namespace weft {

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8U);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20U) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::size_t skip_ws(std::string_view j, std::size_t p) noexcept {
    while (p < j.size() &&
           (j[p] == ' ' || j[p] == '\t' || j[p] == '\n' || j[p] == '\r')) {
        ++p;
    }
    return p;
}

bool parse_json_string(std::string_view j, std::size_t& p, std::string& out) {
    if (p >= j.size() || j[p] != '"') {
        return false;
    }
    ++p;
    out.clear();
    while (p < j.size()) {
        const char c = j[p++];
        if (c == '"') {
            return true;
        }
        if (c == '\\' && p < j.size()) {
            const char e = j[p++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 <= j.size()) {
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char hc = j[p + k];
                            cp <<= 4;
                            if (hc >= '0' && hc <= '9') {
                                cp |= static_cast<unsigned>(hc - '0');
                            } else if (hc >= 'a' && hc <= 'f') {
                                cp |= static_cast<unsigned>(hc - 'a' + 10);
                            } else if (hc >= 'A' && hc <= 'F') {
                                cp |= static_cast<unsigned>(hc - 'A' + 10);
                            }
                        }
                        p += 4;
                        if (cp < 0x80U) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800U) {
                            out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
                        } else {
                            out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
                            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
                        }
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

std::size_t skip_json_value(std::string_view j, std::size_t p) noexcept {
    p = skip_ws(j, p);
    if (p >= j.size()) return j.size();
    if (j[p] == '"') {
        std::string dummy;
        (void)parse_json_string(j, p, dummy);
        return p;
    }
    if (j[p] == '{' || j[p] == '[') {
        const char open = j[p];
        const char close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (p < j.size()) {
            if (j[p] == '"') {
                std::string dummy;
                (void)parse_json_string(j, p, dummy);
                continue;
            }
            if (j[p] == open) {
                ++depth;
            } else if (j[p] == close) {
                --depth;
                ++p;
                if (depth == 0) return p;
                continue;
            }
            ++p;
        }
        return j.size();
    }
    while (p < j.size() && j[p] != ',' && j[p] != '}' && j[p] != ']' && j[p] != ' ' &&
           j[p] != '\n' && j[p] != '\r' && j[p] != '\t') {
        ++p;
    }
    return p;
}

bool json_body_is_object(std::string_view body) noexcept {
    const std::size_t p = skip_ws(body, 0);
    return p < body.size() && body[p] == '{';
}

}  // namespace weft
