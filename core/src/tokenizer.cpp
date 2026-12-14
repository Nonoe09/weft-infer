#include "udf/core/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <utility>

namespace udf::core {

namespace {

// UTF-8 decoding helper (returns consumed byte length >= 1).
inline std::uint32_t decode_utf8_cp(std::string_view s, std::size_t pos, std::size_t& out_len) noexcept {
    if (pos >= s.size()) {
        out_len = 0;
        return 0;
    }
    const auto b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80U) {
        out_len = 1;
        return b0;
    }
    if ((b0 & 0xE0U) == 0xC0U && pos + 1 < s.size()) {
        const auto b1 = static_cast<unsigned char>(s[pos + 1]);
        if ((b1 & 0xC0U) == 0x80U) {
            out_len = 2;
            return ((b0 & 0x1FU) << 6) | (b1 & 0x3FU);
        }
    }
    if ((b0 & 0xF0U) == 0xE0U && pos + 2 < s.size()) {
        const auto b1 = static_cast<unsigned char>(s[pos + 1]);
        const auto b2 = static_cast<unsigned char>(s[pos + 2]);
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U) {
            out_len = 3;
            return ((b0 & 0x0FU) << 12) | ((b1 & 0x3FU) << 6) | (b2 & 0x3FU);
        }
    }
    if ((b0 & 0xF8U) == 0xF0U && pos + 3 < s.size()) {
        const auto b1 = static_cast<unsigned char>(s[pos + 1]);
        const auto b2 = static_cast<unsigned char>(s[pos + 2]);
        const auto b3 = static_cast<unsigned char>(s[pos + 3]);
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U && (b3 & 0xC0U) == 0x80U) {
            out_len = 4;
            return ((b0 & 0x07U) << 18) | ((b1 & 0x3FU) << 12) | ((b2 & 0x3FU) << 6) | (b3 & 0x3FU);
        }
    }
    out_len = 1;
    return b0;
}

inline void encode_utf8_cp(std::uint32_t cp, std::string& out) {
    if (cp < 0x80U) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp < 0x10000U) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

struct CpRange {
    std::uint32_t lo;
    std::uint32_t hi;
};

inline bool in_ranges(std::uint32_t cp, const CpRange* ranges, std::size_t count) noexcept {
    std::size_t l = 0;
    std::size_t r = count;
    while (l < r) {
        const std::size_t mid = l + (r - l) / 2;
        if (cp < ranges[mid].lo) {
            r = mid;
        } else if (cp > ranges[mid].hi) {
            l = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

// Sorted Unicode \p{L} letter ranges covering Latin, Greek, Cyrillic, Arabic, Indic, CJK, Kana, Hangul.
constexpr CpRange kLetterRanges[] = {
    {0x0041, 0x005A}, {0x0061, 0x007A}, {0x00AA, 0x00AA}, {0x00B5, 0x00B5}, {0x00BA, 0x00BA},
    {0x00C0, 0x00D6}, {0x00D8, 0x00F6}, {0x00F8, 0x02C1}, {0x02C6, 0x02D1}, {0x02E0, 0x02E4},
    {0x0370, 0x0374}, {0x0376, 0x0377}, {0x037A, 0x037D}, {0x0386, 0x0386}, {0x0388, 0x038A},
    {0x038C, 0x038C}, {0x038E, 0x03A1}, {0x03A3, 0x03F5}, {0x03F7, 0x0481}, {0x048A, 0x052F},
    {0x0531, 0x0556}, {0x0560, 0x0588}, {0x05D0, 0x05EA}, {0x0620, 0x064A}, {0x066E, 0x066F},
    {0x0671, 0x06D3}, {0x06D5, 0x06D5}, {0x06E5, 0x06E6}, {0x06EE, 0x06EF}, {0x06FA, 0x06FC},
    {0x0710, 0x0710}, {0x0712, 0x072F}, {0x0904, 0x0939}, {0x093D, 0x093D}, {0x0950, 0x0950},
    {0x0958, 0x0961}, {0x0E01, 0x0E30}, {0x0E32, 0x0E33}, {0x0E40, 0x0E46}, {0x1100, 0x1248},
    {0x1D00, 0x1DBF}, {0x1E00, 0x1FBC}, {0x1FBE, 0x1FBE}, {0x1FC2, 0x1FCC}, {0x1FD0, 0x1FDB},
    {0x2102, 0x2102}, {0x2107, 0x2107}, {0x210A, 0x2113}, {0x2115, 0x2115}, {0x2119, 0x211D},
    {0x2124, 0x2124}, {0x2126, 0x2126}, {0x2128, 0x2128}, {0x212A, 0x212D}, {0x212F, 0x2139},
    {0x213C, 0x213F}, {0x2145, 0x2149}, {0x2C00, 0x2CE4}, {0x3005, 0x3006}, {0x3031, 0x3035},
    {0x303B, 0x303C}, {0x3041, 0x3096}, {0x309D, 0x309F}, {0x30A1, 0x30FA}, {0x30FC, 0x30FF},
    {0x3105, 0x312F}, {0x3131, 0x318E}, {0x31A0, 0x31BF}, {0x3400, 0x4DBF}, {0x4E00, 0x9FFF},
    {0xA960, 0xA97C}, {0xAC00, 0xD7A3}, {0xF900, 0xFA6D}, {0xFA70, 0xFAD9}, {0xFB00, 0xFB06},
    {0xFF21, 0xFF3A}, {0xFF41, 0xFF5A}, {0xFF66, 0xFFBE}, {0x20000, 0x2A6DF}, {0x2A700, 0x2CEAF},
};

// Sorted Unicode \p{N} numeric ranges.
constexpr CpRange kNumberRanges[] = {
    {0x0030, 0x0039}, {0x00B2, 0x00B3}, {0x00B9, 0x00B9}, {0x00BC, 0x00BE},
    {0x0660, 0x0669}, {0x06F0, 0x06F9}, {0x0966, 0x096F}, {0x0E50, 0x0E59},
    {0x2070, 0x2070}, {0x2074, 0x2079}, {0x2080, 0x2089}, {0x2150, 0x2189},
    {0x2460, 0x249B}, {0xFF10, 0xFF19},
};

inline bool is_letter(std::uint32_t cp) noexcept {
    if (cp < 0x80U) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    }
    return in_ranges(cp, kLetterRanges, sizeof(kLetterRanges) / sizeof(kLetterRanges[0]));
}

inline bool is_number(std::uint32_t cp) noexcept {
    if (cp < 0x80U) {
        return cp >= '0' && cp <= '9';
    }
    return in_ranges(cp, kNumberRanges, sizeof(kNumberRanges) / sizeof(kNumberRanges[0]));
}

inline bool is_whitespace(std::uint32_t cp) noexcept {
    if (cp < 0x80U) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
    }
    return cp == 0x0085U || cp == 0x00A0U || cp == 0x1680U ||
           (cp >= 0x2000U && cp <= 0x200AU) || cp == 0x2028U || cp == 0x2029U ||
           cp == 0x202FU || cp == 0x205FU || cp == 0x3000U;
}

inline bool is_crlf(std::uint32_t cp) noexcept {
    return cp == '\r' || cp == '\n';
}

inline char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

// Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
std::size_t match_contraction(std::string_view s, std::size_t pos) noexcept {
    if (pos + 1 >= s.size() || s[pos] != '\'') {
        return 0;
    }
    const char c1 = ascii_lower(s[pos + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        return 2;
    }
    if (pos + 2 < s.size()) {
        const char c2 = ascii_lower(s[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

// Fast streaming JSON scanner tailored for large HuggingFace tokenizer.json files.
class TokenizerJsonScanner {
public:
    explicit TokenizerJsonScanner(std::string_view s) : s_(s) {}

    bool parse_tokenizer_json(
        std::vector<AddedTokenEntry>& added_tokens,
        std::unordered_map<std::string, std::int32_t>& vocab,
        std::vector<std::pair<std::string, std::string>>& raw_merges,
        std::string& unk_token) {
        skip_ws();
        if (!expect('{')) return false;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return true;
        }
        std::string key;
        for (;;) {
            if (!parse_string(key)) return false;
            skip_ws();
            if (!expect(':')) return false;
            skip_ws();
            if (key == "added_tokens") {
                if (!parse_added_tokens(added_tokens)) return false;
            } else if (key == "model") {
                if (!parse_model_section(vocab, raw_merges, unk_token)) return false;
            } else {
                if (!skip_value()) return false;
            }
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                return true;
            }
            if (!expect(',')) return false;
            skip_ws();
        }
    }

    bool parse_tokenizer_config(std::string& eos_tok, std::string& bos_tok, std::string& pad_tok) {
        skip_ws();
        if (!expect('{')) return false;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return true;
        }
        std::string key;
        for (;;) {
            if (!parse_string(key)) return false;
            skip_ws();
            if (!expect(':')) return false;
            skip_ws();
            if (key == "eos_token") {
                if (!parse_token_ref_field(eos_tok)) return false;
            } else if (key == "bos_token") {
                if (!parse_token_ref_field(bos_tok)) return false;
            } else if (key == "pad_token") {
                if (!parse_token_ref_field(pad_tok)) return false;
            } else {
                if (!skip_value()) return false;
            }
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                return true;
            }
            if (!expect(',')) return false;
            skip_ws();
        }
    }

private:
    char peek() const noexcept { return (pos_ < s_.size()) ? s_[pos_] : '\0'; }
    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }
    bool expect(char c) noexcept {
        if (pos_ < s_.size() && s_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (!expect('"')) return false;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return false;
                        std::uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<std::uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<std::uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<std::uint32_t>(h - 'A' + 10);
                            else return false;
                        }
                        // Handle UTF-16 surrogate pairs commonly used in JSON for Emoji.
                        if (cp >= 0xD800U && cp <= 0xDBFFU && pos_ + 6 <= s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            std::uint32_t low = 0;
                            for (int i = 0; i < 4; ++i) {
                                const char h = s_[pos_++];
                                low <<= 4;
                                if (h >= '0' && h <= '9') low |= static_cast<std::uint32_t>(h - '0');
                                else if (h >= 'a' && h <= 'f') low |= static_cast<std::uint32_t>(h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') low |= static_cast<std::uint32_t>(h - 'A' + 10);
                                else return false;
                            }
                            cp = 0x10000U + (((cp - 0xD800U) << 10) | (low - 0xDC00U));
                        }
                        encode_utf8_cp(cp, out);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_int(std::int64_t& out) {
        skip_ws();
        const std::size_t start = pos_;
        if (peek() == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        out = std::strtoll(std::string(s_.substr(start, pos_ - start)).c_str(), nullptr, 10);
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out = true;
            return true;
        }
        if (s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool skip_value() {
        skip_ws();
        const char ch = peek();
        if (ch == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (ch == '{') {
            ++pos_;
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                return true;
            }
            std::string k;
            for (;;) {
                if (!parse_string(k)) return false;
                skip_ws();
                if (!expect(':')) return false;
                if (!skip_value()) return false;
                skip_ws();
                if (peek() == '}') {
                    ++pos_;
                    return true;
                }
                if (!expect(',')) return false;
            }
        }
        if (ch == '[') {
            ++pos_;
            skip_ws();
            if (peek() == ']') {
                ++pos_;
                return true;
            }
            for (;;) {
                if (!skip_value()) return false;
                skip_ws();
                if (peek() == ']') {
                    ++pos_;
                    return true;
                }
                if (!expect(',')) return false;
            }
        }
        if (s_.substr(pos_, 4) == "true") { pos_ += 4; return true; }
        if (s_.substr(pos_, 5) == "false") { pos_ += 5; return true; }
        if (s_.substr(pos_, 4) == "null") { pos_ += 4; return true; }
        if (ch == '-' || std::isdigit(static_cast<unsigned char>(ch))) {
            if (ch == '-') ++pos_;
            while (pos_ < s_.size() &&
                   (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '.' ||
                    s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) {
                ++pos_;
            }
            return true;
        }
        return false;
    }

    bool parse_token_ref_field(std::string& out) {
        skip_ws();
        if (peek() == '"') return parse_string(out);
        if (s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return true;
        }
        if (peek() == '{') {
            ++pos_;
            skip_ws();
            if (peek() == '}') { ++pos_; return true; }
            std::string k;
            for (;;) {
                if (!parse_string(k)) return false;
                skip_ws();
                if (!expect(':')) return false;
                if (k == "content") {
                    if (!parse_string(out)) return false;
                } else {
                    if (!skip_value()) return false;
                }
                skip_ws();
                if (peek() == '}') { ++pos_; return true; }
                if (!expect(',')) return false;
            }
        }
        return skip_value();
    }

    bool parse_added_tokens(std::vector<AddedTokenEntry>& out) {
        skip_ws();
        if (!expect('[')) return false;
        skip_ws();
        if (peek() == ']') { ++pos_; return true; }
        for (;;) {
            skip_ws();
            if (!expect('{')) return false;
            AddedTokenEntry entry;
            skip_ws();
            if (peek() != '}') {
                std::string k;
                for (;;) {
                    if (!parse_string(k)) return false;
                    skip_ws();
                    if (!expect(':')) return false;
                    if (k == "id") {
                        std::int64_t id = -1;
                        if (!parse_int(id)) return false;
                        entry.id = static_cast<std::int32_t>(id);
                    } else if (k == "content") {
                        if (!parse_string(entry.content)) return false;
                    } else if (k == "special") {
                        if (!parse_bool(entry.special)) return false;
                    } else if (k == "lstrip") {
                        if (!parse_bool(entry.lstrip)) return false;
                    } else if (k == "rstrip") {
                        if (!parse_bool(entry.rstrip)) return false;
                    } else if (k == "single_word") {
                        if (!parse_bool(entry.single_word)) return false;
                    } else {
                        if (!skip_value()) return false;
                    }
                    skip_ws();
                    if (peek() == '}') break;
                    if (!expect(',')) return false;
                }
            }
            ++pos_; // '}'
            if (entry.id >= 0 && !entry.content.empty()) {
                out.push_back(std::move(entry));
            }
            skip_ws();
            if (peek() == ']') { ++pos_; return true; }
            if (!expect(',')) return false;
        }
    }

    bool parse_model_section(std::unordered_map<std::string, std::int32_t>& vocab,
                             std::vector<std::pair<std::string, std::string>>& raw_merges,
                             std::string& unk_token) {
        skip_ws();
        if (!expect('{')) return false;
        skip_ws();
        if (peek() == '}') { ++pos_; return true; }
        std::string key;
        for (;;) {
            if (!parse_string(key)) return false;
            skip_ws();
            if (!expect(':')) return false;
            skip_ws();
            if (key == "vocab") {
                if (!parse_vocab(vocab)) return false;
            } else if (key == "merges") {
                if (!parse_merges(raw_merges)) return false;
            } else if (key == "unk_token") {
                if (peek() == '"') {
                    if (!parse_string(unk_token)) return false;
                } else {
                    if (!skip_value()) return false;
                }
            } else {
                if (!skip_value()) return false;
            }
            skip_ws();
            if (peek() == '}') { ++pos_; return true; }
            if (!expect(',')) return false;
            skip_ws();
        }
    }

    bool parse_vocab(std::unordered_map<std::string, std::int32_t>& vocab) {
        skip_ws();
        if (!expect('{')) return false;
        skip_ws();
        if (peek() == '}') { ++pos_; return true; }
        std::string tok;
        for (;;) {
            if (!parse_string(tok)) return false;
            skip_ws();
            if (!expect(':')) return false;
            std::int64_t id = 0;
            if (!parse_int(id)) return false;
            vocab.emplace(std::move(tok), static_cast<std::int32_t>(id));
            skip_ws();
            if (peek() == '}') { ++pos_; return true; }
            if (!expect(',')) return false;
        }
    }

    bool parse_merges(std::vector<std::pair<std::string, std::string>>& merges) {
        skip_ws();
        if (!expect('[')) return false;
        skip_ws();
        if (peek() == ']') { ++pos_; return true; }
        std::string line, a, b;
        for (;;) {
            skip_ws();
            if (peek() == '"') {
                if (!parse_string(line)) return false;
                const auto sp = line.find(' ');
                if (sp != std::string::npos) {
                    merges.emplace_back(line.substr(0, sp), line.substr(sp + 1));
                }
            } else if (peek() == '[') {
                ++pos_;
                if (!parse_string(a)) return false;
                skip_ws();
                if (!expect(',')) return false;
                if (!parse_string(b)) return false;
                skip_ws();
                if (!expect(']')) return false;
                merges.emplace_back(std::move(a), std::move(b));
            } else {
                return false;
            }
            skip_ws();
            if (peek() == ']') { ++pos_; return true; }
            if (!expect(',')) return false;
        }
    }

    std::string_view s_;
    std::size_t pos_ = 0;
};

} // namespace

BpeTokenizer::BpeTokenizer() {
    init_byte_tables();
}

void BpeTokenizer::init_byte_tables() {
    std::fill(std::begin(cp_to_byte_), std::end(cp_to_byte_), -1);
    std::uint32_t extra = 0;
    for (std::uint32_t b = 0; b < 256; ++b) {
        const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const std::uint32_t cp = keep ? b : (256U + extra++);
        byte_to_utf8_[b].clear();
        encode_utf8_cp(cp, byte_to_utf8_[b]);
        if (cp < 324U) {
            cp_to_byte_[cp] = static_cast<std::int16_t>(b);
        }
    }
}

Status BpeTokenizer::load_from_json_bytes(std::string_view tokenizer_json,
                                          std::string_view tokenizer_config_json) {
    vocab_to_id_.clear();
    id_to_token_.clear();
    merge_ranks_.clear();
    added_tokens_.clear();
    special_ids_.clear();
    added_id_to_content_.clear();

    std::vector<std::pair<std::string, std::string>> raw_merges;
    std::string unk_token;
    TokenizerJsonScanner scanner(tokenizer_json);
    if (!scanner.parse_tokenizer_json(added_tokens_, vocab_to_id_, raw_merges, unk_token)) {
        return Status::InvalidArgument("Malformed HuggingFace tokenizer.json");
    }

    std::int32_t max_id = -1;
    for (const auto& [tok, id] : vocab_to_id_) {
        (void)tok;
        max_id = std::max(max_id, id);
    }
    for (const auto& at : added_tokens_) {
        max_id = std::max(max_id, at.id);
        vocab_to_id_[at.content] = at.id;
        added_id_to_content_[at.id] = at.content;
        if (at.special) {
            special_ids_.insert(at.id);
        }
        if (at.content == "<|im_start|>") im_start_token_id_ = at.id;
        if (at.content == "<|im_end|>") im_end_token_id_ = at.id;
        if (at.content == "<|eot_id|>") eot_token_id_ = at.id;
        if (at.content == "<|endoftext|>" && eos_token_id_ < 0) eos_token_id_ = at.id;
    }

    // Longest added_token first for greedy special-token matching.
    std::sort(added_tokens_.begin(), added_tokens_.end(), [](const auto& a, const auto& b) {
        return a.content.size() > b.content.size();
    });

    if (max_id >= 0) {
        id_to_token_.assign(static_cast<std::size_t>(max_id) + 1, "");
        for (const auto& [tok, id] : vocab_to_id_) {
            if (id >= 0) {
                id_to_token_[static_cast<std::size_t>(id)] = tok;
            }
        }
    }

    merge_ranks_.reserve(raw_merges.size());
    for (std::size_t r = 0; r < raw_merges.size(); ++r) {
        const auto ita = vocab_to_id_.find(raw_merges[r].first);
        const auto itb = vocab_to_id_.find(raw_merges[r].second);
        if (ita != vocab_to_id_.end() && itb != vocab_to_id_.end()) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(ita->second)) << 32) |
                static_cast<std::uint32_t>(itb->second);
            merge_ranks_.emplace(key, static_cast<std::uint32_t>(r));
        }
    }

    if (!unk_token.empty()) {
        if (auto it = vocab_to_id_.find(unk_token); it != vocab_to_id_.end()) {
            unk_token_id_ = it->second;
        }
    }

    if (!tokenizer_config_json.empty()) {
        std::string eos_tok, bos_tok, pad_tok;
        TokenizerJsonScanner cfg_scanner(tokenizer_config_json);
        if (cfg_scanner.parse_tokenizer_config(eos_tok, bos_tok, pad_tok)) {
            if (!eos_tok.empty()) {
                if (auto it = vocab_to_id_.find(eos_tok); it != vocab_to_id_.end()) {
                    eos_token_id_ = it->second;
                }
            }
            if (!bos_tok.empty()) {
                if (auto it = vocab_to_id_.find(bos_tok); it != vocab_to_id_.end()) {
                    bos_token_id_ = it->second;
                }
            }
            if (!pad_tok.empty()) {
                if (auto it = vocab_to_id_.find(pad_tok); it != vocab_to_id_.end()) {
                    pad_token_id_ = it->second;
                }
            }
        }
    }
    return Status::Ok();
}

Status BpeTokenizer::load_from_gguf_vocab(const std::vector<std::string>& tokens,
                                          const std::vector<std::string>& merges,
                                          const std::vector<std::int32_t>& token_types,
                                          std::int32_t bos_token_id,
                                          std::int32_t eos_token_id) {
    vocab_to_id_.clear();
    id_to_token_.clear();
    merge_ranks_.clear();
    added_tokens_.clear();
    special_ids_.clear();
    added_id_to_content_.clear();
    eos_token_id_ = -1;
    bos_token_id_ = -1;
    pad_token_id_ = -1;
    unk_token_id_ = -1;
    im_start_token_id_ = -1;
    im_end_token_id_ = -1;
    eot_token_id_ = -1;

    if (tokens.empty()) {
        return Status::InvalidArgument("GGUF tokenizer vocabulary is empty");
    }
    const std::int32_t n = static_cast<std::int32_t>(tokens.size());
    vocab_to_id_.reserve(tokens.size());
    id_to_token_.assign(tokens.size(), std::string{});
    for (std::int32_t i = 0; i < n; ++i) {
        vocab_to_id_[tokens[static_cast<std::size_t>(i)]] = i;
        id_to_token_[static_cast<std::size_t>(i)] = tokens[static_cast<std::size_t>(i)];
        const std::int32_t tt = i < static_cast<std::int32_t>(token_types.size())
                                    ? token_types[static_cast<std::size_t>(i)]
                                    : 1;
        if (tt == 2 && unk_token_id_ < 0) {
            unk_token_id_ = i;
        }
        const std::string& content = tokens[static_cast<std::size_t>(i)];
        if (tt == 3 || tt == 4) {
            AddedTokenEntry entry;
            entry.id = i;
            entry.content = content;
            entry.special = true;
            added_tokens_.push_back(std::move(entry));
            special_ids_.insert(i);
            added_id_to_content_[i] = content;
        }
        if (content == "<|im_start|>") im_start_token_id_ = i;
        if (content == "<|im_end|>") im_end_token_id_ = i;
        if (content == "<|eot_id|>") eot_token_id_ = i;
    }

    std::sort(added_tokens_.begin(), added_tokens_.end(), [](const auto& a, const auto& b) {
        return a.content.size() > b.content.size();
    });

    merge_ranks_.reserve(merges.size());
    for (std::size_t r = 0; r < merges.size(); ++r) {
        const std::string& line = merges[r];
        const auto sp = line.find(' ');
        if (sp == std::string::npos) {
            continue;
        }
        const auto ita = vocab_to_id_.find(line.substr(0, sp));
        const auto itb = vocab_to_id_.find(line.substr(sp + 1));
        if (ita != vocab_to_id_.end() && itb != vocab_to_id_.end()) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(ita->second)) << 32) |
                static_cast<std::uint32_t>(itb->second);
            merge_ranks_.emplace(key, static_cast<std::uint32_t>(r));
        }
    }

    auto id_for = [&](std::string_view text) -> std::int32_t {
        const auto it = vocab_to_id_.find(std::string(text));
        return it == vocab_to_id_.end() ? -1 : it->second;
    };
    if (bos_token_id >= 0 && bos_token_id < n) {
        bos_token_id_ = bos_token_id;
    } else {
        bos_token_id_ = id_for("<s>");
    }
    if (eos_token_id >= 0 && eos_token_id < n) {
        eos_token_id_ = eos_token_id;
    } else {
        eos_token_id_ = id_for("</s>");
        if (eos_token_id_ < 0) eos_token_id_ = id_for("<|endoftext|>");
        if (eos_token_id_ < 0) eos_token_id_ = im_end_token_id_;
    }
    return Status::Ok();
}

bool BpeTokenizer::compatible_with(const BpeTokenizer& other) const {
    if (vocab_to_id_ != other.vocab_to_id_ || id_to_token_ != other.id_to_token_ ||
        merge_ranks_ != other.merge_ranks_ || special_ids_ != other.special_ids_ ||
        added_id_to_content_ != other.added_id_to_content_ ||
        eos_token_id_ != other.eos_token_id_ || bos_token_id_ != other.bos_token_id_ ||
        pad_token_id_ != other.pad_token_id_ || unk_token_id_ != other.unk_token_id_ ||
        im_start_token_id_ != other.im_start_token_id_ || im_end_token_id_ != other.im_end_token_id_ ||
        added_tokens_.size() != other.added_tokens_.size()) return false;
    for (const auto& token : added_tokens_) {
        const auto match = std::find_if(other.added_tokens_.begin(), other.added_tokens_.end(),
            [&](const AddedTokenEntry& entry) {
                return token.id == entry.id && token.content == entry.content &&
                    token.special == entry.special && token.lstrip == entry.lstrip &&
                    token.rstrip == entry.rstrip && token.single_word == entry.single_word;
            });
        if (match == other.added_tokens_.end()) return false;
    }
    return true;
}

std::vector<std::string> BpeTokenizer::pretokenize_qwen2(std::string_view text) const {
    std::vector<std::string> pieces;
    std::size_t pos = 0;
    const std::size_t n = text.size();

    while (pos < n) {
        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (const std::size_t clen = match_contraction(text, pos); clen > 0) {
            pieces.emplace_back(text.substr(pos, clen));
            pos += clen;
            continue;
        }

        std::size_t len0 = 0;
        const std::uint32_t cp0 = decode_utf8_cp(text, pos, len0);

        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_letter(cp0)) {
            std::size_t cur = pos + len0;
            while (cur < n) {
                std::size_t l = 0;
                const std::uint32_t cp = decode_utf8_cp(text, cur, l);
                if (!is_letter(cp)) break;
                cur += l;
            }
            pieces.emplace_back(text.substr(pos, cur - pos));
            pos = cur;
            continue;
        }
        if (!is_crlf(cp0) && !is_number(cp0) && (pos + len0) < n) {
            std::size_t len1 = 0;
            const std::uint32_t cp1 = decode_utf8_cp(text, pos + len0, len1);
            if (is_letter(cp1)) {
                std::size_t cur = pos + len0 + len1;
                while (cur < n) {
                    std::size_t l = 0;
                    const std::uint32_t cp = decode_utf8_cp(text, cur, l);
                    if (!is_letter(cp)) break;
                    cur += l;
                }
                pieces.emplace_back(text.substr(pos, cur - pos));
                pos = cur;
                continue;
            }
        }

        // Branch 3: \p{N} (single numeric codepoint per pre-token in Qwen2/3)
        if (is_number(cp0)) {
            pieces.emplace_back(text.substr(pos, len0));
            pos += len0;
            continue;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
        auto is_sym = [](std::uint32_t cp) noexcept {
            return !is_whitespace(cp) && !is_letter(cp) && !is_number(cp);
        };
        std::size_t sym_start = pos;
        bool start_branch4 = false;
        if (cp0 == ' ' && (pos + len0) < n) {
            std::size_t len1 = 0;
            const std::uint32_t cp1 = decode_utf8_cp(text, pos + len0, len1);
            if (is_sym(cp1)) {
                sym_start = pos + len0;
                start_branch4 = true;
            }
        } else if (is_sym(cp0)) {
            start_branch4 = true;
        }
        if (start_branch4) {
            std::size_t cur = sym_start;
            while (cur < n) {
                std::size_t l = 0;
                const std::uint32_t cp = decode_utf8_cp(text, cur, l);
                if (!is_sym(cp)) break;
                cur += l;
            }
            while (cur < n && (text[cur] == '\r' || text[cur] == '\n')) {
                ++cur;
            }
            pieces.emplace_back(text.substr(pos, cur - pos));
            pos = cur;
            continue;
        }

        // Branch 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_whitespace(cp0)) {
            std::size_t cur = pos;
            std::size_t last_nl_end = std::string::npos;
            std::size_t prev_ws_start = pos;
            std::size_t ws_count = 0;
            while (cur < n) {
                std::size_t l = 0;
                const std::uint32_t cp = decode_utf8_cp(text, cur, l);
                if (!is_whitespace(cp)) break;
                prev_ws_start = cur;
                cur += l;
                ++ws_count;
                if (is_crlf(cp)) {
                    last_nl_end = cur;
                }
            }
            if (last_nl_end != std::string::npos) {
                pieces.emplace_back(text.substr(pos, last_nl_end - pos));
                pos = last_nl_end;
            } else if (cur < n && ws_count >= 2) {
                // \s+(?!\S): backtrack 1 whitespace char so trailing space binds to next token.
                pieces.emplace_back(text.substr(pos, prev_ws_start - pos));
                pos = prev_ws_start;
            } else {
                pieces.emplace_back(text.substr(pos, cur - pos));
                pos = cur;
            }
            continue;
        }

        // Defensive single-codepoint fallback.
        pieces.emplace_back(text.substr(pos, len0));
        pos += len0;
    }

    return pieces;
}

void BpeTokenizer::encode_bpe_piece(std::string_view raw_piece,
                                    std::vector<std::int32_t>& out_ids) const {
    if (raw_piece.empty()) {
        return;
    }
    std::vector<std::string> symbols;
    symbols.reserve(raw_piece.size());
    for (unsigned char b : raw_piece) {
        symbols.push_back(byte_to_utf8_[b]);
    }
    if (symbols.size() == 1) {
        if (auto it = vocab_to_id_.find(symbols[0]); it != vocab_to_id_.end()) {
            out_ids.push_back(it->second);
        } else if (unk_token_id_ >= 0) {
            out_ids.push_back(unk_token_id_);
        }
        return;
    }

    // Resolve initial token IDs for byte symbols.
    std::vector<std::int32_t> sym_ids(symbols.size(), -1);
    for (std::size_t i = 0; i < symbols.size(); ++i) {
        if (auto it = vocab_to_id_.find(symbols[i]); it != vocab_to_id_.end()) {
            sym_ids[i] = it->second;
        }
    }

    while (sym_ids.size() >= 2) {
        std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
        std::size_t best_idx = std::string::npos;

        for (std::size_t i = 0; i + 1 < sym_ids.size(); ++i) {
            if (sym_ids[i] < 0 || sym_ids[i + 1] < 0) continue;
            const std::uint64_t key =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(sym_ids[i])) << 32) |
                static_cast<std::uint32_t>(sym_ids[i + 1]);
            if (const auto mit = merge_ranks_.find(key); mit != merge_ranks_.end()) {
                if (mit->second < best_rank) {
                    best_rank = mit->second;
                    best_idx = i;
                }
            }
        }
        if (best_idx == std::string::npos) {
            break;
        }

        const std::string merged_str = symbols[best_idx] + symbols[best_idx + 1];
        std::int32_t merged_id = -1;
        if (auto vit = vocab_to_id_.find(merged_str); vit != vocab_to_id_.end()) {
            merged_id = vit->second;
        }
        symbols[best_idx] = merged_str;
        sym_ids[best_idx] = merged_id;
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
        sym_ids.erase(sym_ids.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    for (std::size_t i = 0; i < symbols.size(); ++i) {
        if (sym_ids[i] >= 0) {
            out_ids.push_back(sym_ids[i]);
        } else if (auto it = vocab_to_id_.find(symbols[i]); it != vocab_to_id_.end()) {
            out_ids.push_back(it->second);
        } else if (unk_token_id_ >= 0) {
            out_ids.push_back(unk_token_id_);
        }
    }
}

Result<std::vector<std::int32_t>> BpeTokenizer::encode(std::string_view text,
                                                       bool parse_special) const {
    std::vector<std::int32_t> ids;
    if (text.empty()) {
        return ids;
    }

    auto encode_plain_segment = [&](std::string_view seg) {
        if (seg.empty()) return;
        const auto pieces = pretokenize_qwen2(seg);
        for (const auto& piece : pieces) {
            encode_bpe_piece(piece, ids);
        }
    };

    if (!parse_special || added_tokens_.empty()) {
        encode_plain_segment(text);
        return ids;
    }

    std::size_t seg_start = 0;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const AddedTokenEntry* matched = nullptr;
        for (const auto& at : added_tokens_) {
            if (pos + at.content.size() <= text.size() &&
                text.substr(pos, at.content.size()) == at.content) {
                matched = &at;
                break;
            }
        }
        if (matched) {
            encode_plain_segment(text.substr(seg_start, pos - seg_start));
            ids.push_back(matched->id);
            pos += matched->content.size();
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    encode_plain_segment(text.substr(seg_start));
    return ids;
}

bool BpeTokenizer::is_special_token(std::int32_t id) const noexcept {
    return special_ids_.find(id) != special_ids_.end();
}

std::int32_t BpeTokenizer::token_id(std::string_view content) const noexcept {
    for (const auto& at : added_tokens_) {
        if (at.content == content) return at.id;
    }
    const auto it = vocab_to_id_.find(std::string(content));
    return it == vocab_to_id_.end() ? -1 : it->second;
}

std::string BpeTokenizer::token_bytes_for_id(std::int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size()) {
        return {};
    }
    if (const auto it = added_id_to_content_.find(id); it != added_id_to_content_.end()) {
        if (skip_special && is_special_token(id)) {
            return {};
        }
        return it->second;
    }

    const std::string& bpe_tok = id_to_token_[static_cast<std::size_t>(id)];
    std::string raw;
    raw.reserve(bpe_tok.size());
    std::size_t pos = 0;
    while (pos < bpe_tok.size()) {
        std::size_t len = 0;
        const std::uint32_t cp = decode_utf8_cp(bpe_tok, pos, len);
        if (cp < 324U && cp_to_byte_[cp] >= 0) {
            raw.push_back(static_cast<char>(static_cast<unsigned char>(cp_to_byte_[cp])));
        } else {
            raw.append(bpe_tok.substr(pos, len));
        }
        pos += len;
    }
    return raw;
}

Result<std::string> BpeTokenizer::decode(const std::vector<std::int32_t>& token_ids,
                                         bool skip_special_tokens) const {
    StreamingDecoder dec(this, skip_special_tokens);
    std::string out;
    for (std::int32_t id : token_ids) {
        out += dec.push_token(id);
    }
    out += dec.flush();
    return out;
}

std::string BpeTokenizer::StreamingDecoder::push_token(std::int32_t token_id) {
    if (!tok_) return {};
    pending_bytes_ += tok_->token_bytes_for_id(token_id, skip_special_);

    // Emit longest prefix of valid complete UTF-8 codepoints; hold trailing partial bytes.
    std::size_t pos = 0;
    const std::size_t n = pending_bytes_.size();
    while (pos < n) {
        const auto b0 = static_cast<unsigned char>(pending_bytes_[pos]);
        std::size_t need = 1;
        if (b0 < 0x80U) need = 1;
        else if ((b0 & 0xE0U) == 0xC0U) need = 2;
        else if ((b0 & 0xF0U) == 0xE0U) need = 3;
        else if ((b0 & 0xF8U) == 0xF0U) need = 4;
        else {
            // Invalid leading byte: advance by 1 byte cleanly.
            ++pos;
            continue;
        }
        if (pos + need > n) {
            break; // Incomplete multi-byte UTF-8 character across token boundary; buffer it!
        }
        bool valid_cont = true;
        for (std::size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(pending_bytes_[pos + k]) & 0xC0U) != 0x80U) {
                valid_cont = false;
                break;
            }
        }
        pos += valid_cont ? need : 1;
    }

    std::string ready = pending_bytes_.substr(0, pos);
    pending_bytes_.erase(0, pos);
    return ready;
}

std::string BpeTokenizer::StreamingDecoder::flush() {
    std::string rem = std::move(pending_bytes_);
    pending_bytes_.clear();
    return rem;
}

std::string BpeTokenizer::format_qwen_chat_prompt(std::string_view user_prompt,
                                                  std::string_view system_prompt) const {
    std::string out;
    out.reserve(user_prompt.size() + system_prompt.size() + 96);
    out += "<|im_start|>system\n";
    out += system_prompt;
    out += "<|im_end|>\n<|im_start|>user\n";
    out += user_prompt;
    out += "<|im_end|>\n<|im_start|>assistant\n";
    return out;
}

} // namespace udf::core
