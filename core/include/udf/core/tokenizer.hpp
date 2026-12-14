#pragma once

#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "udf/core/status.hpp"

namespace udf::core {

struct AddedTokenEntry {
    std::int32_t id = -1;
    std::string content;
    bool special = false;
    bool lstrip = false;
    bool rstrip = false;
    bool single_word = false;
};

/// Pure C++20 byte-level UTF-8 BPE tokenizer (zero std::regex, zero OS headers).
class BpeTokenizer {
public:
    /// Incremental streaming UTF-8 decoder buffering incomplete multi-byte token boundaries.
    class StreamingDecoder {
    public:
        explicit StreamingDecoder(const BpeTokenizer* tok, bool skip_special = true)
            : tok_(tok), skip_special_(skip_special) {}

        std::string push_token(std::int32_t token_id);
        std::string flush();

    private:
        const BpeTokenizer* tok_ = nullptr;
        bool skip_special_ = true;
        std::string pending_bytes_;
    };

    BpeTokenizer();

    Status load_from_json_bytes(std::string_view tokenizer_json,
                                std::string_view tokenizer_config_json = {});

    /// Initialises directly from a GGUF `tokenizer.ggml.*` block. `tokens` are
    /// already GPT-2 byte-unicode strings; `merges` are "a b" lines; `token_types`
    /// uses GGUF's 1=normal, 2=unknown, 3=control, 4=user_defined, 5=unused, 6=byte.
    Status load_from_gguf_vocab(const std::vector<std::string>& tokens,
                                const std::vector<std::string>& merges,
                                const std::vector<std::int32_t>& token_types,
                                std::int32_t bos_token_id,
                                std::int32_t eos_token_id);

    /// Exposes the regex-free Qwen2/GPT-2 UTF-8 pre-tokenizer state machine for testing.
    [[nodiscard]] std::vector<std::string> pretokenize_qwen2(std::string_view text) const;

    [[nodiscard]] Result<std::vector<std::int32_t>> encode(std::string_view text,
                                                           bool parse_special = true) const;
    [[nodiscard]] Result<std::string> decode(const std::vector<std::int32_t>& token_ids,
                                             bool skip_special_tokens = false) const;

    [[nodiscard]] std::string format_qwen_chat_prompt(
        std::string_view user_prompt,
        std::string_view system_prompt = "You are a helpful assistant.") const;

    [[nodiscard]] std::int32_t eos_token_id() const noexcept { return eos_token_id_; }
    [[nodiscard]] std::int32_t im_end_token_id() const noexcept { return im_end_token_id_; }
    [[nodiscard]] std::int32_t eot_token_id() const noexcept { return eot_token_id_; }
    [[nodiscard]] std::int32_t bos_token_id() const noexcept { return bos_token_id_; }
    [[nodiscard]] std::size_t vocab_size() const noexcept { return vocab_to_id_.size(); }
    [[nodiscard]] std::uint32_t vocab_id_limit() const noexcept {
        return static_cast<std::uint32_t>(id_to_token_.size());
    }
    [[nodiscard]] bool is_special_token(std::int32_t id) const noexcept;
    /// Exact lookup of a special/added token (or vocab entry) by its literal content.
    [[nodiscard]] std::int32_t token_id(std::string_view content) const noexcept;
    /// Compares the parsed token-ID mapping and tokenization semantics, ignoring JSON formatting.
    [[nodiscard]] bool compatible_with(const BpeTokenizer& other) const;

private:
    friend class StreamingDecoder;

    void init_byte_tables();
    std::string token_bytes_for_id(std::int32_t id, bool skip_special) const;
    void encode_bpe_piece(std::string_view raw_piece, std::vector<std::int32_t>& out_ids) const;

    std::string byte_to_utf8_[256];
    std::int16_t cp_to_byte_[324]{};

    std::unordered_map<std::string, std::int32_t> vocab_to_id_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::uint64_t, std::uint32_t> merge_ranks_;

    std::vector<AddedTokenEntry> added_tokens_;
    std::unordered_set<std::int32_t> special_ids_;
    std::unordered_map<std::int32_t, std::string> added_id_to_content_;

    std::int32_t eos_token_id_ = -1;
    std::int32_t bos_token_id_ = -1;
    std::int32_t pad_token_id_ = -1;
    std::int32_t unk_token_id_ = -1;
    std::int32_t im_start_token_id_ = -1;
    std::int32_t im_end_token_id_ = -1;
    std::int32_t eot_token_id_ = -1;
};

} // namespace udf::core
