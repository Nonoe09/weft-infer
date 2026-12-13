#pragma once

// Protocol-neutral streaming identity shared by the three wire adapters.
//
// The handler owns the request lifecycle; the adapters only turn a text fragment (or
// the final outcome) into a protocol-specific JSON/SSE frame. Keeping the identity in
// one plain struct is what lets a single in-flight request carry any protocol.

#include <cstdint>
#include <string>
#include <string_view>

namespace weft {

enum class ServeProtocol : std::uint8_t {
    OpenAiChat = 0,
    OpenAiCompletion = 1,
    AnthropicMessages = 2,
    Responses = 3,
};

/// Fields every wire frame echoes: request id, creation time, model and message id.
struct StreamIds {
    std::uint64_t request_id = 0;
    std::uint64_t created_ts = 0;
    std::string_view model;
    std::string_view message_id;
    bool is_chat = true;
};

/// Terminal accounting attached to the final (non-streaming) body.
struct UsageTotals {
    std::uint32_t prompt_tokens = 0;
    std::uint32_t completion_tokens = 0;
    std::uint32_t cached_tokens = 0;
};

}  // namespace weft
