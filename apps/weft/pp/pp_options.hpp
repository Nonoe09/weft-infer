#pragma once

// Options shared by the two pipeline stages. One struct serves the CLI parser and
// the serve control plane: `weft pp` fills it from flags, `POST /v1/cluster/connect`
// fills the same fields from JSON, and the head session never knows the difference.

#include <cstdint>
#include <string>

namespace weft::pp {

enum class WirePref : std::uint8_t { Auto = 0, Fp16 = 1, Int8 = 2 };

struct PpOptions {
    std::string role;
    std::string model_dir;
    std::string backend = "auto";
    std::string profile_path;
    std::string psk;
    std::string psk_file;
    std::string bind_host = "0.0.0.0";
    std::uint32_t port = 0;
    std::string peer;
    std::string prompt;
    std::string prompt_file;
    std::string system_prompt = "You are a helpful assistant.";
    std::string node_id;
    std::string dump_logits;

    bool split_auto = false;
    std::uint32_t split = 0;
    std::string policy = "balanced";

    std::uint64_t vram_budget_bytes = 0;
    std::uint64_t usable_memory_bytes = 0;
    double layer_ms = 0.0;
    double lm_head_ms = 0.0;

    std::uint32_t concurrency = 1;
    WirePref wire_pref = WirePref::Auto;

    bool allow_reconnect = false;
    std::uint32_t recv_timeout_ms = 120000;
    std::uint32_t reconnect_wait_ms = 60000;

    std::uint32_t max_tokens = 64;
    std::uint32_t max_seq_len = 2048;
    std::uint32_t max_batch_tokens = 256;
    std::uint32_t threads = 0;
    bool chat = false;
    float temperature = 0.0f;
    std::uint32_t top_k = 40;
    float top_p = 0.95f;
    float rep_penalty = 1.0f;
    std::uint64_t seed = 42;
    bool show_help = false;
};

}  // namespace weft::pp
