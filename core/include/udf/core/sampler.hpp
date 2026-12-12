#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace udf::core {

struct SamplingParams {
    float temperature = 0.0f;
    std::uint32_t top_k = 40;
    float top_p = 0.95f;
    float repetition_penalty = 1.0f;
    std::uint64_t seed = 42;
    // Ignore padded model logit columns at and beyond this token ID; zero means full vocabulary.
    std::uint32_t vocab_limit = 0;
};

/// Pre-allocated workspace used by host/CPU sampling without dynamic allocation in step().
struct SamplerScratch {
    struct Candidate {
        float logit = 0.0f;
        std::int32_t token_id = 0;
    };
    std::vector<Candidate> candidates;
    std::vector<float> logits_copy;

    void reserve(std::uint32_t vocab_size) {
        candidates.resize(vocab_size);
        logits_copy.resize(vocab_size);
    }
};

/// Samples next token ID deterministically into zero-alloc scratch (Greedy / Top-K / Top-P).
[[nodiscard]] std::int32_t sample_next_token(const float* logits,
                                             std::uint32_t vocab_size,
                                             const std::int32_t* history_tokens,
                                             std::uint32_t history_len,
                                             const SamplingParams& params,
                                             std::uint64_t& rng_state,
                                             SamplerScratch& scratch) noexcept;

/// Wait-free Single-Producer Single-Consumer ring buffer for async token streaming.
template <typename T, std::size_t Capacity>
class SpscRingBuffer {
    static_assert((Capacity & (Capacity - 1)) == 0 && Capacity >= 2,
                  "Capacity must be a power of two >= 2");

public:
    bool try_push(const T& item) noexcept {
        const std::size_t w = write_idx_.load(std::memory_order_relaxed);
        const std::size_t next = (w + 1) & kMask;
        if (next == read_idx_.load(std::memory_order_acquire)) {
            return false;
        }
        buf_[w] = item;
        write_idx_.store(next, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const std::size_t r = read_idx_.load(std::memory_order_relaxed);
        if (r == write_idx_.load(std::memory_order_acquire)) {
            return false;
        }
        out = buf_[r];
        read_idx_.store((r + 1) & kMask, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool empty() const noexcept {
        return read_idx_.load(std::memory_order_acquire) ==
               write_idx_.load(std::memory_order_acquire);
    }

private:
    static constexpr std::size_t kMask = Capacity - 1;
    alignas(64) std::atomic<std::size_t> write_idx_{0};
    alignas(64) std::atomic<std::size_t> read_idx_{0};
    T buf_[Capacity]{};
};

} // namespace udf::core
