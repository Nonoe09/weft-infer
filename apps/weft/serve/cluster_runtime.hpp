#pragma once

// ClusterHead runtime for `weft serve`.
//
// One runtime owns exactly one PpHeadSession and one writer thread. The HTTP reactor
// only ever calls enqueue()/abort()/pop_event(), so a handshake, a weight load or a
// tail round trip can never stall the reactor thread. Requests are served strictly in
// arrival order (the PP link is a single ordered stream), which is also why the queue
// is bounded: a backlog is answered with 503 instead of unbounded memory.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "pp/pp_head_session.hpp"
#include "serve/serve_types.hpp"

namespace weft {

class ClusterRuntime {
public:
    using StageFn = std::function<void(std::string_view)>;

    struct Job {
        std::uint64_t rid = 0;
        std::vector<std::int32_t> prompt;
        std::uint32_t max_tokens = 0;
        udf::core::SamplingParams sampling{};
    };

    ClusterRuntime(pp::PpOptions opts, udf::core::Psk psk);
    ~ClusterRuntime();
    ClusterRuntime(const ClusterRuntime&) = delete;
    ClusterRuntime& operator=(const ClusterRuntime&) = delete;

    /// Blocking: tokenizer, weights, handshake, tail readiness. Reports each stage.
    bool connect(std::string& err, const StageFn& stage);
    /// Stops the worker, sends the end-of-stream frame and closes the link.
    void disconnect();

    [[nodiscard]] bool connected() const { return connected_.load(std::memory_order_acquire); }
    [[nodiscard]] bool busy() const;
    [[nodiscard]] std::size_t queued() const;

    bool enqueue(Job job);
    void abort(std::uint64_t rid);
    /// One queued engine-style event, or false when the queue is empty.
    bool pop_event(ServeOutboundEv& ev);

    [[nodiscard]] const udf::core::BpeTokenizer* tokenizer() const {
        return session_ ? session_->tokenizer() : nullptr;
    }
    [[nodiscard]] udf::core::ChatTemplateKind chat_kind() const {
        return session_ ? session_->chat_kind() : udf::core::ChatTemplateKind::ChatML;
    }
    [[nodiscard]] const std::string& model_id() const { return model_id_; }
    [[nodiscard]] const std::string& model_dir() const { return model_dir_; }
    [[nodiscard]] pp::PpHeadStats stats() const { return session_ ? session_->stats() : stats_; }
    /// Coarse view for the very first telemetry snapshot, before connect() returns.
    [[nodiscard]] pp::PpHeadStats pending_stats() const;
    [[nodiscard]] const pp::PpOptions& options() const { return opts_; }

    static constexpr std::size_t kMaxQueue = 8;

private:
    void worker_loop();
    void push_event(const ServeOutboundEv& ev);

    pp::PpOptions opts_;
    udf::core::Psk psk_;
    std::unique_ptr<pp::PpHeadSession> session_;
    std::string model_id_;
    std::string model_dir_;
    pp::PpHeadStats stats_{};

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> queue_;
    std::set<std::uint64_t> cancelled_;
    bool running_ = false;
    bool stop_ = false;
    std::uint64_t running_rid_ = 0;
    std::uint64_t cancel_rid_ = 0;
    std::thread worker_;

    mutable std::mutex ev_mu_;
    std::deque<ServeOutboundEv> events_;
    std::atomic<bool> connected_{false};
};

}  // namespace weft
