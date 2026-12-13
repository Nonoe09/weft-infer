#pragma once

// Single-writer supervisor for the served model. It owns at most one ready runtime and
// performs RAII swaps: a new model is loaded off to the side, the old runtime is drained
// and only then dropped. Requests hold a shared_ptr, so an unload never pulls memory out
// from under an in-flight stream.
//
// The supervisor also owns the figures that must survive a swap (perf history, last
// error, load counters) so telemetry stays continuous across models.

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "serve/model_runtime.hpp"
#include "serve/serve_options.hpp"

namespace udf::pal {
class IHttpServer;
}

namespace weft {

enum class ModelState : std::uint8_t {
    Empty = 0,    // no model loaded; inference returns 503
    Loading = 1,  // a load is in progress; inference returns 409
    Ready = 2,
    Failed = 3,  // last load failed; the previous model (if any) stayed served
};

struct ServePerfSample {
    double ts_ms = 0.0;
    double ttft_ms = 0.0;
    double tok_s = 0.0;
    double bw_gbps = 0.0;
};

class ModelSupervisor {
public:
    ModelSupervisor(ServeCliOptions opts, udf::pal::IHttpServer* server);

    /// Drains the previous runtime, then loads `model_dir`. `override_opts` (optional)
    /// applies per-request backend knobs such as a VRAM budget for this load only.
    /// On failure there is no ready model: the server answers 503 with `err`.
    bool load(const std::string& model_dir, std::string& err,
              const ServeCliOptions* override_opts = nullptr);
    /// Drains and drops the current runtime; the server keeps answering with 503.
    bool unload(std::string& err);

    [[nodiscard]] ModelState state() const;
    [[nodiscard]] std::string state_message() const;
    [[nodiscard]] std::string current_model_id() const;
    [[nodiscard]] std::shared_ptr<LoadedModelRuntime> current() const;
    /// Every runtime that may still emit events (the current one plus draining ones).
    [[nodiscard]] std::vector<std::shared_ptr<LoadedModelRuntime>> runtimes() const;

    [[nodiscard]] const ServeCliOptions& options() const { return opts_; }
    /// Root that load requests are confined to (absolute, canonical where possible).
    [[nodiscard]] std::string models_root() const;
    [[nodiscard]] std::string initial_model_dir() const { return opts_.model_dir; }

    // ---- swap-independent statistics ----
    void record_request(double ttft_ms, double tok_s, double bw_gbps);
    [[nodiscard]] std::vector<ServePerfSample> perf_history() const;
    [[nodiscard]] std::uint64_t load_count() const;

private:
    void publish(std::shared_ptr<LoadedModelRuntime> rt);
    void retire_current();

    mutable std::mutex mu_;
    std::mutex switch_mu_;
    ServeCliOptions opts_;
    udf::pal::IHttpServer* server_ = nullptr;

    std::shared_ptr<LoadedModelRuntime> current_;
    std::vector<std::shared_ptr<LoadedModelRuntime>> draining_;

    ModelState state_ = ModelState::Empty;
    std::string state_message_;
    std::uint64_t load_count_ = 0;

    mutable std::mutex perf_mu_;
    std::deque<ServePerfSample> perf_;
};

}  // namespace weft
