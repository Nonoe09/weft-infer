#pragma once

// Single-writer supervisor for the served model. It owns at most one ready runtime and
// performs RAII swaps: a new model is loaded off to the side, the old runtime is drained
// and only then dropped. Requests hold a shared_ptr, so an unload never pulls memory out
// from under an in-flight stream.
//
// The supervisor also owns the figures that must survive a swap (perf history, last
// error, load counters) so telemetry stays continuous across models.

#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "serve/cluster_runtime.hpp"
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

/// Which runtime serves inference: a local engine or the PP head of a two-node pipeline.
enum class RuntimeMode : std::uint8_t { SingleNode = 0, ClusterHead = 1 };

/// Body of POST /v1/cluster/connect, already validated by the control route.
struct ClusterConnectOptions {
    std::string model_dir;
    std::string peer_host;
    std::uint16_t peer_port = 0;
    std::string psk;
    std::string split = "auto";
    std::string policy = "balanced";
    std::string wire_codec = "auto";
    std::string backend = "auto";
    std::uint64_t vram_budget_bytes = 0;
    std::uint32_t max_seq_len = 2048;
    std::uint32_t max_batch_tokens = 512;
    std::uint32_t max_tokens = 512;
    std::uint32_t recv_timeout_ms = 120000;
    bool allow_reconnect = true;
};

struct ServePerfSample {
    double ts_ms = 0.0;
    double ttft_ms = 0.0;
    double tok_s = 0.0;
    double bw_gbps = 0.0;
};

/// Atomic load progress exposed by `/health` and `/v1/system/telemetry`.
struct LoadingProgress {
    bool active = false;
    std::string target_model;
    std::string stage = "idle";  // idle|unloading|reading_weights|allocating_vram|warming_up|ready|error
    int progress = 0;            // 0..100
    double elapsed_ms = 0.0;
    std::string error;
};

class ModelSupervisor {
public:
    ModelSupervisor(ServeCliOptions opts, udf::pal::IHttpServer* server);
    ~ModelSupervisor();
    ModelSupervisor(const ModelSupervisor&) = delete;
    ModelSupervisor& operator=(const ModelSupervisor&) = delete;

    /// Blocking load used at startup (before the reactor is serving anything).
    bool load(const std::string& model_dir, std::string& err,
              const ServeCliOptions* override_opts = nullptr);

    /// Starts a background swap. Returns false with `err` when a job is already running.
    /// The reactor thread never blocks: progress is published through state/stage.
    bool begin_load(const std::string& model_dir, const ServeCliOptions* override_opts,
                    std::string& err);
    bool begin_unload(std::string& err);
    /// Async ClusterHead bring-up: draining -> connecting_peer -> handshaking ->
    /// loading_weights -> awaiting_tail -> ready. Never blocks the reactor.
    bool begin_cluster_connect(const ClusterConnectOptions& cfg, std::string& err);
    bool begin_cluster_disconnect(std::string& err);
    [[nodiscard]] RuntimeMode mode() const;
    [[nodiscard]] std::shared_ptr<ClusterRuntime> cluster() const;
    /// Joins the background worker (shutdown path). Safe to call repeatedly.
    void join_background();

    [[nodiscard]] std::string loading_stage() const;
    [[nodiscard]] LoadingProgress loading_progress() const;
    [[nodiscard]] std::string last_error() const;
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
    /// Destroy drained runtimes nobody references, so an unload returns its device memory.
    void reap_drained();
    void retire_cluster();
    void run_cluster_connect(ClusterConnectOptions cfg);
    void run_cluster_disconnect();
    void publish_cluster(std::shared_ptr<ClusterRuntime> rt);
    void run_load(std::string model_dir, ServeCliOptions load_opts);
    void run_unload();
    void set_stage(const std::string& stage);
    void begin_progress(const std::string& model_dir);
    void set_progress(std::string_view stage, int progress);
    void finish_progress(std::string_view stage, int progress, const std::string& error);

    mutable std::mutex mu_;
    std::mutex switch_mu_;
    ServeCliOptions opts_;
    udf::pal::IHttpServer* server_ = nullptr;

    std::shared_ptr<LoadedModelRuntime> current_;
    std::vector<std::shared_ptr<LoadedModelRuntime>> draining_;
    std::shared_ptr<ClusterRuntime> cluster_;
    RuntimeMode mode_ = RuntimeMode::SingleNode;

    ModelState state_ = ModelState::Empty;
    std::string state_message_;
    std::string loading_stage_ = "idle";
    std::string last_error_;
    bool load_active_ = false;
    std::string load_target_;
    int load_progress_ = 0;
    std::chrono::steady_clock::time_point load_started_{};
    double load_elapsed_ms_ = 0.0;
    std::string load_error_;
    std::uint64_t load_count_ = 0;
    bool job_running_ = false;
    std::thread job_thread_;

    mutable std::mutex perf_mu_;
    std::deque<ServePerfSample> perf_;
};

}  // namespace weft
