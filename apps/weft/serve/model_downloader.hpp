#pragma once

// Authenticated remote model downloader for `weft serve`.
//
// The HTTP layer talks to this worker only through small JSON/struct snapshots; the
// worker itself spawns the system `curl` binary with argv (never a shell), writes into
// `<models-dir>/<filename>.part`, checks free space and atomically renames into place.
// A single worker serialises downloads; identical targets are de-duplicated.

#include <cstdint>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace weft {

struct DownloadTaskSnapshot {
    std::string id;
    std::string model_id;
    std::string repo_id;
    std::string filename;
    std::string mmproj_filename;
    std::string mirror;
    std::string status = "queued";  // queued | downloading | completed | failed | cancelled
    std::uint64_t downloaded_bytes = 0;
    std::uint64_t total_bytes = 0;
    double speed_bps = 0.0;
    std::string error;
    std::string error_code;
    std::string models_dir;
    std::string path;
    std::int64_t created_ms = 0;
    std::int64_t updated_ms = 0;
    bool deduplicated = false;
};

struct DownloadStartRequest {
    std::string repo_id;
    std::string filename;
    std::string mmproj_filename;
    std::string mirror;
    std::string model_id;
};

struct DownloadStartResult {
    bool ok = false;
    int code = 400;  // 202 accepted, 400 invalid, 409 exists, 500 storage error
    std::string error;
    DownloadTaskSnapshot task;
};

/// Test-only knobs for the curl worker. Production leaves every override at its default.
struct DownloaderTestOptions {
    std::string base_url;
    int connect_timeout_sec = 0;  // 0 => production 20 s
    int speed_time_sec = 0;       // 0 => production 90 s
    int max_attempts = 0;         // 0 => production 8
    std::vector<int> backoff_ms;  // empty => 2/4/8/15/30/30/30 s
};

class ModelDownloader {
public:
    /// `test` is for loopback unit tests only; `weft serve` always passes defaults so
    /// production URLs stay pinned to the mirror whitelist and use production timings.
    explicit ModelDownloader(std::string models_dir, DownloaderTestOptions test = {});
    ~ModelDownloader();
    ModelDownloader(const ModelDownloader&) = delete;
    ModelDownloader& operator=(const ModelDownloader&) = delete;

    /// Stops the active child but preserves any `.part`/`.part.meta` for a later resume.
    /// Idempotent.
    void shutdown();

    [[nodiscard]] DownloadStartResult start(const DownloadStartRequest& req);
    /// Lists live tasks plus any orphan `*.part` caches found in models_dir.
    [[nodiscard]] std::vector<DownloadTaskSnapshot> list() const;
    [[nodiscard]] bool find(const std::string& id, DownloadTaskSnapshot* out = nullptr) const;
    /// Explicit cancel/cleanup: stops active work or removes retained `.part` caches for a
    /// failed/cancelled task or an orphan `partial_*` entry. Returns false when unknown.
    [[nodiscard]] bool cancel(const std::string& id, DownloadTaskSnapshot* out = nullptr);

    [[nodiscard]] const std::string& models_dir() const { return models_dir_; }
    [[nodiscard]] std::uint64_t disk_free_bytes() const;
    [[nodiscard]] static bool disk_space_sufficient(std::uint64_t free_bytes,
                                                    std::uint64_t required_bytes);

    [[nodiscard]] static bool valid_mirror(const std::string& mirror);
    [[nodiscard]] static bool valid_repo_id(const std::string& repo);
    [[nodiscard]] static bool valid_filename(const std::string& filename);
    [[nodiscard]] static bool valid_model_id(const std::string& model_id);
    [[nodiscard]] static std::string build_url(const std::string& repo_id,
                                               const std::string& filename,
                                               const std::string& mirror,
                                               const std::string& test_base_url = {});
    [[nodiscard]] static std::string task_json(const DownloadTaskSnapshot& task);
    [[nodiscard]] static std::string list_json(const std::vector<DownloadTaskSnapshot>& tasks,
                                               const std::string& models_dir,
                                               std::uint64_t disk_free_bytes);

private:
    struct Task {
        DownloadTaskSnapshot snap;
        std::atomic<bool> cancel_requested{false};
    };

    void worker_loop();
    void run_task(const std::shared_ptr<Task>& task);
    void shutdown_impl();

    [[nodiscard]] std::uint64_t disk_free_for(const std::string& dir) const;
    [[nodiscard]] bool spawn_curl(std::vector<std::string> args,
                                  const std::string& log_path,
                                  std::int64_t* pid_out,
                                  const std::shared_ptr<Task>& task);
    [[nodiscard]] bool wait_child(std::int64_t pid, int* exit_code, bool* cancelled,
                                  const std::shared_ptr<Task>& task);
    void kill_child(std::int64_t pid);
    void update_progress(const std::shared_ptr<Task>& task, std::uint64_t downloaded,
                         std::uint64_t total, double speed);

    std::string models_dir_;
    std::string test_base_url_;
    bool allow_http_ = false;
    int connect_timeout_sec_ = 20;
    int speed_time_sec_ = 90;
    int max_attempts_ = 8;
    std::vector<int> backoff_ms_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::map<std::string, std::shared_ptr<Task>> tasks_;
    std::vector<std::string> order_;
    std::deque<std::string> queue_;
    std::uint64_t seq_ = 0;
    bool stopping_ = false;
    bool joined_ = false;
    std::string active_task_id_;
    std::int64_t active_pid_ = 0;
    std::thread worker_;
};

}  // namespace weft
