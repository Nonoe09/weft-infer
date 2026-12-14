#include "serve/model_supervisor.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <thread>
#include <utility>

#include "serve/http_wire.hpp"
#include "udf/pal/http_server.hpp"

namespace weft {

namespace {

constexpr std::size_t kPerfHistoryPoints = 60;

std::string target_model_name(const std::string& model_dir) {
    if (model_dir.empty()) return {};
    std::filesystem::path p(model_dir);
    while (!p.filename().empty() && p.filename() == ".") p = p.parent_path();
    std::string name = p.filename().string();
    return name.empty() ? model_dir : name;
}

}  // namespace

ModelSupervisor::ModelSupervisor(ServeCliOptions opts, udf::pal::IHttpServer* server)
    : opts_(std::move(opts)), server_(server) {}

ModelSupervisor::~ModelSupervisor() { join_background(); }

void ModelSupervisor::join_background() {
    if (job_thread_.joinable()) job_thread_.join();
}

void ModelSupervisor::set_stage(const std::string& stage) {
    std::lock_guard<std::mutex> lk(mu_);
    loading_stage_ = stage;
}

std::string ModelSupervisor::loading_stage() const {
    std::lock_guard<std::mutex> lk(mu_);
    return loading_stage_;
}

void ModelSupervisor::begin_progress(const std::string& model_dir) {
    std::lock_guard<std::mutex> lk(mu_);
    load_active_ = true;
    load_target_ = target_model_name(model_dir);
    load_progress_ = 0;
    loading_stage_ = "unloading";
    load_started_ = std::chrono::steady_clock::now();
    load_elapsed_ms_ = 0.0;
    load_error_.clear();
}

void ModelSupervisor::set_progress(std::string_view stage, int progress) {
    std::lock_guard<std::mutex> lk(mu_);
    loading_stage_ = std::string(stage);
    load_progress_ = std::clamp(progress, 0, 100);
    if (load_active_ && load_started_.time_since_epoch().count() != 0) {
        load_elapsed_ms_ = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - load_started_)
                               .count();
    }
}

void ModelSupervisor::finish_progress(std::string_view stage, int progress,
                                      const std::string& error) {
    std::lock_guard<std::mutex> lk(mu_);
    loading_stage_ = std::string(stage);
    load_progress_ = std::clamp(progress, 0, 100);
    if (load_started_.time_since_epoch().count() != 0) {
        load_elapsed_ms_ = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - load_started_)
                               .count();
    }
    load_active_ = false;
    load_error_ = error;
}

LoadingProgress ModelSupervisor::loading_progress() const {
    std::lock_guard<std::mutex> lk(mu_);
    LoadingProgress p;
    p.active = load_active_;
    p.target_model = load_target_;
    p.stage = loading_stage_;
    p.progress = load_progress_;
    if (load_active_ && load_started_.time_since_epoch().count() != 0) {
        p.elapsed_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - load_started_)
                           .count();
    } else {
        p.elapsed_ms = load_elapsed_ms_;
    }
    p.error = load_error_;
    return p;
}

std::string ModelSupervisor::last_error() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_error_;
}

std::string ModelSupervisor::models_root() const {
    std::error_code ec;
    std::filesystem::path root;
    if (!opts_.models_dir.empty()) {
        root = opts_.models_dir;
    } else if (!opts_.model_dir.empty()) {
        root = std::filesystem::path(opts_.model_dir).parent_path();
    }
    if (root.empty()) return {};
    auto canon = std::filesystem::weakly_canonical(root, ec);
    return ec ? root.string() : canon.string();
}

void ModelSupervisor::retire_current() {
    std::shared_ptr<LoadedModelRuntime> old;
    {
        std::lock_guard<std::mutex> lk(mu_);
        old = std::move(current_);
        current_.reset();
    }
    if (!old) return;
    old->drain();
    if (server_) server_->wake();
    {
        std::lock_guard<std::mutex> lk(mu_);
        draining_.push_back(std::move(old));
    }
    reap_drained();
    // A request may still hold a shared_ptr while its abort unwinds. Wait briefly for
    // it to drop so the device memory is genuinely free before the next model budgets VRAM.
    for (int attempt = 0; attempt < 1200; ++attempt) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (draining_.empty()) break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        reap_drained();
        if (server_) server_->wake();
    }
}

// A drained runtime is kept until every in-flight request drops it; `use_count() == 1`
// means only this vector owns it, so destroying it now runs ~LoadedModelRuntime (join the
// engine thread) and then frees every device buffer. The destructor runs outside the lock:
// the join is bounded but must not stall telemetry.
void ModelSupervisor::reap_drained() {
    std::vector<std::shared_ptr<LoadedModelRuntime>> dead;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto tail = std::remove_if(draining_.begin(), draining_.end(),
                                   [](const std::shared_ptr<LoadedModelRuntime>& r) {
                                       return r.use_count() == 1;
                                   });
        for (auto it = tail; it != draining_.end(); ++it) dead.push_back(std::move(*it));
        draining_.erase(tail, draining_.end());
    }
    dead.clear();
}

bool ModelSupervisor::load(const std::string& model_dir, std::string& err,
                           const ServeCliOptions* override_opts) {
    std::lock_guard<std::mutex> switch_lk(switch_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = ModelState::Loading;
        state_message_ = "loading " + model_dir;
        last_error_.clear();
    }
    begin_progress(model_dir);

    retire_current();
    set_progress("reading_weights", 5);

    std::string local_err;
    const ServeCliOptions load_opts = override_opts ? *override_opts : opts_;
    auto rt = LoadedModelRuntime::create(
        load_opts, model_dir, server_, local_err,
        [this](std::string_view stage) { set_stage(std::string(stage)); },
        [this](std::string_view stage, int pct) { set_progress(stage, pct); });
    if (!rt) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            state_ = ModelState::Failed;
            state_message_ = local_err;
            last_error_ = local_err;
        }
        finish_progress("error", 100, local_err);
        err = local_err;
        return false;
    }

    publish(std::move(rt));
    return true;
}

void ModelSupervisor::publish(std::shared_ptr<LoadedModelRuntime> rt) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        current_ = std::move(rt);
        ++load_count_;
        state_ = ModelState::Ready;
        state_message_ = "ready";
        job_running_ = false;
        // Reap drained runtimes that no request references any more.
        draining_.erase(std::remove_if(draining_.begin(), draining_.end(),
                                       [](const std::shared_ptr<LoadedModelRuntime>& r) {
                                           return r.use_count() == 1;
                                       }),
                        draining_.end());
    }
    finish_progress("ready", 100, "");
}

bool ModelSupervisor::unload(std::string& err) {
    std::lock_guard<std::mutex> switch_lk(switch_mu_);
    begin_progress({});
    retire_current();
    {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = ModelState::Empty;
        state_message_ = "no model loaded";
    }
    finish_progress("idle", 0, "");
    err.clear();
    return true;
}

ModelState ModelSupervisor::state() const {
    std::lock_guard<std::mutex> lk(mu_);
    return state_;
}

std::string ModelSupervisor::state_message() const {
    std::lock_guard<std::mutex> lk(mu_);
    return state_message_;
}

std::string ModelSupervisor::current_model_id() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (current_) return current_->model_id();
    if (cluster_) return cluster_->model_id();
    return std::string();
}

std::shared_ptr<LoadedModelRuntime> ModelSupervisor::current() const {
    std::lock_guard<std::mutex> lk(mu_);
    return current_;
}

std::vector<std::shared_ptr<LoadedModelRuntime>> ModelSupervisor::runtimes() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::shared_ptr<LoadedModelRuntime>> out;
    if (current_) out.push_back(current_);
    for (const auto& r : draining_) {
        if (r) out.push_back(r);
    }
    return out;
}

void ModelSupervisor::record_request(double ttft_ms, double tok_s, double bw_gbps) {
    std::lock_guard<std::mutex> lk(perf_mu_);
    ServePerfSample sample;
    sample.ts_ms = now_ms();
    sample.ttft_ms = ttft_ms;
    sample.tok_s = tok_s;
    sample.bw_gbps = bw_gbps;
    perf_.push_back(sample);
    while (perf_.size() > kPerfHistoryPoints) perf_.pop_front();
}

std::vector<ServePerfSample> ModelSupervisor::perf_history() const {
    std::lock_guard<std::mutex> lk(perf_mu_);
    return std::vector<ServePerfSample>(perf_.begin(), perf_.end());
}

std::uint64_t ModelSupervisor::load_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return load_count_;
}

bool ModelSupervisor::begin_load(const std::string& model_dir,
                                 const ServeCliOptions* override_opts, std::string& err) {
    std::lock_guard<std::mutex> job_lk(switch_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (job_running_ || state_ == ModelState::Loading) {
            err = "a model operation is already in progress";
            return false;
        }
        job_running_ = true;
        state_ = ModelState::Loading;
        state_message_ = "loading " + model_dir;
        last_error_.clear();
    }
    begin_progress(model_dir);
    join_background();
    const ServeCliOptions load_opts = override_opts ? *override_opts : opts_;
    job_thread_ = std::thread([this, model_dir, load_opts]() { run_load(model_dir, load_opts); });
    return true;
}

bool ModelSupervisor::begin_unload(std::string& err) {
    std::lock_guard<std::mutex> job_lk(switch_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (job_running_ || state_ == ModelState::Loading) {
            err = "a model operation is already in progress";
            return false;
        }
        if (!current_) {
            state_ = ModelState::Empty;
            loading_stage_ = "empty";
            err.clear();
            return true;
        }
        job_running_ = true;
        state_ = ModelState::Empty;
        state_message_ = "unloading";
    }
    begin_progress({});
    join_background();
    job_thread_ = std::thread([this]() { run_unload(); });
    return true;
}

void ModelSupervisor::retire_cluster() {
    std::shared_ptr<ClusterRuntime> old;
    {
        std::lock_guard<std::mutex> lk(mu_);
        old = std::move(cluster_);
        cluster_.reset();
        mode_ = RuntimeMode::SingleNode;
    }
    if (old) old->disconnect();
}

void ModelSupervisor::run_load(std::string model_dir, ServeCliOptions load_opts) {
    set_progress("unloading", 0);
    retire_cluster();
    retire_current();
    set_progress("reading_weights", 5);

    std::string local_err;
    auto rt = LoadedModelRuntime::create(
        load_opts, model_dir, server_, local_err,
        [this](std::string_view stage) { set_stage(std::string(stage)); },
        [this](std::string_view stage, int pct) { set_progress(stage, pct); });
    if (!rt) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            state_ = ModelState::Failed;
            state_message_ = local_err;
            last_error_ = local_err;
            job_running_ = false;
        }
        finish_progress("error", 100, local_err);
        return;
    }
    publish(std::move(rt));
}

void ModelSupervisor::run_unload() {
    set_progress("unloading", 0);
    retire_cluster();
    // retire_current() drains and then reaps, so an unload hands the weights back to the
    // driver instead of parking them in `draining_` until some later load succeeds.
    retire_current();
    {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = ModelState::Empty;
        state_message_ = "no model loaded";
        job_running_ = false;
    }
    finish_progress("idle", 0, "");
}

RuntimeMode ModelSupervisor::mode() const {
    std::lock_guard<std::mutex> lk(mu_);
    return mode_;
}

std::shared_ptr<ClusterRuntime> ModelSupervisor::cluster() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cluster_;
}

bool ModelSupervisor::begin_cluster_connect(const ClusterConnectOptions& cfg, std::string& err) {
    std::lock_guard<std::mutex> job_lk(switch_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (job_running_ || state_ == ModelState::Loading) {
            err = "a model operation is already in progress";
            return false;
        }
        job_running_ = true;
        state_ = ModelState::Loading;
        state_message_ = "connecting cluster head to " + cfg.peer_host;
        last_error_.clear();
    }
    begin_progress(cfg.model_dir);
    join_background();
    job_thread_ = std::thread([this, cfg]() { run_cluster_connect(cfg); });
    return true;
}

bool ModelSupervisor::begin_cluster_disconnect(std::string& err) {
    std::lock_guard<std::mutex> job_lk(switch_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (job_running_ || state_ == ModelState::Loading) {
            err = "a model operation is already in progress";
            return false;
        }
        if (!cluster_) return true;
        job_running_ = true;
        state_ = ModelState::Loading;
        state_message_ = "disconnecting the cluster head";
        loading_stage_ = "draining";
    }
    join_background();
    job_thread_ = std::thread([this]() { run_cluster_disconnect(); });
    return true;
}

void ModelSupervisor::publish_cluster(std::shared_ptr<ClusterRuntime> rt) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        cluster_ = std::move(rt);
        mode_ = RuntimeMode::ClusterHead;
        ++load_count_;
        state_ = ModelState::Ready;
        state_message_ = "pipeline parallel ready";
        job_running_ = false;
    }
    finish_progress("ready", 100, "");
}

void ModelSupervisor::run_cluster_connect(ClusterConnectOptions cfg) {
    set_stage("draining");
    retire_cluster();
    retire_current();

    pp::PpOptions o;
    o.role = "head";
    o.model_dir = cfg.model_dir;
    o.backend = cfg.backend;
    o.peer = cfg.peer_host + ":" + std::to_string(cfg.peer_port);
    o.psk = cfg.psk;
    if (cfg.split == "auto") {
        o.split_auto = true;
    } else {
        o.split = static_cast<std::uint32_t>(std::stoul(cfg.split));
    }
    o.policy = cfg.policy;
    o.vram_budget_bytes = cfg.vram_budget_bytes;
    o.max_seq_len = cfg.max_seq_len;
    o.max_batch_tokens = cfg.max_batch_tokens;
    o.max_tokens = cfg.max_tokens;
    o.recv_timeout_ms = cfg.recv_timeout_ms;
    o.allow_reconnect = cfg.allow_reconnect;
    o.concurrency = 1;
    if (cfg.wire_codec == "fp16") o.wire_pref = pp::WirePref::Fp16;
    else if (cfg.wire_codec == "int8") o.wire_pref = pp::WirePref::Int8;
    else o.wire_pref = pp::WirePref::Auto;

    udf::core::Psk psk;
    psk.assign(cfg.psk.begin(), cfg.psk.end());
    auto rt = std::make_shared<ClusterRuntime>(o, psk);
    std::string local_err;
    const bool ok = rt->connect(local_err, [this](std::string_view stage) {
        set_stage(std::string(stage));
    });
    if (!ok) {
        std::cerr << "[weft serve] cluster connect failed: " << local_err << "\n";
        {
            std::lock_guard<std::mutex> lk(mu_);
            state_ = ModelState::Failed;
            state_message_ = local_err;
            last_error_ = local_err;
            job_running_ = false;
        }
        finish_progress("error", 100, local_err);
        return;
    }
    publish_cluster(std::move(rt));
}

void ModelSupervisor::run_cluster_disconnect() {
    set_stage("unloading");
    retire_cluster();
    {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = ModelState::Empty;
        state_message_ = "no model loaded";
        job_running_ = false;
    }
    finish_progress("idle", 0, "");
}

}  // namespace weft
