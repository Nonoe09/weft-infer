#include "serve/model_supervisor.hpp"

#include <algorithm>
#include <iostream>
#include <filesystem>
#include <utility>

#include "serve/http_wire.hpp"

namespace weft {

namespace {

constexpr std::size_t kPerfHistoryPoints = 60;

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
    {
        std::lock_guard<std::mutex> lk(mu_);
        draining_.push_back(std::move(old));
    }
    reap_drained();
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
        loading_stage_ = "draining";
        last_error_.clear();
    }

    retire_current();
    set_stage("loading_weights");

    std::string local_err;
    const ServeCliOptions load_opts = override_opts ? *override_opts : opts_;
    auto rt = LoadedModelRuntime::create(load_opts, model_dir, server_, local_err,
                                         [this](std::string_view stage) {
                                             set_stage(std::string(stage));
                                         });
    if (!rt) {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = ModelState::Failed;
        state_message_ = local_err;
        last_error_ = local_err;
        loading_stage_ = "failed";
        err = local_err;
        return false;
    }

    publish(std::move(rt));
    return true;
}

void ModelSupervisor::publish(std::shared_ptr<LoadedModelRuntime> rt) {
    std::lock_guard<std::mutex> lk(mu_);
    current_ = std::move(rt);
    ++load_count_;
    state_ = ModelState::Ready;
    state_message_ = "ready";
    loading_stage_ = "ready";
    job_running_ = false;
    // Reap drained runtimes that no request references any more.
    draining_.erase(std::remove_if(draining_.begin(), draining_.end(),
                                   [](const std::shared_ptr<LoadedModelRuntime>& r) {
                                       return r.use_count() == 1;
                                   }),
                    draining_.end());
}

bool ModelSupervisor::unload(std::string& err) {
    std::lock_guard<std::mutex> switch_lk(switch_mu_);
    retire_current();
    std::lock_guard<std::mutex> lk(mu_);
    state_ = ModelState::Empty;
    state_message_ = "no model loaded";
    loading_stage_ = "empty";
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
        loading_stage_ = "draining";
        last_error_.clear();
    }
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
        loading_stage_ = "draining";
    }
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
    set_stage("draining");
    retire_cluster();
    retire_current();

    std::string local_err;
    auto rt = LoadedModelRuntime::create(load_opts, model_dir, server_, local_err,
                                         [this](std::string_view stage) {
                                             set_stage(std::string(stage));
                                         });
    if (!rt) {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = ModelState::Failed;
        state_message_ = local_err;
        last_error_ = local_err;
        loading_stage_ = "failed";
        job_running_ = false;
        return;
    }
    publish(std::move(rt));
}

void ModelSupervisor::run_unload() {
    set_stage("draining");
    retire_cluster();
    // retire_current() drains and then reaps, so an unload hands the weights back to the
    // driver instead of parking them in `draining_` until some later load succeeds.
    retire_current();
    std::lock_guard<std::mutex> lk(mu_);
    state_ = ModelState::Empty;
    state_message_ = "no model loaded";
    loading_stage_ = "empty";
    job_running_ = false;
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
        loading_stage_ = "draining";
        last_error_.clear();
    }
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
    std::lock_guard<std::mutex> lk(mu_);
    cluster_ = std::move(rt);
    mode_ = RuntimeMode::ClusterHead;
    ++load_count_;
    state_ = ModelState::Ready;
    state_message_ = "pipeline parallel ready";
    loading_stage_ = "ready";
    job_running_ = false;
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
        std::lock_guard<std::mutex> lk(mu_);
        state_ = ModelState::Failed;
        state_message_ = local_err;
        last_error_ = local_err;
        loading_stage_ = "failed";
        job_running_ = false;
        return;
    }
    publish_cluster(std::move(rt));
}

void ModelSupervisor::run_cluster_disconnect() {
    set_stage("draining");
    retire_cluster();
    std::lock_guard<std::mutex> lk(mu_);
    state_ = ModelState::Empty;
    state_message_ = "no model loaded";
    loading_stage_ = "empty";
    job_running_ = false;
}

}  // namespace weft
