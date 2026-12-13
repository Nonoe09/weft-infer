#include "serve/model_supervisor.hpp"

#include <algorithm>
#include <filesystem>
#include <utility>

#include "serve/http_wire.hpp"

namespace weft {

namespace {

constexpr std::size_t kPerfHistoryPoints = 60;

}  // namespace

ModelSupervisor::ModelSupervisor(ServeCliOptions opts, udf::pal::IHttpServer* server)
    : opts_(std::move(opts)), server_(server) {}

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
}

bool ModelSupervisor::load(const std::string& model_dir, std::string& err,
                           const ServeCliOptions* override_opts) {
    std::lock_guard<std::mutex> switch_lk(switch_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = ModelState::Loading;
        state_message_ = "loading " + model_dir;
    }

    retire_current();

    std::string local_err;
    const ServeCliOptions load_opts = override_opts ? *override_opts : opts_;
    auto rt = LoadedModelRuntime::create(load_opts, model_dir, server_, local_err);
    if (!rt) {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = ModelState::Failed;
        state_message_ = local_err;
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
    return current_ ? current_->model_id() : std::string();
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

}  // namespace weft
