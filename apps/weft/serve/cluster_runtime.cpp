#include "serve/cluster_runtime.hpp"

#include <cstdio>
#include <iostream>
#include <filesystem>
#include <utility>

namespace weft {

ClusterRuntime::ClusterRuntime(pp::PpOptions opts, udf::core::Psk psk)
    : opts_(std::move(opts)), psk_(std::move(psk)) {
    model_dir_ = opts_.model_dir;
    model_id_ = std::filesystem::path(model_dir_).filename().string();
    stats_.model_id = model_id_;
    stats_.model_dir = model_dir_;
    stats_.peer_host = opts_.peer;
    stats_.total_layers = 0;
    const auto slash = opts_.peer.rfind(':');
    if (slash != std::string::npos) {
        stats_.peer_port = static_cast<std::uint16_t>(std::stoul(opts_.peer.substr(slash + 1)));
    }
}

ClusterRuntime::~ClusterRuntime() { disconnect(); }

bool ClusterRuntime::connect(std::string& err, const StageFn& stage) {
    if (session_) {
        err = "cluster session already exists";
        return false;
    }
    session_ = std::make_unique<pp::PpHeadSession>(opts_, psk_);
    if (!session_->connect(err, stage)) {
        session_.reset();
        return false;
    }
    connected_.store(true, std::memory_order_release);
    stats_ = session_->stats();
    model_id_ = session_->model_id();
    worker_ = std::thread([this]() { worker_loop(); });
    return true;
}

void ClusterRuntime::disconnect() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        queue_.clear();
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    if (session_) {
        session_->finish_remote();
        session_->close();
    }
    connected_.store(false, std::memory_order_release);
}

bool ClusterRuntime::busy() const {
    std::lock_guard<std::mutex> lk(mu_);
    return running_ || !queue_.empty();
}

std::size_t ClusterRuntime::queued() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_.size();
}

bool ClusterRuntime::enqueue(Job job) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_ || queue_.size() >= kMaxQueue) return false;
        queue_.push_back(std::move(job));
    }
    cv_.notify_one();
    return true;
}

void ClusterRuntime::abort(std::uint64_t rid) {
    std::lock_guard<std::mutex> lk(mu_);
    if (running_rid_ == rid) {
        cancel_rid_ = rid;
    } else {
        cancelled_.insert(rid);
    }
}

bool ClusterRuntime::pop_event(ServeOutboundEv& ev) {
    std::lock_guard<std::mutex> lk(ev_mu_);
    if (events_.empty()) return false;
    ev = events_.front();
    events_.pop_front();
    return true;
}

void ClusterRuntime::push_event(const ServeOutboundEv& ev) {
    std::lock_guard<std::mutex> lk(ev_mu_);
    events_.push_back(ev);
}

pp::PpHeadStats ClusterRuntime::pending_stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

void ClusterRuntime::worker_loop() {
    for (;;) {
        Job job;
        bool skipped = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this]() { return stop_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (stop_) break;
                continue;
            }
            job = std::move(queue_.front());
            queue_.pop_front();
            running_ = true;
            running_rid_ = job.rid;
            skipped = cancelled_.erase(job.rid) > 0;
        }
        if (skipped) {
            ServeOutboundEv ev;
            ev.kind = udf::core::StepEventKind::Aborted;
            ev.request_id = job.rid;
            push_event(ev);
            std::lock_guard<std::mutex> lk(mu_);
            running_ = false;
            running_rid_ = 0;
            continue;
        }

        pp::PpGenerationRequest req;
        req.prompt_tokens = job.prompt;
        req.max_tokens = job.max_tokens;
        req.sampling = job.sampling;

        const std::uint64_t rid = job.rid;
        pp::PpTokenSink sink;
        sink.on_token = [this, rid](std::uint32_t, std::int32_t token) {
            ServeOutboundEv ev;
            ev.kind = udf::core::StepEventKind::Token;
            ev.request_id = rid;
            ev.token_id = token;
            push_event(ev);
        };
        sink.cancelled = [this, rid]() {
            std::lock_guard<std::mutex> lk(mu_);
            return cancel_rid_ == rid;
        };

        pp::PpGenerationOutcome out;
        const auto status = session_->generate(req, 1, sink, out);

        ServeOutboundEv ev;
        ev.request_id = rid;
        if (out.cancelled) {
            ev.kind = udf::core::StepEventKind::Aborted;
        } else if (!status.ok()) {
            std::cerr << "[weft serve] cluster request " << rid << " failed: " << status.message()
                      << "\n";
            ev.kind = udf::core::StepEventKind::Error;
            std::snprintf(ev.error_msg, sizeof(ev.error_msg), "%s", status.message().c_str());
        } else {
            ev.kind = udf::core::StepEventKind::Finished;
            ev.prompt_tokens = out.prompt_tokens;
            ev.generated_tokens = static_cast<std::uint32_t>(out.generated);
            ev.stopped_by_eos = out.stopped_by_eos;
        }
        push_event(ev);

        std::lock_guard<std::mutex> lk(mu_);
        running_ = false;
        running_rid_ = 0;
        cancel_rid_ = 0;
    }
}

}  // namespace weft
