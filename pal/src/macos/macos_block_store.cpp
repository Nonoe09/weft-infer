#include "udf/pal/async_block_store.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <unistd.h>

namespace udf::pal {

namespace {

class MacOsBlockStore final : public IAsyncBlockStore {
public:
    ~MacOsBlockStore() override { close(); }

    core::Status open(const BlockStoreConfig& config) override {
        close();
        config_ = config;
        int flags = O_RDWR;
        if (config.create_if_missing) {
            flags |= O_CREAT;
        }
        fd_ = ::open(config.target_file_path.c_str(), flags, 0644);
        if (fd_ < 0) {
            return core::Status::IoError("Failed to open file: " + std::string(std::strerror(errno)));
        }

        direct_io_active_ = false;
        if (config.require_direct_io) {
            if (::fcntl(fd_, F_NOCACHE, 1) == 0) {
                direct_io_active_ = true;
            }
        }

        stop_workers_ = false;
        const std::uint32_t num_workers = std::clamp<std::uint32_t>(config.queue_depth, 1, 8);
        workers_.reserve(num_workers);
        for (std::uint32_t i = 0; i < num_workers; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
        return core::Status::Ok();
    }

    void close() override {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_workers_ = true;
        }
        cv_submit_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) {
                w.join();
            }
        }
        workers_.clear();
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        std::lock_guard<std::mutex> lock(mu_);
        pending_.clear();
        completed_.clear();
    }

    bool is_direct_io_active() const override { return direct_io_active_; }

    std::string mechanism_name() const override {
        return direct_io_active_ ? "F_NOCACHE" : "posix_fallback";
    }

    core::Status register_fixed_buffers(
        const std::vector<std::pair<void*, std::size_t>>& /*buffers*/) override {
        return core::Status::Ok();
    }

    core::Status submit_batch(const std::vector<BlockIoRequest>& requests) override {
        if (fd_ < 0) {
            return core::Status::InvalidArgument("Block store is not open");
        }
        const std::size_t align = std::max<std::size_t>(4096, config_.alignment_bytes);
        for (const auto& req : requests) {
            if (req.length == 0 || (req.file_offset % align) != 0 || (req.length % align) != 0) {
                return core::Status::InvalidArgument(
                    "BlockIoRequest offset and length must be aligned to alignment_bytes");
            }
            if ((reinterpret_cast<std::uintptr_t>(req.aligned_buffer) % align) != 0) {
                return core::Status::InvalidArgument("Buffer must be aligned to alignment_bytes");
            }
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (const auto& req : requests) {
                pending_.push_back(req);
            }
        }
        cv_submit_.notify_all();
        return core::Status::Ok();
    }

    core::Result<std::vector<BlockIoCompletion>> poll_completions(
        std::size_t min_completed, std::uint32_t timeout_ms) override {
        std::unique_lock<std::mutex> lock(mu_);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (completed_.size() < min_completed) {
            if (cv_done_.wait_until(lock, deadline) == std::cv_status::timeout) {
                break;
            }
        }
        std::vector<BlockIoCompletion> out;
        out.swap(completed_);
        return out;
    }

private:
    void worker_loop() {
        for (;;) {
            BlockIoRequest req{};
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_submit_.wait(lock, [this]() { return stop_workers_ || !pending_.empty(); });
                if (stop_workers_ && pending_.empty()) {
                    return;
                }
                req = pending_.front();
                pending_.pop_front();
            }

            const auto t0 = std::chrono::steady_clock::now();
            std::size_t total_done = 0;
            core::Status st = core::Status::Ok();

            auto* byte_ptr = static_cast<char*>(req.aligned_buffer);
            while (total_done < req.length) {
                const std::size_t rem = req.length - total_done;
                const auto off = static_cast<off_t>(req.file_offset + total_done);
                ssize_t n = 0;
                if (req.op == BlockIoOp::Read) {
                    n = ::pread(fd_, byte_ptr + total_done, rem, off);
                } else {
                    n = ::pwrite(fd_, byte_ptr + total_done, rem, off);
                }
                if (n < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    st = core::Status::IoError(std::strerror(errno));
                    break;
                }
                if (n == 0) {
                    st = core::Status::IoError("Unexpected EOF during block I/O");
                    break;
                }
                total_done += static_cast<std::size_t>(n);
            }

            const auto t1 = std::chrono::steady_clock::now();
            BlockIoCompletion comp;
            comp.request_id = req.request_id;
            comp.bytes_transferred = total_done;
            comp.latency_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            comp.status = std::move(st);

            {
                std::lock_guard<std::mutex> lock(mu_);
                completed_.push_back(std::move(comp));
            }
            cv_done_.notify_all();
        }
    }

    BlockStoreConfig config_{};
    int fd_ = -1;
    bool direct_io_active_ = false;
    bool stop_workers_ = false;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_submit_;
    std::condition_variable cv_done_;
    std::deque<BlockIoRequest> pending_;
    std::vector<BlockIoCompletion> completed_;
};

} // namespace

std::unique_ptr<IAsyncBlockStore> create_macos_block_store() {
    return std::make_unique<MacOsBlockStore>();
}

} // namespace udf::pal
