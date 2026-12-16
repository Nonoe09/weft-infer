#include "udf/pal/async_block_store.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <system_error>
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

        completed_.reserve(4096);
        pending_cap_ = std::max<std::size_t>(4096U, static_cast<std::size_t>(config.queue_depth) * 64U);
        pending_ring_.resize(pending_cap_);
        pending_head_ = 0;
        pending_tail_ = 0;
        pending_count_ = 0;

        stop_workers_ = false;
        const std::uint32_t num_workers = std::clamp<std::uint32_t>(config.queue_depth, 4, 16);
        workers_.reserve(num_workers);
        for (std::uint32_t i = 0; i < num_workers; ++i) {
            try {
                workers_.emplace_back([this]() { worker_loop(); });
            } catch (const std::system_error&) {
                // Keep the workers that started; never unwind with joinable
                // std::thread members (which would std::terminate / SIGABRT).
                break;
            }
        }
        if (workers_.empty()) {
            close();
            return core::Status::InternalError("Failed to start async block store worker thread");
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
        pending_ring_.clear();
        pending_head_ = 0;
        pending_tail_ = 0;
        pending_count_ = 0;
        completed_.clear();
        next_batch_id_ = 1;
    }

    bool is_direct_io_active() const override { return direct_io_active_; }

    std::string mechanism_name() const override {
        return direct_io_active_ ? "F_NOCACHE" : "posix_fallback";
    }

    core::Status register_fixed_buffers(
        const std::vector<std::pair<void*, std::size_t>>& /*buffers*/) override {
        return core::Status::Ok();
    }

    core::Result<BlockBatchHandle> submit_batch(std::span<const BlockIoRequest> requests) override {
        if (fd_ < 0) {
            return core::Status::InvalidArgument("Block store is not open");
        }
        if (requests.empty()) {
            return BlockBatchHandle{0, 0};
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
        std::uint64_t bid = 0;
        {
            std::lock_guard<std::mutex> lock(mu_);
            bid = next_batch_id_++;
            if (next_batch_id_ == 0) {
                next_batch_id_ = 1;
            }
            for (const auto& req : requests) {
                if (pending_count_ == pending_cap_) {
                    // Rare overflow fallback outside steady state.
                    std::vector<TaggedReq> grown(pending_cap_ * 2U);
                    for (std::size_t i = 0; i < pending_count_; ++i) {
                        grown[i] = pending_ring_[(pending_head_ + i) % pending_cap_];
                    }
                    pending_ring_ = std::move(grown);
                    pending_head_ = 0;
                    pending_tail_ = pending_count_;
                    pending_cap_ *= 2U;
                }
                pending_ring_[pending_tail_] = TaggedReq{bid, req};
                pending_tail_ = (pending_tail_ + 1U) % pending_cap_;
                ++pending_count_;
            }
        }
        cv_submit_.notify_all();
        return BlockBatchHandle{bid, static_cast<std::uint32_t>(requests.size())};
    }

    core::Result<std::vector<BlockIoCompletion>> wait_batch(
        BlockBatchHandle handle, std::uint32_t timeout_ms) override {
        if (!handle.valid() || handle.expected_count == 0) {
            return std::vector<BlockIoCompletion>{};
        }
        std::unique_lock<std::mutex> lock(mu_);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        auto count_matching = [&]() -> std::size_t {
            std::size_t n = 0;
            for (const auto& item : completed_) {
                if (item.batch_id == handle.batch_id) {
                    ++n;
                }
            }
            return n;
        };
        while (count_matching() < handle.expected_count) {
            if (cv_done_.wait_until(lock, deadline) == std::cv_status::timeout) {
                if (count_matching() < handle.expected_count) {
                    return core::Status::IoError("Timed out waiting for async block batch");
                }
                break;
            }
        }
        std::vector<BlockIoCompletion> out;
        out.reserve(handle.expected_count);
        std::size_t write_idx = 0;
        for (std::size_t i = 0; i < completed_.size(); ++i) {
            if (completed_[i].batch_id == handle.batch_id) {
                out.push_back(std::move(completed_[i].comp));
            } else {
                if (write_idx != i) {
                    completed_[write_idx] = std::move(completed_[i]);
                }
                ++write_idx;
            }
        }
        completed_.resize(write_idx);
        return out;
    }

    core::Status wait_batch_status(BlockBatchHandle handle,
                                   std::uint32_t timeout_ms = 30000) override {
        if (!handle.valid() || handle.expected_count == 0) {
            return core::Status::Ok();
        }
        std::unique_lock<std::mutex> lock(mu_);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        auto count_matching = [&]() -> std::size_t {
            std::size_t n = 0;
            for (const auto& item : completed_) {
                if (item.batch_id == handle.batch_id) {
                    ++n;
                }
            }
            return n;
        };
        while (count_matching() < handle.expected_count) {
            if (cv_done_.wait_until(lock, deadline) == std::cv_status::timeout) {
                if (count_matching() < handle.expected_count) {
                    return core::Status::IoError("Timed out waiting for async block batch");
                }
                break;
            }
        }
        core::Status first_err = core::Status::Ok();
        std::size_t write_idx = 0;
        for (std::size_t i = 0; i < completed_.size(); ++i) {
            if (completed_[i].batch_id == handle.batch_id) {
                if (first_err.ok() && !completed_[i].comp.status.ok()) {
                    first_err = std::move(completed_[i].comp.status);
                }
            } else {
                if (write_idx != i) {
                    completed_[write_idx] = std::move(completed_[i]);
                }
                ++write_idx;
            }
        }
        completed_.resize(write_idx);
        return first_err;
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
        out.reserve(completed_.size());
        for (auto& item : completed_) {
            out.push_back(std::move(item.comp));
        }
        completed_.clear();
        return out;
    }

private:
    struct TaggedReq {
        std::uint64_t batch_id = 0;
        BlockIoRequest req{};
    };
    struct TaggedCompletion {
        std::uint64_t batch_id = 0;
        BlockIoCompletion comp;
    };

    void worker_loop() {
        for (;;) {
            TaggedReq treq{};
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_submit_.wait(lock, [this]() { return stop_workers_ || pending_count_ > 0; });
                if (stop_workers_ && pending_count_ == 0) {
                    return;
                }
                treq = pending_ring_[pending_head_];
                pending_head_ = (pending_head_ + 1U) % pending_cap_;
                --pending_count_;
            }
            const auto& req = treq.req;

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
                completed_.push_back(TaggedCompletion{treq.batch_id, std::move(comp)});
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
    std::vector<TaggedReq> pending_ring_;
    std::size_t pending_cap_ = 0;
    std::size_t pending_head_ = 0;
    std::size_t pending_tail_ = 0;
    std::size_t pending_count_ = 0;
    std::vector<TaggedCompletion> completed_;
    std::uint64_t next_batch_id_ = 1;
};

} // namespace

std::unique_ptr<IAsyncBlockStore> create_macos_block_store() {
    return std::make_unique<MacOsBlockStore>();
}

} // namespace udf::pal
