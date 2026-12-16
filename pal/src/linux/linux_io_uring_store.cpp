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

#if defined(UDF_HAS_LIBURING)
#  include <liburing.h>
#  include <sys/uio.h>
#endif

namespace udf::pal {

namespace {

class LinuxBlockStore final : public IAsyncBlockStore {
public:
    ~LinuxBlockStore() override { close(); }

    core::Status open(const BlockStoreConfig& config) override {
        close();
        config_ = config;

        int flags = O_RDWR;
        if (config.create_if_missing) {
            flags |= O_CREAT;
        }
        direct_io_active_ = false;
        if (config.require_direct_io) {
            fd_ = ::open(config.target_file_path.c_str(), flags | O_DIRECT, 0644);
            if (fd_ >= 0) {
                direct_io_active_ = true;
            }
        }
        if (fd_ < 0) {
            fd_ = ::open(config.target_file_path.c_str(), flags, 0644);
            if (fd_ < 0) {
                return core::Status::IoError("open() failed: " + std::string(std::strerror(errno)));
            }
        }

        completed_.reserve(4096);
        pending_cap_ = std::max<std::size_t>(4096U, static_cast<std::size_t>(config.queue_depth) * 64U);
        pending_ring_.resize(pending_cap_);
        pending_head_ = 0;
        pending_tail_ = 0;
        pending_count_ = 0;

#if defined(UDF_HAS_LIBURING)
        meta_pool_.resize(4096);
        free_meta_.resize(4096);
        for (std::size_t i = 0; i < 4096U; ++i) {
            free_meta_[i] = static_cast<std::uint32_t>(4095U - i);
        }
        const unsigned entries = std::clamp<unsigned>(config.queue_depth * 2U, 16U, 512U);
        if (::io_uring_queue_init(entries, &ring_, 0) == 0) {
            ring_initialized_ = true;
            return core::Status::Ok();
        }
#endif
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
#if defined(UDF_HAS_LIBURING)
        if (ring_initialized_) {
            if (fixed_buffers_registered_) {
                ::io_uring_unregister_buffers(&ring_);
                fixed_buffers_registered_ = false;
            }
            ::io_uring_queue_exit(&ring_);
            ring_initialized_ = false;
        }
#endif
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
        pending_ring_.clear();
        pending_head_ = 0;
        pending_tail_ = 0;
        pending_count_ = 0;
        completed_.clear();
#if defined(UDF_HAS_LIBURING)
        meta_pool_.clear();
        free_meta_.clear();
#endif
        fixed_buffers_.clear();
        next_batch_id_ = 1;
    }

    bool is_direct_io_active() const override { return direct_io_active_; }

    std::string mechanism_name() const override {
#if defined(UDF_HAS_LIBURING)
        if (ring_initialized_) {
            return direct_io_active_ ? "io_uring+O_DIRECT" : "io_uring+buffered";
        }
#endif
        return direct_io_active_ ? "O_DIRECT+threadpool" : "posix_fallback";
    }

    core::Status register_fixed_buffers(
        const std::vector<std::pair<void*, std::size_t>>& buffers) override {
        fixed_buffers_ = buffers;
#if defined(UDF_HAS_LIBURING)
        if (ring_initialized_ && !buffers.empty()) {
            if (fixed_buffers_registered_) {
                ::io_uring_unregister_buffers(&ring_);
                fixed_buffers_registered_ = false;
            }
            std::vector<iovec> iovs(buffers.size());
            for (std::size_t i = 0; i < buffers.size(); ++i) {
                iovs[i].iov_base = buffers[i].first;
                iovs[i].iov_len = buffers[i].second;
            }
            if (::io_uring_register_buffers(&ring_, iovs.data(),
                                           static_cast<unsigned>(iovs.size())) == 0) {
                fixed_buffers_registered_ = true;
            }
        }
#endif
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
                return core::Status::InvalidArgument("Offset and length must be 4 KiB aligned");
            }
            if ((reinterpret_cast<std::uintptr_t>(req.aligned_buffer) % align) != 0) {
                return core::Status::InvalidArgument("Buffer must be 4 KiB aligned");
            }
        }

        std::uint64_t bid = 1;
        {
            std::lock_guard<std::mutex> lock(mu_);
            bid = next_batch_id_++;
            if (next_batch_id_ == 0) {
                next_batch_id_ = 1;
            }
        }

#if defined(UDF_HAS_LIBURING)
        if (ring_initialized_) {
            const auto now = std::chrono::steady_clock::now();
            for (const auto& req : requests) {
                io_uring_sqe* sqe = ::io_uring_get_sqe(&ring_);
                if (!sqe) {
                    ::io_uring_submit(&ring_);
                    sqe = ::io_uring_get_sqe(&ring_);
                }
                if (!sqe) {
                    return core::Status::IoError("io_uring SQ ring exhausted");
                }
                InflightMeta* ctx = nullptr;
                std::size_t ctx_idx = 0;
                if (!free_meta_.empty()) {
                    ctx_idx = free_meta_.back();
                    free_meta_.pop_back();
                    ctx = &meta_pool_[ctx_idx];
                    ctx->batch_id = bid;
                    ctx->request_id = req.request_id;
                    ctx->expected_bytes = req.length;
                    ctx->submitted_at = now;
                    ctx->pool_slot = static_cast<std::int32_t>(ctx_idx);
                } else {
                    ctx = new InflightMeta{bid, req.request_id, req.length, now, -1};
                }
                const int buf_idx = find_fixed_buffer_index(req.aligned_buffer, req.length);
                if (fixed_buffers_registered_ && buf_idx >= 0) {
                    if (req.op == BlockIoOp::Read) {
                        ::io_uring_prep_read_fixed(sqe, fd_, req.aligned_buffer,
                                                   static_cast<unsigned>(req.length),
                                                   req.file_offset, buf_idx);
                    } else {
                        ::io_uring_prep_write_fixed(sqe, fd_, req.aligned_buffer,
                                                    static_cast<unsigned>(req.length),
                                                    req.file_offset, buf_idx);
                    }
                } else {
                    if (req.op == BlockIoOp::Read) {
                        ::io_uring_prep_read(sqe, fd_, req.aligned_buffer,
                                             static_cast<unsigned>(req.length),
                                             req.file_offset);
                    } else {
                        ::io_uring_prep_write(sqe, fd_, req.aligned_buffer,
                                              static_cast<unsigned>(req.length),
                                              req.file_offset);
                    }
                }
                ::io_uring_sqe_set_data(sqe, ctx);
            }
            const int rc = ::io_uring_submit(&ring_);
            if (rc < 0) {
                return core::Status::IoError("io_uring_submit failed");
            }
            return BlockBatchHandle{bid, static_cast<std::uint32_t>(requests.size())};
        }
#endif
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (const auto& req : requests) {
                if (pending_count_ == pending_cap_) {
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
        auto extract_matching = [&]() {
            std::vector<BlockIoCompletion> out;
            out.reserve(handle.expected_count);
            std::size_t w = 0;
            for (std::size_t i = 0; i < completed_.size(); ++i) {
                if (completed_[i].batch_id == handle.batch_id) {
                    out.push_back(std::move(completed_[i].comp));
                } else {
                    if (w != i) {
                        completed_[w] = std::move(completed_[i]);
                    }
                    ++w;
                }
            }
            completed_.resize(w);
            return out;
        };
        auto count_matching = [&]() {
            std::size_t n = 0;
            for (const auto& c : completed_) {
                if (c.batch_id == handle.batch_id) {
                    ++n;
                }
            }
            return n;
        };

#if defined(UDF_HAS_LIBURING)
        if (ring_initialized_) {
            __kernel_timespec ts{};
            ts.tv_sec = timeout_ms / 1000U;
            ts.tv_nsec = static_cast<long long>(timeout_ms % 1000U) * 1000000LL;
            while (count_matching() < handle.expected_count) {
                io_uring_cqe* cqe = nullptr;
                const int rc = ::io_uring_wait_cqe_timeout(&ring_, &cqe, &ts);
                if (rc == -ETIME) {
                    return core::Status::IoError("Timed out waiting for io_uring batch");
                }
                if (rc == -EINTR) {
                    continue;
                }
                if (rc < 0) {
                    return core::Status::IoError("io_uring_wait_cqe_timeout failed");
                }
                unsigned head = 0;
                unsigned count = 0;
                io_uring_for_each_cqe(&ring_, head, cqe) {
                    ++count;
                    auto* ctx = static_cast<InflightMeta*>(::io_uring_cqe_get_data(cqe));
                    const auto t1 = std::chrono::steady_clock::now();
                    BlockIoCompletion comp;
                    comp.request_id = ctx ? ctx->request_id : 0;
                    comp.latency_ns = ctx
                        ? static_cast<std::uint64_t>(
                              std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  t1 - ctx->submitted_at)
                                  .count())
                        : 0;
                    if (cqe->res < 0) {
                        comp.status = core::Status::IoError(std::strerror(-cqe->res));
                    } else {
                        comp.bytes_transferred = static_cast<std::size_t>(cqe->res);
                        comp.status = core::Status::Ok();
                    }
                    const std::uint64_t cbid = ctx ? ctx->batch_id : 0;
                    if (ctx) {
                        if (ctx->pool_slot >= 0) {
                            free_meta_.push_back(static_cast<std::uint32_t>(ctx->pool_slot));
                        } else {
                            delete ctx;
                        }
                    }
                    completed_.push_back(TaggedCompletion{cbid, std::move(comp)});
                }
                ::io_uring_cq_advance(&ring_, count);
            }
            return extract_matching();
        }
#endif
        std::unique_lock<std::mutex> lock(mu_);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (count_matching() < handle.expected_count) {
            if (cv_done_.wait_until(lock, deadline) == std::cv_status::timeout) {
                if (count_matching() < handle.expected_count) {
                    return core::Status::IoError("Timed out waiting for async block batch");
                }
                break;
            }
        }
        return extract_matching();
    }

    core::Status wait_batch_status(BlockBatchHandle handle,
                                   std::uint32_t timeout_ms = 30000) override {
        if (!handle.valid() || handle.expected_count == 0) {
            return core::Status::Ok();
        }
        auto finish_matching = [&]() -> core::Status {
            core::Status first_err = core::Status::Ok();
            std::size_t w = 0;
            for (std::size_t i = 0; i < completed_.size(); ++i) {
                if (completed_[i].batch_id == handle.batch_id) {
                    if (first_err.ok() && !completed_[i].comp.status.ok()) {
                        first_err = std::move(completed_[i].comp.status);
                    }
                } else {
                    if (w != i) {
                        completed_[w] = std::move(completed_[i]);
                    }
                    ++w;
                }
            }
            completed_.resize(w);
            return first_err;
        };
        auto count_matching = [&]() {
            std::size_t n = 0;
            for (const auto& c : completed_) {
                if (c.batch_id == handle.batch_id) {
                    ++n;
                }
            }
            return n;
        };

#if defined(UDF_HAS_LIBURING)
        if (ring_initialized_) {
            __kernel_timespec ts{};
            ts.tv_sec = timeout_ms / 1000U;
            ts.tv_nsec = static_cast<long long>(timeout_ms % 1000U) * 1000000LL;
            while (count_matching() < handle.expected_count) {
                io_uring_cqe* cqe = nullptr;
                const int rc = ::io_uring_wait_cqe_timeout(&ring_, &cqe, &ts);
                if (rc == -ETIME) {
                    return core::Status::IoError("Timed out waiting for io_uring batch");
                }
                if (rc == -EINTR) {
                    continue;
                }
                if (rc < 0) {
                    return core::Status::IoError("io_uring_wait_cqe_timeout failed");
                }
                unsigned head = 0;
                unsigned count = 0;
                io_uring_for_each_cqe(&ring_, head, cqe) {
                    ++count;
                    auto* ctx = static_cast<InflightMeta*>(::io_uring_cqe_get_data(cqe));
                    const auto t1 = std::chrono::steady_clock::now();
                    BlockIoCompletion comp;
                    comp.request_id = ctx ? ctx->request_id : 0;
                    comp.latency_ns = ctx
                        ? static_cast<std::uint64_t>(
                              std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  t1 - ctx->submitted_at)
                                  .count())
                        : 0;
                    if (cqe->res < 0) {
                        comp.status = core::Status::IoError(std::strerror(-cqe->res));
                    } else {
                        comp.bytes_transferred = static_cast<std::size_t>(cqe->res);
                        comp.status = core::Status::Ok();
                    }
                    const std::uint64_t cbid = ctx ? ctx->batch_id : 0;
                    if (ctx) {
                        if (ctx->pool_slot >= 0) {
                            free_meta_.push_back(static_cast<std::uint32_t>(ctx->pool_slot));
                        } else {
                            delete ctx;
                        }
                    }
                    completed_.push_back(TaggedCompletion{cbid, std::move(comp)});
                }
                ::io_uring_cq_advance(&ring_, count);
            }
            return finish_matching();
        }
#endif
        std::unique_lock<std::mutex> lock(mu_);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (count_matching() < handle.expected_count) {
            if (cv_done_.wait_until(lock, deadline) == std::cv_status::timeout) {
                if (count_matching() < handle.expected_count) {
                    return core::Status::IoError("Timed out waiting for async block batch");
                }
                break;
            }
        }
        return finish_matching();
    }

    core::Result<std::vector<BlockIoCompletion>> poll_completions(
        std::size_t min_completed, std::uint32_t timeout_ms) override {
#if defined(UDF_HAS_LIBURING)
        if (ring_initialized_) {
            __kernel_timespec ts{};
            ts.tv_sec = timeout_ms / 1000;
            ts.tv_nsec = static_cast<long long>(timeout_ms % 1000) * 1000000LL;

            io_uring_cqe* cqe = nullptr;
            while (completed_.size() < min_completed) {
                const int rc = ::io_uring_wait_cqe_timeout(&ring_, &cqe, &ts);
                if (rc == -ETIME || rc == -EINTR) {
                    break;
                }
                if (rc < 0) {
                    return core::Status::IoError("io_uring_wait_cqe_timeout failed");
                }
                unsigned head = 0;
                unsigned count = 0;
                io_uring_for_each_cqe(&ring_, head, cqe) {
                    ++count;
                    auto* ctx = static_cast<InflightMeta*>(::io_uring_cqe_get_data(cqe));
                    const auto t1 = std::chrono::steady_clock::now();
                    BlockIoCompletion comp;
                    comp.request_id = ctx ? ctx->request_id : 0;
                    comp.latency_ns = ctx
                        ? static_cast<std::uint64_t>(
                              std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  t1 - ctx->submitted_at)
                                  .count())
                        : 0;
                    if (cqe->res < 0) {
                        comp.status = core::Status::IoError(std::strerror(-cqe->res));
                    } else {
                        comp.bytes_transferred = static_cast<std::size_t>(cqe->res);
                        comp.status = core::Status::Ok();
                    }
                    const std::uint64_t cbid = ctx ? ctx->batch_id : 0;
                    if (ctx) {
                        if (ctx->pool_slot >= 0) {
                            free_meta_.push_back(static_cast<std::uint32_t>(ctx->pool_slot));
                        } else {
                            delete ctx;
                        }
                    }
                    completed_.push_back(TaggedCompletion{cbid, std::move(comp)});
                }
                ::io_uring_cq_advance(&ring_, count);
            }
            std::vector<BlockIoCompletion> out;
            out.reserve(completed_.size());
            for (auto& item : completed_) {
                out.push_back(std::move(item.comp));
            }
            completed_.clear();
            return out;
        }
#endif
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
#if defined(UDF_HAS_LIBURING)
    struct InflightMeta {
        std::uint64_t batch_id;
        std::uint64_t request_id;
        std::size_t length;
        std::chrono::steady_clock::time_point submitted_at{};
        std::int32_t pool_slot = -1;
    };

    int find_fixed_buffer_index(void* ptr, std::size_t len) const {
        const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
        for (std::size_t i = 0; i < fixed_buffers_.size(); ++i) {
            const auto base = reinterpret_cast<std::uintptr_t>(fixed_buffers_[i].first);
            if (addr >= base && (addr + len) <= (base + fixed_buffers_[i].second)) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    io_uring ring_{};
    bool ring_initialized_ = false;
    bool fixed_buffers_registered_ = false;
#endif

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
                ssize_t n = (req.op == BlockIoOp::Read)
                                ? ::pread(fd_, byte_ptr + total_done, rem, off)
                                : ::pwrite(fd_, byte_ptr + total_done, rem, off);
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
    std::vector<std::pair<void*, std::size_t>> fixed_buffers_;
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
#if defined(UDF_HAS_LIBURING)
    std::vector<InflightMeta> meta_pool_;
    std::vector<std::uint32_t> free_meta_;
#endif
    std::uint64_t next_batch_id_ = 1;
};

} // namespace

std::unique_ptr<IAsyncBlockStore> create_linux_block_store() {
    return std::make_unique<LinuxBlockStore>();
}

} // namespace udf::pal
