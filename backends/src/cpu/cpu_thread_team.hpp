#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#include "udf/pal/sys_probe.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <x86intrin.h>
#  endif
#endif

namespace udf::backends::detail {

inline void cpu_spin_pause() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
#  if defined(_MSC_VER)
    __yield();
#  else
    __asm__ __volatile__("yield" ::: "memory");
#  endif
#elif defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

/// Persistent worker pool with lock-free chunk work-stealing, hybrid short spin + atomic::wait sleep, and zero per-dispatch heap allocs.
class PersistentTeam {
public:
    static constexpr std::uint32_t kWorkerSpinIters = 8192;
    static constexpr std::uint32_t kCoordinatorSpinIters = 8192;

    PersistentTeam(std::uint32_t num_threads, pal::ISysProbe* sys_probe, bool prefer_p_cores)
        : n_(std::max<std::uint32_t>(1, num_threads)) {
        if (n_ <= 1) {
            return;
        }
        workers_.reserve(n_ - 1);
        try {
            for (std::uint32_t tid = 1; tid < n_; ++tid) {
                workers_.emplace_back([this, sys_probe, prefer_p_cores]() {
                    if (sys_probe) {
                        pal::ThreadPinRequest pin;
                        pin.prefer_performance_cores = prefer_p_cores;
                        sys_probe->pin_current_thread(pin);
                    }
                    ready_.fetch_add(1, std::memory_order_release);
                    std::uint64_t next_epoch = 1;
                    for (;;) {
                        std::uint32_t spins = 0;
                        while (epoch_.load(std::memory_order_acquire) < next_epoch) {
                            if (++spins < kWorkerSpinIters) {
                                cpu_spin_pause();
                            } else {
                                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
#if defined(__cpp_lib_atomic_wait) && (__cpp_lib_atomic_wait >= 201907L)
                                const std::uint64_t seen = epoch_.load(std::memory_order_seq_cst);
                                if (seen < next_epoch) {
                                    epoch_.wait(seen, std::memory_order_acquire);
                                }
#else
                                {
                                    std::unique_lock<std::mutex> lk(wait_mu_);
                                    worker_cv_.wait(lk, [&]() {
                                        return epoch_.load(std::memory_order_acquire) >= next_epoch;
                                    });
                                }
#endif
                                sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                                spins = 0;
                            }
                        }
                        if (stop_.load(std::memory_order_relaxed)) {
                            return;
                        }
                        const std::size_t items = work_items_;
                        const std::size_t chunk = chunk_size_;
                        for (;;) {
                            const std::size_t begin = next_idx_.fetch_add(chunk, std::memory_order_relaxed);
                            if (begin >= items) {
                                break;
                            }
                            const std::size_t end = std::min(items, begin + chunk);
                            if (fn_) {
                                fn_(ctx_, begin, end);
                            }
                        }
                        if (done_.fetch_add(1, std::memory_order_seq_cst) + 1U == (n_ - 1U)) {
                            if (coordinator_waiting_.load(std::memory_order_seq_cst) > 0U) {
#if defined(__cpp_lib_atomic_wait) && (__cpp_lib_atomic_wait >= 201907L)
                                done_.notify_one();
#else
                                {
                                    std::lock_guard<std::mutex> lk(wait_mu_);
                                }
                                coord_cv_.notify_one();
#endif
                            }
                        }
                        ++next_epoch;
                    }
                });
            }
        } catch (const std::system_error&) {
            // Thread resource exhaustion (common in heavily oversubscribed CI
            // sandboxes): keep however many workers started, or degrade to
            // in-thread execution, instead of leaving joinable threads behind
            // during stack unwinding (which would call std::terminate).
            if (workers_.empty()) {
                n_ = 1;
                return;
            }
            n_ = static_cast<std::uint32_t>(workers_.size() + 1U);
        }
        if (sys_probe) {
            pal::ThreadPinRequest pin;
            pin.prefer_performance_cores = prefer_p_cores;
            sys_probe->pin_current_thread(pin);
        }
        while (ready_.load(std::memory_order_acquire) < (n_ - 1)) {
            cpu_spin_pause();
        }
    }

    ~PersistentTeam() {
        if (workers_.empty()) {
            return;
        }
        stop_.store(true, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_seq_cst);
#if defined(__cpp_lib_atomic_wait) && (__cpp_lib_atomic_wait >= 201907L)
        epoch_.notify_all();
#else
        {
            std::lock_guard<std::mutex> lk(wait_mu_);
        }
        worker_cv_.notify_all();
#endif
        for (auto& w : workers_) {
            if (w.joinable()) {
                w.join();
            }
        }
    }

    [[nodiscard]] std::uint32_t thread_count() const noexcept { return n_; }

    template <typename Fn>
    void parallel_for(std::size_t work_items, Fn&& fn, std::size_t preferred_chunk = 0) {
        if (n_ <= 1 || work_items <= 4) {
            if (work_items > 0) {
                fn(0, work_items);
            }
            return;
        }
        auto thunk = [](void* c, std::size_t b, std::size_t e) {
            (*static_cast<Fn*>(c))(b, e);
        };
        std::size_t chunk = preferred_chunk;
        if (chunk == 0) {
            chunk = std::max<std::size_t>(4, ((work_items / (n_ * 8)) + 3) & ~std::size_t(3));
        }
        ctx_ = &fn;
        fn_ = thunk;
        work_items_ = work_items;
        chunk_size_ = chunk;
        next_idx_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0U) {
#if defined(__cpp_lib_atomic_wait) && (__cpp_lib_atomic_wait >= 201907L)
            epoch_.notify_all();
#else
            {
                std::lock_guard<std::mutex> lk(wait_mu_);
            }
            worker_cv_.notify_all();
#endif
        }

        for (;;) {
            const std::size_t begin = next_idx_.fetch_add(chunk, std::memory_order_relaxed);
            if (begin >= work_items) {
                break;
            }
            const std::size_t end = std::min(work_items, begin + chunk);
            fn(begin, end);
        }

        const std::uint32_t target = n_ - 1U;
        std::uint32_t spins = 0;
        for (;;) {
            const std::uint32_t d = done_.load(std::memory_order_acquire);
            if (d >= target) {
                break;
            }
            if (++spins < kCoordinatorSpinIters) {
                cpu_spin_pause();
            } else {
                coordinator_waiting_.store(1U, std::memory_order_seq_cst);
#if defined(__cpp_lib_atomic_wait) && (__cpp_lib_atomic_wait >= 201907L)
                const std::uint32_t d2 = done_.load(std::memory_order_seq_cst);
                if (d2 < target) {
                    done_.wait(d2, std::memory_order_acquire);
                }
#else
                {
                    std::unique_lock<std::mutex> lk(wait_mu_);
                    coord_cv_.wait(lk, [&]() {
                        return done_.load(std::memory_order_acquire) >= target;
                    });
                }
#endif
                coordinator_waiting_.store(0U, std::memory_order_relaxed);
                spins = 0;
            }
        }
    }

private:
    using Thunk = void (*)(void*, std::size_t, std::size_t);
    std::uint32_t n_ = 1;
    std::vector<std::thread> workers_;
    std::atomic<std::uint64_t> epoch_{0};
    std::atomic<std::uint32_t> ready_{0};
    std::atomic<std::uint32_t> sleeping_workers_{0};
    std::atomic<std::uint32_t> done_{0};
    std::atomic<std::uint32_t> coordinator_waiting_{0};
    std::atomic<std::size_t> next_idx_{0};
    std::atomic<bool> stop_{false};
    void* ctx_ = nullptr;
    Thunk fn_ = nullptr;
    std::size_t work_items_ = 0;
    std::size_t chunk_size_ = 32;
#if !(defined(__cpp_lib_atomic_wait) && (__cpp_lib_atomic_wait >= 201907L))
    std::mutex wait_mu_;
    std::condition_variable worker_cv_;
    std::condition_variable coord_cv_;
#endif
};

} // namespace udf::backends::detail
