#include "udf/pal/async_block_store.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <vector>

namespace udf::pal {

namespace {

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) {
        return {};
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring out(static_cast<std::size_t>(std::max(0, n - 1)), L'\0');
    if (n > 1) {
        MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), n);
    }
    return out;
}

class WindowsIocpStore final : public IAsyncBlockStore {
public:
    ~WindowsIocpStore() override { close(); }

    core::Status open(const BlockStoreConfig& config) override {
        close();
        config_ = config;
        const std::wstring wpath = utf8_to_wide(config.target_file_path);
        const DWORD disp = config.create_if_missing ? OPEN_ALWAYS : OPEN_EXISTING;
        DWORD flags = FILE_FLAG_OVERLAPPED;
        if (config.require_direct_io) {
            flags |= FILE_FLAG_NO_BUFFERING;
        }
        file_ = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, disp, flags, nullptr);
        if (file_ == INVALID_HANDLE_VALUE && config.require_direct_io) {
            file_ = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, disp,
                                FILE_FLAG_OVERLAPPED, nullptr);
            direct_io_active_ = false;
        } else {
            direct_io_active_ = config.require_direct_io;
        }
        if (file_ == INVALID_HANDLE_VALUE) {
            return core::Status::IoError("CreateFileW failed");
        }
        iocp_ = CreateIoCompletionPort(file_, nullptr, 0, 0);
        if (!iocp_) {
            close();
            return core::Status::IoError("CreateIoCompletionPort failed");
        }
        return core::Status::Ok();
    }

    void close() override {
        if (iocp_) {
            CloseHandle(iocp_);
            iocp_ = nullptr;
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
        }
    }

    bool is_direct_io_active() const override { return direct_io_active_; }

    std::string mechanism_name() const override {
        return direct_io_active_ ? "IOCP+NO_BUFFERING" : "IOCP+buffered";
    }

    core::Status register_fixed_buffers(
        const std::vector<std::pair<void*, std::size_t>>& /*buffers*/) override {
        return core::Status::Ok();
    }

    core::Result<BlockBatchHandle> submit_batch(std::span<const BlockIoRequest> requests) override {
        if (file_ == INVALID_HANDLE_VALUE || !iocp_) {
            return core::Status::InvalidArgument("Block store is not open");
        }
        if (requests.empty()) {
            return BlockBatchHandle{0, 0};
        }
        const std::size_t align = std::max<std::size_t>(4096, config_.alignment_bytes);
        for (const auto& req : requests) {
            if (req.length == 0 || (req.file_offset % align) != 0 || (req.length % align) != 0 ||
                (reinterpret_cast<std::uintptr_t>(req.aligned_buffer) % align) != 0) {
                return core::Status::InvalidArgument("Offset, length, and buffer must be 4 KiB aligned");
            }
        }
        const std::uint64_t bid = next_batch_id_++;
        if (next_batch_id_ == 0) {
            next_batch_id_ = 1;
        }
        for (const auto& req : requests) {
            auto* ov = new IoContext{};
            ov->batch_id = bid;
            ov->request_id = req.request_id;
            ov->submitted_at = std::chrono::steady_clock::now();
            ov->ov.Offset = static_cast<DWORD>(req.file_offset & 0xFFFFFFFFULL);
            ov->ov.OffsetHigh = static_cast<DWORD>(req.file_offset >> 32);

            BOOL ok = FALSE;
            if (req.op == BlockIoOp::Read) {
                ok = ReadFile(file_, req.aligned_buffer, static_cast<DWORD>(req.length), nullptr, &ov->ov);
            } else {
                ok = WriteFile(file_, req.aligned_buffer, static_cast<DWORD>(req.length), nullptr, &ov->ov);
            }
            if (!ok && GetLastError() != ERROR_IO_PENDING) {
                delete ov;
                return core::Status::IoError("Async ReadFile/WriteFile submission failed");
            }
        }
        return BlockBatchHandle{bid, static_cast<std::uint32_t>(requests.size())};
    }

    core::Result<std::vector<BlockIoCompletion>> wait_batch(
        BlockBatchHandle handle, std::uint32_t timeout_ms) override {
        if (!handle.valid() || handle.expected_count == 0) {
            return std::vector<BlockIoCompletion>{};
        }
        auto count_matching = [&]() {
            std::size_t n = 0;
            for (const auto& c : completed_) {
                if (c.batch_id == handle.batch_id) {
                    ++n;
                }
            }
            return n;
        };
        while (count_matching() < handle.expected_count) {
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED raw_ov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(iocp_, &bytes, &key, &raw_ov, timeout_ms);
            if (!raw_ov) {
                return core::Status::IoError("Timed out waiting for IOCP batch");
            }
            auto* ctx = reinterpret_cast<IoContext*>(raw_ov);
            const auto t1 = std::chrono::steady_clock::now();
            BlockIoCompletion comp;
            comp.request_id = ctx->request_id;
            comp.bytes_transferred = bytes;
            comp.latency_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - ctx->submitted_at).count());
            comp.status = ok ? core::Status::Ok() : core::Status::IoError("IOCP operation failed");
            const std::uint64_t cbid = ctx->batch_id;
            delete ctx;
            completed_.push_back(TaggedCompletion{cbid, std::move(comp)});
        }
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
    }

    core::Result<std::vector<BlockIoCompletion>> poll_completions(
        std::size_t min_completed, std::uint32_t timeout_ms) override {
        std::vector<BlockIoCompletion> out;
        for (auto& item : completed_) {
            out.push_back(std::move(item.comp));
        }
        completed_.clear();
        while (out.size() < min_completed) {
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED raw_ov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(iocp_, &bytes, &key, &raw_ov, timeout_ms);
            if (!raw_ov) {
                break;
            }
            auto* ctx = reinterpret_cast<IoContext*>(raw_ov);
            const auto t1 = std::chrono::steady_clock::now();
            BlockIoCompletion comp;
            comp.request_id = ctx->request_id;
            comp.bytes_transferred = bytes;
            comp.latency_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - ctx->submitted_at).count());
            comp.status = ok ? core::Status::Ok() : core::Status::IoError("IOCP operation failed");
            delete ctx;
            out.push_back(std::move(comp));
        }
        return out;
    }

private:
    struct TaggedCompletion {
        std::uint64_t batch_id = 0;
        BlockIoCompletion comp;
    };
    struct IoContext {
        OVERLAPPED ov{};
        std::uint64_t batch_id = 0;
        std::uint64_t request_id = 0;
        std::chrono::steady_clock::time_point submitted_at;
    };

    BlockStoreConfig config_{};
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE iocp_ = nullptr;
    bool direct_io_active_ = false;
    std::vector<TaggedCompletion> completed_;
    std::uint64_t next_batch_id_ = 1;
};

} // namespace

std::unique_ptr<IAsyncBlockStore> create_windows_block_store() {
    return std::make_unique<WindowsIocpStore>();
}

} // namespace udf::pal
