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

    core::Status submit_batch(const std::vector<BlockIoRequest>& requests) override {
        if (file_ == INVALID_HANDLE_VALUE || !iocp_) {
            return core::Status::InvalidArgument("Block store is not open");
        }
        const std::size_t align = std::max<std::size_t>(4096, config_.alignment_bytes);
        for (const auto& req : requests) {
            if (req.length == 0 || (req.file_offset % align) != 0 || (req.length % align) != 0 ||
                (reinterpret_cast<std::uintptr_t>(req.aligned_buffer) % align) != 0) {
                return core::Status::InvalidArgument("Offset, length, and buffer must be 4 KiB aligned");
            }
            auto* ov = new IoContext{};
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
        return core::Status::Ok();
    }

    core::Result<std::vector<BlockIoCompletion>> poll_completions(
        std::size_t min_completed, std::uint32_t timeout_ms) override {
        std::vector<BlockIoCompletion> out;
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
    struct IoContext {
        OVERLAPPED ov{};
        std::uint64_t request_id = 0;
        std::chrono::steady_clock::time_point submitted_at;
    };

    BlockStoreConfig config_{};
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE iocp_ = nullptr;
    bool direct_io_active_ = false;
};

} // namespace

std::unique_ptr<IAsyncBlockStore> create_windows_block_store() {
    return std::make_unique<WindowsIocpStore>();
}

} // namespace udf::pal
