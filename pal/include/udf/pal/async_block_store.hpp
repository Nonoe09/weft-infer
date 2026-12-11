#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "udf/core/status.hpp"

namespace udf::pal {

enum class BlockIoOp : std::uint8_t {
    Read = 0,
    Write = 1,
};

struct BlockIoRequest {
    std::uint64_t request_id = 0;
    BlockIoOp op = BlockIoOp::Read;
    std::uint64_t file_offset = 0;
    std::size_t length = 0;
    void* aligned_buffer = nullptr;
};

struct BlockIoCompletion {
    std::uint64_t request_id = 0;
    std::size_t bytes_transferred = 0;
    std::uint64_t latency_ns = 0;
    core::Status status;
};

struct BlockBatchHandle {
    std::uint64_t batch_id = 0;
    std::uint32_t expected_count = 0;

    [[nodiscard]] bool valid() const noexcept { return batch_id != 0; }
};

struct BlockStoreConfig {
    std::string target_file_path;
    bool create_if_missing = false;
    bool require_direct_io = true;
    std::uint32_t queue_depth = 64;
    std::size_t alignment_bytes = 4096;
};

/// Lossless 4 KiB-aligned asynchronous block I/O interface (io_uring / F_NOCACHE / IOCP).
class IAsyncBlockStore {
public:
    virtual ~IAsyncBlockStore() = default;

    virtual core::Status open(const BlockStoreConfig& config) = 0;
    virtual void close() = 0;
    [[nodiscard]] virtual bool is_direct_io_active() const = 0;
    [[nodiscard]] virtual std::string mechanism_name() const = 0;

    virtual core::Status register_fixed_buffers(
        const std::vector<std::pair<void*, std::size_t>>& buffers) = 0;

    /// Non-blocking batch submission (up to queue_depth concurrent requests).
    [[nodiscard]] virtual core::Result<BlockBatchHandle> submit_batch(
        std::span<const BlockIoRequest> requests) = 0;

    /// Convenience helper for small inline initializer lists.
    [[nodiscard]] core::Result<BlockBatchHandle> submit_batch(
        std::initializer_list<BlockIoRequest> requests) {
        return submit_batch(std::span<const BlockIoRequest>(requests.begin(), requests.size()));
    }

    /// Waits for all requests belonging to `handle` to finish without dropping other batches.
    [[nodiscard]] virtual core::Result<std::vector<BlockIoCompletion>> wait_batch(
        BlockBatchHandle handle, std::uint32_t timeout_ms = 10000) = 0;

    /// Zero-allocation wait returning Ok() or the first failing status for `handle`.
    [[nodiscard]] virtual core::Status wait_batch_status(BlockBatchHandle handle,
                                                         std::uint32_t timeout_ms = 10000) {
        auto res = wait_batch(handle, timeout_ms);
        if (!res.ok()) {
            return res.status();
        }
        for (const auto& c : res.value()) {
            if (!c.status.ok()) {
                return c.status;
            }
        }
        return core::Status::Ok();
    }

    virtual core::Result<std::vector<BlockIoCompletion>> poll_completions(
        std::size_t min_completed, std::uint32_t timeout_ms) = 0;
};

[[nodiscard]] std::unique_ptr<IAsyncBlockStore> create_async_block_store();

} // namespace udf::pal
