#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "udf/core/kv_tier_manager.hpp"
#include "udf/core/profile_schema.hpp"
#include "udf/pal/async_block_store.hpp"
#include "udf/pal/sys_probe.hpp"

#if defined(_WIN32)
#  include <process.h>
#else
#  include <unistd.h>
#endif

namespace udf::backends {

/// Zero-allocation bridge between core::IKvDiskStore and pal::IAsyncBlockStore.
class PalKvDiskAdapter final : public core::IKvDiskStore {
public:
    PalKvDiskAdapter() { req_tmp_.reserve(256); }

    ~PalKvDiskAdapter() override { close_and_cleanup(); }

    PalKvDiskAdapter(const PalKvDiskAdapter&) = delete;
    PalKvDiskAdapter& operator=(const PalKvDiskAdapter&) = delete;

    core::Status open_for_directory(const std::string& cache_dir,
                                    bool require_direct_io,
                                    std::int32_t policy_override = -1,
                                    std::uint32_t queue_depth = 32) {
        close_and_cleanup();

        std::error_code ec;
        std::string target_dir;
        if (cache_dir.empty()) {
            const auto tmp = std::filesystem::temp_directory_path(ec);
            if (ec || tmp.empty()) {
                return core::Status::IoError(
                    "Failed to resolve temp directory for KV disk tier" +
                    (ec ? (": " + ec.message()) : std::string()));
            }
            target_dir = tmp.string();
        } else {
            target_dir = cache_dir;
        }
        std::filesystem::create_directories(target_dir, ec);
        if (ec) {
            return core::Status::IoError("Failed to create KV disk cache directory '" +
                                         target_dir + "': " + ec.message());
        }

        // Probe physical storage attributes unless overridden (e.g. rotational HDD tests).
        tier_policy_ = core::TierPolicy::HotKvAllowed;
        seq_read_mbps_ = 1000.0;
        if (policy_override == 0) {
            tier_policy_ = core::TierPolicy::HotKvAllowed;
        } else if (policy_override == 1) {
            tier_policy_ = core::TierPolicy::SequentialSnapshotOnly;
            seq_read_mbps_ = 120.0;
        } else if (auto probe = pal::create_sys_probe()) {
            auto res = probe->discover_storage_targets({target_dir});
            if (res.ok() && !res.value().empty()) {
                const auto& desc = res.value()[0];
                if (desc.rotational || desc.media_type == core::MediaType::Hdd ||
                    desc.media_type == core::MediaType::NasOrVirtual) {
                    tier_policy_ = core::TierPolicy::SequentialSnapshotOnly;
                    seq_read_mbps_ = 120.0;
                } else {
                    tier_policy_ = core::TierPolicy::HotKvAllowed;
                }
            }
        }

        const std::uint64_t seq_id = next_file_id_.fetch_add(1ULL, std::memory_order_relaxed);
#if defined(_WIN32)
        const std::uint64_t pid = static_cast<std::uint64_t>(::_getpid());
#else
        const std::uint64_t pid = static_cast<std::uint64_t>(::getpid());
#endif
        swap_file_path_ =
            (std::filesystem::path(target_dir) /
             ("weft_kv_tier_" + std::to_string(pid) + "_" + std::to_string(seq_id) + ".bin"))
                .string();

        store_ = pal::create_async_block_store();
        if (!store_) {
            swap_file_path_.clear();
            return core::Status::NotSupported("Async block store unavailable on this platform");
        }
        pal::BlockStoreConfig cfg;
        cfg.target_file_path = swap_file_path_;
        cfg.create_if_missing = true;
        cfg.require_direct_io = require_direct_io;
        cfg.queue_depth = queue_depth;
        cfg.alignment_bytes = core::KvTierManager::kDiskAlignBytes;
        const auto st = store_->open(cfg);
        if (!st.ok()) {
            close_and_cleanup();
        }
        return st;
    }

    void close_and_cleanup() noexcept {
        if (store_) {
            store_->close();
            store_.reset();
        }
        if (!swap_file_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(swap_file_path_, ec);
            swap_file_path_.clear();
        }
    }

    [[nodiscard]] core::TierPolicy disk_tier_policy() const noexcept { return tier_policy_; }
    [[nodiscard]] double estimated_seq_read_mbps() const noexcept { return seq_read_mbps_; }
    [[nodiscard]] bool is_open() const noexcept { return store_ != nullptr; }
    [[nodiscard]] bool is_direct_io_active() const noexcept {
        return store_ ? store_->is_direct_io_active() : false;
    }

    core::Result<core::KvDiskBatchHandle> submit_batch(const core::KvDiskIoReq* reqs,
                                                       std::size_t count) override {
        if (!store_) {
            return core::Status::NotSupported(
                "Disk KV store disabled (rotational HDD or closed)");
        }
        if (count == 0 || !reqs) {
            return core::KvDiskBatchHandle{0, 0};
        }
        req_tmp_.clear();
        for (std::size_t i = 0; i < count; ++i) {
            req_tmp_.push_back(pal::BlockIoRequest{
                reqs[i].request_id,
                (reqs[i].op == core::KvDiskOp::Read) ? pal::BlockIoOp::Read : pal::BlockIoOp::Write,
                reqs[i].file_offset,
                reqs[i].length,
                reqs[i].aligned_buffer,
            });
        }
        auto res = store_->submit_batch(req_tmp_);
        if (!res.ok()) {
            return res.status();
        }
        return core::KvDiskBatchHandle{res.value().batch_id, res.value().expected_count};
    }

    core::Status wait_batch(core::KvDiskBatchHandle handle, std::uint32_t timeout_ms) override {
        if (!handle.valid() || handle.expected_count == 0) {
            return core::Status::Ok();
        }
        if (!store_) {
            return core::Status::NotSupported("Disk KV store not open");
        }
        return store_->wait_batch_status(
            pal::BlockBatchHandle{handle.batch_id, handle.expected_count}, timeout_ms);
    }

private:
    inline static std::atomic<std::uint64_t> next_file_id_{1};

    std::unique_ptr<pal::IAsyncBlockStore> store_;
    std::string swap_file_path_;
    core::TierPolicy tier_policy_ = core::TierPolicy::HotKvAllowed;
    double seq_read_mbps_ = 1000.0;
    std::vector<pal::BlockIoRequest> req_tmp_;
};

} // namespace udf::backends
