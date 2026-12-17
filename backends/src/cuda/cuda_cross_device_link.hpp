#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "cuda_device_pool.hpp"
#include "udf/core/status.hpp"

namespace udf::backends::cuda {

enum class CrossDeviceTransferMode : std::uint8_t {
    P2P = 0,
    PinnedStaging = 1,
};

enum class CrossDeviceActivationDtype : std::uint8_t {
    Fp16 = 0,
    Fp32 = 1,
    Bf16 = 2, // Rejected explicitly at cross-device boundaries
};

/// Event-driven zero-blocking cross-device activation link.
/// Uses P2P (`cudaMemcpyPeerAsync`) when enabled and supported between distinct GPUs,
/// or pre-allocated `cudaMallocHost` `PinnedStaging` (`D2H -> H2D`) otherwise (including
/// WEFT_DISABLE_P2P=1 and same-device virtual multi-stage tests).
class CrossDeviceLink {
public:
    ~CrossDeviceLink() noexcept;

    CrossDeviceLink(const CrossDeviceLink&) = delete;
    CrossDeviceLink& operator=(const CrossDeviceLink&) = delete;

    static constexpr std::size_t kDefaultStagingBytes = 16ULL * 1024ULL * 1024ULL;

    [[nodiscard]] static core::Result<std::unique_ptr<CrossDeviceLink>> create(
        const CudaDeviceContext& src,
        const CudaDeviceContext& dst,
        std::size_t staging_capacity_bytes = kDefaultStagingBytes,
        bool force_pinned_staging = false);

    /// Enqueues asynchronous activation transfer from `src.compute_stream` through `dma_stream`(s)
    /// into `dst.compute_stream` using CUDA events (never calls cudaDeviceSynchronize).
    [[nodiscard]] core::Status transfer_async(const void* src_ptr,
                                              void* dst_ptr,
                                              std::size_t bytes,
                                              CrossDeviceActivationDtype dtype) noexcept;

    [[nodiscard]] CrossDeviceTransferMode mode() const noexcept { return mode_; }
    [[nodiscard]] int src_device_id() const noexcept { return src_device_id_; }
    [[nodiscard]] int dst_device_id() const noexcept { return dst_device_id_; }
    [[nodiscard]] std::size_t staging_capacity_bytes() const noexcept {
        return staging_capacity_bytes_;
    }

private:
    CrossDeviceLink() = default;
    void destroy() noexcept;

    CrossDeviceTransferMode mode_ = CrossDeviceTransferMode::PinnedStaging;
    int src_device_id_ = -1;
    int dst_device_id_ = -1;
    cudaStream_t src_compute_stream_ = nullptr;
    cudaStream_t src_dma_stream_ = nullptr;
    cudaStream_t dst_compute_stream_ = nullptr;
    cudaStream_t dst_dma_stream_ = nullptr;

    cudaEvent_t ev_src_ready_ = nullptr;
    cudaEvent_t ev_dst_ready_ = nullptr;
    cudaEvent_t ev_d2h_or_p2p_done_ = nullptr;
    cudaEvent_t ev_h2d_done_ = nullptr;
    bool h2d_event_recorded_ = false;

    void* pinned_staging_ = nullptr;
    std::size_t staging_capacity_bytes_ = 0;
};

} // namespace udf::backends::cuda
