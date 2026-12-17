#include "cuda_cross_device_link.hpp"

#include <algorithm>
#include <cstdint>

namespace udf::backends::cuda {

namespace {

core::Status create_event_on(int device_id, cudaEvent_t& out) noexcept {
    ScopedCudaDevice guard(device_id);
    if (!guard.ok()) {
        return core::Status::InternalError(
            "ScopedCudaDevice failed while creating CUDA event on device " +
            std::to_string(device_id));
    }
    const cudaError_t err = cudaEventCreateWithFlags(&out, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return core::Status::InternalError(
            std::string("cudaEventCreateWithFlags failed: ") + cudaGetErrorString(err));
    }
    return core::Status::Ok();
}

void destroy_event_on(int device_id, cudaEvent_t& ev) noexcept {
    if (!ev) {
        return;
    }
    ScopedCudaDevice guard(device_id);
    if (guard.ok()) {
        if (cudaEventDestroy(ev) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    ev = nullptr;
}

} // namespace

CrossDeviceLink::~CrossDeviceLink() noexcept {
    destroy();
}

void CrossDeviceLink::destroy() noexcept {
    if (src_dma_stream_) {
        ScopedCudaDevice guard(src_device_id_);
        if (guard.ok()) {
            if (cudaStreamSynchronize(src_dma_stream_) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
    if (dst_dma_stream_ && dst_dma_stream_ != src_dma_stream_) {
        ScopedCudaDevice guard(dst_device_id_);
        if (guard.ok()) {
            if (cudaStreamSynchronize(dst_dma_stream_) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
    destroy_event_on(src_device_id_, ev_src_ready_);
    destroy_event_on(dst_device_id_, ev_dst_ready_);
    destroy_event_on(src_device_id_, ev_d2h_or_p2p_done_);
    destroy_event_on(dst_device_id_, ev_h2d_done_);
    h2d_event_recorded_ = false;
    if (pinned_staging_) {
        if (cudaFreeHost(pinned_staging_) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        pinned_staging_ = nullptr;
    }
    staging_capacity_bytes_ = 0;
}

core::Result<std::unique_ptr<CrossDeviceLink>> CrossDeviceLink::create(
    const CudaDeviceContext& src,
    const CudaDeviceContext& dst,
    std::size_t staging_capacity_bytes,
    bool force_pinned_staging) {
    if (!src.compute_stream || !src.dma_stream || !dst.compute_stream || !dst.dma_stream) {
        return core::Status::InvalidArgument(
            "CrossDeviceLink requires valid compute and DMA streams on both src and dst contexts");
    }

    std::unique_ptr<CrossDeviceLink> link(new CrossDeviceLink());
    link->src_device_id_ = src.info.device_id;
    link->dst_device_id_ = dst.info.device_id;
    link->src_compute_stream_ = src.compute_stream;
    link->src_dma_stream_ = src.dma_stream;
    link->dst_compute_stream_ = dst.compute_stream;
    link->dst_dma_stream_ = dst.dma_stream;

    const bool same_device = (src.info.device_id == dst.info.device_id);
    const bool env_no_p2p = core::is_p2p_disabled_by_env();
    const bool can_p2p = !same_device && !force_pinned_staging && !env_no_p2p &&
                         src.has_active_p2p_to(dst.info.device_id);
    link->mode_ = can_p2p ? CrossDeviceTransferMode::P2P : CrossDeviceTransferMode::PinnedStaging;

    if (auto st = create_event_on(link->src_device_id_, link->ev_src_ready_); !st.ok()) {
        return st;
    }
    if (auto st = create_event_on(link->dst_device_id_, link->ev_dst_ready_); !st.ok()) {
        return st;
    }
    if (auto st = create_event_on(link->src_device_id_, link->ev_d2h_or_p2p_done_); !st.ok()) {
        return st;
    }

    if (link->mode_ == CrossDeviceTransferMode::PinnedStaging) {
        if (staging_capacity_bytes == 0) {
            staging_capacity_bytes = kDefaultStagingBytes;
        }
        if (auto st = create_event_on(link->dst_device_id_, link->ev_h2d_done_); !st.ok()) {
            return st;
        }
        ScopedCudaDevice guard(link->src_device_id_);
        if (!guard.ok()) {
            return core::Status::InternalError(
                "ScopedCudaDevice failed while allocating CrossDeviceLink pinned staging");
        }
        const cudaError_t host_err = cudaMallocHost(&link->pinned_staging_, staging_capacity_bytes);
        if (host_err != cudaSuccess || link->pinned_staging_ == nullptr) {
            (void)cudaGetLastError();
            return core::Status::InternalError(
                std::string("cudaMallocHost failed for CrossDeviceLink staging: ") +
                cudaGetErrorString(host_err));
        }
        link->staging_capacity_bytes_ = staging_capacity_bytes;
    }

    return link;
}

core::Status CrossDeviceLink::transfer_async(const void* src_ptr,
                                             void* dst_ptr,
                                             std::size_t bytes,
                                             CrossDeviceActivationDtype dtype) noexcept {
    if (dtype == CrossDeviceActivationDtype::Bf16) {
        return core::Status::InvalidArgument(
            "CrossDeviceLink boundary transfer rejects BF16; only FP16 or FP32 are permitted");
    }
    std::size_t elem_bytes = 0;
    if (dtype == CrossDeviceActivationDtype::Fp16) {
        elem_bytes = 2U;
    } else if (dtype == CrossDeviceActivationDtype::Fp32) {
        elem_bytes = 4U;
    } else {
        return core::Status::InvalidArgument("Unknown CrossDeviceActivationDtype");
    }

    if (!src_ptr || !dst_ptr || bytes == 0U) {
        return core::Status::InvalidArgument("CrossDeviceLink transfer requires non-null buffers and bytes > 0");
    }
    if ((bytes % elem_bytes) != 0U) {
        return core::Status::InvalidArgument(
            "CrossDeviceLink byte count must be a multiple of boundary element size");
    }

    {
        ScopedCudaDevice src_guard(src_device_id_);
        if (!src_guard.ok()) {
            return core::Status::InternalError("Failed to bind src CUDA device for transfer_async");
        }
        if (cudaEventRecord(ev_src_ready_, src_compute_stream_) != cudaSuccess) {
            (void)cudaGetLastError();
            return core::Status::InternalError("cudaEventRecord(src_compute_stream) failed");
        }
        if (cudaStreamWaitEvent(src_dma_stream_, ev_src_ready_, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            return core::Status::InternalError("cudaStreamWaitEvent(src_dma_stream) failed");
        }
    }
    {
        ScopedCudaDevice dst_guard(dst_device_id_);
        if (!dst_guard.ok()) {
            return core::Status::InternalError("Failed to bind dst CUDA device for ready event");
        }
        if (cudaEventRecord(ev_dst_ready_, dst_compute_stream_) != cudaSuccess) {
            (void)cudaGetLastError();
            return core::Status::InternalError("cudaEventRecord(dst_compute_stream) failed");
        }
    }

    if (mode_ == CrossDeviceTransferMode::P2P) {
        {
            ScopedCudaDevice src_guard(src_device_id_);
            if (!src_guard.ok()) {
                return core::Status::InternalError("Failed to bind src CUDA device for P2P copy");
            }
            if (cudaStreamWaitEvent(src_dma_stream_, ev_dst_ready_, 0) != cudaSuccess) {
                (void)cudaGetLastError();
                return core::Status::InternalError(
                    "cudaStreamWaitEvent(src_dma_stream, dst_ready) failed");
            }
            const cudaError_t copy_err = cudaMemcpyPeerAsync(
                dst_ptr, dst_device_id_, src_ptr, src_device_id_, bytes, src_dma_stream_);
            if (copy_err != cudaSuccess) {
                (void)cudaGetLastError();
                return core::Status::InternalError(
                    std::string("cudaMemcpyPeerAsync failed: ") + cudaGetErrorString(copy_err));
            }
            if (cudaEventRecord(ev_d2h_or_p2p_done_, src_dma_stream_) != cudaSuccess) {
                (void)cudaGetLastError();
                return core::Status::InternalError("cudaEventRecord(p2p_done) failed");
            }
        }
        {
            ScopedCudaDevice dst_guard(dst_device_id_);
            if (!dst_guard.ok()) {
                return core::Status::InternalError("Failed to bind dst CUDA device for P2P wait");
            }
            if (cudaStreamWaitEvent(dst_compute_stream_, ev_d2h_or_p2p_done_, 0) != cudaSuccess) {
                (void)cudaGetLastError();
                return core::Status::InternalError("cudaStreamWaitEvent(dst_compute_stream) failed");
            }
        }
        return core::Status::Ok();
    }

    // PinnedStaging mode: D2H(src -> host) + H2D(host -> dst) chained via CUDA events.
    if (!pinned_staging_ || staging_capacity_bytes_ == 0U) {
        return core::Status::InternalError("CrossDeviceLink pinned staging buffer not initialized");
    }

    const auto* src_bytes = static_cast<const std::uint8_t*>(src_ptr);
    auto* dst_bytes = static_cast<std::uint8_t*>(dst_ptr);

    for (std::size_t offset = 0; offset < bytes; offset += staging_capacity_bytes_) {
        const std::size_t chunk = std::min(staging_capacity_bytes_, bytes - offset);
        {
            ScopedCudaDevice src_guard(src_device_id_);
            if (!src_guard.ok()) {
                return core::Status::InternalError("Failed to bind src CUDA device for D2H");
            }
            if (h2d_event_recorded_) {
                if (cudaStreamWaitEvent(src_dma_stream_, ev_h2d_done_, 0) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return core::Status::InternalError(
                        "cudaStreamWaitEvent(src_dma_stream, h2d_done) failed");
                }
            }
            if (cudaMemcpyAsync(pinned_staging_, src_bytes + offset, chunk, cudaMemcpyDeviceToHost,
                                src_dma_stream_) != cudaSuccess) {
                (void)cudaGetLastError();
                return core::Status::InternalError("cudaMemcpyAsync D2H failed");
            }
            if (cudaEventRecord(ev_d2h_or_p2p_done_, src_dma_stream_) != cudaSuccess) {
                (void)cudaGetLastError();
                return core::Status::InternalError("cudaEventRecord(d2h_done) failed");
            }
        }
        {
            ScopedCudaDevice dst_guard(dst_device_id_);
            if (!dst_guard.ok()) {
                return core::Status::InternalError("Failed to bind dst CUDA device for H2D");
            }
            if (offset == 0U) {
                if (cudaStreamWaitEvent(dst_dma_stream_, ev_dst_ready_, 0) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return core::Status::InternalError(
                        "cudaStreamWaitEvent(dst_dma_stream, dst_ready) failed");
                }
            }
            if (cudaStreamWaitEvent(dst_dma_stream_, ev_d2h_or_p2p_done_, 0) != cudaSuccess) {
                (void)cudaGetLastError();
                return core::Status::InternalError("cudaStreamWaitEvent(dst_dma_stream) failed");
            }
            if (cudaMemcpyAsync(dst_bytes + offset, pinned_staging_, chunk, cudaMemcpyHostToDevice,
                                dst_dma_stream_) != cudaSuccess) {
                (void)cudaGetLastError();
                return core::Status::InternalError("cudaMemcpyAsync H2D failed");
            }
            if (cudaEventRecord(ev_h2d_done_, dst_dma_stream_) != cudaSuccess) {
                (void)cudaGetLastError();
                return core::Status::InternalError("cudaEventRecord(h2d_done) failed");
            }
            h2d_event_recorded_ = true;
        }
    }

    {
        ScopedCudaDevice dst_guard(dst_device_id_);
        if (!dst_guard.ok()) {
            return core::Status::InternalError("Failed to bind dst CUDA device for final wait");
        }
        if (cudaStreamWaitEvent(dst_compute_stream_, ev_h2d_done_, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            return core::Status::InternalError("cudaStreamWaitEvent(dst_compute_stream) failed");
        }
    }

    return core::Status::Ok();
}

} // namespace udf::backends::cuda
