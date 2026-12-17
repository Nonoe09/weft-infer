#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "udf/core/multi_gpu_topology.hpp"
#include "udf/core/status.hpp"

namespace udf::backends::cuda {

/// RAII CUDA device guard that saves the caller's active device on construction
/// and restores it on destruction without ever throwing exceptions.
class ScopedCudaDevice {
public:
    explicit ScopedCudaDevice(int target_device) noexcept;
    ~ScopedCudaDevice() noexcept;

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice(ScopedCudaDevice&&) = delete;
    ScopedCudaDevice& operator=(ScopedCudaDevice&&) = delete;

    [[nodiscard]] bool ok() const noexcept { return ok_; }
    [[nodiscard]] cudaError_t error() const noexcept { return error_; }
    [[nodiscard]] int target_device() const noexcept { return target_device_; }
    [[nodiscard]] int previous_device() const noexcept { return prev_device_; }

private:
    int target_device_ = -1;
    int prev_device_ = -1;
    bool has_prev_ = false;
    bool switched_ = false;
    bool ok_ = true;
    cudaError_t error_ = cudaSuccess;
};

/// Move-only RAII device memory allocation bound to its owning CUDA device ID.
/// Always switches to `owner_device_id_` via ScopedCudaDevice before calling cudaFree.
class OwnedDeviceBuffer {
public:
    OwnedDeviceBuffer() = default;
    ~OwnedDeviceBuffer() noexcept { reset(); }

    OwnedDeviceBuffer(const OwnedDeviceBuffer&) = delete;
    OwnedDeviceBuffer& operator=(const OwnedDeviceBuffer&) = delete;

    OwnedDeviceBuffer(OwnedDeviceBuffer&& other) noexcept;
    OwnedDeviceBuffer& operator=(OwnedDeviceBuffer&& other) noexcept;

    [[nodiscard]] static core::Result<OwnedDeviceBuffer> allocate(int device_id,
                                                                  std::size_t bytes);

    void reset() noexcept;

    [[nodiscard]] void* data() const noexcept { return ptr_; }
    template <typename T>
    [[nodiscard]] T* as() const noexcept {
        return static_cast<T*>(ptr_);
    }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] int device_id() const noexcept { return owner_device_id_; }
    [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
    OwnedDeviceBuffer(int device_id, void* ptr, std::size_t bytes) noexcept
        : owner_device_id_(device_id), ptr_(ptr), bytes_(bytes) {}

    int owner_device_id_ = -1;
    void* ptr_ = nullptr;
    std::size_t bytes_ = 0;
};

/// Per-device isolated CUDA context owning its own streams, cuBLAS handle, and capability table.
struct CudaDeviceContext {
    CudaDeviceContext() = default;
    ~CudaDeviceContext() noexcept;

    CudaDeviceContext(const CudaDeviceContext&) = delete;
    CudaDeviceContext& operator=(const CudaDeviceContext&) = delete;
    CudaDeviceContext(CudaDeviceContext&&) = delete;
    CudaDeviceContext& operator=(CudaDeviceContext&&) = delete;

    core::GpuDeviceInfo info{};
    cudaStream_t compute_stream = nullptr;
    cudaStream_t dma_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::uint64_t active_p2p_peer_mask = 0;

    [[nodiscard]] bool has_active_p2p_to(int peer_device_id) const noexcept {
        if (peer_device_id < 0 || peer_device_id >= 64) {
            return false;
        }
        return (active_p2p_peer_mask & (1ULL << static_cast<unsigned>(peer_device_id))) != 0ULL;
    }

    void destroy() noexcept;
};

/// Owns isolated per-device contexts for all selected CUDA GPUs and manages P2P links.
class CudaDevicePool {
public:
    ~CudaDevicePool() noexcept;

    CudaDevicePool(const CudaDevicePool&) = delete;
    CudaDevicePool& operator=(const CudaDevicePool&) = delete;

    /// Probes all visible CUDA devices without altering the caller's active CUDA device.
    [[nodiscard]] static core::Result<std::vector<core::GpuDeviceInfo>> probe_all_devices();

    /// Probes, filters via `policy`, initializes streams/cuBLAS per GPU, and enables P2P.
    [[nodiscard]] static core::Result<std::unique_ptr<CudaDevicePool>> create(
        const core::MultiGpuPolicy& policy = {});

    [[nodiscard]] std::size_t device_count() const noexcept { return contexts_.size(); }
    [[nodiscard]] const CudaDeviceContext& at(std::size_t idx) const { return *contexts_.at(idx); }
    [[nodiscard]] CudaDeviceContext& at(std::size_t idx) { return *contexts_.at(idx); }
    [[nodiscard]] const CudaDeviceContext* find_by_device_id(int device_id) const noexcept;
    [[nodiscard]] CudaDeviceContext* find_by_device_id(int device_id) noexcept;

    [[nodiscard]] const core::DeviceSelectionResult& selection() const noexcept {
        return selection_;
    }
    [[nodiscard]] bool p2p_enabled() const noexcept { return selection_.p2p_enabled; }
    [[nodiscard]] const std::vector<int>& stage_device_ids() const noexcept {
        return stage_device_ids_;
    }

private:
    CudaDevicePool() = default;

    core::DeviceSelectionResult selection_{};
    std::vector<std::unique_ptr<CudaDeviceContext>> contexts_;
    std::vector<int> stage_device_ids_;
};

} // namespace udf::backends::cuda
