#include "cuda_device_pool.hpp"

#include <algorithm>
#include <sstream>
#include <unordered_set>

namespace udf::backends::cuda {

ScopedCudaDevice::ScopedCudaDevice(int target_device) noexcept
    : target_device_(target_device) {
    int cur = -1;
    if (cudaGetDevice(&cur) == cudaSuccess) {
        prev_device_ = cur;
        has_prev_ = true;
    } else {
        (void)cudaGetLastError();
    }
    if (!has_prev_ || cur != target_device) {
        const cudaError_t st = cudaSetDevice(target_device);
        if (st == cudaSuccess) {
            switched_ = true;
            ok_ = true;
        } else {
            ok_ = false;
            error_ = st;
            (void)cudaGetLastError();
        }
    }
}

ScopedCudaDevice::~ScopedCudaDevice() noexcept {
    if (switched_ && has_prev_) {
        const cudaError_t st = cudaSetDevice(prev_device_);
        if (st != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
}

OwnedDeviceBuffer::OwnedDeviceBuffer(OwnedDeviceBuffer&& other) noexcept
    : owner_device_id_(other.owner_device_id_),
      ptr_(other.ptr_),
      bytes_(other.bytes_) {
    other.owner_device_id_ = -1;
    other.ptr_ = nullptr;
    other.bytes_ = 0;
}

OwnedDeviceBuffer& OwnedDeviceBuffer::operator=(OwnedDeviceBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        owner_device_id_ = other.owner_device_id_;
        ptr_ = other.ptr_;
        bytes_ = other.bytes_;
        other.owner_device_id_ = -1;
        other.ptr_ = nullptr;
        other.bytes_ = 0;
    }
    return *this;
}

core::Result<OwnedDeviceBuffer> OwnedDeviceBuffer::allocate(int device_id,
                                                            std::size_t bytes) {
    ScopedCudaDevice guard(device_id);
    if (!guard.ok()) {
        return core::Status::InvalidArgument(
            "ScopedCudaDevice failed for device " + std::to_string(device_id) + ": " +
            cudaGetErrorString(guard.error()));
    }
    if (bytes == 0) {
        return OwnedDeviceBuffer(device_id, nullptr, 0);
    }
    void* ptr = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess || ptr == nullptr) {
        (void)cudaGetLastError();
        std::ostringstream oss;
        oss << "cudaMalloc(" << bytes << " bytes) failed on device " << device_id << ": "
            << cudaGetErrorString(err);
        return core::Status::InternalError(oss.str());
    }
    return OwnedDeviceBuffer(device_id, ptr, bytes);
}

void OwnedDeviceBuffer::reset() noexcept {
    if (ptr_ != nullptr) {
        ScopedCudaDevice guard(owner_device_id_);
        if (guard.ok()) {
            const cudaError_t err = cudaFree(ptr_);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
    ptr_ = nullptr;
    bytes_ = 0;
    owner_device_id_ = -1;
}

CudaDeviceContext::~CudaDeviceContext() noexcept {
    destroy();
}

void CudaDeviceContext::destroy() noexcept {
    if (!compute_stream && !dma_stream && !cublas) {
        return;
    }
    ScopedCudaDevice guard(info.device_id);
    if (compute_stream) {
        if (cudaStreamSynchronize(compute_stream) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    if (dma_stream) {
        if (cudaStreamSynchronize(dma_stream) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    if (cublas) {
        (void)cublasDestroy(cublas);
        cublas = nullptr;
    }
    if (dma_stream) {
        if (cudaStreamDestroy(dma_stream) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        dma_stream = nullptr;
    }
    if (compute_stream) {
        if (cudaStreamDestroy(compute_stream) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        compute_stream = nullptr;
    }
}

CudaDevicePool::~CudaDevicePool() noexcept {
    // Destroy per-device contexts in strict reverse initialization order.
    for (std::size_t i = contexts_.size(); i > 0U; --i) {
        contexts_[i - 1U]->destroy();
    }
    contexts_.clear();
}

core::Result<std::vector<core::GpuDeviceInfo>> CudaDevicePool::probe_all_devices() {
    int count = 0;
    const cudaError_t cnt_err = cudaGetDeviceCount(&count);
    if (cnt_err != cudaSuccess) {
        (void)cudaGetLastError();
        return core::Status::NotFound(
            std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(cnt_err));
    }
    if (count <= 0) {
        return std::vector<core::GpuDeviceInfo>{};
    }

    std::vector<core::GpuDeviceInfo> out;
    out.reserve(static_cast<std::size_t>(count));

    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }

        core::GpuDeviceInfo info;
        info.device_id = i;
        info.name = prop.name;
        info.total_vram_bytes = static_cast<std::uint64_t>(prop.totalGlobalMem);

        int sm_major = prop.major;
        int sm_minor = prop.minor;
        (void)cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, i);
        (void)cudaDeviceGetAttribute(&sm_minor, cudaDevAttrComputeCapabilityMinor, i);
        info.sm_major = sm_major;
        info.sm_minor = sm_minor;

        const int sm_ver = info.sm_version();
        info.caps.has_native_bf16 = (sm_major >= 8);
        info.caps.has_dp4a = (sm_ver >= 61);

        int optin_smem = 0;
        if (cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, i) ==
                cudaSuccess &&
            optin_smem > 0) {
            info.caps.max_shared_mem_bytes = static_cast<std::uint32_t>(optin_smem);
        } else {
            (void)cudaGetLastError();
            info.caps.max_shared_mem_bytes = static_cast<std::uint32_t>(prop.sharedMemPerBlock);
        }

        int mem_clock_khz = 0;
        int bus_width_bits = 0;
        if (cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, i) != cudaSuccess) {
            (void)cudaGetLastError();
            mem_clock_khz = 0;
        }
        if (cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, i) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            bus_width_bits = 0;
        }
        if (mem_clock_khz > 0 && bus_width_bits > 0) {
            info.est_bandwidth_gbps =
                (2.0 * static_cast<double>(mem_clock_khz) * 1.0e3 *
                 (static_cast<double>(bus_width_bits) / 8.0)) /
                1.0e9;
        }

        {
            ScopedCudaDevice guard(i);
            if (guard.ok()) {
                std::size_t free_b = 0;
                std::size_t total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    info.free_vram_bytes = static_cast<std::uint64_t>(free_b);
                    if (total_b > 0) {
                        info.total_vram_bytes = static_cast<std::uint64_t>(total_b);
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
        }

        for (int j = 0; j < count && j < 64; ++j) {
            if (j == i) {
                continue;
            }
            int can_access = 0;
            if (cudaDeviceCanAccessPeer(&can_access, i, j) == cudaSuccess && can_access != 0) {
                info.p2p_peer_mask |= (1ULL << static_cast<unsigned>(j));
            } else {
                (void)cudaGetLastError();
            }
        }

        out.push_back(std::move(info));
    }

    return out;
}

core::Result<std::unique_ptr<CudaDevicePool>> CudaDevicePool::create(
    const core::MultiGpuPolicy& policy) {
    auto probed_res = probe_all_devices();
    if (!probed_res.ok()) {
        return probed_res.status();
    }

    core::MultiGpuPolicy runtime_policy = policy;
    if (!policy.cuda_visible_devices_override.has_value()) {
        runtime_policy.devices_already_filtered_by_runtime = true;
    }

    auto sel_res = core::select_eligible_devices(probed_res.value(), runtime_policy);
    if (!sel_res.ok()) {
        return sel_res.status();
    }

    std::unique_ptr<CudaDevicePool> pool(new CudaDevicePool());
    pool->selection_ = std::move(sel_res.value());

    std::unordered_set<int> created_ids;
    for (const auto& dev_info : pool->selection_.eligible_devices) {
        pool->stage_device_ids_.push_back(dev_info.device_id);
        if (!created_ids.insert(dev_info.device_id).second) {
            continue;
        }

        auto ctx = std::make_unique<CudaDeviceContext>();
        ctx->info = dev_info;

        ScopedCudaDevice guard(dev_info.device_id);
        if (!guard.ok()) {
            return core::Status::InternalError(
                "Failed to activate CUDA device " + std::to_string(dev_info.device_id) + ": " +
                cudaGetErrorString(guard.error()));
        }

        if (cudaStreamCreateWithFlags(&ctx->compute_stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void)cudaGetLastError();
            return core::Status::InternalError(
                "Failed to create compute_stream on CUDA device " +
                std::to_string(dev_info.device_id));
        }
        if (cudaStreamCreateWithFlags(&ctx->dma_stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void)cudaGetLastError();
            return core::Status::InternalError(
                "Failed to create dma_stream on CUDA device " +
                std::to_string(dev_info.device_id));
        }
        if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
            return core::Status::InternalError(
                "Failed to create cublasHandle_t on CUDA device " +
                std::to_string(dev_info.device_id));
        }
        if (cublasSetStream(ctx->cublas, ctx->compute_stream) != CUBLAS_STATUS_SUCCESS) {
            return core::Status::InternalError(
                "Failed to bind cublasHandle_t to compute_stream on CUDA device " +
                std::to_string(dev_info.device_id));
        }

        pool->contexts_.push_back(std::move(ctx));
    }

    if (pool->selection_.p2p_enabled && pool->contexts_.size() > 1U) {
        for (std::size_t i = 0; i < pool->contexts_.size(); ++i) {
            auto& src_ctx = *pool->contexts_[i];
            const int src_id = src_ctx.info.device_id;
            ScopedCudaDevice guard(src_id);
            if (!guard.ok()) {
                continue;
            }
            for (std::size_t j = 0; j < pool->contexts_.size(); ++j) {
                if (i == j) {
                    continue;
                }
                const int dst_id = pool->contexts_[j]->info.device_id;
                if (!src_ctx.info.can_access_peer(dst_id)) {
                    continue;
                }
                const cudaError_t p2p_err = cudaDeviceEnablePeerAccess(dst_id, 0);
                if (p2p_err == cudaSuccess) {
                    src_ctx.active_p2p_peer_mask |= (1ULL << static_cast<unsigned>(dst_id));
                } else if (p2p_err == cudaErrorPeerAccessAlreadyEnabled) {
                    (void)cudaGetLastError();
                    src_ctx.active_p2p_peer_mask |= (1ULL << static_cast<unsigned>(dst_id));
                } else {
                    (void)cudaGetLastError();
                }
            }
        }
    }

    return pool;
}

const CudaDeviceContext* CudaDevicePool::find_by_device_id(int device_id) const noexcept {
    for (const auto& ctx : contexts_) {
        if (ctx->info.device_id == device_id) {
            return ctx.get();
        }
    }
    return nullptr;
}

CudaDeviceContext* CudaDevicePool::find_by_device_id(int device_id) noexcept {
    for (auto& ctx : contexts_) {
        if (ctx->info.device_id == device_id) {
            return ctx.get();
        }
    }
    return nullptr;
}

} // namespace udf::backends::cuda
