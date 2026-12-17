#include "udf/backends/compute_backend.hpp"
#include "udf/core/roofline.hpp"
#include "cuda_device_pool.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <dxgi1_4.h>
#  include <wrl/client.h>
#endif

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace udf::backends {

namespace cuda_kernels {
void launch_vram_triad(const void* a, const void* b, void* c,
                       std::size_t float4_count, cudaStream_t stream);
void launch_fp16_wmma_peak(void* out,
                           std::uint32_t* used_wmma_out,
                           std::uint32_t total_warps,
                           std::uint32_t iters,
                           cudaStream_t stream);
void launch_int4_expert_gemm(const std::uint8_t* packed_w, const void* scales_f16,
                             const float* x, float* y,
                             std::uint32_t batch_size, std::uint32_t rows,
                             std::uint32_t cols, std::uint32_t group_size,
                             cudaStream_t stream);
} // namespace cuda_kernels

namespace {

std::uint64_t query_vmm_granularity(int dev_idx) {
    if (cuInit(0) != CUDA_SUCCESS) {
        return 2097152ULL;
    }
    CUdevice cu_dev = 0;
    if (cuDeviceGet(&cu_dev, dev_idx) != CUDA_SUCCESS) {
        return 2097152ULL;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_idx;
    std::size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) ==
            CUDA_SUCCESS &&
        gran > 0) {
        return static_cast<std::uint64_t>(gran);
    }
    return 2097152ULL;
}

void compute_safe_vram_watermark(int dev_idx,
                                 const cudaDeviceProp& prop,
                                 std::uint64_t free_bytes,
                                 core::ComputeDeviceInfo& out) {
    out.total_vram_bytes = static_cast<std::uint64_t>(prop.totalGlobalMem);
    out.wddm_managed = false;
    out.wddm_headroom_bytes = 0;

#if defined(_WIN32)
    out.wddm_managed = (prop.tccDriver == 0);
    if (out.wddm_managed) {
        // Reserve WDDM headroom to prevent silent driver eviction into shared host RAM.
        std::uint64_t budget_bytes = (out.total_vram_bytes * 85ULL) / 100ULL;
        Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
            Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
            for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
                Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter3;
                if (SUCCEEDED(adapter.As(&adapter3))) {
                    DXGI_QUERY_VIDEO_MEMORY_INFO vmi{};
                    if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(
                            0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi)) &&
                        vmi.Budget > 0) {
                        budget_bytes = std::min(budget_bytes, static_cast<std::uint64_t>(vmi.Budget));
                        break;
                    }
                }
            }
        }
        out.safe_working_set_bytes = std::min(free_bytes, (budget_bytes * 90ULL) / 100ULL);
        out.wddm_headroom_bytes =
            (out.total_vram_bytes > out.safe_working_set_bytes)
                ? (out.total_vram_bytes - out.safe_working_set_bytes)
                : 0;
        return;
    }
#endif
    const std::uint64_t reserve = std::min<std::uint64_t>(512ULL * 1024ULL * 1024ULL,
                                                          out.total_vram_bytes / 10ULL);
    out.safe_working_set_bytes =
        (free_bytes > reserve) ? (free_bytes - reserve) : (free_bytes * 85ULL) / 100ULL;
    (void)dev_idx;
}

class CudaComputeBackend final : public IComputeBackend {
public:
    core::BackendKind kind() const override { return core::BackendKind::Cuda; }
    std::string name() const override { return "cuda"; }

    core::Result<std::vector<core::ComputeDeviceInfo>> discover_devices() override {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
            return std::vector<core::ComputeDeviceInfo>{};
        }
        std::vector<core::ComputeDeviceInfo> devices;
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
                continue;
            }
            cuda::ScopedCudaDevice dev_guard(i);
            std::size_t free_b = 0;
            std::size_t total_b = 0;
            if (dev_guard.ok()) {
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                    (void)cudaGetLastError();
                    free_b = 0;
                }
            }

            core::ComputeDeviceInfo info;
            info.device_index = static_cast<std::uint32_t>(i);
            info.backend = core::BackendKind::Cuda;
            info.name = prop.name;
            info.probe_status = core::ProbeStatus::Measured;
            info.status_note = "CUDA device discovered";
            info.memory_architecture = prop.integrated
                                           ? core::MemoryArchitecture::Unified
                                           : core::MemoryArchitecture::Discrete;
            info.free_bytes = static_cast<std::uint64_t>(free_b);
            compute_safe_vram_watermark(i, prop, free_b, info);
            info.vmm_granularity_bytes = query_vmm_granularity(i);

            char bus_id[32] = {};
            if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), i) == cudaSuccess) {
                info.pcie_bus_id = bus_id;
            }
            if (count > 1) {
                for (int j = 0; j < count; ++j) {
                    if (j == i) continue;
                    int can_p2p = 0;
                    if (cudaDeviceCanAccessPeer(&can_p2p, i, j) == cudaSuccess && can_p2p != 0) {
                        info.supports_p2p = true;
                        break;
                    }
                    (void)cudaGetLastError();
                }
            }
            devices.push_back(std::move(info));
        }
        return devices;
    }

    core::Result<core::GpuComputeBench> benchmark_device(
        std::uint32_t device_index, std::size_t working_set_bytes) override {
        cuda::ScopedCudaDevice dev_guard(static_cast<int>(device_index));
        if (!dev_guard.ok()) {
            return core::Status::NotFound("Invalid CUDA device index");
        }
        cudaStream_t stream = nullptr;
        cudaStreamCreate(&stream);
        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_stop = nullptr;
        cudaEventCreate(&ev_start);
        cudaEventCreate(&ev_stop);

        core::GpuComputeBench bench;

        const std::size_t ws =
            (working_set_bytes > 0) ? working_set_bytes : (128ULL * 1024ULL * 1024ULL);
        const std::size_t float4_cnt = ws / 16ULL;
        const std::size_t alloc_bytes = float4_cnt * 16ULL;

        void* d_a = nullptr;
        void* d_b = nullptr;
        void* d_c = nullptr;
        if (cudaMalloc(&d_a, alloc_bytes) == cudaSuccess &&
            cudaMalloc(&d_b, alloc_bytes) == cudaSuccess &&
            cudaMalloc(&d_c, alloc_bytes) == cudaSuccess) {
            cuda_kernels::launch_vram_triad(d_a, d_b, d_c, float4_cnt, stream);
            cudaStreamSynchronize(stream);

            std::vector<double> bw_samples;
            for (int it = 0; it < 5; ++it) {
                cudaEventRecord(ev_start, stream);
                cuda_kernels::launch_vram_triad(d_a, d_b, d_c, float4_cnt, stream);
                cudaEventRecord(ev_stop, stream);
                cudaEventSynchronize(ev_stop);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_start, ev_stop);
                if (ms > 0.0f) {
                    const double bytes = static_cast<double>(alloc_bytes) * 3.0;
                    bw_samples.push_back((bytes / (ms * 1e-3)) / 1e9);
                }
            }
            if (!bw_samples.empty()) {
                std::sort(bw_samples.begin(), bw_samples.end());
                bench.effective_vram_bw_gbps = bw_samples[bw_samples.size() / 2];
            }
        }
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);

        // FP16 Tensor Core WMMA peak microbenchmark (falls back cleanly to half2 FMA on < sm_70).
        constexpr std::uint32_t kWarps = 2048;
        constexpr std::uint32_t kIters = 8192;
        void* d_out = nullptr;
        std::uint32_t* d_used_wmma = nullptr;
        if (cudaMalloc(&d_out, kWarps * 256ULL * 2ULL) == cudaSuccess &&
            cudaMalloc(&d_used_wmma, sizeof(std::uint32_t)) == cudaSuccess) {
            cudaMemsetAsync(d_used_wmma, 0, sizeof(std::uint32_t), stream);
            cuda_kernels::launch_fp16_wmma_peak(d_out, d_used_wmma, kWarps, 128, stream);
            cudaStreamSynchronize(stream);

            std::uint32_t used_wmma = 0U;
            cudaMemcpy(&used_wmma, d_used_wmma, sizeof(used_wmma), cudaMemcpyDeviceToHost);

            cudaEventRecord(ev_start, stream);
            cuda_kernels::launch_fp16_wmma_peak(d_out, d_used_wmma, kWarps, kIters, stream);
            cudaEventRecord(ev_stop, stream);
            cudaEventSynchronize(ev_stop);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_start, ev_stop);
            if (ms > 0.0f) {
                // WMMA: 4 x (16x16x16 MMA) per warp per iter = 4 * 2 * 16^3 = 32768 FLOP/warp/iter.
                // Fallback half2 FMA: 32 threads/warp * 4 half2 FMAs * 4 FLOP = 512 FLOP/warp/iter.
                const double flops_per_warp_iter = (used_wmma != 0U) ? 32768.0 : 512.0;
                const double flops = static_cast<double>(kWarps) * kIters * flops_per_warp_iter;
                bench.peak_fp16_tflops = (flops / (ms * 1e-3)) / 1e12;
            }
        }
        if (d_used_wmma) {
            cudaFree(d_used_wmma);
        }
        if (d_out) {
            cudaFree(d_out);
        }

        bench.roofline_ridge_fp16_flop_per_byte = core::compute_ridge_point(
            bench.peak_fp16_tflops * 1e12, bench.effective_vram_bw_gbps * 1e9);

        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_stop);
        cudaStreamDestroy(stream);
        return bench;
    }

    core::Result<core::PcieTransferBench> benchmark_pcie_transfers(
        std::uint32_t device_index) override {
        cuda::ScopedCudaDevice dev_guard(static_cast<int>(device_index));
        if (!dev_guard.ok()) {
            return core::Status::NotFound("Invalid CUDA device index");
        }
        constexpr std::size_t kXferBytes = 64ULL * 1024ULL * 1024ULL;
        void* h_pinned = nullptr;
        void* d_buf = nullptr;
        if (cudaHostAlloc(&h_pinned, kXferBytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_buf, kXferBytes) != cudaSuccess) {
            cudaFreeHost(h_pinned);
            cudaFree(d_buf);
            return core::Status::InternalError("Failed to allocate pinned/device buffers");
        }

        cudaStream_t stream = nullptr;
        cudaStreamCreate(&stream);
        cudaEvent_t ev0 = nullptr;
        cudaEvent_t ev1 = nullptr;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);

        core::PcieTransferBench res;
        cudaMemcpyAsync(d_buf, h_pinned, kXferBytes, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);

        cudaEventRecord(ev0, stream);
        cudaMemcpyAsync(d_buf, h_pinned, kXferBytes, cudaMemcpyHostToDevice, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (ms > 0.0f) {
            res.h2d_pinned_gbps = (static_cast<double>(kXferBytes) / (ms * 1e-3)) / 1e9;
        }

        cudaEventRecord(ev0, stream);
        cudaMemcpyAsync(h_pinned, d_buf, kXferBytes, cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (ms > 0.0f) {
            res.d2h_pinned_gbps = (static_cast<double>(kXferBytes) / (ms * 1e-3)) / 1e9;
        }

        // Small 8 KiB sync latency probe.
        cudaEventRecord(ev0, stream);
        cudaMemcpyAsync(d_buf, h_pinned, 8192, cudaMemcpyHostToDevice, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        cudaEventElapsedTime(&ms, ev0, ev1);
        res.h2d_sync_latency_us = static_cast<double>(ms) * 1000.0;

        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaStreamDestroy(stream);
        cudaFree(d_buf);
        cudaFreeHost(h_pinned);
        return res;
    }

    core::Result<double> benchmark_expert_latency_ms(std::uint32_t device_index,
                                                     const ExpertMatrixSpec& spec,
                                                     std::uint32_t batch_size,
                                                     bool include_h2d_weight_stream) override {
        cuda::ScopedCudaDevice dev_guard(static_cast<int>(device_index));
        if (!dev_guard.ok()) {
            return core::Status::NotFound("Invalid CUDA device index");
        }
        const std::uint32_t rows = spec.intermediate_dim;
        const std::uint32_t cols = spec.hidden_dim;
        const std::size_t w_bytes = static_cast<std::size_t>(rows) * (cols / 2);
        const std::size_t s_bytes =
            static_cast<std::size_t>(rows) * (cols / spec.group_size) * sizeof(std::uint16_t);
        const std::size_t total_w = (w_bytes + s_bytes) * spec.num_matrices;

        void* h_w = nullptr;
        void* d_w = nullptr;
        float* d_x = nullptr;
        float* d_y = nullptr;
        cudaHostAlloc(&h_w, total_w, cudaHostAllocDefault);
        cudaMalloc(&d_w, total_w);
        cudaMalloc(&d_x, static_cast<std::size_t>(batch_size) * cols * sizeof(float));
        cudaMalloc(&d_y, static_cast<std::size_t>(batch_size) * rows * sizeof(float));

        cudaStream_t stream = nullptr;
        cudaStreamCreate(&stream);
        cudaEvent_t ev0 = nullptr;
        cudaEvent_t ev1 = nullptr;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);

        auto run_once = [&]() {
            if (include_h2d_weight_stream) {
                cudaMemcpyAsync(d_w, h_w, total_w, cudaMemcpyHostToDevice, stream);
            }
            for (std::uint32_t m = 0; m < spec.num_matrices; ++m) {
                auto* base = static_cast<std::uint8_t*>(d_w) + m * (w_bytes + s_bytes);
                cuda_kernels::launch_int4_expert_gemm(
                    base, base + w_bytes, d_x, d_y, batch_size, rows, cols, spec.group_size, stream);
            }
        };

        run_once();
        cudaStreamSynchronize(stream);

        cudaEventRecord(ev0, stream);
        run_once();
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);

        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaStreamDestroy(stream);
        cudaFree(d_y);
        cudaFree(d_x);
        cudaFree(d_w);
        cudaFreeHost(h_w);
        return static_cast<double>(ms);
    }

    core::Result<core::CpuComputeBench> benchmark_cpu_group_int4(
        const core::CpuTopology&, const ExpertMatrixSpec&, const CpuBenchOptions&) override {
        return core::Status::NotSupported("Use CPU backend for CPU GEMV probes");
    }

    core::Result<double> benchmark_host_stream_bw_gbps(
        const core::CpuTopology&, std::size_t) override {
        return core::Status::NotSupported("Use CPU backend for host stream probes");
    }
};

} // namespace

std::unique_ptr<IComputeBackend> create_cuda_backend() {
    return std::make_unique<CudaComputeBackend>();
}

std::vector<core::GpuDeviceInfo> probe_cuda_gpu_topology() {
    auto res = cuda::CudaDevicePool::probe_all_devices();
    if (!res.ok()) {
        return {};
    }
    return std::move(res.value());
}

} // namespace udf::backends
