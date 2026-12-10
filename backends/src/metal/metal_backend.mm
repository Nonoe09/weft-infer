#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "udf/backends/compute_backend.hpp"
#include "udf/core/roofline.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace udf::backends {

namespace {

NSString* const kMetalProbeSource = @R"(
#include <metal_stdlib>
using namespace metal;

kernel void udf_bw_triad(device const float4* a [[buffer(0)]],
                         device const float4* b [[buffer(1)]],
                         device float4* c [[buffer(2)]],
                         constant uint& count [[buffer(3)]],
                         uint gid [[thread_position_in_grid]],
                         uint gsize [[threads_per_grid]]) {
    for (uint i = gid; i < count; i += gsize) {
        c[i] = a[i] + 1.5f * b[i];
    }
}

kernel void udf_fp16_fma(device half4* out [[buffer(0)]],
                         constant uint& iters [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    half4 acc0 = out[gid];
    half4 acc1 = out[gid] + half4(0.5h);
    const half4 c0 = half4(0.9995h);
    const half4 c1 = half4(half(gid & 63u) * half(0.0001h));
    for (uint i = 0; i < iters; ++i) {
        acc0 = fma(acc0, c0, c1);
        acc1 = fma(acc1, c0, c1);
        acc0 = fma(acc0, c0, c1);
        acc1 = fma(acc1, c0, c1);
    }
    out[gid] = acc0 + acc1;
}
)";

class MetalComputeBackend final : public IComputeBackend {
public:
    core::BackendKind kind() const override { return core::BackendKind::Metal; }
    std::string name() const override { return "metal"; }

    core::Result<std::vector<core::ComputeDeviceInfo>> discover_devices() override {
        @autoreleasepool {
            std::vector<core::ComputeDeviceInfo> devices;
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                core::ComputeDeviceInfo stub;
                stub.device_index = 0;
                stub.backend = core::BackendKind::Metal;
                stub.name = "Apple Metal GPU (Unavailable in current context)";
                stub.probe_status = core::ProbeStatus::Stub;
                stub.status_note =
                    "MTLCreateSystemDefaultDevice() returned nil; Metal compute probe skipped";
                stub.memory_architecture = core::MemoryArchitecture::Unified;
                devices.push_back(std::move(stub));
                return devices;
            }

            core::ComputeDeviceInfo info;
            info.device_index = 0;
            info.backend = core::BackendKind::Metal;
            info.name = dev.name ? std::string([dev.name UTF8String]) : "Apple Metal GPU";
            info.memory_architecture = dev.hasUnifiedMemory
                                           ? core::MemoryArchitecture::Unified
                                           : core::MemoryArchitecture::Discrete;
            const std::uint64_t phys_ram =
                static_cast<std::uint64_t>(NSProcessInfo.processInfo.physicalMemory);
            const std::uint64_t rec_ws =
                static_cast<std::uint64_t>(dev.recommendedMaxWorkingSetSize);
            const std::uint64_t safe_fallback = (phys_ram * 67ULL) / 100ULL;
            const std::uint64_t hard_cap = (phys_ram * 85ULL) / 100ULL;
            info.total_vram_bytes = phys_ram;
            info.safe_working_set_bytes =
                (rec_ws > 0) ? std::min(rec_ws, hard_cap) : safe_fallback;
            info.vmm_granularity_bytes = 16384; // Apple Silicon unified VM page size
            info.probe_status = core::ProbeStatus::Measured;
            info.status_note = "Metal device discovered";
            devices.push_back(std::move(info));
            return devices;
        }
    }

    core::Result<core::GpuComputeBench> benchmark_device(
        std::uint32_t device_index, std::size_t working_set_bytes) override {
        if (device_index != 0) {
            return core::Status::NotFound("Invalid Metal device index");
        }
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                return core::Status::NotSupported("Metal device unavailable in current context");
            }
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalProbeSource options:nil error:&err];
            if (!lib) {
                return core::Status::InternalError("Metal shader compile failed");
            }
            id<MTLCommandQueue> queue = [dev newCommandQueue];
            if (!queue) {
                return core::Status::InternalError("Failed to create Metal command queue");
            }

            core::GpuComputeBench bench;
            // 1. Unified memory bandwidth probe via float4 triad.
            id<MTLFunction> bw_fn = [lib newFunctionWithName:@"udf_bw_triad"];
            id<MTLComputePipelineState> bw_pso =
                [dev newComputePipelineStateWithFunction:bw_fn error:&err];
            if (bw_pso) {
                const std::size_t buf_bytes =
                    (working_set_bytes > 0) ? working_set_bytes : (64ULL * 1024ULL * 1024ULL);
                const std::uint32_t count = static_cast<std::uint32_t>(buf_bytes / 16ULL);
                const std::size_t alloc_bytes = static_cast<std::size_t>(count) * 16ULL;

                id<MTLBuffer> buf_a =
                    [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> buf_b =
                    [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> buf_c =
                    [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];

                if (buf_a && buf_b && buf_c) {
                    // Fault shared pages cleanly before timing GPU Triad bandwidth.
                    std::memset(buf_a.contents, 0x3c, alloc_bytes);
                    std::memset(buf_b.contents, 0x3c, alloc_bytes);
                    std::memset(buf_c.contents, 0x00, alloc_bytes);
                    std::vector<double> samples_gbps;
                    for (int iter = 0; iter < 6; ++iter) {
                        id<MTLCommandBuffer> cmd = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                        [enc setComputePipelineState:bw_pso];
                        [enc setBuffer:buf_a offset:0 atIndex:0];
                        [enc setBuffer:buf_b offset:0 atIndex:1];
                        [enc setBuffer:buf_c offset:0 atIndex:2];
                        [enc setBytes:&count length:sizeof(count) atIndex:3];

                        const NSUInteger tg = std::min<NSUInteger>(256, bw_pso.maxTotalThreadsPerThreadgroup);
                        const NSUInteger grid_threads = std::min<NSUInteger>(65536, count);
                        const MTLSize grid = MTLSizeMake(grid_threads, 1, 1);
                        const MTLSize grp = MTLSizeMake(tg, 1, 1);
                        [enc dispatchThreads:grid threadsPerThreadgroup:grp];
                        [enc endEncoding];

                        const auto t0 = std::chrono::steady_clock::now();
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        const auto t1 = std::chrono::steady_clock::now();

                        if (iter >= 2 && cmd.status == MTLCommandBufferStatusCompleted) {
                            const double gpu_sec =
                                (cmd.GPUEndTime > cmd.GPUStartTime)
                                    ? (cmd.GPUEndTime - cmd.GPUStartTime)
                                    : std::chrono::duration<double>(t1 - t0).count();
                            const double moved = static_cast<double>(alloc_bytes) * 3.0;
                            if (gpu_sec > 0.0) {
                                samples_gbps.push_back((moved / gpu_sec) / 1e9);
                            }
                        }
                    }
                    if (!samples_gbps.empty()) {
                        std::sort(samples_gbps.begin(), samples_gbps.end());
                        bench.effective_vram_bw_gbps = samples_gbps[samples_gbps.size() / 2];
                    }
                }
            }

            // 2. FP16 FMA compute probe.
            id<MTLFunction> fma_fn = [lib newFunctionWithName:@"udf_fp16_fma"];
            id<MTLComputePipelineState> fma_pso =
                [dev newComputePipelineStateWithFunction:fma_fn error:&err];
            if (fma_pso) {
                constexpr std::uint32_t kThreads = 65536;
                constexpr std::uint32_t kIters = 4096;
                id<MTLBuffer> out_buf =
                    [dev newBufferWithLength:kThreads * 8ULL options:MTLResourceStorageModeShared];
                if (out_buf) {
                    std::memset(out_buf.contents, 0x3c, kThreads * 8ULL);
                    std::vector<double> tflops_samples;
                    for (int run = 0; run < 4; ++run) {
                        id<MTLCommandBuffer> cmd = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                        [enc setComputePipelineState:fma_pso];
                        [enc setBuffer:out_buf offset:0 atIndex:0];
                        [enc setBytes:&kIters length:sizeof(kIters) atIndex:1];
                        const NSUInteger tg =
                            std::min<NSUInteger>(256, fma_pso.maxTotalThreadsPerThreadgroup);
                        [enc dispatchThreads:MTLSizeMake(kThreads, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                        [enc endEncoding];

                        const auto t0 = std::chrono::steady_clock::now();
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        const auto t1 = std::chrono::steady_clock::now();
                        if (run > 0 && cmd.status == MTLCommandBufferStatusCompleted) {
                            const double gpu_sec =
                                (cmd.GPUEndTime > cmd.GPUStartTime)
                                    ? (cmd.GPUEndTime - cmd.GPUStartTime)
                                    : std::chrono::duration<double>(t1 - t0).count();
                            // 4 half4 FMAs per iter * 4 lanes * 2 ops (mul+add) = 32 FLOP/iter/thread.
                            const double flops = static_cast<double>(kThreads) * kIters * 32.0;
                            if (gpu_sec > 0.0) {
                                tflops_samples.push_back((flops / gpu_sec) / 1e12);
                            }
                        }
                    }
                    if (!tflops_samples.empty()) {
                        std::sort(tflops_samples.begin(), tflops_samples.end());
                        bench.peak_fp16_tflops = tflops_samples[tflops_samples.size() / 2];
                    }
                }
            }

            bench.roofline_ridge_fp16_flop_per_byte = core::compute_ridge_point(
                bench.peak_fp16_tflops * 1e12, bench.effective_vram_bw_gbps * 1e9);
            return bench;
        }
    }

    core::Result<core::PcieTransferBench> benchmark_pcie_transfers(std::uint32_t) override {
        return core::Status::NotSupported("Unified Apple Metal GPU has zero PCIe copy overhead");
    }

    core::Result<double> benchmark_expert_latency_ms(
        std::uint32_t, const ExpertMatrixSpec&, std::uint32_t, bool) override {
        return core::Status::NotSupported("Expert batch sweep deferred to Stage 2 Metal kernels");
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

std::unique_ptr<IComputeBackend> create_metal_backend() {
    return std::make_unique<MetalComputeBackend>();
}

} // namespace udf::backends
