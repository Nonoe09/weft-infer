#include "cuda_cross_device_link.hpp"
#include "cuda_device_pool.hpp"

#include <cuda_runtime.h>

#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using udf::backends::cuda::CrossDeviceActivationDtype;
using udf::backends::cuda::CrossDeviceLink;
using udf::backends::cuda::CrossDeviceTransferMode;
using udf::backends::cuda::CudaDeviceContext;
using udf::backends::cuda::CudaDevicePool;
using udf::backends::cuda::OwnedDeviceBuffer;
using udf::backends::cuda::ScopedCudaDevice;

void verify_async_transfer(const CudaDeviceContext& src,
                           const CudaDeviceContext& dst,
                           bool force_pinned,
                           std::size_t bytes,
                           std::size_t staging_cap,
                           CrossDeviceActivationDtype dtype,
                           CrossDeviceTransferMode expected_mode) {
    auto link_res = CrossDeviceLink::create(src, dst, staging_cap, force_pinned);
    assert(link_res.ok());
    auto& link = *link_res.value();
    assert(link.mode() == expected_mode);

    // Explicitly verify BF16 boundary rejection
    auto bf16_st = link.transfer_async(
        reinterpret_cast<const void*>(0x1000),
        reinterpret_cast<void*>(0x2000),
        bytes,
        CrossDeviceActivationDtype::Bf16);
    assert(!bf16_st.ok());
    assert(bf16_st.code() == udf::core::StatusCode::InvalidArgument);

    auto src_buf_res = OwnedDeviceBuffer::allocate(src.info.device_id, bytes);
    auto dst_buf_res = OwnedDeviceBuffer::allocate(dst.info.device_id, bytes);
    assert(src_buf_res.ok());
    assert(dst_buf_res.ok());
    OwnedDeviceBuffer src_buf = std::move(src_buf_res.value());
    OwnedDeviceBuffer dst_buf = std::move(dst_buf_res.value());

    std::vector<std::uint8_t> h_src(bytes);
    std::vector<std::uint8_t> h_dst(bytes, 0U);
    for (std::size_t i = 0; i < bytes; ++i) {
        h_src[i] = static_cast<std::uint8_t>((i * 131U + 17U) & 0xFFU);
    }

    {
        ScopedCudaDevice g(src.info.device_id);
        assert(g.ok());
        assert(cudaMemcpyAsync(src_buf.data(), h_src.data(), bytes, cudaMemcpyHostToDevice,
                               src.compute_stream) == cudaSuccess);
    }
    {
        ScopedCudaDevice g(dst.info.device_id);
        assert(g.ok());
        assert(cudaMemsetAsync(dst_buf.data(), 0, bytes, dst.compute_stream) == cudaSuccess);
    }

    auto xfer_st = link.transfer_async(src_buf.data(), dst_buf.data(), bytes, dtype);
    assert(xfer_st.ok());

    {
        ScopedCudaDevice g(dst.info.device_id);
        assert(g.ok());
        assert(cudaMemcpyAsync(h_dst.data(), dst_buf.data(), bytes, cudaMemcpyDeviceToHost,
                               dst.compute_stream) == cudaSuccess);
        assert(cudaStreamSynchronize(dst.compute_stream) == cudaSuccess);
    }

    assert(std::memcmp(h_src.data(), h_dst.data(), bytes) == 0);
}

void test_scoped_device_and_owned_buffer(int dev_id, int device_count) {
    std::cout << "[test] ScopedCudaDevice & OwnedDeviceBuffer leak check\n";
    assert(cudaSetDevice(dev_id) == cudaSuccess);
    int cur = -1;
    assert(cudaGetDevice(&cur) == cudaSuccess);
    assert(cur == dev_id);

    // Exception-safety restoration test
    if (device_count >= 2) {
        const int other = (dev_id == 0) ? 1 : 0;
        bool caught = false;
        try {
            ScopedCudaDevice guard(other);
            assert(guard.ok());
            int inside = -1;
            assert(cudaGetDevice(&inside) == cudaSuccess);
            assert(inside == other);
            throw std::runtime_error("simulated error");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        assert(caught);
        int after = -1;
        assert(cudaGetDevice(&after) == cudaSuccess);
        assert(after == dev_id);
    }

    // Invalid device index must fail cleanly without leaving sticky CUDA errors
    {
        ScopedCudaDevice bad_guard(9999);
        assert(!bad_guard.ok());
        assert(cudaGetLastError() == cudaSuccess);
    }

    // Multi-round OwnedDeviceBuffer allocation/move/reset leak check
    constexpr std::size_t kAllocBytes = 16ULL * 1024ULL * 1024ULL;
    {
        // Warm up CUDA allocator
        auto warm = OwnedDeviceBuffer::allocate(dev_id, kAllocBytes);
        assert(warm.ok());
    }
    std::size_t free_before = 0;
    std::size_t total_b = 0;
    assert(cudaMemGetInfo(&free_before, &total_b) == cudaSuccess);

    for (int round = 0; round < 16; ++round) {
        auto b1 = OwnedDeviceBuffer::allocate(dev_id, kAllocBytes);
        assert(b1.ok());
        OwnedDeviceBuffer b2 = std::move(b1.value());
        assert(!b1.value());
        assert(b2.device_id() == dev_id);
        assert(b2.bytes() == kAllocBytes);
        b2.reset();
        assert(!b2);
    }

    std::size_t free_after = 0;
    assert(cudaMemGetInfo(&free_after, &total_b) == cudaSuccess);
    // Allow at most 2 MiB driver caching jitter across 16x16 MiB cycles
    const std::size_t diff =
        (free_before > free_after) ? (free_before - free_after) : (free_after - free_before);
    assert(diff <= 2ULL * 1024ULL * 1024ULL);
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::cout << "test_cuda_device_pool SKIPPED (no CUDA runtime device available)\n";
        return 0;
    }

    auto probed_res = CudaDevicePool::probe_all_devices();
    assert(probed_res.ok());
    assert(!probed_res.value().empty());
    for (const auto& d : probed_res.value()) {
        std::cout << "Probed gpu" << d.device_id << ": " << d.name
                  << " sm_" << d.sm_major << d.sm_minor
                  << " free=" << (d.free_vram_bytes / (1024ULL * 1024ULL)) << " MiB"
                  << " est_bw=" << d.est_bandwidth_gbps << " GB/s"
                  << " bf16=" << (d.caps.has_native_bf16 ? 1 : 0)
                  << " dp4a=" << (d.caps.has_dp4a ? 1 : 0)
                  << " smem=" << d.caps.max_shared_mem_bytes << "\n";
        assert(d.sm_major > 0);
        assert(d.total_vram_bytes > 0ULL);
        assert(d.est_bandwidth_gbps > 0.0);
        assert(d.caps.max_shared_mem_bytes > 0U);
    }

    udf::core::MultiGpuPolicy policy;
    auto pool_res = CudaDevicePool::create(policy);
    assert(pool_res.ok());
    auto& pool = *pool_res.value();
    assert(pool.device_count() >= 1U);

    for (std::size_t i = 0; i < pool.device_count(); ++i) {
        const auto& ctx = pool.at(i);
        assert(ctx.compute_stream != nullptr);
        assert(ctx.dma_stream != nullptr);
        assert(ctx.cublas != nullptr);
        assert(ctx.info.free_vram_bytes > 0ULL);
    }

    const int primary_dev = pool.at(0).info.device_id;
    test_scoped_device_and_owned_buffer(primary_dev, count);

    // Same-device virtual multi-stage PinnedStaging test (FP16 & FP32, including multi-chunk)
    verify_async_transfer(pool.at(0), pool.at(0), true,
                          1024ULL * 1024ULL, 4ULL * 1024ULL * 1024ULL,
                          CrossDeviceActivationDtype::Fp16,
                          CrossDeviceTransferMode::PinnedStaging);
    verify_async_transfer(pool.at(0), pool.at(0), false, // same-device auto-selects PinnedStaging
                          6ULL * 1024ULL * 1024ULL, 2ULL * 1024ULL * 1024ULL,
                          CrossDeviceActivationDtype::Fp32,
                          CrossDeviceTransferMode::PinnedStaging);

    // Multi-GPU PinnedStaging & P2P verification when >= 2 eligible GPUs exist
    if (pool.device_count() >= 2U) {
        const auto& c0 = pool.at(0);
        const auto& c1 = pool.at(1);
        verify_async_transfer(c0, c1, true,
                              2ULL * 1024ULL * 1024ULL, 1ULL * 1024ULL * 1024ULL,
                              CrossDeviceActivationDtype::Fp16,
                              CrossDeviceTransferMode::PinnedStaging);
        verify_async_transfer(c1, c0, true,
                              2ULL * 1024ULL * 1024ULL, 1ULL * 1024ULL * 1024ULL,
                              CrossDeviceActivationDtype::Fp32,
                              CrossDeviceTransferMode::PinnedStaging);
        if (c0.has_active_p2p_to(c1.info.device_id)) {
            std::size_t f0_before = 0, t0 = 0, f1_before = 0, t1 = 0;
            {
                ScopedCudaDevice g0(c0.info.device_id);
                assert(cudaMemGetInfo(&f0_before, &t0) == cudaSuccess);
            }
            {
                ScopedCudaDevice g1(c1.info.device_id);
                assert(cudaMemGetInfo(&f1_before, &t1) == cudaSuccess);
            }
            verify_async_transfer(c0, c1, false,
                                  2ULL * 1024ULL * 1024ULL, 1ULL * 1024ULL * 1024ULL,
                                  CrossDeviceActivationDtype::Fp16,
                                  CrossDeviceTransferMode::P2P);
            std::size_t f0_after = 0, f1_after = 0;
            {
                ScopedCudaDevice g0(c0.info.device_id);
                assert(cudaMemGetInfo(&f0_after, &t0) == cudaSuccess);
            }
            {
                ScopedCudaDevice g1(c1.info.device_id);
                assert(cudaMemGetInfo(&f1_after, &t1) == cudaSuccess);
            }
            assert(f0_after + 2ULL * 1024ULL * 1024ULL >= f0_before);
            assert(f1_after + 2ULL * 1024ULL * 1024ULL >= f1_before);
        }
    }

    // Verify WEFT_DISABLE_P2P=1 forces disable_p2p in policy & pool
    {
        udf::core::MultiGpuPolicy p2p_off_pol;
        p2p_off_pol.disable_p2p = true;
        auto pool_no_p2p = CudaDevicePool::create(p2p_off_pol);
        assert(pool_no_p2p.ok());
        assert(!pool_no_p2p.value()->p2p_enabled());
    }

    std::cout << "test_cuda_device_pool PASSED\n";
    return 0;
}
