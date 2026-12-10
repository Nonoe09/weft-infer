#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
#  include <mma.h>
#endif

#include <cstdint>

namespace udf::backends::cuda_kernels {

__global__ void vram_triad_kernel(const float4* __restrict__ a,
                                  const float4* __restrict__ b,
                                  float4* __restrict__ c,
                                  std::size_t n) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n; i += stride) {
        const float4 va = a[i];
        const float4 vb = b[i];
        c[i] = make_float4(va.x + 1.5f * vb.x, va.y + 1.5f * vb.y,
                           va.z + 1.5f * vb.z, va.w + 1.5f * vb.w);
    }
}

__global__ void fp16_wmma_peak_kernel(half* __restrict__ out,
                                          std::uint32_t* __restrict__ used_wmma_out,
                                          std::uint32_t iters) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    const std::uint32_t warp_id =
        (static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *used_wmma_out = 1U;
    }

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> c0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> c1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> c2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> c3;

    wmma::fill_fragment(a0, __float2half(0.01f));
    wmma::fill_fragment(a1, __float2half(-0.01f));
    wmma::fill_fragment(b0, __float2half(0.01f));
    wmma::fill_fragment(b1, __float2half(0.01f));
    wmma::fill_fragment(c0, __float2half(0.0f));
    wmma::fill_fragment(c1, __float2half(0.0f));
    wmma::fill_fragment(c2, __float2half(0.0f));
    wmma::fill_fragment(c3, __float2half(0.0f));

    for (std::uint32_t i = 0; i < iters; ++i) {
        wmma::mma_sync(c0, a0, b0, c0);
        wmma::mma_sync(c1, a0, b1, c1);
        wmma::mma_sync(c2, a1, b0, c2);
        wmma::mma_sync(c3, a1, b1, c3);
    }

    for (int t = 0; t < c0.num_elements; ++t) {
        c0.x[t] = __hadd(c0.x[t], __hadd(c1.x[t], __hadd(c2.x[t], c3.x[t])));
    }
    wmma::store_matrix_sync(out + static_cast<std::size_t>(warp_id) * 256U, c0, 16U,
                            wmma::mem_row_major);
#else
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *used_wmma_out = 0U;
    }
    half2 a0 = __float2half2_rn(1.0001f);
    half2 a1 = __float2half2_rn(0.9999f);
    const half2 mul_c = __float2half2_rn(1.00001f);
    const half2 add_c = __float2half2_rn(0.00001f);
    for (std::uint32_t i = 0; i < iters; ++i) {
        a0 = __hfma2(a0, mul_c, add_c);
        a1 = __hfma2(a1, mul_c, add_c);
        a0 = __hfma2(a0, mul_c, add_c);
        a1 = __hfma2(a1, mul_c, add_c);
    }
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    reinterpret_cast<half2*>(out)[idx] = __hadd2(a0, a1);
#endif
}

__global__ void int4_dp4a_expert_kernel(const std::uint8_t* __restrict__ packed_w,
                                        const half* __restrict__ scales,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        std::uint32_t batch_size,
                                        std::uint32_t rows,
                                        std::uint32_t cols,
                                        std::uint32_t group_size) {
    const std::uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const std::uint32_t b = blockIdx.y;
    if (row >= rows || b >= batch_size) {
        return;
    }

    const std::uint32_t lane = threadIdx.x;
    const std::uint32_t packed_cols = cols / 2;
    const std::uint32_t groups_per_row = cols / group_size;
    const std::uint8_t* w_row = packed_w + static_cast<std::size_t>(row) * packed_cols;
    const half* s_row = scales + static_cast<std::size_t>(row) * groups_per_row;
    const float* x_row = x + static_cast<std::size_t>(b) * cols;

    float acc = 0.0f;
    for (std::uint32_t k = lane * 2; k < cols; k += blockDim.x * 2) {
        const std::uint8_t byte = w_row[k / 2];
        const float s = __half2float(s_row[k / group_size]);
        const float w0 = static_cast<float>(static_cast<int>(byte & 0x0FU) - 8) * s;
        const float w1 = static_cast<float>(static_cast<int>(byte >> 4) - 8) * s;
        acc += w0 * x_row[k] + w1 * x_row[k + 1];
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0) {
        y[static_cast<std::size_t>(b) * rows + row] = acc;
    }
}

void launch_vram_triad(const void* a, const void* b, void* c,
                       std::size_t float4_count, cudaStream_t stream) {
    constexpr int threads = 256;
    const int blocks = static_cast<int>((float4_count + threads - 1) / threads);
    const int clamped_blocks = blocks > 4096 ? 4096 : (blocks < 1 ? 1 : blocks);
    vram_triad_kernel<<<clamped_blocks, threads, 0, stream>>>(
        static_cast<const float4*>(a), static_cast<const float4*>(b),
        static_cast<float4*>(c), float4_count);
}

void launch_fp16_wmma_peak(void* out,
                           std::uint32_t* used_wmma_out,
                           std::uint32_t total_warps,
                           std::uint32_t iters,
                           cudaStream_t stream) {
    constexpr int threads = 256; // 8 warps per block
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>((total_warps + warps_per_block - 1) / warps_per_block);
    fp16_wmma_peak_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<half*>(out), used_wmma_out, iters);
}

void launch_int4_expert_gemm(const std::uint8_t* packed_w, const void* scales_f16,
                             const float* x, float* y,
                             std::uint32_t batch_size, std::uint32_t rows,
                             std::uint32_t cols, std::uint32_t group_size,
                             cudaStream_t stream) {
    dim3 block(32, 4);
    dim3 grid((rows + block.y - 1) / block.y, batch_size);
    int4_dp4a_expert_kernel<<<grid, block, 0, stream>>>(
        packed_w, static_cast<const half*>(scales_f16), x, y,
        batch_size, rows, cols, group_size);
}

} // namespace udf::backends::cuda_kernels
