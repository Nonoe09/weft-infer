#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "udf/core/hetero_planner.hpp"
#include "udf/core/profile_schema.hpp"
#include "udf/core/status.hpp"
#include "udf/core/tensor_layout.hpp"

namespace udf::backends {

/// Pre-quantized INT8 activations split into even/odd indices for zero-shuffle W4A8 SDOT/VNNI.
struct PreparedW4A8Input {
    std::uint32_t batch_size = 0;
    std::uint32_t cols = 0;
    std::uint32_t group_size = 128;
    std::uint32_t groups_per_row = 0;
    std::vector<std::int8_t> q_even;   // [batch_size, cols / 2]
    std::vector<std::int8_t> q_odd;    // [batch_size, cols / 2]
    std::vector<float> scales;         // [batch_size, groups_per_row]
    std::vector<std::int32_t> sum_q_x; // [batch_size, groups_per_row] = sum(q_x in group)

    void reserve_for(std::uint32_t max_batch, std::uint32_t max_cols, std::uint32_t gs) {
        const std::uint32_t gpr = max_cols / gs;
        q_even.reserve(static_cast<std::size_t>(max_batch) * (max_cols / 2));
        q_odd.reserve(static_cast<std::size_t>(max_batch) * (max_cols / 2));
        scales.reserve(static_cast<std::size_t>(max_batch) * gpr);
        sum_q_x.reserve(static_cast<std::size_t>(max_batch) * gpr);
    }
};

/// Portable IEEE-754 binary16 -> binary32 conversion for group-quantized scale factors.
[[nodiscard]] float fp16_bits_to_f32(std::uint16_t h) noexcept;

/// Portable binary32 -> IEEE-754 binary16 conversion for packing/test helpers.
[[nodiscard]] std::uint16_t f32_to_fp16_bits(float v) noexcept;

/// Dynamically quantize FP32 activations [B, K] into group-wise symmetric INT8 W4A8 format.
void prepare_w4a8_activations(const float* x,
                              std::uint32_t batch_size,
                              std::uint32_t cols,
                              std::uint32_t group_size,
                              PreparedW4A8Input& out) noexcept;

/// Scalar W4A32 FP32 reference supporting both Symmetric8 and AWQ AsymmetricPerGroup qzeros.
void group_int4_gemm_ref_f32(const std::uint8_t* packed_w,
                             const std::uint16_t* scales_f16,
                             const std::uint8_t* qzeros,
                             core::QuantZeroMode zero_mode,
                             const float* bias,
                             const float* x,
                             float* y,
                             std::uint32_t batch_size,
                             std::uint32_t rows,
                             std::uint32_t cols,
                             std::uint32_t group_size,
                             std::size_t weight_row_stride_bytes = 0,
                             std::size_t scale_row_stride_elems = 0) noexcept;

/// Scalar W4A8 integer dot-product reference matching the SIMD W4A8 kernels bit-for-bit.
void group_int4_w4a8_gemm_ref_f32(const std::uint8_t* packed_w,
                                  const std::uint16_t* scales_f16,
                                  const std::uint8_t* qzeros,
                                  core::QuantZeroMode zero_mode,
                                  const float* bias,
                                  const PreparedW4A8Input& qx,
                                  float* y,
                                  std::uint32_t rows,
                                  std::uint32_t row_begin,
                                  std::uint32_t row_end,
                                  std::size_t weight_row_stride_bytes = 0,
                                  std::size_t scale_row_stride_elems = 0) noexcept;

/// Dispatch W4A8 SIMD GEMM/GEMV kernel over [row_begin, row_end) using prepared INT8 activations.
const char* group_int4_w4a8_gemm_dispatch(const core::IsaCapabilities& isa,
                                          const std::uint8_t* packed_w,
                                          const std::uint16_t* scales_f16,
                                          const std::uint8_t* qzeros,
                                          core::QuantZeroMode zero_mode,
                                          const float* bias,
                                          const PreparedW4A8Input& qx,
                                          float* y,
                                          std::uint32_t rows,
                                          std::uint32_t row_begin,
                                          std::uint32_t row_end,
                                          std::size_t weight_row_stride_bytes = 0,
                                          std::size_t scale_row_stride_elems = 0) noexcept;

/// Convenience wrapper preparing W4A8 activations and dispatching over [row_begin, row_end).
std::string group_int4_gemm_dispatch_f32(const core::IsaCapabilities& isa,
                                         const std::uint8_t* packed_w,
                                         const std::uint16_t* scales_f16,
                                         const std::uint8_t* qzeros,
                                         core::QuantZeroMode zero_mode,
                                         const float* bias,
                                         const float* x,
                                         float* y,
                                         std::uint32_t batch_size,
                                         std::uint32_t rows,
                                         std::uint32_t cols,
                                         std::uint32_t group_size,
                                         std::uint32_t row_begin,
                                         std::uint32_t row_end,
                                         std::size_t weight_row_stride_bytes = 0,
                                         std::size_t scale_row_stride_elems = 0);

/// Convert `count` IEEE-754 FP16 values into FP32 using SIMD when available.
void fp16_row_to_f32(const std::uint16_t* src, float* dst, std::uint32_t count) noexcept;

/// Scalar reference GEMM/GEMV for [rows, cols] FP16 weights x [batch_size, cols] FP32 activations.
void fp16_weights_f32_gemm_ref(const std::uint16_t* weights_f16,
                               const float* x_f32,
                               float* y_f32,
                               std::uint32_t batch_size,
                               std::uint32_t rows,
                               std::uint32_t cols,
                               std::uint32_t row_begin,
                               std::uint32_t row_end) noexcept;

/// Dispatches vectorized FP16 weights x FP32 activation dot products over [row_begin, row_end).
const char* fp16_weights_f32_gemm_dispatch(const core::IsaCapabilities& isa,
                                           const std::uint16_t* weights_f16,
                                           const float* x_f32,
                                           float* y_f32,
                                           std::uint32_t batch_size,
                                           std::uint32_t rows,
                                           std::uint32_t cols,
                                           std::uint32_t row_begin,
                                           std::uint32_t row_end) noexcept;

/// Precomputes q_sum[num_q_heads], q_pos[num_q_heads * head_dim], q_neg[num_q_heads * head_dim]
/// for algebraic SIMD Mode B bounding-box metadata scoring.
void prepare_mode_b_query_split(const float* q_heads_f32,
                                std::uint32_t num_q_heads,
                                std::uint32_t head_dim,
                                float* out_q_sum,
                                float* out_q_pos,
                                float* out_q_neg) noexcept;

/// Vectorized NEON/AVX2 upper-bound Mode B scoring over contiguous `[layer][uid]` metadata range
/// `[lb_begin, lb_end)`. Writes `out_scores[lb]` for each block in `[lb_begin, lb_end)`.
void score_mode_b_metadata_simd_range(const core::IsaCapabilities& isa,
                                      const std::uint8_t* layer_meta_base,
                                      std::size_t meta_stride_bytes,
                                      std::uint32_t lb_begin,
                                      std::uint32_t lb_end,
                                      const float* q_sum,
                                      const float* q_pos,
                                      const float* q_neg,
                                      std::uint32_t num_q_heads,
                                      std::uint32_t num_kv_heads,
                                      std::uint32_t head_dim,
                                      float* out_scores) noexcept;

/// Cold expert descriptor referencing a single Host RAM ExpertBlobLayout instance.
struct CpuColdSlotSpec {
    std::uint32_t token_idx = 0;
    float weight = 0.0f;
    const std::uint8_t* expert_blob = nullptr;
};

/// Pre-allocated persistent CPU runner for Track A in-place cold MoE expert execution.
/// Uses PersistentTeam with 2 barriers per layer and zero dynamic allocations during step().
class CpuColdExpertRunner {
public:
    CpuColdExpertRunner();
    ~CpuColdExpertRunner();
    CpuColdExpertRunner(const CpuColdExpertRunner&) = delete;
    CpuColdExpertRunner& operator=(const CpuColdExpertRunner&) = delete;

    core::Status initialize(std::uint32_t max_batch_tokens,
                            std::uint32_t hidden_size,
                            std::uint32_t moe_inter_size,
                            std::uint32_t top_k,
                            std::uint32_t group_size,
                            const std::string& profile_path,
                            std::uint32_t threads_override = 0);

    void evaluate_cold_experts_f16(const std::uint16_t* x_norm_f16,
                                   std::uint32_t num_tokens,
                                   const CpuColdSlotSpec* slots,
                                   std::uint32_t num_slots,
                                   const core::ExpertBlobLayout& layout,
                                   std::uint16_t* out_accum_f16) noexcept;

    [[nodiscard]] std::uint32_t active_threads() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace udf::backends
