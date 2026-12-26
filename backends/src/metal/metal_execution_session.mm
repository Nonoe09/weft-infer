#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../cpu/cpu_thread_team.hpp"
#include "metal_kernels_embedded.hpp"
#include "udf/backends/speculative_distribution.hpp"
#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/backends/kv_tier_helper.hpp"
#include "udf/core/execution_spec.hpp"
#include "udf/core/paged_kv_layout.hpp"
#include "udf/core/recurrent_state.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/gguf_quant.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/core/scratchpad.hpp"
#include "udf/core/vram_arena.hpp"
#include "udf/pal/sys_probe.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace udf::backends {

namespace {
// Mirrors Int8CodecParams in metal_kernels.metal.
struct Int8CodecParams {
    std::uint32_t rows;
    std::uint32_t hidden;
    std::uint32_t pad0;
    std::uint32_t pad1;
};
}  // namespace

namespace {

// Must mirror backends/src/metal/metal_kernels.metal constant structs byte-for-byte.
struct EmbedParams {
    std::uint32_t num_tokens;
    std::uint32_t hidden_size;
    std::uint32_t vocab_size;
    std::uint32_t pad0;
};

struct RmsNormParams {
    std::uint32_t rows;
    std::uint32_t hidden_size;
    float eps;
    std::uint32_t mode;
};

struct QuantLinearParams {
    std::uint32_t in_features;
    std::uint32_t out_features;
    std::uint32_t group_size;
    std::uint32_t num_groups;
    std::uint32_t batch_rows;
    std::uint32_t asymmetric;
    std::uint32_t has_bias;
    std::uint32_t k_packs;
};

struct MoeQuantLinearParams {
    std::uint32_t in_features;
    std::uint32_t out_features;
    std::uint32_t group_size;
    std::uint32_t num_groups;
    std::uint32_t total_slots;
    std::uint32_t top_k;
    std::uint32_t asymmetric;
    std::uint32_t has_bias;
    std::uint32_t k_packs;
    std::uint32_t x_per_slot;
    std::uint32_t w_stride_words;
    std::uint32_t sz_stride_elems;
};

struct QkNormRopeParams {
    std::uint32_t num_tokens;
    std::uint32_t num_q_heads;
    std::uint32_t num_kv_heads;
    std::uint32_t head_dim;
    std::uint32_t block_size;
    std::uint32_t max_blocks_per_seq;
    std::uint32_t has_q_norm;
    std::uint32_t has_k_norm;
    float rope_theta;
    float rms_eps;
    std::uint32_t arena_v_half_elems;
    std::uint32_t use_arena_kv;
    std::uint32_t has_inv_freq;
};

struct QkMropeParams {
    std::uint32_t num_tokens;
    std::uint32_t num_q_heads;
    std::uint32_t num_kv_heads;
    std::uint32_t head_dim;
    std::uint32_t block_size;
    std::uint32_t max_blocks_per_seq;
    std::uint32_t has_q_norm;
    std::uint32_t has_k_norm;
    float rope_theta;
    float rms_eps;
    std::uint32_t arena_v_half_elems;
    std::uint32_t use_arena_kv;
    std::uint32_t has_inv_freq;
    std::uint32_t mrope_s0;
    std::uint32_t mrope_s1;
    std::uint32_t pad0;
};

struct PagedAttnParams {
    std::uint32_t num_tokens;
    std::uint32_t num_q_heads;
    std::uint32_t num_kv_heads;
    std::uint32_t head_dim;
    std::uint32_t block_size;
    std::uint32_t max_blocks_per_seq;
    float inv_sqrt_d;
    std::uint32_t arena_v_half_elems;
    std::uint32_t use_arena_kv;
    std::uint32_t pad0;
};

struct ElementwiseParams {
    std::uint32_t count;
    std::uint32_t hidden_size;
    std::uint32_t top_k;
    std::uint32_t num_experts;
    std::uint32_t norm_topk_prob;
    std::uint32_t pad0;
    std::uint32_t pad1;
    std::uint32_t pad2;
};

struct LmHeadParams {
    std::uint32_t vocab_size;
    std::uint32_t hidden_size;
    std::uint32_t num_seqs;
    std::uint32_t pad0;
};

struct GgufLinearParams {
    std::uint32_t in_features;
    std::uint32_t out_features;
    std::uint32_t batch_rows;
    std::uint32_t type;
    std::uint32_t has_bias;
    std::uint32_t row_stride_bytes;
    std::uint32_t block_elems;
    std::uint32_t block_bytes;
};

struct GgufLmHeadParams {
    std::uint32_t vocab_size;
    std::uint32_t hidden_size;
    std::uint32_t num_seqs;
    std::uint32_t type;
    std::uint32_t row_stride_bytes;
    std::uint32_t block_elems;
    std::uint32_t block_bytes;
    std::uint32_t pad0;
};

struct GgufEmbedParams {
    std::uint32_t num_tokens;
    std::uint32_t hidden_size;
    std::uint32_t vocab_size;
    std::uint32_t type;
    std::uint32_t row_stride_bytes;
    std::uint32_t block_elems;
    std::uint32_t block_bytes;
    std::uint32_t pad0;
};

struct SampleCandidate {
    float val;
    std::int32_t idx;
};

struct SampleParams {
    std::uint32_t vocab_size;
    std::uint32_t num_stages;
    std::uint32_t top_k;
    std::uint32_t seq_idx;
    float inv_temp;
    float top_p;
    float rep_penalty;
    std::uint32_t history_len;
};

struct SpecParams {
    std::uint32_t vocab, padded, history_len, top_k;
    float inv_temp, top_p, rep_penalty;
    std::uint32_t greedy, sort_width, sort_stride, proposed, mode;
};
struct GreedyVerifyParams {
    std::uint32_t vocab, row_stride, rows, stages;
    std::uint32_t history_len, draft_count;
    float rep_penalty;
    std::uint32_t pad;
};
struct SpecResult {
    std::uint64_t rng;
    std::int32_t token;
    std::uint32_t accepted;
    float probability;
};

struct GdnConv1dParams {
    std::uint64_t seq_state_stride;
    std::uint64_t layer_conv_off;
    std::uint32_t num_seqs;
    std::uint32_t seq_len;
    std::uint32_t conv_channels;
    std::uint32_t conv_k;
};

struct GdnRecurrenceParams {
    std::uint64_t seq_state_stride;
    std::uint64_t layer_ssm_off;
    std::uint32_t num_seqs;
    std::uint32_t seq_len;
    std::uint32_t num_k_heads;
    std::uint32_t num_v_heads;
    std::uint32_t v_dim;
    float rms_eps;
};

struct GdnGatedNormParams {
    std::uint32_t num_tokens;
    std::uint32_t num_v_heads;
    std::uint32_t v_dim;
    float rms_eps;
};

struct GdnQGateParams {
    std::uint32_t num_tokens;
    std::uint32_t num_q_heads;
    std::uint32_t head_dim;
    std::uint32_t count;
};

struct QkNormPartialRopeParams {
    std::uint32_t num_tokens;
    std::uint32_t num_q_heads;
    std::uint32_t num_kv_heads;
    std::uint32_t head_dim;
    std::uint32_t rotary_dim;
    std::uint32_t block_size;
    std::uint32_t max_blocks_per_seq;
    std::uint32_t has_q_norm;
    std::uint32_t has_k_norm;
    std::uint32_t use_arena_kv;
    std::uint32_t arena_v_half_elems;
    std::uint32_t has_inv_freq;
    float rope_theta;
    float rms_eps;
};

std::uint16_t f32_to_fp16(float v) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 127;
    const std::uint32_t mant = bits & 0x007FFFFFU;
    if (exp == 128) {
        return static_cast<std::uint16_t>(sign | 0x7C00U | (mant ? 1U : 0U));
    }
    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | 0x7BFFU);
    }
    if (exp < -24) {
        return sign;
    }
    if (exp < -14) {
        const std::uint32_t m = mant | 0x00800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp + 13);
        return static_cast<std::uint16_t>(sign | (m >> shift));
    }
    const std::uint16_t h_exp = static_cast<std::uint16_t>((exp + 15) << 10);
    const std::uint16_t h_mant = static_cast<std::uint16_t>((mant + 0x00001000U) >> 13);
    return static_cast<std::uint16_t>(sign | h_exp | (h_mant & 0x03FFU));
}

float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;
    std::uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            std::uint32_t m = mant;
            std::int32_t e = -14;
            while ((m & 0x0400U) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            f_bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000U | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

float bf16_to_f32(std::uint16_t b) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

bool read_text_small(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    ifs.seekg(0, std::ios::end);
    const auto sz = ifs.tellg();
    if (sz <= 0 || sz > 16 * 1024 * 1024) {
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<std::size_t>(sz));
    ifs.read(out.data(), sz);
    return static_cast<bool>(ifs);
}

std::uint64_t parse_u64_json_field(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    const std::size_t pos = json.find(needle);
    if (pos == std::string_view::npos) {
        return 0;
    }
    std::size_t cur = json.find(':', pos + needle.size());
    if (cur == std::string_view::npos) {
        return 0;
    }
    ++cur;
    while (cur < json.size() && std::isspace(static_cast<unsigned char>(json[cur]))) {
        ++cur;
    }
    if (cur >= json.size() || !std::isdigit(static_cast<unsigned char>(json[cur]))) {
        return 0;
    }
    return static_cast<std::uint64_t>(
        std::strtoull(std::string(json.substr(cur, 24)).c_str(), nullptr, 10));
}

std::uint64_t resolve_wired_budget_bytes(id<MTLDevice> dev, const std::string& profile_path) {
    const std::uint64_t phys_ram =
        static_cast<std::uint64_t>(NSProcessInfo.processInfo.physicalMemory);
    const std::uint64_t rec_ws = dev ? static_cast<std::uint64_t>(dev.recommendedMaxWorkingSetSize) : 0;
    const std::uint64_t safe_fallback = (phys_ram * 67ULL) / 100ULL;
    const std::uint64_t hard_cap = (phys_ram * 85ULL) / 100ULL;
    std::uint64_t hw_limit = (rec_ws > 0) ? std::min(rec_ws, hard_cap) : safe_fallback;

    std::string txt;
    bool loaded = false;
    if (!profile_path.empty()) {
        loaded = read_text_small(profile_path, txt);
    } else {
        if (const char* env_p = std::getenv("UDF_PROFILE_PATH"); env_p && env_p[0] != '\0') {
            loaded = read_text_small(env_p, txt);
        }
        if (!loaded) loaded = read_text_small("profile.json", txt);
        if (!loaded) loaded = read_text_small("build/profile.json", txt);
    }
    if (loaded) {
        const std::uint64_t prof_limit = parse_u64_json_field(txt, "unified_wired_limit_bytes");
        if (prof_limit > 0) {
            hw_limit = std::min(hw_limit, prof_limit);
        }
    }
    return hw_limit;
}

core::Status unpack_gptq_qzeros_to_rowmajor(const std::int32_t* qzeros,
                                            std::uint32_t num_groups,
                                            std::uint32_t out_features,
                                            std::uint8_t* dst_qzeros,
                                            std::size_t dst_row_stride_elems) {
    if (!qzeros || !dst_qzeros || (out_features % 8) != 0 || dst_row_stride_elems < num_groups) {
        return core::Status::InvalidArgument("Invalid GPTQ qzeros dimensions");
    }
    const std::uint32_t n_packs = out_features / 8;
    for (std::uint32_t g = 0; g < num_groups; ++g) {
        for (std::uint32_t nb = 0; nb < n_packs; ++nb) {
            const std::uint32_t word =
                static_cast<std::uint32_t>(qzeros[static_cast<std::size_t>(g) * n_packs + nb]);
            for (std::uint32_t c = 0; c < 8; ++c) {
                const std::uint8_t zp =
                    static_cast<std::uint8_t>(((word >> (c * 4U)) & 0x0FU) + 1U);
                const std::uint32_t row = nb * 8 + c;
                dst_qzeros[static_cast<std::size_t>(row) * dst_row_stride_elems + g] = zp;
            }
        }
    }
    return core::Status::Ok();
}

std::size_t align_up(std::size_t v, std::size_t a) noexcept {
    return ((v + a - 1) / a) * a;
}

struct MetalQuantLinearWeight {
    std::uint32_t in_features = 0;
    std::uint32_t out_features = 0;
    std::uint32_t group_size = 128;
    core::QuantZeroMode zero_mode = core::QuantZeroMode::Symmetric8;
    bool has_bias = false;

    id<MTLBuffer> w_u32 = nil;
    NSUInteger w_off = 0;
    id<MTLBuffer> scales_f16 = nil;
    NSUInteger scales_off = 0;
    id<MTLBuffer> qzeros_u8 = nil;
    NSUInteger qzeros_off = 0;
    id<MTLBuffer> bias_f32 = nil;
    NSUInteger bias_off = 0;

    // Populated for expert projections so MoE grouped forward can dispatch indirectly in 1 call.
    std::uint32_t w_stride_words = 0;
    std::uint32_t sz_stride_elems = 0;
};

struct MetalGgufLinearWeight {
    core::GgmlType type = core::GgmlType::F16;
    std::uint32_t in_features = 0;
    std::uint32_t out_features = 0;
    std::uint32_t block_elems = 1;
    std::uint32_t block_bytes = 2;
    std::size_t row_stride_bytes = 0;
    bool has_bias = false;
    id<MTLBuffer> w = nil;
    NSUInteger w_off = 0;
    id<MTLBuffer> bias_f32 = nil;
    NSUInteger bias_off = 0;
};

struct MetalGgufTensor {
    core::GgmlType type = core::GgmlType::F16;
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    std::uint32_t block_elems = 1;
    std::uint32_t block_bytes = 2;
    std::size_t row_stride_bytes = 0;
    id<MTLBuffer> buf = nil;
    NSUInteger off = 0;
};

struct MetalBufferRef {
    id<MTLBuffer> buf = nil;
    NSUInteger offset = 0;
    NSUInteger length = 0;
};

struct StepMetaLayout {
    NSUInteger token_ids_off = 0;
    NSUInteger positions_off = 0;
    NSUInteger positions_t_off = 0;
    NSUInteger positions_h_off = 0;
    NSUInteger positions_w_off = 0;
    NSUInteger token_seq_slots_off = 0;
    NSUInteger last_token_indices_off = 0;
    NSUInteger block_table_off = 0;
    NSUInteger seq_lens_off = 0;
    NSUInteger out_tokens_off = 0;
    NSUInteger rng_states_off = 0;
    NSUInteger rep_history_off = 0;
    NSUInteger rep_history_cap_ints = 0;
    NSUInteger arena_kv_off256_off = 0;
    NSUInteger compact_block_table_off = 0;
    NSUInteger compact_seq_lens_off = 0;
    NSUInteger total_bytes = 0;
};

class MetalExecutionSession final : public IExecutionSession {
public:
    explicit MetalExecutionSession(const MetalSessionOptions& opts) : opts_(opts) {
        @autoreleasepool {
            dev_ = MTLCreateSystemDefaultDevice();
            if (!dev_) {
                init_error_ = "Metal device unavailable in current context";
                return;
            }
            wired_budget_bytes_ = resolve_wired_budget_bytes(dev_, opts_.profile_path);
            if (opts_.vram_budget_bytes > 0 && wired_budget_bytes_ > 0) {
                wired_budget_bytes_ = std::min(wired_budget_bytes_, opts_.vram_budget_bytes);
            } else if (opts_.vram_budget_bytes > 0) {
                wired_budget_bytes_ = opts_.vram_budget_bytes;
            }
            queue_ = [dev_ newCommandQueue];
            if (!queue_) {
                init_error_ = "Failed to create MTLCommandQueue";
                return;
            }
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:detail::kMetalKernelsSource];
            lib_ = [dev_ newLibraryWithSource:src options:nil error:&err];
            if (!lib_) {
                init_error_ = "Failed to compile Metal kernels";
                if (err) {
                    init_error_ += std::string(": ") + err.localizedDescription.UTF8String;
                }
                return;
            }

            auto make_pso = [&](NSString* fn_name,
                                __strong id<MTLComputePipelineState>& out_pso) -> bool {
                id<MTLFunction> fn = [lib_ newFunctionWithName:fn_name];
                if (!fn) {
                    init_error_ =
                        std::string("Missing Metal kernel function: ") + fn_name.UTF8String;
                    return false;
                }
                NSError* pso_err = nil;
                out_pso = [dev_ newComputePipelineStateWithFunction:fn error:&pso_err];
                if (!out_pso) {
                    init_error_ = std::string("Pipeline build failed for ") + fn_name.UTF8String;
                    if (pso_err) {
                        init_error_ += std::string(": ") + pso_err.localizedDescription.UTF8String;
                    }
                    return false;
                }
                return true;
            };

            const bool ok =
                make_pso(@"udf_embed_tokens_f16", pso_embed_tokens_) &&
                make_pso(@"udf_rmsnorm_residual_f16", pso_rmsnorm_residual_) &&
                make_pso(@"udf_quantize_int8_per_token", pso_quantize_int8_) &&
                make_pso(@"udf_dequantize_int8_per_token", pso_dequantize_int8_) &&
                make_pso(@"udf_linear_w4a16_decode_m1", pso_linear_w4a16_m1_) &&
                make_pso(@"udf_linear_w4a16_decode_mb", pso_linear_w4a16_mb_) &&
                make_pso(@"udf_linear_w4a16_prefill", pso_linear_w4a16_prefill_) &&
                make_pso(@"udf_qk_norm_rope_append_kv_f16", pso_qk_norm_rope_append_kv_) &&
                make_pso(@"udf_qk_norm_rope_append_kv_k8v4_f16", pso_qk_norm_rope_k8v4_) &&
                make_pso(@"udf_qk_norm_rope_append_kv_q4_f16", pso_qk_norm_rope_q4_) &&
                make_pso(@"udf_qk_norm_rope_append_kv_mrope_f16", pso_qk_norm_rope_mrope_) &&
                make_pso(@"udf_paged_attention_f16", pso_paged_attention_) &&
                make_pso(@"udf_paged_attention_k8v4_f16", pso_paged_attention_k8v4_) &&
                make_pso(@"udf_paged_attention_q4_f16", pso_paged_attention_q4_) &&
                make_pso(@"udf_swiglu_f16", pso_swiglu_) &&
                make_pso(@"udf_add_residual_f16", pso_add_residual_) &&
                make_pso(@"udf_gather_rows_f16", pso_gather_rows_) &&
                make_pso(@"udf_moe_router_topk_f16", pso_moe_router_topk_) &&
                make_pso(@"udf_moe_linear_indirect_f16", pso_moe_linear_indirect_) &&
                make_pso(@"udf_moe_weighted_reduce_f16", pso_moe_weighted_reduce_) &&
                make_pso(@"udf_moe_shared_gate_combine_f16", pso_moe_shared_gate_combine_) &&
                make_pso(@"udf_lm_head_fp16_metal", pso_lm_head_) &&
                make_pso(@"udf_linear_gguf", pso_linear_gguf_) &&
                make_pso(@"udf_lm_head_gguf", pso_lm_head_gguf_) &&
                make_pso(@"udf_embed_gguf", pso_embed_gguf_) &&
                make_pso(@"udf_apply_rep_penalty_f32", pso_apply_rep_penalty_) &&
                make_pso(@"udf_sample_greedy_stage1_f32", pso_sample_greedy_s1_) &&
                make_pso(@"udf_sample_greedy_stage2_f32", pso_sample_greedy_s2_) &&
                make_pso(@"udf_sample_topk_stage1_f32", pso_sample_topk_s1_) &&
                make_pso(@"udf_sample_topk_topp_stage2_f32", pso_sample_topk_topp_s2_) &&
                make_pso(@"udf_spec_prepare", pso_spec_prepare_) &&
                make_pso(@"udf_spec_sort", pso_spec_sort_) &&
                make_pso(@"udf_spec_distribution", pso_spec_distribution_) &&
                make_pso(@"udf_spec_greedy_stats_best", pso_spec_greedy_best_) &&
                make_pso(@"udf_spec_greedy_stats_max", pso_spec_greedy_max_) &&
                make_pso(@"udf_spec_greedy_stats_sum", pso_spec_greedy_sum_) &&
                make_pso(@"udf_spec_greedy_stats_final", pso_spec_greedy_final_) &&
                make_pso(@"udf_spec_decide", pso_spec_decide_) &&
                make_pso(@"udf_spec_greedy_verify_stage1", pso_spec_greedy_s1_) &&
                make_pso(@"udf_spec_greedy_verify_stage2", pso_spec_greedy_s2_) &&
                make_pso(@"udf_gdn_conv1d_silu_f16", pso_gdn_conv1d_silu_) &&
                make_pso(@"udf_gdn_recurrence_vtile32_k128", pso_gdn_recurrence_k128_) &&
                make_pso(@"udf_gdn_recurrence_vtile32_k64", pso_gdn_recurrence_k64_) &&
                make_pso(@"udf_gdn_gated_rmsnorm_f16", pso_gdn_gated_rmsnorm_) &&
                make_pso(@"udf_gdn_deinterleave_q_gate_f16", pso_gdn_deinterleave_q_gate_) &&
                make_pso(@"udf_apply_attn_output_gate_f16", pso_apply_attn_output_gate_) &&
                make_pso(@"udf_qk_norm_partial_imrope_append_kv_f16", pso_qk_norm_partial_imrope_);
            if (!ok) {
                return;
            }
            dummy_buf_ = [dev_ newBufferWithLength:64 options:MTLResourceStorageModeShared];
        }
    }

    ~MetalExecutionSession() override { abort_active_command_buffer(); }

    std::string backend_name() const override { return "metal"; }
    std::uint64_t wired_budget_bytes() const noexcept override { return wired_budget_bytes_; }
    ArenaTelemetry arena_telemetry() const noexcept override {
        const auto s = arena_.stats();
        ArenaTelemetry t;
        t.page_bytes = s.page_bytes;
        t.total_pages = s.total_pages;
        t.budget_total_pages = budget_plan_.budget_total_pages;
        t.kv_blocks_per_page = s.kv_blocks_per_page;
        t.kv_slab_pages = s.kv_slab_pages;
        t.peak_kv_slab_pages = s.peak_kv_slab_pages;
        t.active_kv_blocks = s.active_kv_blocks;
        t.peak_kv_blocks = s.peak_active_kv_blocks;
        t.hot_expert_capacity_slots = budget_plan_.hot_expert_capacity_slots;
        tiered_kv_.fill_telemetry(t);
        return t;
    }
    std::uint64_t allocated_device_bytes() const noexcept override { return allocated_bytes_; }
    std::size_t activation_elem_bytes() const noexcept override { return sizeof(std::uint16_t); }
    bool manages_own_kv_pool() const noexcept override { return true; }

    core::Status swap_out_kv_blocks(std::uint32_t seq_slot,
                                    std::uint32_t start_block,
                                    std::uint32_t end_block) override {
        if (!tiered_kv_.active) {
            return core::Status::NotSupported("Metal KV tiering not active");
        }
        if (seq_slot >= tiered_kv_.cfg.max_seqs || end_block > tiered_kv_.cfg.max_blocks_per_seq) {
            return core::Status::InvalidArgument("Invalid swap_out_kv_blocks range");
        }
        const std::size_t row =
            static_cast<std::size_t>(seq_slot) * tiered_kv_.cfg.max_blocks_per_seq;
        for (std::uint32_t lb = start_block; lb < end_block; ++lb) {
            const std::int32_t phys = tiered_kv_.logical_to_phys[row + lb];
            if (phys < 0) {
                continue;
            }
            if (auto st = offload_phys_block_to_kv_tier(seq_slot, lb, phys); !st.ok()) {
                return st;
            }
            free_phys_block_arena_handles(phys);
            tiered_kv_.logical_to_phys[row + lb] = -1;
            tiered_kv_.append_block_table[row + lb] = -1;
            tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] = phys;
        }
        return core::Status::Ok();
    }

    core::Status prepare_runtime(const core::ModelConfig& cfg, std::uint32_t max_batch_tokens) {
        cfg_ = cfg;
        handles_ = core::ModelWeightHandles{};
        handles_.layers.resize(cfg.num_hidden_layers);
        stats_ = WeightMemoryStats{};

        const std::uint32_t max_seqs = std::max<std::uint32_t>(2U, opts_.max_seqs);
        const std::uint32_t row_capacity = std::max<std::uint32_t>(8U, max_seqs);
        const std::uint32_t token_capacity = std::max<std::uint32_t>(8U, max_batch_tokens);
        const std::uint32_t max_seq_len = std::max<std::uint32_t>(
            max_batch_tokens + 16U, std::max<std::uint32_t>(128U, opts_.max_seq_len));

        // 1. Pre-plan scratchpad, KV pool, and step metadata shared Metal buffers.
        exec_spec_ = core::make_default_execution_spec(cfg);
        auto sp_res = core::ActivationScratchpadPlan::build(
            cfg, token_capacity, row_capacity, sizeof(std::uint16_t));
        if (!sp_res.ok()) {
            return sp_res.status();
        }
        scratch_plan_ = sp_res.value();

        if (exec_spec_.num_linear_recurrent_layers() > 0U) {
            auto lay_res = core::RecurrentStateLayout::from_execution_spec(
                exec_spec_, core::RecurrentStateLayout::kDefaultAlignmentBytes);
            if (!lay_res.ok()) {
                return lay_res.status();
            }
            recurrent_layout_ = std::move(lay_res.value());
            recurrent_max_concurrency_ = max_seqs;
            recurrent_state_seq_stride_floats_ =
                static_cast<std::size_t>(recurrent_layout_.total_bytes_per_seq / sizeof(float));
            const std::size_t pool_bytes =
                static_cast<std::size_t>(recurrent_layout_.total_pool_bytes(max_seqs));
            recurrent_state_pool_buf_ = alloc_shared_buffer(pool_bytes);
            if (!recurrent_state_pool_buf_) {
                return core::Status::NotSupported("RecurrentStatePool exceeds Metal budget");
            }
            std::memset(recurrent_state_pool_buf_.contents, 0, pool_bytes);

            std::uint32_t max_conv_c = 1U, max_z_dim = 1U, max_v_heads = 1U;
            for (const auto& ls : exec_spec_.layers) {
                if (ls.attn_kind == core::LayerAttnKind::LinearRecurrent) {
                    max_conv_c = std::max(max_conv_c, ls.conv_channels);
                    max_z_dim = std::max(max_z_dim, ls.ssm_num_v_heads * ls.ssm_v_head_dim);
                    max_v_heads = std::max(max_v_heads, ls.ssm_num_v_heads);
                }
            }
            const std::size_t max_tok = token_capacity;
            gdn_qkv_buf_ = alloc_shared_buffer(max_tok * max_conv_c * sizeof(std::uint16_t));
            gdn_qkv_conv_buf_ = alloc_shared_buffer(max_tok * max_conv_c * sizeof(float));
            gdn_z_buf_ = alloc_shared_buffer(max_tok * max_z_dim * sizeof(std::uint16_t));
            gdn_alpha_buf_ = alloc_shared_buffer(max_tok * max_v_heads * sizeof(std::uint16_t));
            gdn_beta_buf_ = alloc_shared_buffer(max_tok * max_v_heads * sizeof(std::uint16_t));
            gdn_attn_out_buf_ = alloc_shared_buffer(max_tok * max_z_dim * sizeof(float));
            gdn_gated_out_buf_ = alloc_shared_buffer(max_tok * max_z_dim * sizeof(std::uint16_t));
            const std::size_t q_dim_max =
                static_cast<std::size_t>(cfg.num_attention_heads) * cfg.head_dim;
            attn_gate_buf_ = alloc_shared_buffer(max_tok * q_dim_max * sizeof(std::uint16_t));
            gdn_q_full_buf_ = alloc_shared_buffer(max_tok * 2ULL * q_dim_max * sizeof(std::uint16_t));
            if (!gdn_qkv_buf_ || !gdn_qkv_conv_buf_ || !gdn_z_buf_ || !gdn_alpha_buf_ ||
                !gdn_beta_buf_ || !gdn_attn_out_buf_ || !gdn_gated_out_buf_ ||
                !attn_gate_buf_ || !gdn_q_full_buf_) {
                return core::Status::NotSupported("GDN scratch buffers exceed Metal budget");
            }
        }

        if (opts_.kv_quant == core::KvCacheQuant::Q8_0) {
            return core::Status::NotSupported("Q8_0 KV cache requires the CUDA backend");
        }
        auto kv_res =
            core::PagedKvPoolPlan::build(cfg, max_seq_len, max_seqs, 0, sizeof(std::uint16_t),
                                         opts_.kv_quant);
        if (!kv_res.ok()) {
            return kv_res.status();
        }
        kv_plan_ = kv_res.value();

        @autoreleasepool {
            scratch_buf_ = alloc_shared_buffer(scratch_plan_.total_bytes);
            if (!scratch_buf_) {
                return core::Status::NotSupported("Scratchpad exceeds --vram-budget / wired limit");
            }

            // INT8 wire staging: [u16 scale][int8 x hidden] per row.
            int8_wire_buf_ = alloc_shared_buffer(
                static_cast<std::size_t>(max_batch_tokens) * (cfg.hidden_size + 2U));
            if (!int8_wire_buf_) {
                return core::Status::NotSupported("INT8 wire staging exceeds wired limit");
            }

            // Build fixed-offset metadata buffer for integer indices, block_table, RNG, history.
            NSUInteger cur = 0;
            meta_layout_ = StepMetaLayout{};
            auto alloc_meta = [&](std::size_t bytes) -> NSUInteger {
                const NSUInteger off = static_cast<NSUInteger>(align_up(cur, 256));
                cur = off + static_cast<NSUInteger>(std::max<std::size_t>(bytes, 16));
                return off;
            };
            meta_layout_.token_ids_off = alloc_meta(token_capacity * sizeof(std::int32_t));
            meta_layout_.positions_off = alloc_meta(token_capacity * sizeof(std::int32_t));
            meta_layout_.positions_t_off = alloc_meta(token_capacity * sizeof(std::int32_t));
            meta_layout_.positions_h_off = alloc_meta(token_capacity * sizeof(std::int32_t));
            meta_layout_.positions_w_off = alloc_meta(token_capacity * sizeof(std::int32_t));
            meta_layout_.token_seq_slots_off = alloc_meta(token_capacity * sizeof(std::int32_t));
            meta_layout_.last_token_indices_off = alloc_meta(row_capacity * sizeof(std::int32_t));
            meta_layout_.block_table_off =
                alloc_meta(static_cast<std::size_t>(max_seqs) * kv_plan_.max_blocks_per_seq *
                           sizeof(std::int32_t));
            meta_layout_.seq_lens_off = alloc_meta(row_capacity * sizeof(std::int32_t));
            meta_layout_.out_tokens_off = alloc_meta(row_capacity * sizeof(std::int32_t));
            meta_layout_.rng_states_off = alloc_meta(row_capacity * sizeof(std::uint64_t));
            meta_layout_.rep_history_cap_ints = static_cast<NSUInteger>(max_seq_len + 64U);
            meta_layout_.rep_history_off =
                alloc_meta(static_cast<std::size_t>(row_capacity) * meta_layout_.rep_history_cap_ints * sizeof(std::int32_t));
            const std::uint32_t meta_stage_extra =
                2U * std::min(kv_plan_.max_blocks_per_seq,
                              std::max<std::uint32_t>(opts_.kv_tier.kv_sparse_topk, 256U));
            meta_layout_.arena_kv_off256_off =
                alloc_meta(static_cast<std::size_t>(cfg.num_hidden_layers) *
                           (kv_plan_.num_blocks + meta_stage_extra) * sizeof(std::uint32_t));
            const std::uint32_t compact_bt_stride = std::max(
                kv_plan_.max_blocks_per_seq,
                opts_.kv_tier.sink_blocks + opts_.kv_tier.recent_window_blocks +
                    std::min(kv_plan_.max_blocks_per_seq,
                             std::max<std::uint32_t>(opts_.kv_tier.kv_sparse_topk, 256U)) +
                    4U);
            meta_layout_.compact_block_table_off =
                alloc_meta(static_cast<std::size_t>(cfg.num_hidden_layers) * max_seqs *
                           compact_bt_stride * sizeof(std::int32_t));
            meta_layout_.compact_seq_lens_off =
                alloc_meta(static_cast<std::size_t>(cfg.num_hidden_layers) * max_seqs *
                           sizeof(std::int32_t));
            meta_layout_.total_bytes = static_cast<NSUInteger>(align_up(cur, 256));

            step_meta_buf_ = alloc_shared_buffer(meta_layout_.total_bytes);
            // Worst-case Stage-1 sample reduction buffer: 64 TGs * 128 top-k * sizeof(SampleCandidate).
            sample_stage_buf_ = alloc_shared_buffer(64ULL * 128ULL * sizeof(SampleCandidate));
            if (!step_meta_buf_ || !sample_stage_buf_) {
                return core::Status::NotSupported("Metal step metadata exceeds wired budget");
            }

            spec_padded_vocab_ = 1U;
            while (spec_padded_vocab_ < cfg.vocab_size) spec_padded_vocab_ <<= 1U;
            spec_work_ = alloc_shared_buffer(static_cast<std::size_t>(spec_padded_vocab_) * sizeof(SampleCandidate));
            // Greedy confidence reduction tree: one partial per 1024-token chunk (+2).
            spec_partials_ = alloc_shared_buffer(
                static_cast<std::size_t>((spec_padded_vocab_ + 1023U) / 1024U + 2U) *
                sizeof(SampleCandidate));
            spec_result_ = alloc_shared_buffer(sizeof(SpecResult));
            if (!spec_work_ || !spec_partials_ || !spec_result_)
                return core::Status::NotSupported("Metal speculative workspace exceeds wired budget");
            for (std::uint32_t i = 0; i < spec_buffers_.size(); ++i) {
                spec_buffers_[i] = alloc_shared_buffer(static_cast<std::size_t>(cfg.vocab_size) * sizeof(float));
                if (!spec_buffers_[i]) return core::Status::NotSupported("Metal speculative snapshots exceed wired budget");
                if (i < spec_distributions_.size()) spec_distributions_[i] = {SpeculativeDistribution::kMagic, SpeculativeDistribution::Metal,
                    cfg.vocab_size, (__bridge void*)spec_buffers_[i], (__bridge void*)dev_};
            }
        }

        return core::Status::Ok();
    }

    core::Status finalize_runtime(const core::ModelConfig& cfg, std::uint32_t max_seqs) {
            // 3. Allocate Unified VRAM Arena contiguous backing buffer (unified uses 2 MiB KV pages).
            const bool explicit_kv_tier =
                !opts_.kv_tier.kv_cache_dir.empty() || opts_.kv_tier.ram_kv_budget_bytes > 0 ||
                opts_.kv_tier.kv_sparse_offload != core::KvSparseOffloadMode::Off ||
                opts_.kv_tier.tier0_kv_blocks_cap > 0 || opts_.kv_tier.disk_policy_override >= 0;
            const bool kv_overflows_budget =
                (wired_budget_bytes_ > 0) &&
                (allocated_bytes_ + kv_plan_.total_kv_bytes > wired_budget_bytes_);
            const bool enable_kv_tier = explicit_kv_tier || kv_overflows_budget;

            core::ArenaBudgetInput budget_in;
            budget_in.hardware_safe_limit_bytes = wired_budget_bytes_;
            budget_in.user_vram_budget_bytes = opts_.vram_budget_bytes;
            budget_in.resident_static_bytes = allocated_bytes_;
            budget_in.kv_block_bytes = kv_plan_.kv_pair_block_bytes();
            budget_in.expert_slot_bytes = 0; // Unified memory shares L1/L2, no discrete offload

            if (enable_kv_tier) {
                const std::uint64_t per_logical_blk_bytes =
                    static_cast<std::uint64_t>(cfg.num_hidden_layers) * budget_in.kv_block_bytes;
                const std::uint32_t min_pinned = std::min(
                    kv_plan_.num_blocks,
                    opts_.kv_tier.sink_blocks + opts_.kv_tier.recent_window_blocks + 1U);
                const std::uint32_t est_stage =
                    2U * std::max<std::uint32_t>(
                             1U,
                             (opts_.kv_tier.kv_sparse_offload == core::KvSparseOffloadMode::Int8)
                                 ? std::min(opts_.kv_tier.kv_sparse_topk,
                                            kv_plan_.max_blocks_per_seq)
                                 : std::min<std::uint32_t>(kv_plan_.max_blocks_per_seq, 256U));
                const std::uint64_t eff_budget =
                    (opts_.vram_budget_bytes > 0 && wired_budget_bytes_ > 0)
                        ? std::min(opts_.vram_budget_bytes, wired_budget_bytes_)
                        : ((opts_.vram_budget_bytes > 0) ? opts_.vram_budget_bytes
                                                         : wired_budget_bytes_);
                std::uint32_t req_cap = kv_plan_.num_blocks;
                if (opts_.kv_tier.tier0_kv_blocks_cap > 0U) {
                    req_cap = std::min(kv_plan_.num_blocks, opts_.kv_tier.tier0_kv_blocks_cap);
                } else if (eff_budget > allocated_bytes_ && per_logical_blk_bytes > 0) {
                    const std::uint64_t fit_total =
                        (eff_budget - allocated_bytes_) / per_logical_blk_bytes;
                    const std::uint64_t fit_t0 =
                        (fit_total > est_stage) ? (fit_total - est_stage) : min_pinned;
                    req_cap = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(
                        fit_t0, min_pinned, kv_plan_.num_blocks));
                }
                if (auto st = tiered_kv_.initialize(
                        opts_.kv_tier, cfg.num_hidden_layers, cfg.num_key_value_heads,
                        cfg.num_attention_heads, cfg.head_dim, kv_plan_.block_size, max_seqs,
                        kv_plan_.max_blocks_per_seq, sizeof(std::uint16_t), req_cap,
                        opts_.kv_quant);
                    !st.ok()) {
                    return st;
                }
                budget_in.required_kv_bytes =
                    static_cast<std::uint64_t>(tiered_kv_.total_phys_slots) * per_logical_blk_bytes;
            } else {
                budget_in.required_kv_bytes = kv_plan_.total_kv_bytes;
            }

            auto bp_res = core::ArenaBudgetPlan::compute(budget_in);
            if (!bp_res.ok()) {
                return bp_res.status();
            }
            budget_plan_ = bp_res.value();
            if (auto st = arena_.initialize(budget_plan_.prealloc_arena_pages,
                                            budget_plan_.arena_page_bytes,
                                            budget_in.kv_block_bytes);
                !st.ok()) {
                return st;
            }
            arena_buf_ = alloc_shared_buffer(budget_plan_.prealloc_arena_bytes());
            if (!arena_buf_) {
                return core::Status::NotSupported(
                    "Unified VRAM Arena allocation exceeds --vram-budget / wired limit");
            }
            arena_kv_slots_per_layer_ =
                tiered_kv_.active ? tiered_kv_.total_phys_slots : kv_plan_.num_blocks;
            arena_kv_handles_.assign(
                static_cast<std::size_t>(cfg.num_hidden_layers) * arena_kv_slots_per_layer_, -1);
            phys_blk_refcnt_.assign(arena_kv_slots_per_layer_, 0);
            slot_bound_blocks_.assign(
                static_cast<std::size_t>(max_seqs) * kv_plan_.max_blocks_per_seq, -1);

            if (tiered_kv_.active) {
                auto* off_ptr = reinterpret_cast<std::uint32_t*>(
                    reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents) +
                    meta_layout_.arena_kv_off256_off);
                for (std::uint32_t s = 0; s < tiered_kv_.stage_slots_total; ++s) {
                    const std::int32_t phys = tiered_kv_.stage_phys_slots[s];
                    for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
                        auto bres = arena_.alloc_kv_block();
                        if (!bres.ok()) {
                            return bres.status();
                        }
                        const std::size_t idx =
                            static_cast<std::size_t>(l) * arena_kv_slots_per_layer_ +
                            static_cast<std::uint32_t>(phys);
                        arena_kv_handles_[idx] = static_cast<std::int32_t>(bres.value());
                        off_ptr[idx] = static_cast<std::uint32_t>(
                            arena_.kv_block_offset_bytes(bres.value()) >> 8);
                    }
                }
                if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8) {
                    auto sys = pal::create_sys_probe();
                    if (sys) {
                        auto t_res = sys->probe_cpu_topology();
                        if (t_res.ok()) {
                            mode_b_topo_ = t_res.value();
                        }
                    }
                    mode_b_threads_ = (mode_b_topo_.performance_cores > 0U)
                                          ? mode_b_topo_.performance_cores
                                          : std::max<std::uint32_t>(1U, mode_b_topo_.logical_cores);
                    mode_b_team_ = std::make_unique<detail::PersistentTeam>(
                        mode_b_threads_, sys.get(), mode_b_topo_.performance_cores > 0U);
                    mode_b_q_sum_.assign(cfg.num_attention_heads, 0.0f);
                    mode_b_q_pos_.assign(
                        static_cast<std::size_t>(cfg.num_attention_heads) * cfg.head_dim, 0.0f);
                    mode_b_q_neg_.assign(
                        static_cast<std::size_t>(cfg.num_attention_heads) * cfg.head_dim, 0.0f);
                }
            }
        return core::Status::Ok();
    }

    core::Status load_from_safetensors(const core::ModelConfig& cfg,
                                       const core::SafetensorsWeightLoader& loader,
                                       std::uint32_t max_batch_tokens) override {
        if (!dev_) {
            return core::Status::NotSupported(init_error_);
        }
        if (!init_error_.empty()) {
            return core::Status::InternalError(init_error_);
        }
        if (auto st = core::validate_model_config(cfg); !st.ok()) {
            return st;
        }

        abort_active_command_buffer();
        reset_allocations();

        struct LoaderGuard {
            const core::SafetensorsWeightLoader*& slot;
            ~LoaderGuard() { slot = nullptr; }
        } loader_guard{active_loader_};
        active_loader_ = &loader;

        if (auto st = prepare_runtime(cfg, max_batch_tokens); !st.ok()) {
            return st;
        }
        const std::uint32_t max_seqs = std::max<std::uint32_t>(2U, opts_.max_seqs);

            // 2. Load embeddings & tied LM head as unified FP16 shared MTLBuffer.
            // Stage roles are honoured: a head stage skips final norm / lm_head,
            // a tail stage skips the embedding table (unless tied, where the
            // shared table backs lm_head).
            if (loader.wants_embed()) {
                if (auto st = load_fp16_slice(loader, "model.embed_tokens.weight", handles_.embed_tokens);
                    !st.ok()) {
                    return st;
                }
            }
            if (loader.wants_lm_head()) {
                if (auto st = load_f32_slice("model.norm.weight", handles_.final_norm_w);
                    !st.ok()) {
                    return st;
                }
                if (loader.find_tensor("lm_head.weight") != nullptr) {
                    // An explicit head always wins, even on a model flagged tied.
                    if (auto st = load_fp16_slice(loader, "lm_head.weight", handles_.lm_head_w);
                        !st.ok()) {
                        return st;
                    }
                } else if (cfg.tie_word_embeddings) {
                    if (!handles_.embed_tokens.ptr) {
                        return core::Status::NotFound(
                            "Tied lm_head needs model.embed_tokens.weight");
                    }
                    handles_.lm_head_w = handles_.embed_tokens;
                } else {
                    return core::Status::NotFound(
                        "Untied model is missing lm_head.weight; refusing to alias embeddings");
                }
            }

            stats_.active_decode_weight_bytes =
                static_cast<std::uint64_t>(cfg.hidden_size) * sizeof(std::uint16_t) +
                handles_.final_norm_w.byte_size + handles_.lm_head_w.byte_size;

            const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
            const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;

            for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
                const std::string lp = "model.layers." + std::to_string(l);
                auto& lw = handles_.layers[l];
                std::uint64_t b_q = 0, b_k = 0, b_v = 0, b_o = 0;

                if (auto st = load_f32_slice(lp + ".input_layernorm.weight", lw.input_layernorm_w);
                    !st.ok()) {
                    return st;
                }
                if (auto st = load_quant_linear(
                        lp + ".self_attn.q_proj", cfg.hidden_size, q_dim, cfg.use_qkv_bias,
                        lw.q_proj, b_q);
                    !st.ok()) {
                    return st;
                }
                if (auto st = load_quant_linear(
                        lp + ".self_attn.k_proj", cfg.hidden_size, kv_dim, cfg.use_qkv_bias,
                        lw.k_proj, b_k);
                    !st.ok()) {
                    return st;
                }
                if (auto st = load_quant_linear(
                        lp + ".self_attn.v_proj", cfg.hidden_size, kv_dim, cfg.use_qkv_bias,
                        lw.v_proj, b_v);
                    !st.ok()) {
                    return st;
                }
                if (cfg.use_qk_norm) {
                    if (auto st =
                            load_f32_slice(lp + ".self_attn.q_norm.weight", lw.q_norm_w);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st =
                            load_f32_slice(lp + ".self_attn.k_norm.weight", lw.k_norm_w);
                        !st.ok()) {
                        return st;
                    }
                }
                if (auto st = load_quant_linear(
                        lp + ".self_attn.o_proj", q_dim, cfg.hidden_size, false, lw.o_proj, b_o);
                    !st.ok()) {
                    return st;
                }
                if (auto st = load_f32_slice(
                        lp + ".post_attention_layernorm.weight", lw.post_attn_layernorm_w);
                    !st.ok()) {
                    return st;
                }

                stats_.active_decode_weight_bytes +=
                    lw.input_layernorm_w.byte_size + lw.post_attn_layernorm_w.byte_size +
                    lw.q_norm_w.byte_size + lw.k_norm_w.byte_size + b_q + b_k + b_v + b_o;

                if (cfg.arch == core::ModelArchKind::Dense) {
                    std::uint64_t b_g = 0, b_u = 0, b_d = 0;
                    if (auto st = load_quant_linear(
                            lp + ".mlp.gate_proj", cfg.hidden_size, cfg.intermediate_size, false,
                            lw.gate_proj, b_g);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = load_quant_linear(
                            lp + ".mlp.up_proj", cfg.hidden_size, cfg.intermediate_size, false,
                            lw.up_proj, b_u);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = load_quant_linear(
                            lp + ".mlp.down_proj", cfg.intermediate_size, cfg.hidden_size, false,
                            lw.down_proj, b_d);
                        !st.ok()) {
                        return st;
                    }
                    stats_.active_decode_weight_bytes += b_g + b_u + b_d;
                } else {
                    if (auto st = load_f32_slice(lp + ".mlp.gate.weight", lw.moe_router_w);
                        !st.ok()) {
                        return st;
                    }
                    stats_.active_decode_weight_bytes += lw.moe_router_w.byte_size;

                    std::uint64_t ex_active = 0;
                    if (auto st = load_moe_experts_layer(lp, l, lw.experts, ex_active); !st.ok()) {
                        return st;
                    }
                    stats_.active_decode_weight_bytes +=
                        static_cast<std::uint64_t>(cfg.num_experts_per_tok) * ex_active;

                    if (cfg.shared_expert_intermediate_size > 0) {
                        std::uint64_t sg = 0, su = 0, sd = 0;
                        const std::string sp = lp + ".mlp.shared_expert";
                        if (auto st = load_quant_linear(
                                sp + ".gate_proj", cfg.hidden_size,
                                cfg.shared_expert_intermediate_size, false,
                                lw.shared_expert.gate_proj, sg);
                            !st.ok()) {
                            return st;
                        }
                        if (auto st = load_quant_linear(
                                sp + ".up_proj", cfg.hidden_size,
                                cfg.shared_expert_intermediate_size, false,
                                lw.shared_expert.up_proj, su);
                            !st.ok()) {
                            return st;
                        }
                        if (auto st = load_quant_linear(
                                sp + ".down_proj", cfg.shared_expert_intermediate_size,
                                cfg.hidden_size, false, lw.shared_expert.down_proj, sd);
                            !st.ok()) {
                            return st;
                        }
                        stats_.active_decode_weight_bytes += sg + su + sd;
                        if (loader.find_tensor(lp + ".mlp.shared_expert_gate.weight") != nullptr) {
                            if (auto st = load_f32_slice(lp + ".mlp.shared_expert_gate.weight",
                                                         lw.shared_expert_gate_w);
                                !st.ok()) {
                                return st;
                            }
                            stats_.active_decode_weight_bytes += lw.shared_expert_gate_w.byte_size;
                        }
                    }
                }
            }

        if (auto st = finalize_runtime(cfg, max_seqs); !st.ok()) {
            return st;
        }

        return core::Status::Ok();
    }

    core::Status load_from_gguf(const core::ModelConfig& cfg,
                                const core::GgufModelLoader& loader,
                                std::uint32_t max_batch_tokens) override {
        if (!dev_) return core::Status::NotSupported(init_error_);
        if (!init_error_.empty()) return core::Status::InternalError(init_error_);
        if (auto st = core::validate_model_config(cfg); !st.ok()) return st;

        abort_active_command_buffer();
        reset_allocations();
        active_loader_ = nullptr;
        active_gguf_loader_ = &loader;
        if (auto st = prepare_runtime(cfg, max_batch_tokens); !st.ok()) {
            active_gguf_loader_ = nullptr;
            return st;
        }

        auto block_layout = [](core::GgmlType t, std::uint32_t& elems, std::uint32_t& bytes) {
            elems = core::ggml_type_block_elems(t);
            bytes = core::ggml_type_block_bytes(t);
            return elems != 0 && bytes != 0;
        };

        auto load_raw = [&](const std::string& name, core::GgmlType& type,
                            std::uint32_t& block_elems, std::uint32_t& block_bytes,
                            std::size_t& row_stride, __strong id<MTLBuffer>& buf,
                            NSUInteger& off, std::uint32_t cols) -> core::Status {
            core::GgufTensorInfo info;
            auto res = loader.tensor_view(name, &info);
            if (!res.ok()) return res.status();
            if (info.n_dims != 2 || info.dims[0] != cols) {
                return core::Status::InvalidArgument("GGUF tensor shape mismatch: " + name);
            }
            if (!block_layout(info.type, block_elems, block_bytes)) {
                return core::Status::NotSupported(std::string("Unsupported GGUF type ") +
                                                  core::ggml_type_name(info.type));
            }
            row_stride = core::gguf_row_bytes(info.type, cols);
            if (row_stride == 0) {
                return core::Status::InvalidArgument("GGUF row is not block aligned: " + name);
            }
            type = info.type;
            buf = alloc_shared_buffer(info.byte_size);
            if (!buf) {
                return core::Status::NotSupported("GGUF weight exceeds wired budget: " + name);
            }
            std::memcpy(buf.contents, res.value(), static_cast<std::size_t>(info.byte_size));
            off = 0;
            stats_.total_resident_weight_bytes += info.byte_size;
            return core::Status::Ok();
        };

        auto load_f32 = [&](const std::string& name, core::DeviceSlice& out) -> core::Status {
            core::GgufTensorInfo info;
            auto res = loader.tensor_view(name, &info);
            if (!res.ok()) return res.status();
            if (core::ggml_type_is_quantized(info.type)) {
                return core::Status::InvalidArgument("Expected dense GGUF tensor: " + name);
            }
            const std::size_t elems = static_cast<std::size_t>(info.element_count);
            id<MTLBuffer> buf = alloc_shared_buffer(elems * sizeof(float));
            if (!buf) return core::Status::NotSupported("GGUF float slice exceeds wired budget");
            auto* dst = static_cast<float*>(buf.contents);
            if (!core::dequantize_row(info.type, res.value(), dst, elems)) {
                return core::Status::InvalidArgument("Cannot convert GGUF tensor: " + name);
            }
            out.ptr = dst;
            out.byte_size = elems * sizeof(float);
            stats_.total_resident_weight_bytes += out.byte_size;
            slice_map_[out.ptr] = MetalBufferRef{buf, 0, out.byte_size};
            return core::Status::Ok();
        };

        auto load_linear = [&](const std::string& prefix, std::uint32_t in_f,
                               std::uint32_t out_f, bool opt_bias,
                               core::QuantLinearHandle& handle,
                               std::uint64_t& out_bytes) -> core::Status {
            auto w = std::make_unique<MetalGgufLinearWeight>();
            if (auto st = load_raw(prefix + ".weight", w->type, w->block_elems,
                                   w->block_bytes, w->row_stride_bytes, w->w, w->w_off, in_f);
                !st.ok()) {
                return st;
            }
            w->in_features = in_f;
            w->out_features = out_f;
            out_bytes = static_cast<std::uint64_t>(w->row_stride_bytes) * out_f;
            if (opt_bias && loader.find_tensor(prefix + ".bias") != nullptr) {
                core::GgufTensorInfo bi;
                auto bres = loader.tensor_view(prefix + ".bias", &bi);
                if (!bres.ok()) return bres.status();
                std::vector<float> host(static_cast<std::size_t>(bi.element_count));
                if (!core::dequantize_row(bi.type, bres.value(), host.data(), host.size())) {
                    return core::Status::InvalidArgument("Cannot convert GGUF bias: " + prefix);
                }
                if (host.size() != out_f) return core::Status::InvalidArgument("GGUF bias size");
                w->bias_f32 = alloc_shared_buffer(host.size() * sizeof(float));
                if (!w->bias_f32) return core::Status::NotSupported("GGUF bias exceeds budget");
                std::memcpy(w->bias_f32.contents, host.data(), host.size() * sizeof(float));
                w->bias_off = 0;
                w->has_bias = true;
                out_bytes += host.size() * sizeof(float);
            }
            out_bytes += 0;
            handle.impl = w.get();
            handle.in_features = in_f;
            handle.out_features = out_f;
            handle.has_bias = w->has_bias;
            handle.layout = core::QuantLinearLayout::GgufBlocks;
            gguf_linear_weights_.push_back(std::move(w));
            return core::Status::Ok();
        };

        auto load_tensor = [&](const std::string& name, std::uint32_t cols,
                               std::unique_ptr<MetalGgufTensor>& out) -> core::Status {
            auto t = std::make_unique<MetalGgufTensor>();
            core::GgufTensorInfo info;
            auto res = loader.tensor_view(name, &info);
            if (!res.ok()) return res.status();
            if (info.n_dims != 2 || info.dims[0] != cols) {
                return core::Status::InvalidArgument("GGUF tensor shape mismatch: " + name);
            }
            if (!block_layout(info.type, t->block_elems, t->block_bytes)) {
                return core::Status::NotSupported("Unsupported GGUF embedding type");
            }
            t->type = info.type;
            t->rows = static_cast<std::uint32_t>(info.dims[1]);
            t->cols = cols;
            t->row_stride_bytes = core::gguf_row_bytes(info.type, cols);
            if (t->row_stride_bytes == 0) return core::Status::InvalidArgument("GGUF row");
            t->buf = alloc_shared_buffer(info.byte_size);
            if (!t->buf) return core::Status::NotSupported("GGUF embedding exceeds budget");
            std::memcpy(t->buf.contents, res.value(), static_cast<std::size_t>(info.byte_size));
            t->off = 0;
            stats_.total_resident_weight_bytes += info.byte_size;
            out = std::move(t);
            return core::Status::Ok();
        };

        if (loader.loads_embed()) {
            if (auto st = load_tensor("model.embed_tokens.weight", cfg.hidden_size, gguf_embed_);
                !st.ok()) return st;
            if (gguf_embed_->rows != cfg.vocab_size) {
                return core::Status::InvalidArgument("GGUF embedding vocab mismatch");
            }
            handles_.embed_tokens.ptr = gguf_embed_.get();
            handles_.embed_tokens.byte_size =
                static_cast<std::size_t>(gguf_embed_->row_stride_bytes) * gguf_embed_->rows;
            slice_map_[handles_.embed_tokens.ptr] =
                MetalBufferRef{gguf_embed_->buf, gguf_embed_->off, handles_.embed_tokens.byte_size};
        }

        if (loader.loads_lm_head()) {
            if (auto st = load_f32("model.norm.weight", handles_.final_norm_w); !st.ok()) return st;
            if (loader.find_tensor("lm_head.weight") != nullptr) {
                gguf_lm_head_ = std::make_unique<MetalGgufLinearWeight>();
                std::uint64_t bytes = 0;
                core::QuantLinearHandle h;
                if (auto st = load_linear("lm_head", cfg.hidden_size, cfg.vocab_size, false, h, bytes);
                    !st.ok()) return st;
                gguf_lm_head_ = std::move(gguf_linear_weights_.back());
                gguf_linear_weights_.pop_back();
                handles_.lm_head_w.ptr = gguf_lm_head_.get();
                handles_.lm_head_w.byte_size = bytes;
            } else if (cfg.tie_word_embeddings) {
                if (!gguf_embed_) return core::Status::NotFound("Tied lm_head needs embedding");
                auto w = std::make_unique<MetalGgufLinearWeight>();
                w->type = gguf_embed_->type;
                w->in_features = cfg.hidden_size;
                w->out_features = cfg.vocab_size;
                w->block_elems = gguf_embed_->block_elems;
                w->block_bytes = gguf_embed_->block_bytes;
                w->row_stride_bytes = gguf_embed_->row_stride_bytes;
                w->w = gguf_embed_->buf;
                w->w_off = gguf_embed_->off;
                handles_.lm_head_w.ptr = w.get();
                handles_.lm_head_w.byte_size = handles_.embed_tokens.byte_size;
                gguf_lm_head_ = std::move(w);
            } else {
                return core::Status::NotFound("Untied GGUF is missing output.weight");
            }
            stats_.active_decode_weight_bytes =
                static_cast<std::uint64_t>(cfg.hidden_size) * sizeof(std::uint16_t) +
                handles_.final_norm_w.byte_size + handles_.lm_head_w.byte_size;
        }

        const core::ModelExecutionSpec gguf_spec = core::make_default_execution_spec(cfg);
        const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
        const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string lp = "model.layers." + std::to_string(l);
            const auto& lspec = gguf_spec.layers[l];
            auto& lw = handles_.layers[l];
            std::uint64_t b_q = 0, b_k = 0, b_v = 0, b_o = 0;
            if (auto st = load_f32(lp + ".input_layernorm.weight", lw.input_layernorm_w);
                !st.ok()) return st;
            if (lspec.attn_kind == core::LayerAttnKind::LinearRecurrent) {
                const std::uint32_t z_dim = lspec.ssm_num_v_heads * lspec.ssm_v_head_dim;
                std::uint64_t b_qkv = 0, b_z = 0, b_a = 0, b_b = 0, b_out = 0;
                if (auto st = load_linear(lp + ".linear_attn.in_proj_qkv", cfg.hidden_size,
                                          lspec.conv_channels, false, lw.ssm_qkv_proj, b_qkv);
                    !st.ok()) return st;
                if (auto st = load_linear(lp + ".linear_attn.in_proj_z", cfg.hidden_size,
                                          z_dim, false, lw.ssm_gate_proj, b_z);
                    !st.ok()) return st;
                if (auto st = load_linear(lp + ".linear_attn.in_proj_a", cfg.hidden_size,
                                          lspec.ssm_num_v_heads, false, lw.ssm_alpha_proj, b_a);
                    !st.ok()) return st;
                if (auto st = load_linear(lp + ".linear_attn.in_proj_b", cfg.hidden_size,
                                          lspec.ssm_num_v_heads, false, lw.ssm_beta_proj, b_b);
                    !st.ok()) return st;
                if (auto st = load_f32(lp + ".linear_attn.conv1d.weight", lw.ssm_conv1d_w);
                    !st.ok()) return st;
                if (auto st = load_f32(lp + ".linear_attn.A_log", lw.ssm_a_w);
                    !st.ok()) return st;
                if (auto st = load_f32(lp + ".linear_attn.dt_bias", lw.ssm_dt_bias_w);
                    !st.ok()) return st;
                if (auto st = load_f32(lp + ".linear_attn.norm.weight", lw.ssm_norm_w);
                    !st.ok()) return st;
                if (auto st = load_linear(lp + ".linear_attn.out_proj", z_dim,
                                          cfg.hidden_size, false, lw.ssm_out_proj, b_out);
                    !st.ok()) return st;
                stats_.active_decode_weight_bytes +=
                    b_qkv + b_z + b_a + b_b + b_out + lw.ssm_conv1d_w.byte_size +
                    lw.ssm_a_w.byte_size + lw.ssm_dt_bias_w.byte_size + lw.ssm_norm_w.byte_size;
            } else {
                const std::uint32_t q_out_dim = lspec.has_attn_output_gate ? (2U * q_dim) : q_dim;
                if (auto st = load_linear(lp + ".self_attn.q_proj", cfg.hidden_size, q_out_dim,
                                          cfg.use_qkv_bias, lw.q_proj, b_q); !st.ok()) return st;
                if (auto st = load_linear(lp + ".self_attn.k_proj", cfg.hidden_size, kv_dim,
                                          cfg.use_qkv_bias, lw.k_proj, b_k); !st.ok()) return st;
                if (auto st = load_linear(lp + ".self_attn.v_proj", cfg.hidden_size, kv_dim,
                                          cfg.use_qkv_bias, lw.v_proj, b_v); !st.ok()) return st;
                if (cfg.use_qk_norm) {
                    if (auto st = load_f32(lp + ".self_attn.q_norm.weight", lw.q_norm_w); !st.ok()) return st;
                    if (auto st = load_f32(lp + ".self_attn.k_norm.weight", lw.k_norm_w); !st.ok()) return st;
                }
                if (auto st = load_linear(lp + ".self_attn.o_proj", q_dim, cfg.hidden_size,
                                          false, lw.o_proj, b_o); !st.ok()) return st;
            }
            if (auto st = load_f32(lp + ".post_attention_layernorm.weight",
                                   lw.post_attn_layernorm_w); !st.ok()) return st;
            stats_.active_decode_weight_bytes += lw.input_layernorm_w.byte_size +
                lw.post_attn_layernorm_w.byte_size + lw.q_norm_w.byte_size +
                lw.k_norm_w.byte_size + b_q + b_k + b_v + b_o;
            if (cfg.arch == core::ModelArchKind::Dense) {
                std::uint64_t b_g = 0, b_u = 0, b_d = 0;
                if (auto st = load_linear(lp + ".mlp.gate_proj", cfg.hidden_size,
                                          cfg.intermediate_size, false, lw.gate_proj, b_g); !st.ok()) return st;
                if (auto st = load_linear(lp + ".mlp.up_proj", cfg.hidden_size,
                                          cfg.intermediate_size, false, lw.up_proj, b_u); !st.ok()) return st;
                if (auto st = load_linear(lp + ".mlp.down_proj", cfg.intermediate_size,
                                          cfg.hidden_size, false, lw.down_proj, b_d); !st.ok()) return st;
                stats_.active_decode_weight_bytes += b_g + b_u + b_d;
            } else {
                if (auto st = load_f32(lp + ".mlp.gate.weight", lw.moe_router_w); !st.ok()) return st;
                lw.experts.resize(cfg.num_experts);
                std::uint64_t per_expert = 0;
                for (std::uint32_t e = 0; e < cfg.num_experts; ++e) {
                    const std::string ep = lp + ".mlp.experts." + std::to_string(e);
                    std::uint64_t bg = 0, bu = 0, bd = 0;
                    if (auto st = load_linear(ep + ".gate_proj", cfg.hidden_size,
                                              cfg.moe_intermediate_size, false,
                                              lw.experts[e].gate_proj, bg); !st.ok()) return st;
                    if (auto st = load_linear(ep + ".up_proj", cfg.hidden_size,
                                              cfg.moe_intermediate_size, false,
                                              lw.experts[e].up_proj, bu); !st.ok()) return st;
                    if (auto st = load_linear(ep + ".down_proj", cfg.moe_intermediate_size,
                                              cfg.hidden_size, false,
                                              lw.experts[e].down_proj, bd); !st.ok()) return st;
                    if (e == 0) per_expert = bg + bu + bd;
                }
                stats_.active_decode_weight_bytes += per_expert * cfg.num_experts_per_tok;
                if (cfg.shared_expert_intermediate_size > 0) {
                    const std::string sp = lp + ".mlp.shared_expert";
                    std::uint64_t sg = 0, su = 0, sd = 0;
                    if (auto st = load_linear(sp + ".gate_proj", cfg.hidden_size,
                                              cfg.shared_expert_intermediate_size, false,
                                              lw.shared_expert.gate_proj, sg); !st.ok()) return st;
                    if (auto st = load_linear(sp + ".up_proj", cfg.hidden_size,
                                              cfg.shared_expert_intermediate_size, false,
                                              lw.shared_expert.up_proj, su); !st.ok()) return st;
                    if (auto st = load_linear(sp + ".down_proj",
                                              cfg.shared_expert_intermediate_size,
                                              cfg.hidden_size, false,
                                              lw.shared_expert.down_proj, sd); !st.ok()) return st;
                    stats_.active_decode_weight_bytes += sg + su + sd;
                    if (loader.find_tensor(lp + ".mlp.shared_expert_gate.weight") != nullptr) {
                        if (auto st = load_f32(lp + ".mlp.shared_expert_gate.weight",
                                               lw.shared_expert_gate_w); !st.ok()) return st;
                        stats_.active_decode_weight_bytes += lw.shared_expert_gate_w.byte_size;
                    }
                }
            }
        }
        const std::uint32_t max_seqs = std::max<std::uint32_t>(2U, opts_.max_seqs);
        if (auto st = finalize_runtime(cfg, max_seqs); !st.ok()) {
            active_gguf_loader_ = nullptr;
            return st;
        }
        active_gguf_loader_ = nullptr;
        return core::Status::Ok();
    }

    const core::ModelWeightHandles& model_weights() const noexcept override { return handles_; }
    WeightMemoryStats weight_stats() const noexcept override { return stats_; }

    core::Status copy_last_step_logits(float* dst, std::size_t num_floats) const override {
        if (!dst || !scratch_buf_ || num_floats == 0 ||
            last_lm_logits_floats_ < num_floats ||
            last_lm_logits_off_ + num_floats * sizeof(float) > scratch_buf_.length) {
            return core::Status::InvalidArgument("No valid Metal logits snapshot available");
        }
        // The step's kernels may still be queued; drain before touching the
        // shared buffer so a tail stage can read its logits back on the host.
        const_cast<MetalExecutionSession*>(this)->flush_active_encoding();
        const auto* src = reinterpret_cast<const std::uint8_t*>(scratch_buf_.contents) +
                          last_lm_logits_off_;
        std::memcpy(dst, src, num_floats * sizeof(float));
        return core::Status::Ok();
    }

    // -------------------------------------------------------------------------
    // IKernelExecutor Step Pipeline (Single CommandBuffer + Single Encoder)
    // -------------------------------------------------------------------------
    core::Status embedding_lookup(const core::DeviceSlice& embed_table,
                                  const std::int32_t* token_ids,
                                  void* out_hidden,
                                  std::uint32_t num_tokens,
                                  std::uint32_t hidden_size) override {
        if (!dev_ || !scratch_buf_) {
            return core::Status::NotSupported("MetalExecutionSession not initialized");
        }
        if (num_tokens > scratch_plan_.max_tokens) {
            return core::Status::InvalidArgument("num_tokens exceeds Metal scratchpad capacity");
        }
        const auto embed_ref = lookup_device_slice(embed_table);
        if (!embed_ref.buf) {
            return core::Status::InvalidArgument("Unknown embed_tokens DeviceSlice");
        }

        abort_active_command_buffer();
        host_scratch_base_ = static_cast<const std::uint8_t*>(out_hidden);
        step_active_ = true;
        if (tiered_kv_.active) {
            ++tiered_kv_.step_id;
        }
        pending_embed_residual_mirror_ = true;
        cur_layer_idx_ = 0;
        kv_meta_copied_this_step_ = false;

        std::memcpy(
            reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents) + meta_layout_.token_ids_off,
            token_ids, static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));

        @autoreleasepool {
            active_cmd_ = [queue_ commandBufferWithUnretainedReferences];
            if (!active_cmd_) {
                step_active_ = false;
                return core::Status::InternalError("Failed to create MTLCommandBuffer");
            }
            active_enc_ =
                [active_cmd_ computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!active_enc_) {
                active_cmd_ = nil;
                step_active_ = false;
                return core::Status::InternalError("Failed to create MTLComputeCommandEncoder");
            }
        }
        hazard_tracker_.reset();

        const BufferSpan reads[1] = {{kBufStepMeta, meta_layout_.token_ids_off,
                                      static_cast<NSUInteger>(num_tokens) * sizeof(std::int32_t)}};
        const BufferSpan writes[1] = {{kBufScratch, 0,
                                       static_cast<NSUInteger>(num_tokens) * hidden_size *
                                           sizeof(std::uint16_t)}};
        sync_and_record(active_enc_, reads, 1, writes, 1);

        if (gguf_embed_ && embed_table.ptr == gguf_embed_.get()) {
            GgufEmbedParams p{num_tokens, hidden_size, cfg_.vocab_size,
                              static_cast<std::uint32_t>(gguf_embed_->type),
                              static_cast<std::uint32_t>(gguf_embed_->row_stride_bytes),
                              gguf_embed_->block_elems, gguf_embed_->block_bytes, 0};
            [active_enc_ setComputePipelineState:pso_embed_gguf_];
            [active_enc_ setBuffer:embed_ref.buf offset:embed_ref.offset atIndex:0];
            [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.token_ids_off atIndex:1];
            [active_enc_ setBuffer:scratch_buf_ offset:0 atIndex:2];
            [active_enc_ setBytes:&p length:sizeof(p) atIndex:3];
            const NSUInteger tg_x =
                std::min<NSUInteger>(256, pso_embed_gguf_.maxTotalThreadsPerThreadgroup);
            [active_enc_ dispatchThreads:MTLSizeMake(hidden_size, num_tokens, 1)
                   threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
            return core::Status::Ok();
        }
        EmbedParams p{num_tokens, hidden_size, cfg_.vocab_size, 0};
        [active_enc_ setComputePipelineState:pso_embed_tokens_];
        [active_enc_ setBuffer:embed_ref.buf offset:embed_ref.offset atIndex:0];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.token_ids_off atIndex:1];
        [active_enc_ setBuffer:scratch_buf_ offset:0 atIndex:2];
        [active_enc_ setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger tg_x = std::min<NSUInteger>(256, pso_embed_tokens_.maxTotalThreadsPerThreadgroup);
        [active_enc_ dispatchThreads:MTLSizeMake(hidden_size, num_tokens, 1)
               threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
        return core::Status::Ok();
    }

    /// Opens a step for a tail stage, which never calls embedding_lookup. Without
    /// this the split import path had no host scratch base and no active encoder.
    core::Status begin_step(std::uint32_t num_tokens, const void* host_scratch) override {
        if (!dev_ || !scratch_buf_) {
            return core::Status::NotSupported("MetalExecutionSession not initialized");
        }
        if (num_tokens == 0U || num_tokens > scratch_plan_.max_tokens) {
            return core::Status::InvalidArgument("num_tokens exceeds Metal scratchpad capacity");
        }
        abort_active_command_buffer();
        if (host_scratch) host_scratch_base_ = static_cast<const std::uint8_t*>(host_scratch);
        step_active_ = true;
        if (tiered_kv_.active) ++tiered_kv_.step_id;
        // Activations are injected directly, so there is no embedding to mirror.
        pending_embed_residual_mirror_ = false;
        cur_layer_idx_ = 0;
        kv_meta_copied_this_step_ = false;
        @autoreleasepool {
            active_cmd_ = [queue_ commandBufferWithUnretainedReferences];
            if (!active_cmd_) {
                step_active_ = false;
                return core::Status::InternalError("Failed to create MTLCommandBuffer");
            }
            active_enc_ =
                [active_cmd_ computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!active_enc_) {
                active_cmd_ = nil;
                step_active_ = false;
                return core::Status::InternalError("Failed to create MTLComputeCommandEncoder");
            }
        }
        hazard_tracker_.reset();
        return core::Status::Ok();
    }

    void bind_host_scratch(const void* base) noexcept override {
        if (base) host_scratch_base_ = static_cast<const std::uint8_t*>(base);
    }

    core::Status export_residual_f16(const void* residual, void* dst_host,
                                     std::uint32_t num_tokens,
                                     std::uint32_t hidden_size) override {
        if (!residual || !dst_host || !scratch_buf_ || !host_scratch_base_ ||
            num_tokens == 0U || hidden_size == 0U) {
            return core::Status::InvalidArgument("Invalid Metal split export args");
        }
        // Partial-stage runs skip the sampling tail, so the in-flight encoder must
        // be closed and waited on before the host reads the residual rows.
        flush_active_encoding();
        const std::size_t off = static_cast<std::size_t>(
            reinterpret_cast<std::uintptr_t>(residual) -
            reinterpret_cast<std::uintptr_t>(host_scratch_base_));
        const std::size_t bytes = static_cast<std::size_t>(num_tokens) * hidden_size *
                                  sizeof(std::uint16_t);
        if (off + bytes > scratch_buf_.length) {
            return core::Status::InvalidArgument("Metal split export range out of bounds");
        }
        std::memcpy(dst_host,
                    static_cast<const std::uint8_t*>(scratch_buf_.contents) + off, bytes);
        return core::Status::Ok();
    }

    core::Status import_residual_f16(const void* src_host, void* hidden, void* residual,
                                     std::uint32_t num_tokens,
                                     std::uint32_t hidden_size) override {
        if (!src_host || !hidden || !residual || !scratch_buf_ || !host_scratch_base_ ||
            num_tokens == 0U || hidden_size == 0U) {
            return core::Status::InvalidArgument("Invalid Metal split import args");
        }
        flush_active_encoding();
        const std::size_t bytes = static_cast<std::size_t>(num_tokens) * hidden_size *
                                  sizeof(std::uint16_t);
        auto* base = static_cast<std::uint8_t*>(scratch_buf_.contents);
        for (const void* dst : {hidden, residual}) {
            const std::size_t off = static_cast<std::size_t>(
                reinterpret_cast<std::uintptr_t>(dst) -
                reinterpret_cast<std::uintptr_t>(host_scratch_base_));
            if (off + bytes > scratch_buf_.length) {
                return core::Status::InvalidArgument("Metal split import range out of bounds");
            }
            // Same rows into both entry points: layer 0 must see the
            // embedding-equivalent state exactly once, never a doubled residual.
            std::memcpy(base + off, src_host, bytes);
        }
        reopen_active_encoding();
        return core::Status::Ok();
    }

    bool supports_int8_codec() const noexcept override { return true; }

    core::Status export_residual_int8(const void* residual, void* dst_wire,
                                      std::uint32_t num_tokens,
                                      std::uint32_t hidden_size) override {
        if (!residual || !dst_wire || !scratch_buf_ || !int8_wire_buf_ || !host_scratch_base_ ||
            num_tokens == 0U || hidden_size == 0U) {
            return core::Status::InvalidArgument("Invalid Metal INT8 split export args");
        }
        flush_active_encoding();
        const std::size_t off = static_cast<std::size_t>(
            reinterpret_cast<std::uintptr_t>(residual) -
            reinterpret_cast<std::uintptr_t>(host_scratch_base_));
        const std::size_t f16_bytes = static_cast<std::size_t>(num_tokens) * hidden_size * 2U;
        const std::size_t wire_bytes =
            static_cast<std::size_t>(num_tokens) * (hidden_size + 2U);
        if (off + f16_bytes > scratch_buf_.length || wire_bytes > int8_wire_buf_.length) {
            return core::Status::InvalidArgument("Metal INT8 export range out of bounds");
        }
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_quantize_int8_];
        [enc setBuffer:scratch_buf_ offset:off atIndex:0];
        [enc setBuffer:int8_wire_buf_ offset:0 atIndex:1];
        Int8CodecParams p{num_tokens, hidden_size, 0U, 0U};
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(num_tokens, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            return core::Status::InternalError("Metal INT8 quantize kernel failed");
        }
        std::memcpy(dst_wire, int8_wire_buf_.contents, wire_bytes);
        return core::Status::Ok();
    }

    core::Status import_residual_int8(const void* src_wire, void* hidden, void* residual,
                                      std::uint32_t num_tokens,
                                      std::uint32_t hidden_size) override {
        if (!src_wire || !hidden || !residual || !scratch_buf_ || !int8_wire_buf_ ||
            !host_scratch_base_ || num_tokens == 0U || hidden_size == 0U) {
            return core::Status::InvalidArgument("Invalid Metal INT8 split import args");
        }
        flush_active_encoding();
        const std::size_t wire_bytes =
            static_cast<std::size_t>(num_tokens) * (hidden_size + 2U);
        const std::size_t f16_bytes = static_cast<std::size_t>(num_tokens) * hidden_size * 2U;
        if (wire_bytes > int8_wire_buf_.length) {
            return core::Status::InvalidArgument("Metal INT8 import wire too large");
        }
        std::memcpy(int8_wire_buf_.contents, src_wire, wire_bytes);

        std::size_t offs[2] = {0U, 0U};
        for (int i = 0; i < 2; ++i) {
            const void* dst = (i == 0) ? hidden : residual;
            offs[i] = static_cast<std::size_t>(
                reinterpret_cast<std::uintptr_t>(dst) -
                reinterpret_cast<std::uintptr_t>(host_scratch_base_));
            if (offs[i] + f16_bytes > scratch_buf_.length) {
                return core::Status::InvalidArgument("Metal INT8 import range out of bounds");
            }
        }
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_dequantize_int8_];
        [enc setBuffer:int8_wire_buf_ offset:0 atIndex:0];
        [enc setBuffer:scratch_buf_ offset:offs[0] atIndex:1];
        [enc setBuffer:scratch_buf_ offset:offs[1] atIndex:2];
        Int8CodecParams p{num_tokens, hidden_size, 0U, 0U};
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_tokens, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            return core::Status::InternalError("Metal INT8 dequantize kernel failed");
        }
        reopen_active_encoding();
        return core::Status::Ok();
    }

    // Closes and waits on the in-flight encoder so host code can touch the
    // shared scratch buffer (used by the pipeline-split export/import boundary).
    void flush_active_encoding() {
        if (active_enc_) {
            [active_enc_ endEncoding];
            active_enc_ = nil;
        }
        if (active_cmd_) {
            [active_cmd_ commit];
            [active_cmd_ waitUntilCompleted];
            active_cmd_ = nil;
        }
    }

    // Re-opens an encoder after a split import had to flush the in-flight command
    // buffer (host memcpy must not race queued kernels). Without this the rest of
    // the tail step would dispatch into a nil encoder and silently do nothing.
    void reopen_active_encoding() {
        if (!step_active_ || active_enc_) return;
        @autoreleasepool {
            active_cmd_ = [queue_ commandBufferWithUnretainedReferences];
            if (!active_cmd_) {
                step_active_ = false;
                return;
            }
            active_enc_ =
                [active_cmd_ computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!active_enc_) {
                active_cmd_ = nil;
                step_active_ = false;
                return;
            }
        }
        hazard_tracker_.reset();
    }

    core::Status rmsnorm_residual(const void* x_ptr,
                                  void* residual_io_ptr,
                                  const core::DeviceSlice& weight,
                                  void* out_ptr,
                                  float eps,
                                  std::uint32_t rows,
                                  std::uint32_t hidden_size) override {
        const auto norm_ref = lookup_device_slice(weight);
        if (!norm_ref.buf) {
            return abort_with(core::Status::InvalidArgument("Unknown norm weight DeviceSlice"));
        }

        NSUInteger x_off = 0, res_off = 0, out_off = 0;
        if (!resolve_scratch_offset(out_ptr, out_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds scratch out_ptr"));
        }

        RmsNormParams p{rows, hidden_size, eps, 0U};
        if (residual_io_ptr != nullptr) {
            if (!resolve_scratch_offset(x_ptr, x_off) ||
                !resolve_scratch_offset(residual_io_ptr, res_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds rmsnorm ptr"));
            }
            p.mode = 1U;
        } else if (pending_embed_residual_mirror_) {
            // MvpEngine mirrors hidden_state (offset 0) -> residual on CPU right before layer 0.
            // Fusing mirror into layer 0's first RMSNorm preserves single-CommandBuffer execution.
            if (!resolve_scratch_offset(x_ptr, res_off)) {
                return abort_with(core::Status::InvalidArgument("Invalid residual target ptr"));
            }
            x_off = 0;
            p.mode = 2U;
            pending_embed_residual_mirror_ = false;
        } else {
            if (!resolve_scratch_offset(x_ptr, x_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds rmsnorm x_ptr"));
            }
            res_off = x_off;
            p.mode = 0U;
        }

        if (!step_active_) {
            return core::Status::NotSupported("Standalone rmsnorm outside MvpEngine::step");
        }

        const NSUInteger vec_bytes =
            static_cast<NSUInteger>(rows) * hidden_size * sizeof(std::uint16_t);
        const BufferSpan reads[2] = {{kBufScratch, x_off, vec_bytes},
                                     {kBufScratch, res_off, vec_bytes}};
        const BufferSpan writes[2] = {{kBufScratch, out_off, vec_bytes},
                                      {kBufScratch, res_off, vec_bytes}};
        sync_and_record(active_enc_, reads, (p.mode == 1U) ? 2U : 1U, writes,
                        (p.mode == 0U) ? 1U : 2U);

        [active_enc_ setComputePipelineState:pso_rmsnorm_residual_];
        [active_enc_ setBuffer:scratch_buf_ offset:x_off atIndex:0];
        [active_enc_ setBuffer:scratch_buf_ offset:res_off atIndex:1];
        [active_enc_ setBuffer:norm_ref.buf offset:norm_ref.offset atIndex:2];
        [active_enc_ setBuffer:scratch_buf_ offset:out_off atIndex:3];
        [active_enc_ setBytes:&p length:sizeof(p) atIndex:4];
        [active_enc_ dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return core::Status::Ok();
    }

    core::Status linear_quant(const void* x_ptr,
                              const core::QuantLinearHandle& weight,
                              void* out_ptr,
                              std::uint32_t batch_rows) override {
        if (weight.layout == core::QuantLinearLayout::GgufBlocks) {
            const auto* gw = static_cast<const MetalGgufLinearWeight*>(weight.impl);
            if (!gw || !gw->w) {
                return abort_with(core::Status::InvalidArgument("Null MetalGgufLinearWeight handle"));
            }
            GgufLinearParams p{gw->in_features, gw->out_features, batch_rows,
                               static_cast<std::uint32_t>(gw->type),
                               gw->has_bias ? 1U : 0U,
                               static_cast<std::uint32_t>(gw->row_stride_bytes),
                               gw->block_elems, gw->block_bytes};
            auto encode = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xb,
                              NSUInteger xo, id<MTLBuffer> yb, NSUInteger yo) {
                [enc setComputePipelineState:pso_linear_gguf_];
                [enc setBuffer:gw->w offset:gw->w_off atIndex:0];
                [enc setBuffer:(gw->bias_f32 ? gw->bias_f32 : dummy_buf_) offset:gw->bias_off atIndex:1];
                [enc setBuffer:xb offset:xo atIndex:2];
                [enc setBuffer:yb offset:yo atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(gw->out_features, batch_rows, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };
            if (step_active_) {
                NSUInteger x_off = 0, out_off = 0;
                if (!resolve_scratch_offset(x_ptr, x_off) ||
                    !resolve_scratch_offset(out_ptr, out_off)) {
                    return abort_with(core::Status::InvalidArgument("Out-of-bounds GGUF linear ptr"));
                }
                const BufferSpan reads[1] = {{kBufScratch, x_off,
                    static_cast<NSUInteger>(batch_rows) * gw->in_features * sizeof(std::uint16_t)}};
                const BufferSpan writes[1] = {{kBufScratch, out_off,
                    static_cast<NSUInteger>(batch_rows) * gw->out_features * sizeof(std::uint16_t)}};
                sync_and_record(active_enc_, reads, 1, writes, 1);
                encode(active_enc_, scratch_buf_, x_off, scratch_buf_, out_off);
                return core::Status::Ok();
            }
            @autoreleasepool {
                const std::size_t in_b =
                    static_cast<std::size_t>(batch_rows) * gw->in_features * sizeof(std::uint16_t);
                const std::size_t out_b =
                    static_cast<std::size_t>(batch_rows) * gw->out_features * sizeof(std::uint16_t);
                id<MTLBuffer> xb = [dev_ newBufferWithLength:in_b options:MTLResourceStorageModeShared];
                id<MTLBuffer> yb = [dev_ newBufferWithLength:out_b options:MTLResourceStorageModeShared];
                if (!xb || !yb) return core::Status::InternalError("GGUF standalone linear alloc");
                std::memcpy(xb.contents, x_ptr, in_b);
                id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                encode(enc, xb, 0, yb, 0);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted)
                    return core::Status::InternalError("GGUF standalone linear command failed");
                std::memcpy(out_ptr, yb.contents, out_b);
            }
            return core::Status::Ok();
        }
        const auto* mw = static_cast<const MetalQuantLinearWeight*>(weight.impl);
        if (!mw) {
            return abort_with(core::Status::InvalidArgument("Null MetalQuantLinearWeight handle"));
        }

        const bool asym = (mw->zero_mode == core::QuantZeroMode::AsymmetricPerGroup);
        QuantLinearParams p{
            mw->in_features,
            mw->out_features,
            mw->group_size,
            mw->in_features / mw->group_size,
            batch_rows,
            asym ? 1U : 0U,
            mw->has_bias ? 1U : 0U,
            mw->in_features / 8U,
        };

        auto encode_linear = [&](id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> x_buf, NSUInteger x_off,
                                 id<MTLBuffer> y_buf, NSUInteger y_off) {
            // One unified decode kernel for 1..8 rows. Verification rows must be
            // bit-identical to a one-token autoregressive decode, so both use the
            // same compiled pipeline while weights are still read once per group.
            if (batch_rows <= 8) {
                [enc setComputePipelineState:pso_linear_w4a16_mb_];
                [enc setBuffer:mw->w_u32 offset:mw->w_off atIndex:0];
                [enc setBuffer:mw->scales_f16 offset:mw->scales_off atIndex:1];
                [enc setBuffer:(mw->qzeros_u8 ? mw->qzeros_u8 : dummy_buf_)
                        offset:mw->qzeros_off
                       atIndex:2];
                [enc setBuffer:(mw->bias_f32 ? mw->bias_f32 : dummy_buf_)
                        offset:mw->bias_off
                       atIndex:3];
                [enc setBuffer:x_buf offset:x_off atIndex:4];
                [enc setBuffer:y_buf offset:y_off atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                const NSUInteger tgs = (mw->out_features + 15U) / 16U;
                [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_linear_w4a16_prefill_];
                [enc setBuffer:mw->w_u32 offset:mw->w_off atIndex:0];
                [enc setBuffer:mw->scales_f16 offset:mw->scales_off atIndex:1];
                [enc setBuffer:(mw->qzeros_u8 ? mw->qzeros_u8 : dummy_buf_)
                        offset:mw->qzeros_off
                       atIndex:2];
                [enc setBuffer:(mw->bias_f32 ? mw->bias_f32 : dummy_buf_)
                        offset:mw->bias_off
                       atIndex:3];
                [enc setBuffer:x_buf offset:x_off atIndex:4];
                [enc setBuffer:y_buf offset:y_off atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                const NSUInteger tx = (mw->out_features + 15U) / 16U;
                const NSUInteger ty = (batch_rows + 15U) / 16U;
                [enc dispatchThreadgroups:MTLSizeMake(tx, ty, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }
        };

        if (step_active_) {
            NSUInteger x_off = 0, out_off = 0;
            if (!resolve_scratch_offset(x_ptr, x_off) || !resolve_scratch_offset(out_ptr, out_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds linear_quant ptr"));
            }
            const BufferSpan reads[1] = {
                {kBufScratch, x_off,
                 static_cast<NSUInteger>(batch_rows) * mw->in_features * sizeof(std::uint16_t)}};
            const BufferSpan writes[1] = {
                {kBufScratch, out_off,
                 static_cast<NSUInteger>(batch_rows) * mw->out_features * sizeof(std::uint16_t)}};
            sync_and_record(active_enc_, reads, 1, writes, 1);
            encode_linear(active_enc_, scratch_buf_, x_off, scratch_buf_, out_off);
            return core::Status::Ok();
        }

        // Standalone synchronous fallback (expects FP16 x / out buffers for unit testing).
        @autoreleasepool {
            const std::size_t in_bytes =
                static_cast<std::size_t>(batch_rows) * mw->in_features * sizeof(std::uint16_t);
            const std::size_t out_bytes =
                static_cast<std::size_t>(batch_rows) * mw->out_features * sizeof(std::uint16_t);
            id<MTLBuffer> xb = [dev_ newBufferWithLength:in_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> yb = [dev_ newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
            std::memcpy(xb.contents, x_ptr, in_bytes);
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            encode_linear(enc, xb, 0, yb, 0);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            std::memcpy(out_ptr, yb.contents, out_bytes);
        }
        return core::Status::Ok();
    }

    core::Status inject_token_embeddings(const float* features,
                                         const std::int32_t* rows,
                                         std::uint32_t num_rows,
                                         void* hidden,
                                         std::uint32_t hidden_size) override {
        if (!step_active_ || !scratch_buf_ || !features || !rows || num_rows == 0 ||
            hidden_size == 0) {
            return abort_with(core::Status::InvalidArgument("Invalid Metal embedding injection args"));
        }
        NSUInteger hidden_off = 0;
        if (!resolve_scratch_offset(hidden, hidden_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds Metal hidden ptr"));
        }
        if (active_enc_ || active_cmd_) flush_active_encoding();
        auto* base = reinterpret_cast<std::uint16_t*>(
            static_cast<std::uint8_t*>(scratch_buf_.contents) + hidden_off);
        const std::size_t cap = (scratch_buf_.length - hidden_off) / sizeof(std::uint16_t);
        for (std::uint32_t r = 0; r < num_rows; ++r) {
            const std::int32_t row = rows[r];
            if (row < 0) {
                reopen_active_encoding();
                return core::Status::InvalidArgument("Negative vision token row");
            }
            const std::size_t off = static_cast<std::size_t>(row) * hidden_size;
            if (off + hidden_size > cap) {
                reopen_active_encoding();
                return core::Status::InvalidArgument("Metal vision injection out of bounds");
            }
            const float* src = features + static_cast<std::size_t>(r) * hidden_size;
            for (std::uint32_t c = 0; c < hidden_size; ++c) {
                base[off + c] = core::gguf_f32_to_fp16(src[c]);
            }
        }
        reopen_active_encoding();
        if (!active_enc_) return core::Status::InternalError("Metal encoder reopen failed");
        return core::Status::Ok();
    }

    core::Status qk_norm_rope_and_append_kv_mrope(
        void* q_buf_ptr, void* k_buf_ptr, const void* v_buf_ptr, const core::DeviceSlice& q_norm_w,
        const core::DeviceSlice& k_norm_w, void* kv_cache_k_ptr, void* kv_cache_v_ptr,
        const std::int32_t* block_table, const std::int32_t* positions,
        const std::int32_t* token_seq_slots, std::uint32_t num_tokens,
        std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
        std::uint32_t block_size, std::uint32_t max_blocks_per_seq, float rope_theta,
        float rms_eps, const float* rope_inv_freq, const std::int32_t* positions_t,
        const std::int32_t* positions_h, const std::int32_t* positions_w,
        std::uint32_t mrope_s0, std::uint32_t mrope_s1) override {
        if (!positions_t || !positions_h || !positions_w) {
            return qk_norm_rope_and_append_kv(
                q_buf_ptr, k_buf_ptr, v_buf_ptr, q_norm_w, k_norm_w, kv_cache_k_ptr,
                kv_cache_v_ptr, block_table, positions, token_seq_slots, num_tokens, num_q_heads,
                num_kv_heads, head_dim, block_size, max_blocks_per_seq, rope_theta, rms_eps,
                rope_inv_freq);
        }
        if (!step_active_) {
            return core::Status::NotSupported("Standalone qk_norm_rope outside step");
        }
        NSUInteger q_off = 0, k_off = 0, v_off = 0;
        if (!resolve_scratch_offset(q_buf_ptr, q_off) ||
            !resolve_scratch_offset(k_buf_ptr, k_off) ||
            !resolve_scratch_offset(v_buf_ptr, v_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds q/k/v scratch ptr"));
        }

        if (!kv_meta_copied_this_step_) {
            if (max_blocks_per_seq > kv_plan_.max_blocks_per_seq) {
                return abort_with(core::Status::InvalidArgument(
                    "MvpEngine max_blocks_per_seq exceeds MetalSessionOptions::max_seq_len"));
            }
            std::uint32_t max_slot = 0;
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                if (token_seq_slots[t] < 0 ||
                    static_cast<std::uint32_t>(token_seq_slots[t]) >= kv_plan_.max_seqs) {
                    return abort_with(core::Status::InvalidArgument("seq_slot out of Metal bounds"));
                }
                max_slot = std::max(max_slot, static_cast<std::uint32_t>(token_seq_slots[t]));
            }
            if (auto st = ensure_arena_kv_for_step(kv_cache_k_ptr, kv_cache_v_ptr, positions,
                                                   token_seq_slots, block_table, num_tokens,
                                                   block_size, max_blocks_per_seq);
                !st.ok()) {
                return abort_with(st);
            }
            auto* meta_base = reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents);
            std::memcpy(meta_base + meta_layout_.positions_off, positions,
                        static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
            std::memcpy(meta_base + meta_layout_.positions_t_off, positions_t,
                        static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
            std::memcpy(meta_base + meta_layout_.positions_h_off, positions_h,
                        static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
            std::memcpy(meta_base + meta_layout_.positions_w_off, positions_w,
                        static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
            std::memcpy(meta_base + meta_layout_.token_seq_slots_off, token_seq_slots,
                        static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
            const std::int32_t* bt_src =
                tiered_kv_.active ? tiered_kv_.append_block_table.data() : block_table;
            std::memcpy(meta_base + meta_layout_.block_table_off, bt_src,
                        static_cast<std::size_t>(max_slot + 1U) * max_blocks_per_seq *
                            sizeof(std::int32_t));
            kv_max_seq_slots_this_step_ = max_slot + 1U;
            kv_meta_copied_this_step_ = true;
        }
        NSUInteger kv_k_off = 0, kv_v_off = 0;
        if (!resolve_kv_offsets(kv_cache_k_ptr, kv_cache_v_ptr, kv_k_off, kv_v_off)) {
            return abort_with(core::Status::InvalidArgument("KV cache offset exceeds Metal pool"));
        }

        const auto qn_ref = q_norm_w.ptr ? lookup_device_slice(q_norm_w) : MetalBufferRef{};
        const auto kn_ref = k_norm_w.ptr ? lookup_device_slice(k_norm_w) : MetalBufferRef{};
        const std::uint32_t v_half_elems =
            static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes >> 1);
        QkMropeParams p{
            num_tokens,
            num_q_heads,
            num_kv_heads,
            head_dim,
            block_size,
            max_blocks_per_seq,
            (qn_ref.buf != nil) ? 1U : 0U,
            (kn_ref.buf != nil) ? 1U : 0U,
            rope_theta,
            rms_eps,
            v_half_elems,
            1U,
            rope_inv_freq != nullptr ? 1U : 0U,
            mrope_s0,
            mrope_s1,
            0U,
        };

        const NSUInteger q_bytes =
            static_cast<NSUInteger>(num_tokens) * num_q_heads * head_dim * sizeof(std::uint16_t);
        const NSUInteger kv_token_bytes =
            static_cast<NSUInteger>(num_tokens) * num_kv_heads * head_dim * sizeof(std::uint16_t);
        const BufferSpan reads[3] = {
            {kBufScratch, q_off, q_bytes},
            {kBufScratch, k_off, kv_token_bytes},
            {kBufScratch, v_off, kv_token_bytes},
        };
        const BufferSpan writes[3] = {
            {kBufScratch, q_off, q_bytes},
            {kBufScratch, k_off, kv_token_bytes},
            {kBufArena, 0, arena_buf_.length},
        };
        sync_and_record(active_enc_, reads, 3, writes, 3);

        const NSUInteger layer_off256_off =
            meta_layout_.arena_kv_off256_off +
            static_cast<NSUInteger>(cur_layer_idx_) * arena_kv_slots_per_layer_ *
                sizeof(std::uint32_t);
        [active_enc_ setComputePipelineState:pso_qk_norm_rope_mrope_];
        [active_enc_ setBuffer:scratch_buf_ offset:q_off atIndex:0];
        [active_enc_ setBuffer:scratch_buf_ offset:k_off atIndex:1];
        [active_enc_ setBuffer:scratch_buf_ offset:v_off atIndex:2];
        [active_enc_ setBuffer:(qn_ref.buf ? qn_ref.buf : dummy_buf_) offset:qn_ref.offset atIndex:3];
        [active_enc_ setBuffer:(kn_ref.buf ? kn_ref.buf : dummy_buf_) offset:kn_ref.offset atIndex:4];
        [active_enc_ setBuffer:arena_buf_ offset:0 atIndex:5];
        [active_enc_ setBuffer:arena_buf_ offset:0 atIndex:6];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.positions_off atIndex:7];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.token_seq_slots_off atIndex:8];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.block_table_off atIndex:9];
        [active_enc_ setBytes:&p length:sizeof(p) atIndex:10];
        [active_enc_ setBuffer:step_meta_buf_ offset:layer_off256_off atIndex:11];
        if (rope_inv_freq != nullptr) {
            [active_enc_ setBytes:rope_inv_freq
                           length:static_cast<NSUInteger>(head_dim / 2U) * sizeof(float)
                          atIndex:12];
        }
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.positions_t_off atIndex:13];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.positions_h_off atIndex:14];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.positions_w_off atIndex:15];
        [active_enc_ dispatchThreadgroups:MTLSizeMake(num_q_heads + num_kv_heads, num_tokens, 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return core::Status::Ok();
    }


    core::Status qk_norm_rope_and_append_kv(void* q_buf_ptr,
                                            void* k_buf_ptr,
                                            const void* v_buf_ptr,
                                            const core::DeviceSlice& q_norm_w,
                                            const core::DeviceSlice& k_norm_w,
                                            void* kv_cache_k_ptr,
                                            void* kv_cache_v_ptr,
                                            const std::int32_t* block_table,
                                            const std::int32_t* positions,
                                            const std::int32_t* token_seq_slots,
                                            std::uint32_t num_tokens,
                                            std::uint32_t num_q_heads,
                                            std::uint32_t num_kv_heads,
                                            std::uint32_t head_dim,
                                            std::uint32_t block_size,
                                            std::uint32_t max_blocks_per_seq,
                                            float rope_theta,
                                            float rms_eps,
                                            const float* rope_inv_freq = nullptr) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone qk_norm_rope outside step");
        }
        NSUInteger q_off = 0, k_off = 0, v_off = 0;
        if (!resolve_scratch_offset(q_buf_ptr, q_off) ||
            !resolve_scratch_offset(k_buf_ptr, k_off) ||
            !resolve_scratch_offset(v_buf_ptr, v_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds q/k/v scratch ptr"));
        }

        if (!kv_meta_copied_this_step_) {
            if (max_blocks_per_seq > kv_plan_.max_blocks_per_seq) {
                return abort_with(core::Status::InvalidArgument(
                    "MvpEngine max_blocks_per_seq exceeds MetalSessionOptions::max_seq_len"));
            }
            std::uint32_t max_slot = 0;
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                if (token_seq_slots[t] < 0 ||
                    static_cast<std::uint32_t>(token_seq_slots[t]) >= kv_plan_.max_seqs) {
                    return abort_with(core::Status::InvalidArgument("seq_slot out of Metal bounds"));
                }
                max_slot = std::max(max_slot, static_cast<std::uint32_t>(token_seq_slots[t]));
            }
            if (auto st = ensure_arena_kv_for_step(kv_cache_k_ptr, kv_cache_v_ptr, positions,
                                                   token_seq_slots, block_table, num_tokens,
                                                   block_size, max_blocks_per_seq);
                !st.ok()) {
                return abort_with(st);
            }
            auto* meta_base = reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents);
            std::memcpy(meta_base + meta_layout_.positions_off, positions,
                        static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
            std::memcpy(meta_base + meta_layout_.token_seq_slots_off, token_seq_slots,
                        static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
            const std::int32_t* bt_src =
                tiered_kv_.active ? tiered_kv_.append_block_table.data() : block_table;
            std::memcpy(meta_base + meta_layout_.block_table_off, bt_src,
                        static_cast<std::size_t>(max_slot + 1U) * max_blocks_per_seq *
                            sizeof(std::int32_t));
            kv_max_seq_slots_this_step_ = max_slot + 1U;
            kv_meta_copied_this_step_ = true;
        }
        NSUInteger kv_k_off = 0, kv_v_off = 0;
        if (!resolve_kv_offsets(kv_cache_k_ptr, kv_cache_v_ptr, kv_k_off, kv_v_off)) {
            return abort_with(core::Status::InvalidArgument("KV cache offset exceeds Metal pool"));
        }

        const auto qn_ref = q_norm_w.ptr ? lookup_device_slice(q_norm_w) : MetalBufferRef{};
        const auto kn_ref = k_norm_w.ptr ? lookup_device_slice(k_norm_w) : MetalBufferRef{};
        const bool is_byte_kv = (kv_plan_.kv_quant == core::KvCacheQuant::K8V4 ||
                                 kv_plan_.kv_quant == core::KvCacheQuant::Q4_0);
        const std::uint32_t v_half_elems =
            is_byte_kv ? static_cast<std::uint32_t>(kv_plan_.k_block_bytes)
                       : static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes >> 1);
        QkNormRopeParams p{
            num_tokens,
            num_q_heads,
            num_kv_heads,
            head_dim,
            block_size,
            max_blocks_per_seq,
            (qn_ref.buf != nil) ? 1U : 0U,
            (kn_ref.buf != nil) ? 1U : 0U,
            rope_theta,
            rms_eps,
            v_half_elems,
            1U,
            rope_inv_freq != nullptr ? 1U : 0U,
        };

        const NSUInteger q_bytes =
            static_cast<NSUInteger>(num_tokens) * num_q_heads * head_dim * sizeof(std::uint16_t);
        const NSUInteger kv_token_bytes =
            static_cast<NSUInteger>(num_tokens) * num_kv_heads * head_dim * sizeof(std::uint16_t);
        const BufferSpan reads[3] = {
            {kBufScratch, q_off, q_bytes},
            {kBufScratch, k_off, kv_token_bytes},
            {kBufScratch, v_off, kv_token_bytes},
        };
        const BufferSpan writes[3] = {
            {kBufScratch, q_off, q_bytes},
            {kBufScratch, k_off, kv_token_bytes},
            {kBufArena, 0, arena_buf_.length},
        };
        sync_and_record(active_enc_, reads, 3, writes, 3);

        const NSUInteger layer_off256_off =
            meta_layout_.arena_kv_off256_off +
            static_cast<NSUInteger>(cur_layer_idx_) * arena_kv_slots_per_layer_ *
                sizeof(std::uint32_t);
        [active_enc_ setComputePipelineState:(kv_plan_.kv_quant == core::KvCacheQuant::Q4_0
                                                   ? pso_qk_norm_rope_q4_
                                                   : (kv_plan_.kv_quant == core::KvCacheQuant::K8V4
                                                          ? pso_qk_norm_rope_k8v4_
                                                          : pso_qk_norm_rope_append_kv_))];
        [active_enc_ setBuffer:scratch_buf_ offset:q_off atIndex:0];
        [active_enc_ setBuffer:scratch_buf_ offset:k_off atIndex:1];
        [active_enc_ setBuffer:scratch_buf_ offset:v_off atIndex:2];
        [active_enc_ setBuffer:(qn_ref.buf ? qn_ref.buf : dummy_buf_) offset:qn_ref.offset atIndex:3];
        [active_enc_ setBuffer:(kn_ref.buf ? kn_ref.buf : dummy_buf_) offset:kn_ref.offset atIndex:4];
        [active_enc_ setBuffer:arena_buf_ offset:0 atIndex:5];
        [active_enc_ setBuffer:arena_buf_ offset:0 atIndex:6];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.positions_off atIndex:7];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.token_seq_slots_off atIndex:8];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.block_table_off atIndex:9];
        [active_enc_ setBytes:&p length:sizeof(p) atIndex:10];
        [active_enc_ setBuffer:step_meta_buf_ offset:layer_off256_off atIndex:11];
        if (rope_inv_freq != nullptr) {
            [active_enc_ setBytes:rope_inv_freq
                           length:static_cast<NSUInteger>(head_dim / 2U) * sizeof(float)
                          atIndex:12];
        }
        [active_enc_ dispatchThreadgroups:MTLSizeMake(num_q_heads + num_kv_heads, num_tokens, 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return core::Status::Ok();
    }

    core::Status paged_attention(const void* q_buf_ptr,
                                 const void* kv_cache_k_ptr,
                                 const void* kv_cache_v_ptr,
                                 const std::int32_t* /*block_table*/,
                                 const std::int32_t* seq_lens,
                                 const std::int32_t* /*positions*/,
                                 const std::int32_t* /*token_seq_slots*/,
                                 void* attn_out_ptr,
                                 std::uint32_t num_tokens,
                                 std::uint32_t num_q_heads,
                                 std::uint32_t num_kv_heads,
                                 std::uint32_t head_dim,
                                 std::uint32_t block_size,
                                 std::uint32_t max_blocks_per_seq) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone paged_attention outside step");
        }
        NSUInteger q_off = 0, out_off = 0, kv_k_off = 0, kv_v_off = 0;
        if (!resolve_scratch_offset(q_buf_ptr, q_off) ||
            !resolve_scratch_offset(attn_out_ptr, out_off) ||
            !resolve_kv_offsets(kv_cache_k_ptr, kv_cache_v_ptr, kv_k_off, kv_v_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds paged_attention ptr"));
        }

        if (cur_layer_idx_ == 0) {
            std::memcpy(
                reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents) +
                    meta_layout_.seq_lens_off,
                seq_lens, static_cast<std::size_t>(kv_max_seq_slots_this_step_) * sizeof(std::int32_t));
        }

        NSUInteger bt_off = meta_layout_.block_table_off;
        NSUInteger sl_off = meta_layout_.seq_lens_off;
        std::uint32_t attn_bt_stride = max_blocks_per_seq;

        if (tiered_kv_.active && tiered_kv_.has_offloaded_blocks()) {
            const auto* meta_ro = reinterpret_cast<const std::uint8_t*>(step_meta_buf_.contents);
            const std::uint32_t seq_slot = static_cast<std::uint32_t>(
                reinterpret_cast<const std::int32_t*>(meta_ro + meta_layout_.token_seq_slots_off)[0]);
            const std::uint32_t pos_last = static_cast<std::uint32_t>(
                reinterpret_cast<const std::int32_t*>(
                    meta_ro + meta_layout_.positions_off)[num_tokens - 1U]);
            const std::uint32_t true_seq_len = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(seq_lens[seq_slot]), pos_last + 1U);
            const std::uint32_t total_blks = (true_seq_len + block_size - 1U) / block_size;
            const std::size_t half_b = kv_plan_.k_or_v_block_bytes;
            const std::uint32_t bank = cur_layer_idx_ & 1U;
            const std::size_t bank_base =
                static_cast<std::size_t>(bank) * tiered_kv_.stage_cap_per_bank;
            auto* arena_base = reinterpret_cast<std::uint8_t*>(arena_buf_.contents);

            if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8) {
                const auto t_q0 = std::chrono::steady_clock::now();
                if (auto st = flush_and_reopen_command_buffer(); !st.ok()) {
                    return abort_with(st);
                }
                const std::uint32_t q_elems = num_q_heads * head_dim;
                const std::uint32_t query_rows = num_tokens <= 8U ? num_tokens : 1U;
                const std::uint32_t query_start = query_rows == 1U ? num_tokens - 1U : 0U;
                const auto* q_h16 = reinterpret_cast<const std::uint16_t*>(
                    static_cast<const std::uint8_t*>(scratch_buf_.contents) + q_off +
                    static_cast<std::size_t>(query_start) * q_elems * sizeof(std::uint16_t));
                fp16_row_to_f32(q_h16, tiered_kv_.q_f32_tmp.data(), q_elems * query_rows);
                tiered_kv_.prof_q_sync_ns += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t_q0)
                        .count());
                for (std::uint32_t s = 0; s < tiered_kv_.stage_slots_total; ++s) {
                    const std::int32_t stage_phys = tiered_kv_.stage_phys_slots[s];
                    const std::size_t h_idx =
                        static_cast<std::size_t>(cur_layer_idx_) * arena_kv_slots_per_layer_ +
                        static_cast<std::uint32_t>(stage_phys);
                    const std::uint64_t arena_off = arena_.kv_block_offset_bytes(
                        static_cast<std::uint32_t>(arena_kv_handles_[h_idx]));
                    tiered_kv_.stage_k_ptrs_tmp[s] = arena_base + arena_off;
                    tiered_kv_.stage_v_ptrs_tmp[s] = arena_base + arena_off + half_b;
                }
                const std::uint32_t end_lb =
                    std::min(total_blks, tiered_kv_.cfg.max_blocks_per_seq);
                const float* ext_scores = nullptr;
                const std::uint8_t* layer_meta =
                    tiered_kv_.mgr.layer_page_meta_ptr(cur_layer_idx_);
                const std::size_t meta_stride = tiered_kv_.mgr.page_meta_bytes_per_block();
                if (query_rows == 1U && layer_meta && meta_stride > 0U && end_lb > 0U && mode_b_team_) {
                    const auto t_sc0 = std::chrono::steady_clock::now();
                    prepare_mode_b_query_split(tiered_kv_.q_f32_tmp.data(), num_q_heads, head_dim,
                                               mode_b_q_sum_.data(), mode_b_q_pos_.data(),
                                               mode_b_q_neg_.data());
                    const std::uint8_t* seq_meta =
                        layer_meta + static_cast<std::size_t>(seq_slot) *
                                         tiered_kv_.cfg.max_blocks_per_seq * meta_stride;
                    float* scores_out = tiered_kv_.mode_b_lb_scores_tmp.data();
                    const std::size_t chunk = std::max<std::size_t>(
                        32U, ((end_lb / (std::max<std::uint32_t>(1U, mode_b_threads_) * 2U)) +
                              15U) &
                                 ~std::size_t(15U));
                    mode_b_team_->parallel_for(
                        end_lb,
                        [&](std::size_t b0, std::size_t e0) {
                            score_mode_b_metadata_simd_range(
                                mode_b_topo_.isa, seq_meta, meta_stride,
                                static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(e0),
                                mode_b_q_sum_.data(), mode_b_q_pos_.data(), mode_b_q_neg_.data(),
                                num_q_heads, num_kv_heads, head_dim, scores_out);
                        },
                        chunk);
                    tiered_kv_.mgr.record_external_score_ns(static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t_sc0)
                            .count()));
                    ext_scores = scores_out;
                }
                std::uint32_t topk_cnt = 0;
                std::uint32_t dirty_cnt = 0;
                if (auto st = tiered_kv_.mgr.resolve_mode_b_layer_cached(
                        seq_slot, cur_layer_idx_, total_blks, tiered_kv_.q_f32_tmp.data(),
                        num_q_heads, tiered_kv_.stage_k_ptrs_tmp.data(),
                        tiered_kv_.stage_v_ptrs_tmp.data(), tiered_kv_.selected_lbs_tmp.data(),
                        topk_cnt, nullptr, dirty_cnt, ext_scores, query_rows);
                    !st.ok()) {
                    return abort_with(st);
                }

                const std::size_t row_c =
                    static_cast<std::size_t>(seq_slot) * tiered_kv_.compact_max_blocks;
                const std::uint32_t out_n = tiered_kv_.build_mode_b_compact_table_from_slots(
                    seq_slot, true_seq_len, block_size, tiered_kv_.selected_lbs_tmp.data(),
                    topk_cnt);

                const NSUInteger layer_cbt_off =
                    meta_layout_.compact_block_table_off +
                    static_cast<NSUInteger>(cur_layer_idx_) * tiered_kv_.cfg.max_seqs *
                        tiered_kv_.compact_max_blocks * sizeof(std::int32_t);
                const NSUInteger layer_csl_off =
                    meta_layout_.compact_seq_lens_off +
                    static_cast<NSUInteger>(cur_layer_idx_) * tiered_kv_.cfg.max_seqs *
                        sizeof(std::int32_t);
                auto* m_u8 = reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents);
                std::memcpy(m_u8 + layer_cbt_off + row_c * sizeof(std::int32_t),
                            tiered_kv_.compact_block_table.data() + row_c,
                            static_cast<std::size_t>(out_n) * sizeof(std::int32_t));
                reinterpret_cast<std::int32_t*>(m_u8 + layer_csl_off)[seq_slot] =
                    tiered_kv_.compact_seq_lens[seq_slot];
                bt_off = layer_cbt_off;
                sl_off = layer_csl_off;
                attn_bt_stride = tiered_kv_.compact_max_blocks;
            } else {
                // Mode A lossless restore + layer-ahead prefetch directly into shared Arena.
                const std::size_t row_l =
                    static_cast<std::size_t>(seq_slot) * tiered_kv_.cfg.max_blocks_per_seq;
                const std::size_t row_c =
                    static_cast<std::size_t>(seq_slot) * tiered_kv_.compact_max_blocks;
                tiered_kv_.restore_lbs_tmp.clear();
                for (std::uint32_t lb = 0; lb < total_blks; ++lb) {
                    if (tiered_kv_.logical_to_phys[row_l + lb] < 0 &&
                        tiered_kv_.mgr.block_tier(seq_slot, lb) != core::KvResidencyTier::Unallocated) {
                        tiered_kv_.restore_lbs_tmp.push_back(lb);
                    }
                }
                if (!tiered_kv_.restore_lbs_tmp.empty()) {
                    if (cur_layer_idx_ + 1U < cfg_.num_hidden_layers) {
                        if (auto st = tiered_kv_.mgr.submit_layer_restore_prefetch(
                                seq_slot, cur_layer_idx_ + 1U, tiered_kv_.restore_lbs_tmp.data(),
                                tiered_kv_.restore_lbs_tmp.size(), (cur_layer_idx_ + 1U) & 1U);
                            !st.ok()) {
                            return abort_with(st);
                        }
                    }
                    for (std::size_t i = 0; i < tiered_kv_.restore_lbs_tmp.size(); ++i) {
                        const std::int32_t stage_phys = tiered_kv_.stage_phys_slots[bank_base + i];
                        const std::size_t h_idx =
                            static_cast<std::size_t>(cur_layer_idx_) * arena_kv_slots_per_layer_ +
                            static_cast<std::uint32_t>(stage_phys);
                        const std::uint64_t arena_off = arena_.kv_block_offset_bytes(
                            static_cast<std::uint32_t>(arena_kv_handles_[h_idx]));
                        tiered_kv_.stage_k_ptrs_tmp[i] = arena_base + arena_off;
                        tiered_kv_.stage_v_ptrs_tmp[i] = arena_base + arena_off + half_b;
                    }
                    if (auto st = tiered_kv_.mgr.wait_and_materialize_layer_restore(
                            seq_slot, cur_layer_idx_, tiered_kv_.restore_lbs_tmp.data(),
                            tiered_kv_.restore_lbs_tmp.size(), tiered_kv_.stage_k_ptrs_tmp.data(),
                            tiered_kv_.stage_v_ptrs_tmp.data(), bank);
                        !st.ok()) {
                        return abort_with(st);
                    }
                }
                std::size_t r_idx = 0;
                for (std::uint32_t lb = 0; lb < total_blks; ++lb) {
                    const std::int32_t p_id = tiered_kv_.logical_to_phys[row_l + lb];
                    if (p_id >= 0) {
                        tiered_kv_.compact_block_table[row_c + lb] = p_id;
                    } else {
                        tiered_kv_.compact_block_table[row_c + lb] =
                            tiered_kv_.stage_phys_slots[bank_base + r_idx++];
                    }
                }
                const NSUInteger layer_cbt_off =
                    meta_layout_.compact_block_table_off +
                    static_cast<NSUInteger>(cur_layer_idx_) * tiered_kv_.cfg.max_seqs *
                        tiered_kv_.compact_max_blocks * sizeof(std::int32_t);
                auto* m_u8 = reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents);
                std::memcpy(m_u8 + layer_cbt_off + row_c * sizeof(std::int32_t),
                            tiered_kv_.compact_block_table.data() + row_c,
                            static_cast<std::size_t>(total_blks) * sizeof(std::int32_t));
                bt_off = layer_cbt_off;
                attn_bt_stride = tiered_kv_.compact_max_blocks;
            }
        }

        const std::uint32_t v_half_elems =
            (kv_plan_.kv_quant == core::KvCacheQuant::K8V4 ||
             kv_plan_.kv_quant == core::KvCacheQuant::Q4_0)
                ? static_cast<std::uint32_t>(kv_plan_.k_block_bytes)
                : static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes >> 1);
        PagedAttnParams p{
            num_tokens,
            num_q_heads,
            num_kv_heads,
            head_dim,
            block_size,
            attn_bt_stride,
            1.0f / std::sqrt(static_cast<float>(head_dim)),
            v_half_elems,
            1U,
            sl_off != meta_layout_.seq_lens_off ? 1U : 0U,
        };

        const NSUInteger q_bytes =
            static_cast<NSUInteger>(num_tokens) * num_q_heads * head_dim * sizeof(std::uint16_t);
        const BufferSpan reads[2] = {
            {kBufScratch, q_off, q_bytes},
            {kBufArena, 0, arena_buf_.length},
        };
        const BufferSpan writes[1] = {{kBufScratch, out_off, q_bytes}};
        sync_and_record(active_enc_, reads, 2, writes, 1);

        const NSUInteger layer_off256_off =
            meta_layout_.arena_kv_off256_off +
            static_cast<NSUInteger>(cur_layer_idx_) * arena_kv_slots_per_layer_ *
                sizeof(std::uint32_t);
        [active_enc_ setComputePipelineState:(kv_plan_.kv_quant == core::KvCacheQuant::Q4_0
                                                   ? pso_paged_attention_q4_
                                                   : (kv_plan_.kv_quant == core::KvCacheQuant::K8V4
                                                          ? pso_paged_attention_k8v4_
                                                          : pso_paged_attention_))];
        [active_enc_ setBuffer:scratch_buf_ offset:q_off atIndex:0];
        [active_enc_ setBuffer:arena_buf_ offset:0 atIndex:1];
        [active_enc_ setBuffer:arena_buf_ offset:0 atIndex:2];
        [active_enc_ setBuffer:step_meta_buf_ offset:bt_off atIndex:3];
        [active_enc_ setBuffer:step_meta_buf_ offset:sl_off atIndex:4];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.positions_off atIndex:5];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.token_seq_slots_off atIndex:6];
        [active_enc_ setBuffer:scratch_buf_ offset:out_off atIndex:7];
        [active_enc_ setBytes:&p length:sizeof(p) atIndex:8];
        [active_enc_ setBuffer:step_meta_buf_ offset:layer_off256_off atIndex:9];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.seq_lens_off atIndex:10];
        [active_enc_ dispatchThreadgroups:MTLSizeMake(num_q_heads, num_tokens, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        ++cur_layer_idx_;
        return core::Status::Ok();
    }

    core::Status swiglu(const void* gate_ptr,
                        const void* up_ptr,
                        void* out_ptr,
                        std::uint32_t rows,
                        std::uint32_t inter_dim) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone swiglu outside step");
        }
        NSUInteger g_off = 0, u_off = 0, o_off = 0;
        if (!resolve_scratch_offset(gate_ptr, g_off) || !resolve_scratch_offset(up_ptr, u_off) ||
            !resolve_scratch_offset(out_ptr, o_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds swiglu ptr"));
        }
        const std::uint32_t count = rows * inter_dim;
        const NSUInteger bytes = static_cast<NSUInteger>(count) * sizeof(std::uint16_t);
        const BufferSpan reads[2] = {{kBufScratch, g_off, bytes}, {kBufScratch, u_off, bytes}};
        const BufferSpan writes[1] = {{kBufScratch, o_off, bytes}};
        sync_and_record(active_enc_, reads, 2, writes, 1);

        ElementwiseParams p{count, 0, 0, 0, 0, 0, 0, 0};
        [active_enc_ setComputePipelineState:pso_swiglu_];
        [active_enc_ setBuffer:scratch_buf_ offset:g_off atIndex:0];
        [active_enc_ setBuffer:scratch_buf_ offset:u_off atIndex:1];
        [active_enc_ setBuffer:scratch_buf_ offset:o_off atIndex:2];
        [active_enc_ setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger tg = std::min<NSUInteger>(256, pso_swiglu_.maxTotalThreadsPerThreadgroup);
        [active_enc_ dispatchThreads:MTLSizeMake(count, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        return core::Status::Ok();
    }

    core::Status add_residual(const void* addend_ptr,
                              void* accum_io_ptr,
                              std::uint32_t count) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone add_residual outside step");
        }
        NSUInteger add_off = 0, acc_off = 0;
        if (!resolve_scratch_offset(addend_ptr, add_off) ||
            !resolve_scratch_offset(accum_io_ptr, acc_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds add_residual ptr"));
        }
        const NSUInteger bytes = static_cast<NSUInteger>(count) * sizeof(std::uint16_t);
        const BufferSpan reads[2] = {{kBufScratch, add_off, bytes}, {kBufScratch, acc_off, bytes}};
        const BufferSpan writes[1] = {{kBufScratch, acc_off, bytes}};
        sync_and_record(active_enc_, reads, 2, writes, 1);

        ElementwiseParams p{count, 0, 0, 0, 0, 0, 0, 0};
        [active_enc_ setComputePipelineState:pso_add_residual_];
        [active_enc_ setBuffer:scratch_buf_ offset:add_off atIndex:0];
        [active_enc_ setBuffer:scratch_buf_ offset:acc_off atIndex:1];
        [active_enc_ setBytes:&p length:sizeof(p) atIndex:2];
        const NSUInteger tg =
            std::min<NSUInteger>(256, pso_add_residual_.maxTotalThreadsPerThreadgroup);
        [active_enc_ dispatchThreads:MTLSizeMake(count, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        return core::Status::Ok();
    }

    core::Status moe_router_topk(const void* hidden_ptr,
                                   const core::DeviceSlice& router_w,
                                   std::int32_t* topk_ids_out,
                                   float* topk_weights_out,
                                   std::uint32_t num_tokens,
                                   std::uint32_t hidden_size,
                                   std::uint32_t num_experts,
                                   std::uint32_t top_k,
                                   bool norm_topk_prob) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone moe_router_topk outside step");
        }
        if (num_experts > 256) {
            return abort_with(core::Status::NotSupported("Metal MoE router supports <= 256 experts"));
        }
        const auto rw_ref = lookup_device_slice(router_w);
        NSUInteger h_off = 0, ids_off = 0, w_off = 0;
        if (!rw_ref.buf || !resolve_scratch_offset(hidden_ptr, h_off) ||
            !resolve_scratch_offset(topk_ids_out, ids_off) ||
            !resolve_scratch_offset(topk_weights_out, w_off)) {
            return abort_with(core::Status::InvalidArgument("Invalid moe_router_topk buffers"));
        }
        const BufferSpan reads[1] = {
            {kBufScratch, h_off,
             static_cast<NSUInteger>(num_tokens) * hidden_size * sizeof(std::uint16_t)}};
        const BufferSpan writes[2] = {
            {kBufScratch, ids_off,
             static_cast<NSUInteger>(num_tokens) * top_k * sizeof(std::int32_t)},
            {kBufScratch, w_off, static_cast<NSUInteger>(num_tokens) * top_k * sizeof(float)},
        };
        sync_and_record(active_enc_, reads, 1, writes, 2);

        ElementwiseParams p{
            num_tokens, hidden_size, top_k, num_experts, norm_topk_prob ? 1U : 0U, 0, 0, 0};
        [active_enc_ setComputePipelineState:pso_moe_router_topk_];
        [active_enc_ setBuffer:scratch_buf_ offset:h_off atIndex:0];
        [active_enc_ setBuffer:rw_ref.buf offset:rw_ref.offset atIndex:1];
        [active_enc_ setBuffer:scratch_buf_ offset:ids_off atIndex:2];
        [active_enc_ setBuffer:scratch_buf_ offset:w_off atIndex:3];
        [active_enc_ setBytes:&p length:sizeof(p) atIndex:4];
        [active_enc_ dispatchThreadgroups:MTLSizeMake(num_tokens, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return core::Status::Ok();
    }

    core::Status moe_grouped_forward_and_combine(
        const void* hidden_ptr,
        const std::vector<core::ExpertWeightsHandles>& experts,
        const std::int32_t* topk_ids,
        const float* topk_weights,
        void* expert_gate_scratch,
        void* expert_up_scratch,
        void* expert_out_scratch,
        void* out_accum,
        std::uint32_t num_tokens,
        std::uint32_t hidden_size,
        std::uint32_t moe_inter_size,
        std::uint32_t top_k) override {
        if (!step_active_ || experts.empty()) {
            return abort_with(core::Status::InvalidArgument("Invalid MoE grouped forward state"));
        }
        NSUInteger h_off = 0, ids_off = 0, tw_off = 0, eg_off = 0, eu_off = 0, eo_off = 0,
                   acc_off = 0;
        if (!resolve_scratch_offset(hidden_ptr, h_off) ||
            !resolve_scratch_offset(topk_ids, ids_off) ||
            !resolve_scratch_offset(topk_weights, tw_off) ||
            !resolve_scratch_offset(expert_gate_scratch, eg_off) ||
            !resolve_scratch_offset(expert_up_scratch, eu_off) ||
            !resolve_scratch_offset(expert_out_scratch, eo_off) ||
            !resolve_scratch_offset(out_accum, acc_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds MoE scratch ptr"));
        }

        const auto* gw0 = static_cast<const MetalQuantLinearWeight*>(experts[0].gate_proj.impl);
        const auto* uw0 = static_cast<const MetalQuantLinearWeight*>(experts[0].up_proj.impl);
        const auto* dw0 = static_cast<const MetalQuantLinearWeight*>(experts[0].down_proj.impl);
        if (!gw0 || !uw0 || !dw0) {
            return abort_with(core::Status::InvalidArgument("Null MoE expert Metal handle"));
        }

        const std::uint32_t total_slots = num_tokens * top_k;
        auto encode_moe_proj = [&](const MetalQuantLinearWeight* mw, NSUInteger x_off,
                                   NSUInteger y_off, std::uint32_t x_per_slot) {
            const bool asym = (mw->zero_mode == core::QuantZeroMode::AsymmetricPerGroup);
            MoeQuantLinearParams mp{
                mw->in_features,
                mw->out_features,
                mw->group_size,
                mw->in_features / mw->group_size,
                total_slots,
                top_k,
                asym ? 1U : 0U,
                mw->has_bias ? 1U : 0U,
                mw->in_features / 8U,
                x_per_slot,
                mw->w_stride_words,
                mw->sz_stride_elems,
            };
            const std::uint32_t x_rows = (x_per_slot != 0U) ? total_slots : num_tokens;
            const BufferSpan reads[2] = {
                {kBufScratch, x_off,
                 static_cast<NSUInteger>(x_rows) * mw->in_features * sizeof(std::uint16_t)},
                {kBufScratch, ids_off,
                 static_cast<NSUInteger>(total_slots) * sizeof(std::int32_t)},
            };
            const BufferSpan writes[1] = {
                {kBufScratch, y_off,
                 static_cast<NSUInteger>(total_slots) * mw->out_features * sizeof(std::uint16_t)},
            };
            sync_and_record(active_enc_, reads, 2, writes, 1);
            [active_enc_ setComputePipelineState:pso_moe_linear_indirect_];
            [active_enc_ setBuffer:mw->w_u32 offset:0 atIndex:0];
            [active_enc_ setBuffer:mw->scales_f16 offset:0 atIndex:1];
            [active_enc_ setBuffer:(mw->qzeros_u8 ? mw->qzeros_u8 : dummy_buf_) offset:0 atIndex:2];
            [active_enc_ setBuffer:(mw->bias_f32 ? mw->bias_f32 : dummy_buf_) offset:0 atIndex:3];
            [active_enc_ setBuffer:scratch_buf_ offset:x_off atIndex:4];
            [active_enc_ setBuffer:scratch_buf_ offset:ids_off atIndex:5];
            [active_enc_ setBuffer:scratch_buf_ offset:y_off atIndex:6];
            [active_enc_ setBytes:&mp length:sizeof(mp) atIndex:7];
            [active_enc_ dispatchThreadgroups:MTLSizeMake((mw->out_features + 3U) / 4U, total_slots, 1)
                       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        // 1. gate_proj + up_proj indirectly indexed via topk_ids on GPU.
        encode_moe_proj(gw0, h_off, eg_off, 0U);
        encode_moe_proj(uw0, h_off, eu_off, 0U);

        // 2. SwiGLU across [total_slots, moe_inter_size].
        if (auto st = swiglu(expert_gate_scratch, expert_up_scratch, expert_gate_scratch,
                             total_slots, moe_inter_size);
            !st.ok()) {
            return st;
        }

        // 3. down_proj indirectly indexed via topk_ids -> expert_out_scratch.
        encode_moe_proj(dw0, eg_off, eo_off, 1U);

        // 4. Weighted expert combine -> out_accum.
        const BufferSpan reduce_reads[2] = {
            {kBufScratch, eo_off,
             static_cast<NSUInteger>(total_slots) * hidden_size * sizeof(std::uint16_t)},
            {kBufScratch, tw_off, static_cast<NSUInteger>(total_slots) * sizeof(float)},
        };
        const BufferSpan reduce_writes[1] = {
            {kBufScratch, acc_off,
             static_cast<NSUInteger>(num_tokens) * hidden_size * sizeof(std::uint16_t)},
        };
        sync_and_record(active_enc_, reduce_reads, 2, reduce_writes, 1);

        ElementwiseParams rp{num_tokens, hidden_size, top_k, 0, 0, 0, 0, 0};
        [active_enc_ setComputePipelineState:pso_moe_weighted_reduce_];
        [active_enc_ setBuffer:scratch_buf_ offset:eo_off atIndex:0];
        [active_enc_ setBuffer:scratch_buf_ offset:tw_off atIndex:1];
        [active_enc_ setBuffer:scratch_buf_ offset:acc_off atIndex:2];
        [active_enc_ setBytes:&rp length:sizeof(rp) atIndex:3];
        const NSUInteger tg =
            std::min<NSUInteger>(256, pso_moe_weighted_reduce_.maxTotalThreadsPerThreadgroup);
        [active_enc_ dispatchThreads:MTLSizeMake(hidden_size, num_tokens, 1)
               threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        return core::Status::Ok();
    }

    core::Status moe_shared_expert_add(const void* hidden_ptr,
                                       const core::ExpertWeightsHandles& shared_expert,
                                       const core::DeviceSlice& shared_expert_gate_w,
                                       void* shared_gate_scratch,
                                       void* shared_up_scratch,
                                       void* shared_out_scratch,
                                       void* accum_io_ptr,
                                       std::uint32_t num_tokens,
                                       std::uint32_t hidden_size,
                                       std::uint32_t shared_inter_size) override {
        if (auto st = linear_quant(
                hidden_ptr, shared_expert.gate_proj, shared_gate_scratch, num_tokens);
            !st.ok()) {
            return st;
        }
        if (auto st = linear_quant(
                hidden_ptr, shared_expert.up_proj, shared_up_scratch, num_tokens);
            !st.ok()) {
            return st;
        }
        if (auto st = swiglu(shared_gate_scratch, shared_up_scratch, shared_gate_scratch,
                             num_tokens, shared_inter_size);
            !st.ok()) {
            return st;
        }
        if (auto st = linear_quant(
                shared_gate_scratch, shared_expert.down_proj, shared_out_scratch, num_tokens);
            !st.ok()) {
            return st;
        }

        NSUInteger h_off = 0, so_off = 0, acc_off = 0;
        if (!resolve_scratch_offset(hidden_ptr, h_off) ||
            !resolve_scratch_offset(shared_out_scratch, so_off) ||
            !resolve_scratch_offset(accum_io_ptr, acc_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds shared_expert ptr"));
        }
        const auto gw_ref =
            shared_expert_gate_w.ptr ? lookup_device_slice(shared_expert_gate_w) : MetalBufferRef{};
        const NSUInteger h_bytes =
            static_cast<NSUInteger>(num_tokens) * hidden_size * sizeof(std::uint16_t);
        const BufferSpan reads[3] = {{kBufScratch, h_off, h_bytes},
                                     {kBufScratch, so_off, h_bytes},
                                     {kBufScratch, acc_off, h_bytes}};
        const BufferSpan writes[1] = {{kBufScratch, acc_off, h_bytes}};
        sync_and_record(active_enc_, reads, 3, writes, 1);

        ElementwiseParams p{
            num_tokens, hidden_size, 0, 0, (gw_ref.buf != nil) ? 1U : 0U, 0, 0, 0};
        [active_enc_ setComputePipelineState:pso_moe_shared_gate_combine_];
        [active_enc_ setBuffer:scratch_buf_ offset:h_off atIndex:0];
        [active_enc_ setBuffer:(gw_ref.buf ? gw_ref.buf : dummy_buf_) offset:gw_ref.offset atIndex:1];
        [active_enc_ setBuffer:scratch_buf_ offset:so_off atIndex:2];
        [active_enc_ setBuffer:scratch_buf_ offset:acc_off atIndex:3];
        [active_enc_ setBytes:&p length:sizeof(p) atIndex:4];
        [active_enc_ dispatchThreadgroups:MTLSizeMake(num_tokens, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return core::Status::Ok();
    }

    core::Status gather_rows(const void* src_ptr,
                             const std::int32_t* row_indices,
                             void* dst_ptr,
                             std::uint32_t num_rows,
                             std::uint32_t row_elems) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone gather_rows outside step");
        }
        NSUInteger src_off = 0, dst_off = 0;
        if (!resolve_scratch_offset(src_ptr, src_off) ||
            !resolve_scratch_offset(dst_ptr, dst_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds gather_rows ptr"));
        }
        if (num_rows > scratch_plan_.max_seqs) {
            return abort_with(core::Status::InvalidArgument("gather_rows exceeds meta capacity"));
        }
        std::memcpy(reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents) +
                        meta_layout_.last_token_indices_off,
                    row_indices, static_cast<std::size_t>(num_rows) * sizeof(std::int32_t));
        const BufferSpan reads[2] = {
            {kBufScratch, src_off, scratch_buf_.length - src_off},
            {kBufStepMeta, meta_layout_.last_token_indices_off,
             static_cast<NSUInteger>(num_rows) * sizeof(std::int32_t)},
        };
        const BufferSpan writes[1] = {
            {kBufScratch, dst_off,
             static_cast<NSUInteger>(num_rows) * row_elems * sizeof(std::uint16_t)},
        };
        sync_and_record(active_enc_, reads, 2, writes, 1);

        ElementwiseParams p{num_rows, row_elems, 0, 0, 0, 0, 0, 0};
        [active_enc_ setComputePipelineState:pso_gather_rows_];
        [active_enc_ setBuffer:scratch_buf_ offset:src_off atIndex:0];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.last_token_indices_off atIndex:1];
        [active_enc_ setBuffer:scratch_buf_ offset:dst_off atIndex:2];
        [active_enc_ setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger tg =
            std::min<NSUInteger>(256, pso_gather_rows_.maxTotalThreadsPerThreadgroup);
        [active_enc_ dispatchThreads:MTLSizeMake(row_elems, num_rows, 1)
               threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        return core::Status::Ok();
    }

    core::Status lm_head_logits(const void* hidden_ptr,
                                const core::DeviceSlice& lm_head_w,
                                float* logits_out,
                                std::uint32_t num_seqs,
                                std::uint32_t hidden_size,
                                std::uint32_t vocab_size) override {
        if (gguf_lm_head_ && lm_head_w.ptr == gguf_lm_head_.get()) {
            const MetalGgufLinearWeight& gw = *gguf_lm_head_;
            GgufLmHeadParams p{gw.out_features, gw.in_features, num_seqs,
                               static_cast<std::uint32_t>(gw.type),
                               static_cast<std::uint32_t>(gw.row_stride_bytes),
                               gw.block_elems, gw.block_bytes, 0};
            auto encode = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> hb,
                              NSUInteger ho, id<MTLBuffer> lb, NSUInteger lo) {
                [enc setComputePipelineState:pso_lm_head_gguf_];
                [enc setBuffer:gw.w offset:gw.w_off atIndex:0];
                [enc setBuffer:hb offset:ho atIndex:1];
                [enc setBuffer:lb offset:lo atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(gw.out_features, num_seqs, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };
            if (step_active_) {
                NSUInteger h_off = 0, out_off = 0;
                if (!resolve_scratch_offset(hidden_ptr, h_off) ||
                    !resolve_scratch_offset(logits_out, out_off)) {
                    return abort_with(core::Status::InvalidArgument("Out-of-bounds GGUF lm_head ptr"));
                }
                last_lm_logits_off_ = out_off;
                last_lm_logits_floats_ = static_cast<std::size_t>(num_seqs) * vocab_size;
                const BufferSpan reads[1] = {{kBufScratch, h_off,
                    static_cast<NSUInteger>(num_seqs) * hidden_size * sizeof(std::uint16_t)}};
                const BufferSpan writes[1] = {{kBufScratch, out_off,
                    static_cast<NSUInteger>(num_seqs) * vocab_size * sizeof(float)}};
                sync_and_record(active_enc_, reads, 1, writes, 1);
                encode(active_enc_, scratch_buf_, h_off, scratch_buf_, out_off);
                return core::Status::Ok();
            }
            @autoreleasepool {
                const std::size_t in_b =
                    static_cast<std::size_t>(num_seqs) * hidden_size * sizeof(std::uint16_t);
                const std::size_t out_b =
                    static_cast<std::size_t>(num_seqs) * vocab_size * sizeof(float);
                id<MTLBuffer> hb = [dev_ newBufferWithLength:in_b options:MTLResourceStorageModeShared];
                id<MTLBuffer> lb = [dev_ newBufferWithLength:out_b options:MTLResourceStorageModeShared];
                if (!hb || !lb) return core::Status::InternalError("GGUF lm_head alloc");
                std::memcpy(hb.contents, hidden_ptr, in_b);
                id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                encode(enc, hb, 0, lb, 0);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted)
                    return core::Status::InternalError("GGUF lm_head command failed");
                std::memcpy(logits_out, lb.contents, out_b);
            }
            return core::Status::Ok();
        }
        const auto lm_ref = lookup_device_slice(lm_head_w);
        if (!lm_ref.buf) {
            return abort_with(core::Status::InvalidArgument("Unknown lm_head DeviceSlice"));
        }
        LmHeadParams p{vocab_size, hidden_size, num_seqs, 0};

        if (step_active_) {
            NSUInteger h_off = 0, out_off = 0;
            if (!resolve_scratch_offset(hidden_ptr, h_off) ||
                !resolve_scratch_offset(logits_out, out_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds lm_head ptr"));
            }
            last_lm_logits_off_ = out_off;
            last_lm_logits_floats_ = static_cast<std::size_t>(num_seqs) * vocab_size;
            const BufferSpan reads[1] = {
                {kBufScratch, h_off,
                 static_cast<NSUInteger>(num_seqs) * hidden_size * sizeof(std::uint16_t)}};
            const BufferSpan writes[1] = {
                {kBufScratch, out_off,
                 static_cast<NSUInteger>(num_seqs) * vocab_size * sizeof(float)}};
            sync_and_record(active_enc_, reads, 1, writes, 1);
            [active_enc_ setComputePipelineState:pso_lm_head_];
            [active_enc_ setBuffer:lm_ref.buf offset:lm_ref.offset atIndex:0];
            [active_enc_ setBuffer:scratch_buf_ offset:h_off atIndex:1];
            [active_enc_ setBuffer:scratch_buf_ offset:out_off atIndex:2];
            [active_enc_ setBytes:&p length:sizeof(p) atIndex:3];
            [active_enc_ dispatchThreadgroups:MTLSizeMake((vocab_size + 15U) / 16U, num_seqs, 1)
                       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return core::Status::Ok();
        }

        // Standalone synchronous fallback (expects FP16 hidden, outputs FP32 logits).
        @autoreleasepool {
            const std::size_t in_b =
                static_cast<std::size_t>(num_seqs) * hidden_size * sizeof(std::uint16_t);
            const std::size_t out_b =
                static_cast<std::size_t>(num_seqs) * vocab_size * sizeof(float);
            id<MTLBuffer> hb = [dev_ newBufferWithLength:in_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> lb = [dev_ newBufferWithLength:out_b options:MTLResourceStorageModeShared];
            std::memcpy(hb.contents, hidden_ptr, in_b);
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_lm_head_];
            [enc setBuffer:lm_ref.buf offset:lm_ref.offset atIndex:0];
            [enc setBuffer:hb offset:0 atIndex:1];
            [enc setBuffer:lb offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((vocab_size + 15U) / 16U, num_seqs, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            std::memcpy(logits_out, lb.contents, out_b);
        }
        return core::Status::Ok();
    }

    core::Status sample_batch(const float* logits,
                               std::uint32_t num_seqs,
                               std::uint32_t vocab_size,
                               const std::int32_t* const* history_ptrs,
                               const std::uint32_t* history_lens,
                               const core::SamplingParams& params,
                               std::uint64_t* rng_states,
                               std::int32_t* sampled_ids_out) override {
        if (!step_active_)
            return core::Status::NotSupported("Standalone sample_batch outside step");
        if (params.temperature <= 0.0f)
            return sample_greedy_batch(logits, num_seqs, vocab_size, history_ptrs,
                                       history_lens, params, sampled_ids_out);
        // Exact stochastic filtering preserves raw logits for later snapshots.
        if (!num_seqs || num_seqs > scratch_plan_.max_seqs || !rng_states || !sampled_ids_out)
            return abort_with(core::Status::InvalidArgument("Invalid Metal sampling batch"));
        for (std::uint32_t row = 0; row < num_seqs; ++row) {
            SpecResult result{};
            const auto* history = history_ptrs ? history_ptrs[row] : nullptr;
            const auto history_len = history_lens && history ? history_lens[row] : 0U;
            auto st = run_spec_distribution(logits, row, vocab_size, history, history_len,
                                            nullptr, 0, params, 6, nil, 0, false,
                                            rng_states[row], result);
            if (!st.ok()) return st;
            rng_states[row] = result.rng;
            sampled_ids_out[row] = result.token;
        }
        return core::Status::Ok();
    }

    core::Status snapshot_distribution(const float* logits, std::uint32_t row,
                                        std::uint32_t vocab, const std::int32_t* history,
                                        std::uint32_t history_len, const core::SamplingParams& params,
                                        std::uint32_t snapshot_slot, core::DeviceSlice& out,
                                        float& sampled_probability, std::int32_t& sampled_id,
                                        std::uint64_t& rng) override {
        if (snapshot_slot >= spec_distributions_.size())
            return core::Status::InvalidArgument("Metal snapshot slot exceeds preallocated capacity");
        SpecResult result{};
        auto st = run_spec_distribution(logits, row, vocab, history, history_len, nullptr, 0,
                                        params, snapshot_slot, nil, 0, false, rng, result);
        if (!st.ok()) return st;
        spec_distributions_[snapshot_slot].vocab = params.vocab_limit ? std::min(params.vocab_limit, vocab) : vocab;
        out = {&spec_distributions_[snapshot_slot], sizeof(SpeculativeDistribution)};
        sampled_probability = result.probability;
        sampled_id = result.token;
        rng = result.rng;
        return core::Status::Ok();
    }

    core::Status verify_speculative(const float* target_logits, std::uint32_t rows,
                                    std::uint32_t vocab, const core::DeviceSlice* draft_distributions,
                                    const std::int32_t* draft_ids, std::uint32_t draft_count,
                                    const std::int32_t* history, std::uint32_t history_len,
                                    const core::SamplingParams& params, std::uint64_t& rng,
                                    std::uint32_t& accepted, std::int32_t& correction) override {
        accepted = 0;
        correction = -1;
        const std::uint32_t active_vocab = params.vocab_limit ? std::min(params.vocab_limit, vocab) : vocab;
        if (draft_count > 6 || rows < draft_count + 1 ||
            (draft_count && (!draft_ids ||
                (params.temperature > 0.0f && !draft_distributions))))
            return core::Status::InvalidArgument("Invalid Metal speculative verification shape");
        // Validate every descriptor before changing the RNG or publishing acceptance.
        for (std::uint32_t i = 0; params.temperature > 0.0f && i < draft_count; ++i) {
            const auto& slice = draft_distributions[i];
            if (!slice.ptr || slice.byte_size != sizeof(SpeculativeDistribution) ||
                draft_ids[i] < 0 || static_cast<std::uint32_t>(draft_ids[i]) >= active_vocab)
                return core::Status::InvalidArgument("Invalid Metal draft distribution");
            const auto& desc = *static_cast<const SpeculativeDistribution*>(slice.ptr);
            if (desc.magic != SpeculativeDistribution::kMagic || desc.backend != SpeculativeDistribution::Metal ||
                desc.vocab != active_vocab || desc.device != (__bridge void*)dev_ || !desc.probabilities)
                return core::Status::InvalidArgument("Incompatible Metal draft distribution device or vocabulary");
        }
        if (params.temperature <= 0.0f) {
            for (std::uint32_t i = 0; i < draft_count; ++i) {
                if (draft_ids[i] < 0 || static_cast<std::uint32_t>(draft_ids[i]) >= active_vocab)
                    return core::Status::InvalidArgument("Invalid Metal draft token");
            }
            return verify_greedy_rows(target_logits, vocab, active_vocab, draft_ids, draft_count,
                                      history, history_len, params.repetition_penalty, accepted, correction);
        }
        for (std::uint32_t row = 0; row <= draft_count; ++row) {
            id<MTLBuffer> q = nil;
            if (row < draft_count) {
                const auto& desc = *static_cast<const SpeculativeDistribution*>(draft_distributions[row].ptr);
                q = (__bridge id<MTLBuffer>)desc.probabilities;
                if (q.length < static_cast<NSUInteger>(active_vocab) * sizeof(float))
                    return core::Status::InvalidArgument("Metal draft probability buffer is too small");
            }
            SpecResult result{};
            auto st = run_spec_distribution(target_logits, row, vocab, history, history_len,
                                            draft_ids, row, params, 6, q,
                                            row < draft_count ? static_cast<std::uint32_t>(draft_ids[row]) : 0,
                                            row < draft_count, rng, result);
            if (!st.ok()) return st;
            rng = result.rng;
            if (row == draft_count || !result.accepted) {
                correction = result.token;
                return core::Status::Ok();
            }
            ++accepted;
        }
        return core::Status::InternalError("Metal verifier did not produce a correction");
    }

    void rollback_kv_sequence(std::uint32_t slot, std::uint32_t total_tokens) noexcept override {
        if (slot >= kv_plan_.max_seqs) return;
        // Verification has completed all device work before this hook is called.
        if (tiered_kv_.active) {
            tiered_kv_.rollback_sequence(slot, total_tokens, [this](std::int32_t phys) {
                free_phys_block_arena_handles(phys);
            });
            return;
        }
        const std::uint32_t keep_blocks = (total_tokens + kv_plan_.block_size - 1) / kv_plan_.block_size;
        const std::size_t row = static_cast<std::size_t>(slot) * kv_plan_.max_blocks_per_seq;
        for (std::uint32_t lb = keep_blocks; lb < kv_plan_.max_blocks_per_seq; ++lb) {
            const std::int32_t blk = slot_bound_blocks_[row + lb];
            if (blk < 0) continue;
            slot_bound_blocks_[row + lb] = -1;
            release_kv_blocks(&blk, 1);
        }
    }

private:
    core::Status sample_greedy_batch(const float* logits, std::uint32_t rows,
                                     std::uint32_t row_stride,
                                     const std::int32_t* const* histories,
                                     const std::uint32_t* history_lens,
                                     const core::SamplingParams& params,
                                     std::int32_t* sampled_ids) {
        const std::uint32_t active_vocab = params.vocab_limit ? std::min(params.vocab_limit, row_stride) : row_stride;
        if (!logits || !sampled_ids || !host_scratch_base_ || !scratch_buf_ ||
            row_stride != cfg_.vocab_size || !active_vocab || !rows || rows > scratch_plan_.max_seqs ||
            !(params.repetition_penalty > 0.0f))
            return core::Status::InvalidArgument("Invalid Metal greedy sampling arguments");
        const auto base = reinterpret_cast<std::uintptr_t>(host_scratch_base_);
        const auto address = reinterpret_cast<std::uintptr_t>(logits);
        if (address < base) return core::Status::InvalidArgument("Invalid Metal greedy sampling logits sentinel");
        const std::uint64_t offset = address - base;
        const std::uint64_t bytes = static_cast<std::uint64_t>(rows) * row_stride * sizeof(float);
        if (offset < last_lm_logits_off_ || offset + bytes > scratch_buf_.length ||
            offset + bytes > last_lm_logits_off_ + last_lm_logits_floats_ * sizeof(float))
            return core::Status::InvalidArgument("Metal greedy sampling rows exceed valid LM output");
        for (std::uint32_t row = 0; row < rows; ++row) {
            if (params.repetition_penalty != 1.0f && histories && histories[row] && history_lens &&
                history_lens[row] > meta_layout_.rep_history_cap_ints)
                return core::Status::InvalidArgument("Metal greedy sampling history exceeds capacity");
        }
        auto* meta_base = static_cast<std::uint8_t*>(step_meta_buf_.contents);
        GreedyVerifyParams p{active_vocab, row_stride, 1U,
            std::clamp<std::uint32_t>((active_vocab + 255U) / 256U, 1U, 256U),
            0U, 0U, params.repetition_penalty, 0U};
        const std::int32_t no_draft = 0;
        @autoreleasepool {
            if (!active_cmd_) active_cmd_ = [queue_ commandBuffer];
            if (!active_enc_) active_enc_ = [active_cmd_ computeCommandEncoder];
            if (!active_cmd_ || !active_enc_)
                return abort_with(core::Status::InternalError("Cannot encode Metal greedy sampling"));
            for (std::uint32_t row = 0; row < rows; ++row) {
                p.history_len = params.repetition_penalty != 1.0f && histories && histories[row] && history_lens
                    ? history_lens[row] : 0U;
                const NSUInteger history_offset = meta_layout_.rep_history_off +
                    static_cast<NSUInteger>(row) * meta_layout_.rep_history_cap_ints * sizeof(std::int32_t);
                if (p.history_len) std::memcpy(meta_base + history_offset, histories[row],
                                              static_cast<std::size_t>(p.history_len) * sizeof(std::int32_t));
                // Reuse partials only after the previous row's final reduction.
                // All row reductions and model work still share a single wait.
                [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [active_enc_ setComputePipelineState:pso_spec_greedy_s1_];
                [active_enc_ setBuffer:scratch_buf_
                    offset:static_cast<NSUInteger>(offset + static_cast<std::uint64_t>(row) * row_stride * sizeof(float)) atIndex:0];
                [active_enc_ setBuffer:sample_stage_buf_ offset:0 atIndex:1];
                [active_enc_ setBuffer:step_meta_buf_ offset:history_offset atIndex:2];
                [active_enc_ setBytes:&no_draft length:sizeof(no_draft) atIndex:3];
                [active_enc_ setBytes:&p length:sizeof(p) atIndex:4];
                [active_enc_ dispatchThreadgroups:MTLSizeMake(p.stages, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [active_enc_ setComputePipelineState:pso_spec_greedy_s2_];
                [active_enc_ setBuffer:sample_stage_buf_ offset:0 atIndex:0];
                [active_enc_ setBuffer:step_meta_buf_
                    offset:meta_layout_.out_tokens_off + static_cast<NSUInteger>(row) * sizeof(std::int32_t) atIndex:1];
                [active_enc_ setBytes:&p length:sizeof(p) atIndex:2];
                [active_enc_ dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [active_enc_ endEncoding];
            active_enc_ = nil;
            [active_cmd_ commit];
            [active_cmd_ waitUntilCompleted];
            const bool completed = active_cmd_.status == MTLCommandBufferStatusCompleted;
            active_cmd_ = nil;
            abort_active_command_buffer();
            if (!completed) return core::Status::InternalError("Metal greedy sampling command failed");
        }
        std::memcpy(sampled_ids, meta_base + meta_layout_.out_tokens_off,
                    static_cast<std::size_t>(rows) * sizeof(std::int32_t));
        return core::Status::Ok();
    }

    core::Status verify_greedy_rows(const float* logits, std::uint32_t row_stride,
                                    std::uint32_t active_vocab, const std::int32_t* draft_ids,
                                    std::uint32_t draft_count, const std::int32_t* history,
                                    std::uint32_t history_len, float rep_penalty,
                                    std::uint32_t& accepted, std::int32_t& correction) {
        const std::uint32_t rows = draft_count + 1U;
        if (!logits || !host_scratch_base_ || !scratch_buf_ || row_stride != cfg_.vocab_size ||
            !active_vocab || rows > scratch_plan_.max_seqs ||
            history_len > meta_layout_.rep_history_cap_ints || (history_len && !history) || !(rep_penalty > 0.0f))
            return core::Status::InvalidArgument("Invalid Metal batched greedy verification arguments");
        const auto base = reinterpret_cast<std::uintptr_t>(host_scratch_base_);
        const auto address = reinterpret_cast<std::uintptr_t>(logits);
        if (address < base) return core::Status::InvalidArgument("Invalid Metal greedy logits sentinel");
        const std::uint64_t offset = address - base;
        const std::uint64_t bytes = static_cast<std::uint64_t>(rows) * row_stride * sizeof(float);
        if (offset < last_lm_logits_off_ || offset + bytes > scratch_buf_.length ||
            offset + bytes > last_lm_logits_off_ + last_lm_logits_floats_ * sizeof(float))
            return core::Status::InvalidArgument("Metal batched greedy rows exceed valid LM output");
        auto* meta_base = static_cast<std::uint8_t*>(step_meta_buf_.contents);
        if (history_len) std::memcpy(meta_base + meta_layout_.rep_history_off, history,
                                     static_cast<std::size_t>(history_len) * sizeof(std::int32_t));
        std::array<std::int32_t, 6> proposals{};
        if (draft_count) std::copy_n(draft_ids, draft_count, proposals.data());
        GreedyVerifyParams p{active_vocab, row_stride, rows,
            std::clamp<std::uint32_t>((active_vocab + 255U) / 256U, 1U, 256U),
            history_len, draft_count, rep_penalty, 0U};
        @autoreleasepool {
            // Append both reductions to the still-pending model command, so
            // model execution and all M verification rows incur one wait total.
            if (!active_cmd_) active_cmd_ = [queue_ commandBuffer];
            if (!active_enc_) active_enc_ = [active_cmd_ computeCommandEncoder];
            if (!active_cmd_ || !active_enc_)
                return abort_with(core::Status::InternalError("Cannot encode Metal greedy verifier"));
            [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [active_enc_ setComputePipelineState:pso_spec_greedy_s1_];
            [active_enc_ setBuffer:scratch_buf_ offset:static_cast<NSUInteger>(offset) atIndex:0];
            [active_enc_ setBuffer:sample_stage_buf_ offset:0 atIndex:1];
            [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.rep_history_off atIndex:2];
            [active_enc_ setBytes:proposals.data() length:sizeof(proposals) atIndex:3];
            [active_enc_ setBytes:&p length:sizeof(p) atIndex:4];
            [active_enc_ dispatchThreadgroups:MTLSizeMake(p.stages, rows, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [active_enc_ setComputePipelineState:pso_spec_greedy_s2_];
            [active_enc_ setBuffer:sample_stage_buf_ offset:0 atIndex:0];
            [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.out_tokens_off atIndex:1];
            [active_enc_ setBytes:&p length:sizeof(p) atIndex:2];
            [active_enc_ dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [active_enc_ endEncoding];
            active_enc_ = nil;
            [active_cmd_ commit];
            [active_cmd_ waitUntilCompleted];
            const bool completed = active_cmd_.status == MTLCommandBufferStatusCompleted;
            active_cmd_ = nil;
            abort_active_command_buffer();
            if (!completed) return core::Status::InternalError("Metal greedy verification command failed");
        }
        // This is the entire host readback: at most M integer token IDs.
        const auto* ids = reinterpret_cast<const std::int32_t*>(meta_base + meta_layout_.out_tokens_off);
        accepted = 0;
        while (accepted < draft_count && ids[accepted] == draft_ids[accepted]) ++accepted;
        correction = ids[accepted];
        return core::Status::Ok();
    }

    core::Status run_spec_distribution(const float* logits, std::uint32_t row,
                                        std::uint32_t vocab, const std::int32_t* history,
                                        std::uint32_t history_len, const std::int32_t* suffix,
                                        std::uint32_t suffix_len, const core::SamplingParams& params,
                                        std::uint32_t slot, id<MTLBuffer> draft,
                                        std::uint32_t proposed, bool verify, std::uint64_t rng,
                                        SpecResult& result) {
        if (!logits || !host_scratch_base_ || !spec_work_ || vocab != cfg_.vocab_size || !vocab ||
            (history_len && !history) || (suffix_len && !suffix) ||
            static_cast<std::uint64_t>(history_len) + suffix_len > meta_layout_.rep_history_cap_ints ||
            !(params.repetition_penalty > 0.0f))
            return core::Status::InvalidArgument("Invalid Metal speculative distribution arguments");
        // The core's logits pointer is a host scratch sentinel. The actual logits
        // remain in our Metal buffer even after sample_batch closes the step.
        const auto base = reinterpret_cast<std::uintptr_t>(host_scratch_base_);
        const auto address = reinterpret_cast<std::uintptr_t>(logits);
        if (address < base) return core::Status::InvalidArgument("Invalid Metal logits sentinel");
        const std::uint64_t offset = address - base + static_cast<std::uint64_t>(row) * vocab * sizeof(float);
        if (offset + static_cast<std::uint64_t>(vocab) * sizeof(float) > scratch_buf_.length ||
            offset < last_lm_logits_off_ ||
            offset + static_cast<std::uint64_t>(vocab) * sizeof(float) >
                last_lm_logits_off_ + last_lm_logits_floats_ * sizeof(float))
            return core::Status::InvalidArgument("Metal speculative logits row exceeds valid LM output");
        if (active_cmd_) {
            // Finish the concurrent model encoder before touching shared metadata.
            if (auto st = flush_and_reopen_command_buffer(); !st.ok()) return st;
            abort_active_command_buffer();
        }
        auto* history_dst = reinterpret_cast<std::int32_t*>(
            static_cast<std::uint8_t*>(step_meta_buf_.contents) + meta_layout_.rep_history_off);
        if (history_len) std::memcpy(history_dst, history, static_cast<std::size_t>(history_len) * sizeof(std::int32_t));
        if (suffix_len) std::memcpy(history_dst + history_len, suffix, static_cast<std::size_t>(suffix_len) * sizeof(std::int32_t));
        result = {rng, -1, 0, 0.0f};
        std::memcpy(spec_result_.contents, &result, sizeof(result));
        // Keep the physical LM row stride separate from the shared active token
        // domain, since compatible models may pad their output heads differently.
        const std::uint32_t active_vocab = params.vocab_limit ? std::min(params.vocab_limit, vocab) : vocab;
        SpecParams p{active_vocab, spec_padded_vocab_, history_len + suffix_len, params.top_k,
                     params.temperature > 0.0f ? 1.0f / params.temperature : 0.0f,
                     params.top_p, params.repetition_penalty,
                     params.temperature <= 0.0f ? 1U : 0U, 0, 0, proposed, verify ? 1U : 0U};
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!cmd || !enc) return core::Status::InternalError("Cannot encode Metal speculative sampling");
            [enc setComputePipelineState:pso_spec_prepare_];
            [enc setBuffer:scratch_buf_ offset:static_cast<NSUInteger>(offset) atIndex:0];
            [enc setBuffer:step_meta_buf_ offset:meta_layout_.rep_history_off atIndex:1];
            [enc setBuffer:spec_work_ offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(p.padded, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (!p.greedy) {
                [enc setComputePipelineState:pso_spec_sort_];
                [enc setBuffer:spec_work_ offset:0 atIndex:0];
                for (std::uint32_t width = 2; width <= p.padded; width <<= 1) {
                    p.sort_width = width;
                    for (std::uint32_t stride = width >> 1; stride; stride >>= 1) {
                        p.sort_stride = stride;
                        [enc setBytes:&p length:sizeof(p) atIndex:1];
                        [enc dispatchThreads:MTLSizeMake(p.padded, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            }
            if (p.greedy) {
                // Parallel max/sum tree: no single-threaded full-vocabulary scan.
                constexpr std::uint32_t kChunk = 1024U;
                const std::uint32_t stages = std::max(1U, (p.vocab + kChunk - 1U) / kChunk);
                p.sort_width = stages;
                p.sort_stride = kChunk;
                [enc setComputePipelineState:pso_spec_greedy_best_];
                [enc setBuffer:spec_work_ offset:0 atIndex:0];
                [enc setBuffer:spec_partials_ offset:0 atIndex:1];
                [enc setBuffer:spec_buffers_[slot] offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(stages, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pso_spec_greedy_max_];
                [enc setBuffer:spec_partials_ offset:0 atIndex:0];
                [enc setBytes:&p length:sizeof(p) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setComputePipelineState:pso_spec_greedy_sum_];
                [enc setBuffer:spec_work_ offset:0 atIndex:0];
                [enc setBuffer:spec_partials_ offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(stages, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pso_spec_greedy_final_];
                [enc setBuffer:spec_partials_ offset:0 atIndex:0];
                [enc setBuffer:spec_buffers_[slot] offset:0 atIndex:1];
                [enc setBuffer:spec_result_ offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_spec_distribution_];
                [enc setBuffer:spec_work_ offset:0 atIndex:0];
                [enc setBuffer:spec_buffers_[slot] offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc setBuffer:spec_result_ offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }
            [enc setComputePipelineState:pso_spec_decide_];
            [enc setBuffer:spec_buffers_[slot] offset:0 atIndex:0];
            [enc setBuffer:(draft ? draft : spec_buffers_[slot]) offset:0 atIndex:1];
            [enc setBuffer:spec_result_ offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                return core::Status::InternalError("Metal speculative sampling command failed");
        }
        // No vocabulary-sized host copy or host scan: this is the complete readback.
        std::memcpy(&result, spec_result_.contents, sizeof(result));
        return core::Status::Ok();
    }

    id<MTLBuffer> alloc_shared_buffer(std::size_t bytes) {
        const std::size_t alloc_sz = std::max<std::size_t>(16, align_up(bytes, 16));
        if (allocated_bytes_ + alloc_sz > wired_budget_bytes_) {
            return nil;
        }
        id<MTLBuffer> buf = [dev_ newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
        if (!buf) {
            return nil;
        }
        allocated_bytes_ += alloc_sz;
        owned_buffers_.push_back(buf);
        return buf;
    }

    core::Status load_f32_slice(const std::string& name,
                                core::DeviceSlice& out_slice) {
        core::LogicalTensorDescriptor desc;
        auto view_res = active_loader_->tensor_view(name, &desc);
        if (!view_res.ok()) {
            return view_res.status();
        }
        std::size_t elems = 1;
        for (auto d : desc.shape) elems *= static_cast<std::size_t>(d);
        id<MTLBuffer> buf = alloc_shared_buffer(elems * sizeof(float));
        if (!buf) {
            return core::Status::NotSupported("Metal weight allocation exceeds wired budget: " + name);
        }
        auto* dst = static_cast<float*>(buf.contents);
        const std::uint8_t* raw = view_res.value();
        if (desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
            std::memcpy(dst, raw, elems * sizeof(float));
        } else if (desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
            const auto* s16 = reinterpret_cast<const std::uint16_t*>(raw);
            for (std::size_t i = 0; i < elems; ++i) dst[i] = fp16_to_f32(s16[i]);
        } else if (desc.source_format == core::SourceQuantFormat::SafetensorsBf16) {
            const auto* s16 = reinterpret_cast<const std::uint16_t*>(raw);
            for (std::size_t i = 0; i < elems; ++i) dst[i] = bf16_to_f32(s16[i]);
        } else {
            return core::Status::InvalidArgument("Unsupported float tensor dtype for " + name);
        }
        active_loader_->release_shard_pages(desc.shard_index, desc.byte_offset, desc.byte_size);

        out_slice.ptr = dst;
        out_slice.byte_size = elems * sizeof(float);
        stats_.total_resident_weight_bytes += out_slice.byte_size;
        slice_map_[out_slice.ptr] = MetalBufferRef{buf, 0, out_slice.byte_size};
        return core::Status::Ok();
    }

    core::Status load_fp16_slice(const core::SafetensorsWeightLoader& loader,
                                 const std::string& name,
                                 core::DeviceSlice& out_slice) {
        core::LogicalTensorDescriptor desc;
        auto view_res = loader.tensor_view(name, &desc);
        if (!view_res.ok()) {
            return view_res.status();
        }
        std::size_t elems = 1;
        for (auto d : desc.shape) elems *= static_cast<std::size_t>(d);
        id<MTLBuffer> buf = alloc_shared_buffer(elems * sizeof(std::uint16_t));
        if (!buf) {
            return core::Status::NotSupported("Metal FP16 allocation exceeds wired budget: " + name);
        }
        auto* dst = static_cast<std::uint16_t*>(buf.contents);
        const std::uint8_t* raw = view_res.value();
        if (desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
            std::memcpy(dst, raw, elems * sizeof(std::uint16_t));
        } else if (desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
            const auto* s32 = reinterpret_cast<const float*>(raw);
            for (std::size_t i = 0; i < elems; ++i) dst[i] = f32_to_fp16(s32[i]);
        } else if (desc.source_format == core::SourceQuantFormat::SafetensorsBf16) {
            const auto* s16 = reinterpret_cast<const std::uint16_t*>(raw);
            for (std::size_t i = 0; i < elems; ++i) dst[i] = f32_to_fp16(bf16_to_f32(s16[i]));
        } else {
            return core::Status::InvalidArgument("Unsupported FP16 tensor dtype for " + name);
        }
        loader.release_shard_pages(desc.shard_index, desc.byte_offset, desc.byte_size);

        out_slice.ptr = dst;
        out_slice.byte_size = elems * sizeof(std::uint16_t);
        stats_.total_resident_weight_bytes += out_slice.byte_size;
        slice_map_[out_slice.ptr] = MetalBufferRef{buf, 0, out_slice.byte_size};
        return core::Status::Ok();
    }

    core::Status unpack_quant_into(const core::SafetensorsWeightLoader& loader,
                                   const std::string& prefix,
                                   std::uint32_t in_f,
                                   std::uint32_t out_f,
                                   std::uint32_t group_size,
                                   bool opt_bias,
                                   std::uint8_t* dst_w,
                                   std::uint16_t* dst_scales,
                                   std::uint8_t* dst_qzeros,
                                   float* dst_bias,
                                   core::QuantZeroMode& out_mode,
                                   bool& out_has_bias) {
        core::LogicalTensorDescriptor qw_desc, sc_desc;
        auto qw_res = loader.tensor_view(prefix + ".qweight", &qw_desc);
        if (!qw_res.ok()) return qw_res.status();
        auto sc_res = loader.tensor_view(prefix + ".scales", &sc_desc);
        if (!sc_res.ok()) return sc_res.status();

        const std::uint32_t num_groups = in_f / group_size;
        const std::size_t w_stride = in_f / 2U;
        out_mode = qw_desc.zero_mode;

        const auto* qw_i32 = reinterpret_cast<const std::int32_t*>(qw_res.value());
        if (qw_desc.source_format == core::SourceQuantFormat::SafetensorsAwqInt4G128) {
            if (auto st = core::unpack_awq_int32_to_rowmajor_int4(qw_i32, in_f, out_f, dst_w, w_stride);
                !st.ok()) {
                return st;
            }
        } else if (qw_desc.source_format == core::SourceQuantFormat::SafetensorsGptqInt4G128) {
            if (auto st = core::unpack_gptq_int32_to_rowmajor_int4(qw_i32, in_f, out_f, dst_w, w_stride);
                !st.ok()) {
                return st;
            }
        } else {
            return core::Status::InvalidArgument("Unsupported qweight format for " + prefix);
        }

        if (sc_desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
            const auto* sc_f16 = reinterpret_cast<const std::uint16_t*>(sc_res.value());
            if (auto st = core::transpose_scales_f16_to_rowmajor(
                    sc_f16, num_groups, out_f, dst_scales, num_groups);
                !st.ok()) {
                return st;
            }
        } else if (sc_desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
            const auto* sc_f32 = reinterpret_cast<const float*>(sc_res.value());
            tmp_f16_.resize(static_cast<std::size_t>(num_groups) * out_f);
            for (std::size_t i = 0; i < tmp_f16_.size(); ++i) tmp_f16_[i] = f32_to_fp16(sc_f32[i]);
            if (auto st = core::transpose_scales_f16_to_rowmajor(
                    tmp_f16_.data(), num_groups, out_f, dst_scales, num_groups);
                !st.ok()) {
                return st;
            }
        } else {
            return core::Status::InvalidArgument("Unsupported scales format for " + prefix);
        }

        if (out_mode == core::QuantZeroMode::AsymmetricPerGroup && dst_qzeros) {
            core::LogicalTensorDescriptor qz_desc;
            auto qz_res = loader.tensor_view(prefix + ".qzeros", &qz_desc);
            if (!qz_res.ok()) return qz_res.status();
            const auto* qz_i32 = reinterpret_cast<const std::int32_t*>(qz_res.value());
            if (qw_desc.source_format == core::SourceQuantFormat::SafetensorsAwqInt4G128) {
                if (auto st = core::unpack_awq_qzeros_to_rowmajor(
                        qz_i32, num_groups, out_f, dst_qzeros, num_groups);
                    !st.ok()) {
                    return st;
                }
            } else {
                if (auto st = unpack_gptq_qzeros_to_rowmajor(
                        qz_i32, num_groups, out_f, dst_qzeros, num_groups);
                    !st.ok()) {
                    return st;
                }
            }
        }

        out_has_bias = false;
        if (opt_bias && dst_bias && loader.find_tensor(prefix + ".bias") != nullptr) {
            core::LogicalTensorDescriptor b_desc;
            auto b_res = loader.tensor_view(prefix + ".bias", &b_desc);
            if (!b_res.ok()) return b_res.status();
            const std::uint8_t* raw = b_res.value();
            if (b_desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
                std::memcpy(dst_bias, raw, static_cast<std::size_t>(out_f) * sizeof(float));
            } else if (b_desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
                const auto* b16 = reinterpret_cast<const std::uint16_t*>(raw);
                for (std::uint32_t i = 0; i < out_f; ++i) dst_bias[i] = fp16_to_f32(b16[i]);
            } else if (b_desc.source_format == core::SourceQuantFormat::SafetensorsBf16) {
                const auto* b16 = reinterpret_cast<const std::uint16_t*>(raw);
                for (std::uint32_t i = 0; i < out_f; ++i) dst_bias[i] = bf16_to_f32(b16[i]);
            }
            out_has_bias = true;
        }

        if (loader.find_tensor(prefix + ".g_idx") != nullptr) {
            auto gidx_res = loader.tensor_view(prefix + ".g_idx");
            if (!gidx_res.ok()) return gidx_res.status();
            const auto* gidx = reinterpret_cast<const std::int32_t*>(gidx_res.value());
            for (std::uint32_t k = 0; k < in_f; ++k) {
                if (gidx[k] != static_cast<std::int32_t>(k / group_size)) {
                    return core::Status::NotSupported(
                        "Non-identity GPTQ g_idx (desc_act=true) unsupported: " + prefix);
                }
            }
        }

        loader.release_shard_pages(qw_desc.shard_index, qw_desc.byte_offset, qw_desc.byte_size);
        return core::Status::Ok();
    }

    core::Status load_quant_linear(const std::string& prefix,
                                   std::uint32_t in_f,
                                   std::uint32_t out_f,
                                   bool opt_bias,
                                   core::QuantLinearHandle& out_handle,
                                   std::uint64_t& out_bytes) {
        const std::uint32_t num_groups = in_f / cfg_.group_size;
        const std::size_t w_bytes = static_cast<std::size_t>(out_f) * (in_f / 2U);
        const std::size_t sc_bytes = static_cast<std::size_t>(out_f) * num_groups * sizeof(std::uint16_t);
        const bool asym = (cfg_.quant_zero_mode == core::QuantZeroMode::AsymmetricPerGroup);
        const std::size_t qz_bytes = asym ? static_cast<std::size_t>(out_f) * num_groups : 0U;

        auto mw = std::make_unique<MetalQuantLinearWeight>();
        mw->in_features = in_f;
        mw->out_features = out_f;
        mw->group_size = cfg_.group_size;
        mw->w_u32 = alloc_shared_buffer(w_bytes);
        mw->scales_f16 = alloc_shared_buffer(sc_bytes);
        if (!mw->w_u32 || !mw->scales_f16) {
            return core::Status::NotSupported("Quant linear exceeds wired budget: " + prefix);
        }
        if (asym) {
            mw->qzeros_u8 = alloc_shared_buffer(qz_bytes);
            if (!mw->qzeros_u8) {
                return core::Status::NotSupported("Quant qzeros exceeds wired budget: " + prefix);
            }
        }
        const bool bias_present =
            opt_bias && loader_has_tensor(*active_loader_, prefix + ".bias");
        if (bias_present) {
            mw->bias_f32 = alloc_shared_buffer(static_cast<std::size_t>(out_f) * sizeof(float));
            if (!mw->bias_f32) {
                return core::Status::NotSupported("Quant bias exceeds wired budget: " + prefix);
            }
        }

        core::QuantZeroMode mode = cfg_.quant_zero_mode;
        bool has_bias = false;
        if (auto st = unpack_quant_into(
                *active_loader_, prefix, in_f, out_f, cfg_.group_size, opt_bias,
                static_cast<std::uint8_t*>(mw->w_u32.contents),
                static_cast<std::uint16_t*>(mw->scales_f16.contents),
                mw->qzeros_u8 ? static_cast<std::uint8_t*>(mw->qzeros_u8.contents) : nullptr,
                mw->bias_f32 ? static_cast<float*>(mw->bias_f32.contents) : nullptr,
                mode, has_bias);
            !st.ok()) {
            return st;
        }
        mw->zero_mode = mode;
        mw->has_bias = has_bias;

        out_bytes = w_bytes + sc_bytes + qz_bytes + (has_bias ? out_f * sizeof(float) : 0ULL);
        stats_.total_resident_weight_bytes += out_bytes;
        out_handle.impl = mw.get();
        out_handle.in_features = in_f;
        out_handle.out_features = out_f;
        out_handle.has_bias = has_bias;
        quant_weights_.push_back(std::move(mw));
        return core::Status::Ok();
    }

    static bool loader_has_tensor(const core::SafetensorsWeightLoader& loader,
                                  const std::string& name) {
        return loader.find_tensor(name) != nullptr;
    }

    core::Status load_moe_experts_layer(const std::string& lp,
                                        std::uint32_t /*layer_idx*/,
                                        std::vector<core::ExpertWeightsHandles>& out_experts,
                                        std::uint64_t& out_per_expert_bytes) {
        const std::uint32_t E = cfg_.num_experts;
        const std::uint32_t H = cfg_.hidden_size;
        const std::uint32_t I = cfg_.moe_intermediate_size;
        const std::uint32_t gs = cfg_.group_size;
        const bool asym = (cfg_.quant_zero_mode == core::QuantZeroMode::AsymmetricPerGroup);

        auto load_pack = [&](const std::string& proj_name,
                             std::uint32_t in_f,
                             std::uint32_t out_f,
                             std::vector<core::QuantLinearHandle*> targets,
                             std::uint64_t& per_expert_bytes) -> core::Status {
            const std::uint32_t ng = in_f / gs;
            const std::size_t one_w_bytes = static_cast<std::size_t>(out_f) * (in_f / 2U);
            const std::size_t one_sz_elems = static_cast<std::size_t>(out_f) * ng;
            const std::size_t one_s_bytes = one_sz_elems * sizeof(std::uint16_t);
            const std::size_t one_z_bytes = asym ? one_sz_elems : 0U;

            id<MTLBuffer> w_all = alloc_shared_buffer(one_w_bytes * E);
            id<MTLBuffer> s_all = alloc_shared_buffer(one_s_bytes * E);
            id<MTLBuffer> z_all = asym ? alloc_shared_buffer(one_z_bytes * E) : nil;
            if (!w_all || !s_all || (asym && !z_all)) {
                return core::Status::NotSupported("MoE expert pack exceeds wired budget");
            }

            per_expert_bytes = one_w_bytes + one_s_bytes + one_z_bytes;
            stats_.total_resident_weight_bytes += per_expert_bytes * E;

            for (std::uint32_t e = 0; e < E; ++e) {
                const std::string prefix = lp + ".mlp.experts." + std::to_string(e) + "." + proj_name;
                core::QuantZeroMode mode = cfg_.quant_zero_mode;
                bool has_bias = false;
                if (auto st = unpack_quant_into(
                        *active_loader_, prefix, in_f, out_f, gs, false,
                        static_cast<std::uint8_t*>(w_all.contents) + e * one_w_bytes,
                        static_cast<std::uint16_t*>(s_all.contents) + e * one_sz_elems,
                        z_all ? (static_cast<std::uint8_t*>(z_all.contents) + e * one_sz_elems)
                              : nullptr,
                        nullptr, mode, has_bias);
                    !st.ok()) {
                    return st;
                }
                auto mw = std::make_unique<MetalQuantLinearWeight>();
                mw->in_features = in_f;
                mw->out_features = out_f;
                mw->group_size = gs;
                mw->zero_mode = mode;
                mw->has_bias = false;
                mw->w_u32 = w_all;
                mw->w_off = static_cast<NSUInteger>(e * one_w_bytes);
                mw->scales_f16 = s_all;
                mw->scales_off = static_cast<NSUInteger>(e * one_s_bytes);
                mw->qzeros_u8 = z_all;
                mw->qzeros_off = static_cast<NSUInteger>(e * one_z_bytes);
                mw->w_stride_words = static_cast<std::uint32_t>(one_w_bytes / 4U);
                mw->sz_stride_elems = static_cast<std::uint32_t>(one_sz_elems);

                targets[e]->impl = mw.get();
                targets[e]->in_features = in_f;
                targets[e]->out_features = out_f;
                targets[e]->has_bias = false;
                quant_weights_.push_back(std::move(mw));
            }
            return core::Status::Ok();
        };

        out_experts.resize(E);
        std::vector<core::QuantLinearHandle*> g_ptrs(E), u_ptrs(E), d_ptrs(E);
        for (std::uint32_t e = 0; e < E; ++e) {
            g_ptrs[e] = &out_experts[e].gate_proj;
            u_ptrs[e] = &out_experts[e].up_proj;
            d_ptrs[e] = &out_experts[e].down_proj;
        }
        std::uint64_t bg = 0, bu = 0, bd = 0;
        if (auto st = load_pack("gate_proj", H, I, g_ptrs, bg); !st.ok()) return st;
        if (auto st = load_pack("up_proj", H, I, u_ptrs, bu); !st.ok()) return st;
        if (auto st = load_pack("down_proj", I, H, d_ptrs, bd); !st.ok()) return st;
        out_per_expert_bytes = bg + bu + bd;
        return core::Status::Ok();
    }

    MetalBufferRef lookup_device_slice(const core::DeviceSlice& s) const {
        auto it = slice_map_.find(s.ptr);
        if (it == slice_map_.end()) {
            return {};
        }
        return it->second;
    }

    bool resolve_scratch_offset(const void* ptr, NSUInteger& out_off) const noexcept {
        if (!step_active_ || !host_scratch_base_ || !ptr || !scratch_buf_) {
            return false;
        }
        const auto* u8 = static_cast<const std::uint8_t*>(ptr);
        if (u8 < host_scratch_base_) {
            return false;
        }
        const std::size_t off = static_cast<std::size_t>(u8 - host_scratch_base_);
        if (off >= scratch_buf_.length) {
            return false;
        }
        out_off = static_cast<NSUInteger>(off);
        return true;
    }

    core::Status flush_and_reopen_command_buffer() {
        @autoreleasepool {
            if (active_enc_) {
                [active_enc_ endEncoding];
                active_enc_ = nil;
            }
            if (active_cmd_) {
                [active_cmd_ commit];
                [active_cmd_ waitUntilCompleted];
                if (active_cmd_.status == MTLCommandBufferStatusError) {
                    active_cmd_ = nil;
                    return core::Status::InternalError("Metal Mode B mid-step command error");
                }
                active_cmd_ = nil;
            }
            hazard_tracker_.reset();
            active_cmd_ = [queue_ commandBufferWithUnretainedReferences];
            if (!active_cmd_) {
                return core::Status::InternalError("Failed to reopen MTLCommandBuffer");
            }
            active_enc_ = [active_cmd_ computeCommandEncoder];
            if (!active_enc_) {
                active_cmd_ = nil;
                return core::Status::InternalError("Failed to reopen MTLComputeCommandEncoder");
            }
        }
        return core::Status::Ok();
    }

    core::Status offload_phys_block_to_kv_tier(std::uint32_t seq_slot,
                                               std::uint32_t lb,
                                               std::int32_t phys_slot) {
        if (active_cmd_ && active_enc_) {
            if (auto st = flush_and_reopen_command_buffer(); !st.ok()) {
                return st;
            }
        }
        const std::size_t half_b = kv_plan_.k_or_v_block_bytes;
        auto* arena_base = reinterpret_cast<std::uint8_t*>(arena_buf_.contents);
        for (std::uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
            const std::size_t idx =
                static_cast<std::size_t>(l) * arena_kv_slots_per_layer_ +
                static_cast<std::uint32_t>(phys_slot);
            const std::int32_t h = arena_kv_handles_[idx];
            if (h < 0) {
                return core::Status::InternalError("Missing Metal Arena KV handle during offload");
            }
            const std::uint64_t arena_off =
                arena_.kv_block_offset_bytes(static_cast<std::uint32_t>(h));
            tiered_kv_.k_ptrs_tmp[l] = arena_base + arena_off;
            tiered_kv_.v_ptrs_tmp[l] = arena_base + arena_off + half_b;
        }
        return tiered_kv_.mgr.offload_block_from_tier0(
            seq_slot, lb, tiered_kv_.k_ptrs_tmp.data(), tiered_kv_.v_ptrs_tmp.data(),
            tiered_kv_.step_id);
    }

    void free_phys_block_arena_handles(std::int32_t phys_slot) noexcept {
        if (phys_slot < 0 || !step_meta_buf_) {
            return;
        }
        auto* off_ptr = reinterpret_cast<std::uint32_t*>(
            reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents) +
            meta_layout_.arena_kv_off256_off);
        for (std::uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
            const std::size_t idx =
                static_cast<std::size_t>(l) * arena_kv_slots_per_layer_ +
                static_cast<std::uint32_t>(phys_slot);
            if (arena_kv_handles_[idx] >= 0) {
                arena_.free_kv_block(static_cast<std::uint32_t>(arena_kv_handles_[idx]));
                arena_kv_handles_[idx] = -1;
                off_ptr[idx] = 0U;
            }
        }
    }

    core::Status alloc_phys_block_arena_handles(std::int32_t phys_slot) noexcept {
        auto* off_ptr = reinterpret_cast<std::uint32_t*>(
            reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents) +
            meta_layout_.arena_kv_off256_off);
        for (std::uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto bres = arena_.alloc_kv_block();
            if (!bres.ok()) {
                for (std::uint32_t rl = 0; rl < l; ++rl) {
                    const std::size_t ridx =
                        static_cast<std::size_t>(rl) * arena_kv_slots_per_layer_ +
                        static_cast<std::uint32_t>(phys_slot);
                    if (arena_kv_handles_[ridx] >= 0) {
                        arena_.free_kv_block(static_cast<std::uint32_t>(arena_kv_handles_[ridx]));
                        arena_kv_handles_[ridx] = -1;
                        off_ptr[ridx] = 0U;
                    }
                }
                return bres.status();
            }
            const std::uint32_t h = bres.value();
            const std::size_t idx =
                static_cast<std::size_t>(l) * arena_kv_slots_per_layer_ +
                static_cast<std::uint32_t>(phys_slot);
            arena_kv_handles_[idx] = static_cast<std::int32_t>(h);
            off_ptr[idx] = static_cast<std::uint32_t>(arena_.kv_block_offset_bytes(h) >> 8);
        }
        return core::Status::Ok();
    }

    void arena_reset_all_kv() noexcept {
        const std::uint32_t clear_limit =
            tiered_kv_.active ? tiered_kv_.tier0_pool_slots : arena_kv_slots_per_layer_;
        auto* off_ptr =
            step_meta_buf_
                ? reinterpret_cast<std::uint32_t*>(
                      reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents) +
                      meta_layout_.arena_kv_off256_off)
                : nullptr;
        for (std::uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
            for (std::uint32_t b = 0; b < clear_limit; ++b) {
                const std::size_t idx =
                    static_cast<std::size_t>(l) * arena_kv_slots_per_layer_ + b;
                if (idx < arena_kv_handles_.size() && arena_kv_handles_[idx] >= 0) {
                    arena_.free_kv_block(static_cast<std::uint32_t>(arena_kv_handles_[idx]));
                    arena_kv_handles_[idx] = -1;
                    if (off_ptr) {
                        off_ptr[idx] = 0U;
                    }
                }
            }
        }
        std::fill(phys_blk_refcnt_.begin(), phys_blk_refcnt_.end(), 0);
        std::fill(slot_bound_blocks_.begin(), slot_bound_blocks_.end(), -1);
        if (tiered_kv_.active) {
            tiered_kv_.reset_all_sequences();
        }
    }

    void retain_kv_blocks(const std::int32_t* phys_blocks, std::uint32_t count) noexcept override {
        if (!phys_blocks || tiered_kv_.active) {
            return;
        }
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::int32_t blk = phys_blocks[i];
            if (blk >= 0 && static_cast<std::size_t>(blk) < phys_blk_refcnt_.size()) {
                ++phys_blk_refcnt_[static_cast<std::size_t>(blk)];
            }
        }
    }

    void release_kv_blocks(const std::int32_t* phys_blocks, std::uint32_t count) noexcept override {
        if (!phys_blocks || tiered_kv_.active) {
            return;
        }
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::int32_t blk = phys_blocks[i];
            if (blk >= 0 && static_cast<std::size_t>(blk) < phys_blk_refcnt_.size()) {
                auto& rc = phys_blk_refcnt_[static_cast<std::size_t>(blk)];
                if (rc > 0) {
                    --rc;
                }
                if (rc == 0) {
                    free_phys_block_arena_handles(blk);
                }
            }
        }
    }

    void unbind_kv_sequence_slot(std::uint32_t seq_slot) noexcept override {
        reset_recurrent_slot(static_cast<std::int32_t>(seq_slot));
        if (seq_slot < kv_plan_.max_seqs) {
            arena_free_slot_kv(seq_slot);
        }
    }

    // -------------------------------------------------------------------------
    // v0.3.0 Phase 1D: Hybrid Gated DeltaNet / Partial IMROPE / Q-Gate / State
    // -------------------------------------------------------------------------
    std::size_t recurrent_state_bytes_per_seq() const noexcept override {
        return static_cast<std::size_t>(recurrent_layout_.total_bytes_per_seq);
    }

    void reset_recurrent_slot(std::int32_t slot_id) noexcept override {
        if (!recurrent_state_pool_buf_ || slot_id < 0 ||
            static_cast<std::uint32_t>(slot_id) >= recurrent_max_concurrency_) {
            return;
        }
        flush_active_encoding();
        const std::size_t bytes =
            static_cast<std::size_t>(recurrent_layout_.total_bytes_per_seq);
        auto* dst = static_cast<float*>(recurrent_state_pool_buf_.contents) +
                    static_cast<std::size_t>(slot_id) * recurrent_state_seq_stride_floats_;
        std::memset(dst, 0, bytes);
    }

    core::Status export_recurrent_state(std::int32_t slot_id,
                                        void* dst_host,
                                        std::size_t size) const override {
        const std::size_t bytes = recurrent_state_bytes_per_seq();
        if (!recurrent_state_pool_buf_ || slot_id < 0 ||
            static_cast<std::uint32_t>(slot_id) >= recurrent_max_concurrency_ ||
            !dst_host || size < bytes || bytes == 0U) {
            return core::Status::InvalidArgument("Invalid Metal export_recurrent_state args");
        }
        const_cast<MetalExecutionSession*>(this)->flush_active_encoding();
        const auto* src = static_cast<const float*>(recurrent_state_pool_buf_.contents) +
                          static_cast<std::size_t>(slot_id) * recurrent_state_seq_stride_floats_;
        std::memcpy(dst_host, src, bytes);
        return core::Status::Ok();
    }

    core::Status import_recurrent_state(std::int32_t slot_id,
                                        const void* src_host,
                                        std::size_t size) override {
        const std::size_t bytes = recurrent_state_bytes_per_seq();
        if (!recurrent_state_pool_buf_ || slot_id < 0 ||
            static_cast<std::uint32_t>(slot_id) >= recurrent_max_concurrency_ ||
            !src_host || size < bytes || bytes == 0U) {
            return core::Status::InvalidArgument("Invalid Metal import_recurrent_state args");
        }
        flush_active_encoding();
        auto* dst = static_cast<float*>(recurrent_state_pool_buf_.contents) +
                    static_cast<std::size_t>(slot_id) * recurrent_state_seq_stride_floats_;
        std::memcpy(dst, src_host, bytes);
        return core::Status::Ok();
    }

    core::Status linear_q_gate_deinterleave(const void* norm_out,
                                            const core::QuantLinearHandle& q_full_proj,
                                            void* /*q_full_scratch*/,
                                            void* q_out,
                                            void* /*gate_out*/,
                                            std::uint32_t num_tokens,
                                            std::uint32_t num_q_heads,
                                            std::uint32_t head_dim) override {
        if (!step_active_ || !gdn_q_full_buf_ || !attn_gate_buf_) {
            return core::Status::NotSupported("Metal linear_q_gate_deinterleave unavailable");
        }
        const auto* gw = static_cast<const MetalGgufLinearWeight*>(q_full_proj.impl);
        if (!gw || !gw->w) {
            return core::Status::InvalidArgument("Missing Metal gated Q weight");
        }
        NSUInteger x_off = 0, q_off = 0;
        if (!resolve_scratch_offset(norm_out, x_off) || !resolve_scratch_offset(q_out, q_off)) {
            return core::Status::InvalidArgument("Out-of-bounds Metal gated Q scratch");
        }
        GgufLinearParams lp{gw->in_features, gw->out_features, num_tokens,
                            static_cast<std::uint32_t>(gw->type), gw->has_bias ? 1U : 0U,
                            static_cast<std::uint32_t>(gw->row_stride_bytes),
                            gw->block_elems, gw->block_bytes};
        [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [active_enc_ setComputePipelineState:pso_linear_gguf_];
        [active_enc_ setBuffer:gw->w offset:gw->w_off atIndex:0];
        [active_enc_ setBuffer:(gw->bias_f32 ? gw->bias_f32 : dummy_buf_) offset:gw->bias_off atIndex:1];
        [active_enc_ setBuffer:scratch_buf_ offset:x_off atIndex:2];
        [active_enc_ setBuffer:gdn_q_full_buf_ offset:0 atIndex:3];
        [active_enc_ setBytes:&lp length:sizeof(lp) atIndex:4];
        [active_enc_ dispatchThreadgroups:MTLSizeMake((gw->out_features + 3U) / 4U, num_tokens, 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        GdnQGateParams qp{num_tokens, num_q_heads, head_dim, num_tokens * num_q_heads * head_dim};
        [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [active_enc_ setComputePipelineState:pso_gdn_deinterleave_q_gate_];
        [active_enc_ setBuffer:gdn_q_full_buf_ offset:0 atIndex:0];
        [active_enc_ setBuffer:scratch_buf_ offset:q_off atIndex:1];
        [active_enc_ setBuffer:attn_gate_buf_ offset:0 atIndex:2];
        [active_enc_ setBytes:&qp length:sizeof(qp) atIndex:3];
        [active_enc_ dispatchThreadgroups:MTLSizeMake(num_tokens * num_q_heads, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return core::Status::Ok();
    }

    core::Status apply_attn_output_gate(void* attn_out,
                                        const void* /*gate*/,
                                        std::uint32_t count) override {
        if (!step_active_ || !attn_gate_buf_) {
            return core::Status::NotSupported("Metal apply_attn_output_gate unavailable");
        }
        NSUInteger out_off = 0;
        if (!resolve_scratch_offset(attn_out, out_off)) {
            return core::Status::InvalidArgument("Out-of-bounds Metal attn_out pointer");
        }
        GdnQGateParams qp{0U, 0U, 0U, count};
        [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [active_enc_ setComputePipelineState:pso_apply_attn_output_gate_];
        [active_enc_ setBuffer:scratch_buf_ offset:out_off atIndex:0];
        [active_enc_ setBuffer:attn_gate_buf_ offset:0 atIndex:1];
        [active_enc_ setBytes:&qp length:sizeof(qp) atIndex:2];
        const NSUInteger tg = 128;
        [active_enc_ dispatchThreads:MTLSizeMake(count, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(tg, count), 1, 1)];
        return core::Status::Ok();
    }

    core::Status qk_norm_rope_and_append_kv_partial(
        void* q_buf_ptr, void* k_buf_ptr, const void* v_buf_ptr,
        const core::DeviceSlice& q_norm_w, const core::DeviceSlice& k_norm_w,
        void* /*kv_cache_k*/, void* /*kv_cache_v*/,
        const std::int32_t* block_table, const std::int32_t* positions,
        const std::int32_t* token_seq_slots, std::uint32_t num_tokens,
        std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
        std::uint32_t rotary_dim, bool rope_is_imrope,
        std::uint32_t block_size, std::uint32_t max_blocks_per_seq,
        float rope_theta, float rms_eps, const float* rope_inv_freq) override {
        if (rotary_dim == 0U || rotary_dim >= head_dim) {
            return qk_norm_rope_and_append_kv(
                q_buf_ptr, k_buf_ptr, v_buf_ptr, q_norm_w, k_norm_w, nullptr, nullptr,
                block_table, positions, token_seq_slots, num_tokens, num_q_heads,
                num_kv_heads, head_dim, block_size, max_blocks_per_seq, rope_theta,
                rms_eps, rope_inv_freq);
        }
        (void)rope_is_imrope;
        if (!step_active_) {
            return core::Status::NotSupported("Standalone partial RoPE outside step");
        }
        NSUInteger q_off = 0, k_off = 0, v_off = 0;
        if (!resolve_scratch_offset(q_buf_ptr, q_off) ||
            !resolve_scratch_offset(k_buf_ptr, k_off) ||
            !resolve_scratch_offset(v_buf_ptr, v_off)) {
            return core::Status::InvalidArgument("Out-of-bounds Metal partial RoPE scratch");
        }
        auto* meta = reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents);
        if (!kv_meta_copied_this_step_) {
            std::memcpy(meta + meta_layout_.positions_off, positions,
                        static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
            std::memcpy(meta + meta_layout_.token_seq_slots_off, token_seq_slots,
                        static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
            std::memcpy(meta + meta_layout_.block_table_off, block_table,
                        static_cast<std::size_t>(kv_plan_.max_seqs) * max_blocks_per_seq *
                            sizeof(std::int32_t));
            kv_meta_copied_this_step_ = true;
        }
        const auto qn_ref = lookup_device_slice(q_norm_w);
        const auto kn_ref = lookup_device_slice(k_norm_w);
        QkNormPartialRopeParams p{
            num_tokens, num_q_heads, num_kv_heads, head_dim, rotary_dim,
            block_size, max_blocks_per_seq,
            qn_ref.buf ? 1U : 0U, kn_ref.buf ? 1U : 0U,
            1U, static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes / sizeof(std::uint16_t)),
            rope_inv_freq ? 1U : 0U, rope_theta, rms_eps};
        const NSUInteger layer_off256_off =
            meta_layout_.arena_kv_off256_off +
            static_cast<NSUInteger>(cur_layer_idx_) * arena_kv_slots_per_layer_ *
                sizeof(std::uint32_t);
        [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [active_enc_ setComputePipelineState:pso_qk_norm_partial_imrope_];
        [active_enc_ setBuffer:scratch_buf_ offset:q_off atIndex:0];
        [active_enc_ setBuffer:scratch_buf_ offset:k_off atIndex:1];
        [active_enc_ setBuffer:scratch_buf_ offset:v_off atIndex:2];
        [active_enc_ setBuffer:(qn_ref.buf ? qn_ref.buf : dummy_buf_) offset:qn_ref.offset atIndex:3];
        [active_enc_ setBuffer:(kn_ref.buf ? kn_ref.buf : dummy_buf_) offset:kn_ref.offset atIndex:4];
        [active_enc_ setBuffer:arena_buf_ offset:0 atIndex:5];
        [active_enc_ setBuffer:arena_buf_ offset:0 atIndex:6];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.positions_off atIndex:7];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.token_seq_slots_off atIndex:8];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.block_table_off atIndex:9];
        [active_enc_ setBytes:&p length:sizeof(p) atIndex:10];
        [active_enc_ setBuffer:step_meta_buf_ offset:layer_off256_off atIndex:11];
        if (rope_inv_freq) {
            [active_enc_ setBytes:rope_inv_freq
                           length:static_cast<NSUInteger>(rotary_dim / 2U) * sizeof(float)
                          atIndex:12];
        } else {
            [active_enc_ setBuffer:dummy_buf_ offset:0 atIndex:12];
        }
        [active_enc_ dispatchThreadgroups:MTLSizeMake(num_q_heads + num_kv_heads, num_tokens, 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return core::Status::Ok();
    }

    core::Status gated_deltanet_layer(const void* norm_out,
                                      void* out_proj,
                                      const core::LayerWeightHandles& lw,
                                      const core::LayerSpec& ls,
                                      const std::int32_t* token_seq_slots,
                                      std::uint32_t num_tokens,
                                      std::uint32_t /*hidden_size*/,
                                      float rms_eps) override {
        if (!step_active_ || !recurrent_state_pool_buf_) {
            return core::Status::NotSupported("Metal gated_deltanet_layer unavailable");
        }
        NSUInteger x_off = 0, out_off = 0;
        if (!resolve_scratch_offset(norm_out, x_off) ||
            !resolve_scratch_offset(out_proj, out_off)) {
            return core::Status::InvalidArgument("Out-of-bounds Metal GDN scratch");
        }
        const auto* slot_layout = recurrent_layout_.find_by_slot(ls.state_slot_idx);
        if (!slot_layout) {
            return core::Status::InternalError("Missing Metal RecurrentStateLayout slot");
        }
        auto* meta = reinterpret_cast<std::uint8_t*>(step_meta_buf_.contents);
        if (!kv_meta_copied_this_step_) {
            std::memcpy(meta + meta_layout_.token_seq_slots_off, token_seq_slots,
                        static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t));
        }

        auto run_lin = [&](id<MTLBuffer> x_buf, NSUInteger xb_off,
                           const core::QuantLinearHandle& h,
                           id<MTLBuffer> y_buf, NSUInteger yb_off) -> core::Status {
            const auto* gw = static_cast<const MetalGgufLinearWeight*>(h.impl);
            if (!gw || !gw->w) return core::Status::InvalidArgument("Missing Metal GDN weight");
            GgufLinearParams lp{gw->in_features, gw->out_features, num_tokens,
                                static_cast<std::uint32_t>(gw->type), gw->has_bias ? 1U : 0U,
                                static_cast<std::uint32_t>(gw->row_stride_bytes),
                                gw->block_elems, gw->block_bytes};
            [active_enc_ setComputePipelineState:pso_linear_gguf_];
            [active_enc_ setBuffer:gw->w offset:gw->w_off atIndex:0];
            [active_enc_ setBuffer:(gw->bias_f32 ? gw->bias_f32 : dummy_buf_) offset:gw->bias_off atIndex:1];
            [active_enc_ setBuffer:x_buf offset:xb_off atIndex:2];
            [active_enc_ setBuffer:y_buf offset:yb_off atIndex:3];
            [active_enc_ setBytes:&lp length:sizeof(lp) atIndex:4];
            [active_enc_ dispatchThreadgroups:MTLSizeMake((gw->out_features + 3U) / 4U, num_tokens, 1)
                       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return core::Status::Ok();
        };

        [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (auto st = run_lin(scratch_buf_, x_off, lw.ssm_qkv_proj, gdn_qkv_buf_, 0); !st.ok()) return st;
        if (auto st = run_lin(scratch_buf_, x_off, lw.ssm_gate_proj, gdn_z_buf_, 0); !st.ok()) return st;
        if (auto st = run_lin(scratch_buf_, x_off, lw.ssm_alpha_proj, gdn_alpha_buf_, 0); !st.ok()) return st;
        if (auto st = run_lin(scratch_buf_, x_off, lw.ssm_beta_proj, gdn_beta_buf_, 0); !st.ok()) return st;

        bool same_slot = true;
        for (std::uint32_t t = 1U; t < num_tokens; ++t) {
            if (token_seq_slots[t] != token_seq_slots[0]) { same_slot = false; break; }
        }
        const std::uint32_t num_seqs = same_slot ? 1U : num_tokens;
        const std::uint32_t seq_len = same_slot ? num_tokens : 1U;

        const auto conv_w = lookup_device_slice(lw.ssm_conv1d_w);
        const auto ssm_a = lookup_device_slice(lw.ssm_a_w);
        const auto dt_b = lookup_device_slice(lw.ssm_dt_bias_w);
        const auto ssm_n = lookup_device_slice(lw.ssm_norm_w);

        GdnConv1dParams cp{
            recurrent_state_seq_stride_floats_,
            static_cast<std::uint64_t>(slot_layout->conv_offset / sizeof(float)),
            num_seqs, seq_len, ls.conv_channels, ls.conv_kernel_size};
        [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [active_enc_ setComputePipelineState:pso_gdn_conv1d_silu_];
        [active_enc_ setBuffer:gdn_qkv_buf_ offset:0 atIndex:0];
        [active_enc_ setBuffer:conv_w.buf offset:conv_w.offset atIndex:1];
        [active_enc_ setBuffer:recurrent_state_pool_buf_ offset:0 atIndex:2];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.token_seq_slots_off atIndex:3];
        [active_enc_ setBuffer:gdn_qkv_conv_buf_ offset:0 atIndex:4];
        [active_enc_ setBytes:&cp length:sizeof(cp) atIndex:5];
        [active_enc_ dispatchThreads:MTLSizeMake(ls.conv_channels, num_seqs, 1)
               threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256, ls.conv_channels), 1, 1)];

        id<MTLComputePipelineState> rec_pso =
            (ls.ssm_k_head_dim == 64U) ? pso_gdn_recurrence_k64_ : pso_gdn_recurrence_k128_;
        GdnRecurrenceParams rp{
            recurrent_state_seq_stride_floats_,
            static_cast<std::uint64_t>(slot_layout->ssm_offset / sizeof(float)),
            num_seqs, seq_len, ls.ssm_num_k_heads, ls.ssm_num_v_heads,
            ls.ssm_v_head_dim, rms_eps};
        const std::uint32_t tiles = ls.ssm_num_v_heads * (ls.ssm_v_head_dim / 32U);
        [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [active_enc_ setComputePipelineState:rec_pso];
        [active_enc_ setBuffer:gdn_qkv_conv_buf_ offset:0 atIndex:0];
        [active_enc_ setBuffer:gdn_alpha_buf_ offset:0 atIndex:1];
        [active_enc_ setBuffer:gdn_beta_buf_ offset:0 atIndex:2];
        [active_enc_ setBuffer:ssm_a.buf offset:ssm_a.offset atIndex:3];
        [active_enc_ setBuffer:dt_b.buf offset:dt_b.offset atIndex:4];
        [active_enc_ setBuffer:recurrent_state_pool_buf_ offset:0 atIndex:5];
        [active_enc_ setBuffer:step_meta_buf_ offset:meta_layout_.token_seq_slots_off atIndex:6];
        [active_enc_ setBuffer:gdn_attn_out_buf_ offset:0 atIndex:7];
        [active_enc_ setBytes:&rp length:sizeof(rp) atIndex:8];
        [active_enc_ dispatchThreadgroups:MTLSizeMake(tiles, num_seqs, 1)
                   threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        GdnGatedNormParams np{num_tokens, ls.ssm_num_v_heads, ls.ssm_v_head_dim, rms_eps};
        [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [active_enc_ setComputePipelineState:pso_gdn_gated_rmsnorm_];
        [active_enc_ setBuffer:gdn_attn_out_buf_ offset:0 atIndex:0];
        [active_enc_ setBuffer:ssm_n.buf offset:ssm_n.offset atIndex:1];
        [active_enc_ setBuffer:gdn_z_buf_ offset:0 atIndex:2];
        [active_enc_ setBuffer:gdn_gated_out_buf_ offset:0 atIndex:3];
        [active_enc_ setBytes:&np length:sizeof(np) atIndex:4];
        [active_enc_ dispatchThreadgroups:MTLSizeMake(ls.ssm_num_v_heads, num_tokens, 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [active_enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (auto st = run_lin(gdn_gated_out_buf_, 0, lw.ssm_out_proj, scratch_buf_, out_off); !st.ok()) {
            return st;
        }
        ++cur_layer_idx_;
        return core::Status::Ok();
    }

    void rebind_kv_block(std::uint32_t seq_slot,
                         std::uint32_t lb,
                         std::int32_t new_phys_blk) noexcept override {
        if (tiered_kv_.active || seq_slot >= kv_plan_.max_seqs ||
            lb >= kv_plan_.max_blocks_per_seq) {
            return;
        }
        const std::size_t slot_idx =
            static_cast<std::size_t>(seq_slot) * kv_plan_.max_blocks_per_seq + lb;
        const std::int32_t old_blk = slot_bound_blocks_[slot_idx];
        if (old_blk == new_phys_blk) {
            return;
        }
        if (old_blk >= 0 && static_cast<std::size_t>(old_blk) < phys_blk_refcnt_.size()) {
            auto& rc = phys_blk_refcnt_[static_cast<std::size_t>(old_blk)];
            if (rc > 0) {
                --rc;
            }
            if (rc == 0) {
                free_phys_block_arena_handles(old_blk);
            }
        }
        if (new_phys_blk >= 0 &&
            static_cast<std::size_t>(new_phys_blk) < phys_blk_refcnt_.size()) {
            ++phys_blk_refcnt_[static_cast<std::size_t>(new_phys_blk)];
        }
        slot_bound_blocks_[slot_idx] = new_phys_blk;
    }

    void arena_free_slot_kv(std::uint32_t slot) noexcept {
        if (tiered_kv_.active) {
            tiered_kv_.free_sequence(slot, [this](std::int32_t phys) {
                free_phys_block_arena_handles(phys);
            });
            return;
        }
        const std::size_t row_off = static_cast<std::size_t>(slot) * kv_plan_.max_blocks_per_seq;
        for (std::uint32_t lb = 0; lb < kv_plan_.max_blocks_per_seq; ++lb) {
            const std::int32_t blk = slot_bound_blocks_[row_off + lb];
            if (blk >= 0) {
                slot_bound_blocks_[row_off + lb] = -1;
                if (static_cast<std::size_t>(blk) < phys_blk_refcnt_.size()) {
                    auto& rc = phys_blk_refcnt_[static_cast<std::size_t>(blk)];
                    if (rc > 0) {
                        --rc;
                    }
                    if (rc == 0) {
                        free_phys_block_arena_handles(blk);
                    }
                } else {
                    free_phys_block_arena_handles(blk);
                }
            }
        }
    }

    core::Status ensure_arena_kv_for_step(const void* kv_cache_k_ptr,
                                          const void* kv_cache_v_ptr,
                                          const std::int32_t* positions,
                                          const std::int32_t* token_seq_slots,
                                          const std::int32_t* block_table,
                                          std::uint32_t num_tokens,
                                          std::uint32_t block_size,
                                          std::uint32_t max_blocks_per_seq) {
        if (!host_kv_latched_ || kv_cache_k_ptr != host_kv_k_base_ ||
            kv_cache_v_ptr != host_kv_v_base_) {
            arena_reset_all_kv();
            host_kv_k_base_ = static_cast<const std::uint8_t*>(kv_cache_k_ptr);
            host_kv_v_base_ = static_cast<const std::uint8_t*>(kv_cache_v_ptr);
            host_kv_latched_ = true;
        }
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            if (positions[t] == 0) {
                arena_free_slot_kv(static_cast<std::uint32_t>(token_seq_slots[t]));
            }
        }
        if (tiered_kv_.active) {
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
                const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
                const std::uint32_t lb = pos / block_size;
                if (lb >= tiered_kv_.cfg.max_blocks_per_seq) {
                    return core::Status::InvalidArgument("Logical KV block exceeds max_blocks_per_seq");
                }
                const std::size_t row =
                    static_cast<std::size_t>(slot) * tiered_kv_.cfg.max_blocks_per_seq;
                std::int32_t phys = tiered_kv_.logical_to_phys[row + lb];
                if (phys < 0) {
                    bool need_evict = (tiered_kv_.free_phys_top == 0);
                    if (!need_evict) {
                        phys = tiered_kv_.free_phys_stack[--tiered_kv_.free_phys_top];
                        if (!alloc_phys_block_arena_handles(phys).ok()) {
                            tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] = phys;
                            phys = -1;
                            need_evict = true;
                        }
                    }
                    if (need_evict) {
                        const std::int32_t victim_lb =
                            tiered_kv_.mgr.select_eviction_victim_block(slot, lb + 1U);
                        if (victim_lb < 0) {
                            return core::Status::NotSupported(
                                "Tier-0 Metal KV pool full with no unpinned eviction victim");
                        }
                        const std::int32_t vphys = tiered_kv_.logical_to_phys[row + victim_lb];
                        if (auto st = offload_phys_block_to_kv_tier(
                                slot, static_cast<std::uint32_t>(victim_lb), vphys);
                            !st.ok()) {
                            return st;
                        }
                        tiered_kv_.logical_to_phys[row + victim_lb] = -1;
                        tiered_kv_.append_block_table[row + victim_lb] = -1;
                        phys = vphys;
                    }
                    tiered_kv_.logical_to_phys[row + lb] = phys;
                    tiered_kv_.append_block_table[row + lb] = phys;
                    tiered_kv_.register_tier0_block(slot, lb, phys, tiered_kv_.step_id);
                } else {
                    tiered_kv_.register_tier0_block(slot, lb, phys, tiered_kv_.step_id);
                }
            }
            if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8 &&
                tiered_kv_.has_offloaded_blocks() && num_tokens == 1U) {
                (void)tiered_kv_.mgr.submit_mode_b_speculative_prefetch(
                    static_cast<std::uint32_t>(token_seq_slots[0]), 0U);
            }
            return core::Status::Ok();
        }

        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
            const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
            const std::uint32_t lb = pos / block_size;
            const std::int32_t logical_blk =
                block_table[static_cast<std::size_t>(slot) * max_blocks_per_seq + lb];
            if (logical_blk < 0 ||
                static_cast<std::uint32_t>(logical_blk) >= arena_kv_slots_per_layer_) {
                return core::Status::InvalidArgument("Logical KV block index out of Arena bounds");
            }
            const std::size_t slot_idx =
                static_cast<std::size_t>(slot) * kv_plan_.max_blocks_per_seq + lb;
            const std::int32_t old_blk = slot_bound_blocks_[slot_idx];
            if (old_blk != logical_blk) {
                if (old_blk >= 0 && static_cast<std::size_t>(old_blk) < phys_blk_refcnt_.size()) {
                    auto& old_rc = phys_blk_refcnt_[static_cast<std::size_t>(old_blk)];
                    if (old_rc > 0) {
                        --old_rc;
                    }
                    if (old_rc == 0) {
                        free_phys_block_arena_handles(old_blk);
                    }
                }
                if (arena_kv_handles_[static_cast<std::uint32_t>(logical_blk)] < 0) {
                    if (auto st = alloc_phys_block_arena_handles(logical_blk); !st.ok()) {
                        return st;
                    }
                }
                ++phys_blk_refcnt_[static_cast<std::size_t>(logical_blk)];
                slot_bound_blocks_[slot_idx] = logical_blk;
            }
        }
        return core::Status::Ok();
    }

    bool resolve_kv_offsets(const void* k_ptr,
                            const void* v_ptr,
                            NSUInteger& out_k_off,
                            NSUInteger& out_v_off) const noexcept {
        if (!host_kv_latched_ || !arena_buf_) {
            return false;
        }
        const auto* ku8 = static_cast<const std::uint8_t*>(k_ptr);
        const auto* vu8 = static_cast<const std::uint8_t*>(v_ptr);
        if (ku8 < host_kv_k_base_ || vu8 < host_kv_v_base_) {
            return false;
        }
        const std::size_t ko = static_cast<std::size_t>(ku8 - host_kv_k_base_);
        const std::size_t vo = static_cast<std::size_t>(vu8 - host_kv_v_base_);
        const std::size_t max_sentinel = std::max<std::size_t>(
            static_cast<std::size_t>(cfg_.num_hidden_layers) * 64ULL, kv_plan_.total_kv_bytes / 2ULL);
        if (ko >= max_sentinel || vo >= max_sentinel) {
            return false;
        }
        out_k_off = static_cast<NSUInteger>(ko);
        out_v_off = static_cast<NSUInteger>(vo);
        return true;
    }

    void reset_allocations() {
        tiered_kv_.reset();
        arena_kv_slots_per_layer_ = 0;
        quant_weights_.clear();
        gguf_linear_weights_.clear();
        gguf_embed_.reset();
        gguf_lm_head_.reset();
        slice_map_.clear();
        owned_buffers_.clear();
        scratch_buf_ = nil;
        arena_buf_ = nil;
        arena_ = core::UnifiedVramArena{};
        budget_plan_ = core::ArenaBudgetPlan{};
        arena_kv_handles_.clear();
        slot_bound_blocks_.clear();
        step_meta_buf_ = nil;
        sample_stage_buf_ = nil;
        spec_work_ = nil;
        spec_partials_ = nil;
        spec_result_ = nil;
        for (auto& buf : spec_buffers_) buf = nil;
        spec_distributions_ = {};
        allocated_bytes_ = 0;
        host_kv_latched_ = false;
        last_lm_logits_off_ = 0;
        last_lm_logits_floats_ = 0;
    }

    void abort_active_command_buffer() {
        @autoreleasepool {
            if (active_enc_) {
                [active_enc_ endEncoding];
                active_enc_ = nil;
            }
            if (active_cmd_) {
                active_cmd_ = nil;
            }
        }
        hazard_tracker_.reset();
        step_active_ = false;
        pending_embed_residual_mirror_ = false;
    }

    struct BufferSpan {
        std::uint8_t buf_id = 0;
        NSUInteger offset = 0;
        NSUInteger size = 0;
    };

    static constexpr std::uint8_t kBufScratch = 0;
    static constexpr std::uint8_t kBufArena = 1;
    static constexpr std::uint8_t kBufStepMeta = 2;

    struct HazardTracker {
        static constexpr std::size_t kMaxSpans = 32;
        std::array<BufferSpan, kMaxSpans> reads{};
        std::array<BufferSpan, kMaxSpans> writes{};
        std::size_t num_reads = 0;
        std::size_t num_writes = 0;

        void reset() noexcept {
            num_reads = 0;
            num_writes = 0;
        }

        static bool overlaps(const BufferSpan& a, const BufferSpan& b) noexcept {
            if (a.buf_id != b.buf_id) {
                return false;
            }
            const NSUInteger a_end = a.offset + a.size;
            const NSUInteger b_end = b.offset + b.size;
            return a.offset < b_end && b.offset < a_end;
        }
    };

    void sync_and_record(id<MTLComputeCommandEncoder> enc,
                         const BufferSpan* next_reads,
                         std::size_t nr,
                         const BufferSpan* next_writes,
                         std::size_t nw) noexcept {
        bool hazard = false;
        if (hazard_tracker_.num_reads + nr > HazardTracker::kMaxSpans ||
            hazard_tracker_.num_writes + nw > HazardTracker::kMaxSpans) {
            hazard = true;
        }
        for (std::size_t i = 0; !hazard && i < nr; ++i) {
            for (std::size_t j = 0; j < hazard_tracker_.num_writes; ++j) {
                if (HazardTracker::overlaps(next_reads[i], hazard_tracker_.writes[j])) {
                    hazard = true;
                    break;
                }
            }
        }
        for (std::size_t i = 0; !hazard && i < nw; ++i) {
            for (std::size_t j = 0; j < hazard_tracker_.num_writes; ++j) {
                if (HazardTracker::overlaps(next_writes[i], hazard_tracker_.writes[j])) {
                    hazard = true;
                    break;
                }
            }
            for (std::size_t j = 0; !hazard && j < hazard_tracker_.num_reads; ++j) {
                if (HazardTracker::overlaps(next_writes[i], hazard_tracker_.reads[j])) {
                    hazard = true;
                    break;
                }
            }
        }
        if (hazard) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            hazard_tracker_.reset();
        }
        for (std::size_t i = 0; i < nr && hazard_tracker_.num_reads < HazardTracker::kMaxSpans;
             ++i) {
            hazard_tracker_.reads[hazard_tracker_.num_reads++] = next_reads[i];
        }
        for (std::size_t i = 0; i < nw && hazard_tracker_.num_writes < HazardTracker::kMaxSpans;
             ++i) {
            hazard_tracker_.writes[hazard_tracker_.num_writes++] = next_writes[i];
        }
    }

    core::Status abort_with(const core::Status& st) {
        abort_active_command_buffer();
        return st;
    }

    MetalSessionOptions opts_;
    std::string init_error_;
    std::uint64_t wired_budget_bytes_ = 0;
    std::uint64_t allocated_bytes_ = 0;

    id<MTLDevice> dev_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> lib_ = nil;
    id<MTLBuffer> dummy_buf_ = nil;

    id<MTLComputePipelineState> pso_embed_tokens_ = nil;
    id<MTLComputePipelineState> pso_rmsnorm_residual_ = nil;
    id<MTLComputePipelineState> pso_quantize_int8_ = nil;
    id<MTLComputePipelineState> pso_dequantize_int8_ = nil;
    id<MTLBuffer> int8_wire_buf_ = nil;
    id<MTLComputePipelineState> pso_linear_w4a16_m1_ = nil;
    id<MTLComputePipelineState> pso_linear_w4a16_mb_ = nil;
    id<MTLComputePipelineState> pso_linear_w4a16_prefill_ = nil;
    id<MTLComputePipelineState> pso_qk_norm_rope_append_kv_ = nil;
    id<MTLComputePipelineState> pso_qk_norm_rope_k8v4_ = nil;
    id<MTLComputePipelineState> pso_qk_norm_rope_q4_ = nil;
    id<MTLComputePipelineState> pso_qk_norm_rope_mrope_ = nil;
    id<MTLComputePipelineState> pso_paged_attention_ = nil;
    id<MTLComputePipelineState> pso_paged_attention_k8v4_ = nil;
    id<MTLComputePipelineState> pso_paged_attention_q4_ = nil;
    id<MTLComputePipelineState> pso_swiglu_ = nil;
    id<MTLComputePipelineState> pso_add_residual_ = nil;
    id<MTLComputePipelineState> pso_gather_rows_ = nil;
    id<MTLComputePipelineState> pso_moe_router_topk_ = nil;
    id<MTLComputePipelineState> pso_moe_linear_indirect_ = nil;
    id<MTLComputePipelineState> pso_moe_weighted_reduce_ = nil;
    id<MTLComputePipelineState> pso_moe_shared_gate_combine_ = nil;
    id<MTLComputePipelineState> pso_lm_head_ = nil;
    id<MTLComputePipelineState> pso_linear_gguf_ = nil;
    id<MTLComputePipelineState> pso_lm_head_gguf_ = nil;
    id<MTLComputePipelineState> pso_embed_gguf_ = nil;
    id<MTLComputePipelineState> pso_apply_rep_penalty_ = nil;
    id<MTLComputePipelineState> pso_sample_greedy_s1_ = nil;
    id<MTLComputePipelineState> pso_sample_greedy_s2_ = nil;
    id<MTLComputePipelineState> pso_sample_topk_s1_ = nil;
    id<MTLComputePipelineState> pso_sample_topk_topp_s2_ = nil;
    id<MTLComputePipelineState> pso_gdn_conv1d_silu_ = nil;
    id<MTLComputePipelineState> pso_gdn_recurrence_k128_ = nil;
    id<MTLComputePipelineState> pso_gdn_recurrence_k64_ = nil;
    id<MTLComputePipelineState> pso_gdn_gated_rmsnorm_ = nil;
    id<MTLComputePipelineState> pso_gdn_deinterleave_q_gate_ = nil;
    id<MTLComputePipelineState> pso_apply_attn_output_gate_ = nil;
    id<MTLComputePipelineState> pso_qk_norm_partial_imrope_ = nil;

    core::ModelExecutionSpec exec_spec_;
    core::RecurrentStateLayout recurrent_layout_;
    std::uint32_t recurrent_max_concurrency_ = 0;
    std::size_t recurrent_state_seq_stride_floats_ = 0;
    id<MTLBuffer> recurrent_state_pool_buf_ = nil;
    id<MTLBuffer> gdn_qkv_buf_ = nil;
    id<MTLBuffer> gdn_qkv_conv_buf_ = nil;
    id<MTLBuffer> gdn_z_buf_ = nil;
    id<MTLBuffer> gdn_alpha_buf_ = nil;
    id<MTLBuffer> gdn_beta_buf_ = nil;
    id<MTLBuffer> gdn_attn_out_buf_ = nil;
    id<MTLBuffer> gdn_gated_out_buf_ = nil;
    id<MTLBuffer> attn_gate_buf_ = nil;
    id<MTLBuffer> gdn_q_full_buf_ = nil;

    core::ModelConfig cfg_;
    core::ModelWeightHandles handles_;
    WeightMemoryStats stats_;
    core::ActivationScratchpadPlan scratch_plan_;
    core::PagedKvPoolPlan kv_plan_;
    StepMetaLayout meta_layout_;

    std::vector<id<MTLBuffer>> owned_buffers_;
    std::unordered_map<const void*, MetalBufferRef> slice_map_;
    std::vector<std::unique_ptr<MetalQuantLinearWeight>> quant_weights_;
    std::vector<std::unique_ptr<MetalGgufLinearWeight>> gguf_linear_weights_;
    std::unique_ptr<MetalGgufTensor> gguf_embed_;
    std::unique_ptr<MetalGgufLinearWeight> gguf_lm_head_;
    std::vector<std::uint16_t> tmp_f16_;

    id<MTLBuffer> scratch_buf_ = nil;
    id<MTLBuffer> arena_buf_ = nil;
    core::ArenaBudgetPlan budget_plan_;
    core::UnifiedVramArena arena_;
    TieredKvRuntime tiered_kv_;
    core::CpuTopology mode_b_topo_;
    std::uint32_t mode_b_threads_ = 1;
    std::unique_ptr<detail::PersistentTeam> mode_b_team_;
    std::vector<float> mode_b_q_sum_;
    std::vector<float> mode_b_q_pos_;
    std::vector<float> mode_b_q_neg_;
    std::uint32_t arena_kv_slots_per_layer_ = 0;
    std::vector<std::int32_t> arena_kv_handles_;
    std::vector<std::int32_t> phys_blk_refcnt_;
    std::vector<std::int32_t> slot_bound_blocks_;
    id<MTLBuffer> step_meta_buf_ = nil;
    id<MTLBuffer> sample_stage_buf_ = nil;
    id<MTLBuffer> spec_work_ = nil;
    id<MTLBuffer> spec_partials_ = nil;
    id<MTLBuffer> spec_result_ = nil;
    std::array<id<MTLBuffer>, 7> spec_buffers_{};
    std::array<SpeculativeDistribution, 6> spec_distributions_{};
    std::uint32_t spec_padded_vocab_ = 0;
    id<MTLComputePipelineState> pso_spec_prepare_ = nil;
    id<MTLComputePipelineState> pso_spec_sort_ = nil;
    id<MTLComputePipelineState> pso_spec_distribution_ = nil;
    id<MTLComputePipelineState> pso_spec_greedy_best_ = nil;
    id<MTLComputePipelineState> pso_spec_greedy_max_ = nil;
    id<MTLComputePipelineState> pso_spec_greedy_sum_ = nil;
    id<MTLComputePipelineState> pso_spec_greedy_final_ = nil;
    id<MTLComputePipelineState> pso_spec_decide_ = nil;
    id<MTLComputePipelineState> pso_spec_greedy_s1_ = nil;
    id<MTLComputePipelineState> pso_spec_greedy_s2_ = nil;

    const core::SafetensorsWeightLoader* active_loader_ = nullptr;
    const core::GgufModelLoader* active_gguf_loader_ = nullptr;

    id<MTLCommandBuffer> active_cmd_ = nil;
    id<MTLComputeCommandEncoder> active_enc_ = nil;
    const std::uint8_t* host_scratch_base_ = nullptr;
    const std::uint8_t* host_kv_k_base_ = nullptr;
    const std::uint8_t* host_kv_v_base_ = nullptr;
    bool host_kv_latched_ = false;
    bool step_active_ = false;
    bool pending_embed_residual_mirror_ = false;
    bool kv_meta_copied_this_step_ = false;
    std::uint32_t cur_layer_idx_ = 0;
    std::uint32_t kv_max_seq_slots_this_step_ = 0;
    NSUInteger last_lm_logits_off_ = 0;
    std::size_t last_lm_logits_floats_ = 0;
    HazardTracker hazard_tracker_;
};

} // namespace

bool is_metal_device_available() noexcept {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev != nil;
    }
}

std::unique_ptr<IExecutionSession> create_metal_execution_session(const MetalSessionOptions& opts) {
    return std::make_unique<MetalExecutionSession>(opts);
}

} // namespace udf::backends
