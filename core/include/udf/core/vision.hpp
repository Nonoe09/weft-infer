#pragma once

// Qwen2.5-VL vision tower: mmproj GGUF loading, image preprocessing and the
// ViT + 2x2 patch-merger forward pass.
//
// `core/` owns the maths and the weight layout; the backends provide the
// accelerated half of `IVisionRuntime` (CUDA / Metal) and a thin CPU wrapper
// around `vision_encode_cpu`. Nothing here opens a file or touches an OS API:
// the mapped GGUF region arrives as a byte span and image bytes as a buffer.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "udf/core/gguf.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

/// Hyperparameters read from the `clip.vision.*` metadata block of the mmproj GGUF.
struct VisionConfig {
    std::uint32_t patch_size = 14;
    std::uint32_t temporal_patch_size = 2;
    std::uint32_t spatial_merge_size = 2;
    std::uint32_t window_size = 112;
    std::uint32_t hidden_size = 1280;
    std::uint32_t intermediate_size = 3420;
    std::uint32_t num_heads = 16;
    std::uint32_t num_layers = 32;
    std::uint32_t out_hidden_size = 3584;
    std::vector<std::uint32_t> fullatt_block_indexes;
    float eps = 1e-6f;
    float rope_theta = 10000.0f;
    float image_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float image_std[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    std::uint64_t min_pixels = 3136;
    std::uint64_t max_pixels = 12845056;
    bool use_silu = true;

    [[nodiscard]] std::uint32_t merge_unit() const noexcept {
        return spatial_merge_size * spatial_merge_size;
    }
    /// Patch tokens per side of one attention window, in merged-grid cells.
    [[nodiscard]] std::uint32_t window_cells() const noexcept {
        const std::uint32_t unit = std::max(1U, spatial_merge_size * patch_size);
        return window_size >= unit ? (window_size / unit) : 1U;
    }
};

/// One dense matrix kept as FP16 with an explicit [rows, cols] shape.
struct VisionTensorF16 {
    std::uint32_t rows = 0; // out_features
    std::uint32_t cols = 0; // in_features
    std::vector<std::uint16_t> data; // row-major [rows][cols]
};

struct VisionLayerWeights {
    VisionTensorF16 attn_q_w;
    VisionTensorF16 attn_k_w;
    VisionTensorF16 attn_v_w;
    VisionTensorF16 attn_out_w;
    std::vector<float> attn_q_b;
    std::vector<float> attn_k_b;
    std::vector<float> attn_v_b;
    std::vector<float> attn_out_b;
    VisionTensorF16 ffn_gate_w;
    VisionTensorF16 ffn_up_w;
    VisionTensorF16 ffn_down_w;
    std::vector<float> ffn_gate_b;
    std::vector<float> ffn_up_b;
    std::vector<float> ffn_down_b;
    std::vector<float> ln1_w;
    std::vector<float> ln2_w;
};

/// Full dequantised vision tower: patch embed (temporal slices folded), ViT blocks
/// and the patch merger. FP16 weights keep the resident footprint near the mmproj
/// file size; biases and RMSNorm weights stay FP32 (a few KB).
struct VisionModel {
    VisionConfig cfg;
    /// [hidden_size, 3 * patch_size * patch_size] in (channel, ph, pw) order.
    VisionTensorF16 patch_w;
    std::vector<VisionLayerWeights> layers;
    std::vector<float> post_ln_w; // RMSNorm before the merger
    VisionTensorF16 mm0_w;        // [merge^2*hidden, merge^2*hidden]
    std::vector<float> mm0_b;
    VisionTensorF16 mm2_w;        // [out_hidden, merge^2*hidden]
    std::vector<float> mm2_b;

    /// Parses an mmproj GGUF and dequantises every clip tensor into FP16/FP32.
    [[nodiscard]] Status load_from_mmproj(const GgufReader& reader);

    [[nodiscard]] bool is_valid() const noexcept {
        return cfg.hidden_size > 0 && !layers.empty() && mm0_w.rows > 0;
    }
};

/// Smart-resize result: both sides are multiples of `factor`.
struct SmartResizeResult {
    std::uint32_t height = 0;
    std::uint32_t width = 0;
};

/// Qwen2.5-VL's `smart_resize` (the reference implementation lives in the HF
/// image processor; rounding matches Python's round-half-to-even).
[[nodiscard]] SmartResizeResult smart_resize(std::uint32_t height, std::uint32_t width,
                                             std::uint32_t factor, std::uint64_t min_pixels,
                                             std::uint64_t max_pixels);

/// Patch grid of one image, in patch units (grid_h = resized_h / patch_size).
struct ImageGrid {
    std::uint32_t t = 1;
    std::uint32_t h = 0;
    std::uint32_t w = 0;
};

/// A preprocessed image: `patches` is [num_patches, 3 * p * p] normalised RGB in
/// the Qwen2.5 patch order (merged cell row-major, then the 2x2 sub-patches).
struct VisionImageInput {
    ImageGrid grid;
    std::vector<float> patches; // num_patches * (3 * patch_size * patch_size)
    std::uint32_t width = 0;    // resized pixel width / height
    std::uint32_t height = 0;
    std::uint64_t hash = 0;     // identity of the pixels, for prefix-cache salting

    [[nodiscard]] std::uint32_t num_patches() const noexcept {
        return grid.t * grid.h * grid.w;
    }
};

/// Decodes PNG/JPEG/GIF/BMP bytes into tightly packed RGB (width*height*3).
[[nodiscard]] bool decode_image_rgb(const std::uint8_t* bytes, std::size_t size,
                                    std::uint32_t& width, std::uint32_t& height,
                                    std::vector<std::uint8_t>& rgb);

/// Decodes PNG/JPEG/GIF/BMP bytes and runs resize + normalise + patchify.
[[nodiscard]] Result<VisionImageInput> preprocess_image_bytes(const std::uint8_t* bytes,
                                                              std::size_t size,
                                                              const VisionConfig& cfg);

/// Same, from a `data:image/...;base64,...` URL. Base64 is decoded inline so the
/// serve layer never needs a second decoder.
[[nodiscard]] Result<VisionImageInput> preprocess_image_data_url(const std::string& data_url,
                                                                 const VisionConfig& cfg);

/// Layout of one image inside the vision tower after window reordering.
struct VisionLayout {
    std::vector<std::uint32_t> window_index; // merged-unit permutation (size = N_patches / merge_unit)
    std::vector<std::uint32_t> reverse_index; // argsort(window_index)
    std::vector<std::uint32_t> cu_seqlens;    // [0, N_patches] (per image)
    std::vector<std::uint32_t> cu_window_seqlens;
    /// RoPE frequencies [N_patches, head_dim/2] (40 for head_dim 80), already
    /// reordered into window order: [h_freq..., w_freq...].
    std::vector<float> rope_freqs;
    std::uint32_t head_dim = 0;
};

[[nodiscard]] VisionLayout build_vision_layout(const VisionConfig& cfg, const ImageGrid& grid);

/// Runs the ViT + merger on the CPU (reference path; also the fallback when no
/// accelerator is available). Output is row-major [merged_tokens, out_hidden] in
/// the original merged-grid order.
[[nodiscard]] Status vision_encode_cpu(const VisionModel& model, const VisionImageInput& input,
                                       std::vector<float>& out_features);

/// 3D M-RoPE position plan for a rendered prompt. For image_pad runs it matches
/// Qwen2.5-VL's `get_rope_index`: text advances one per token on all three axes,
/// image tokens take (base + t, base + row, base + col) over the merged grid,
/// and text after the image resumes at max(previous)+1.
struct MropePositions {
    std::vector<std::int32_t> t;
    std::vector<std::int32_t> h;
    std::vector<std::int32_t> w;
    std::int32_t delta = 0; // decode position = sequential index + delta
};

[[nodiscard]] MropePositions build_mrope_positions(const std::vector<std::int32_t>& tokens,
                                                   std::int32_t image_token_id,
                                                   std::int32_t vision_start_id,
                                                   const std::vector<ImageGrid>& image_grids,
                                                   std::uint32_t spatial_merge_size);

/// Accelerated vision executor implemented by each backend. The runtime owns the
/// uploaded copy of the weights; `encode` consumes a preprocessed image and emits
/// merged features in host memory. `release` must return every device allocation so
/// unloading the model brings VRAM back to zero.
class IVisionRuntime {
public:
    virtual ~IVisionRuntime() = default;

    [[nodiscard]] virtual const char* name() const noexcept = 0;
    /// Uploads (or references) the weights. Returns NotSupported when the device
    /// path cannot handle this model and the caller should fall back to CPU.
    virtual Status load(const VisionModel& model) = 0;
    virtual void release() = 0;
    [[nodiscard]] virtual std::uint64_t device_bytes() const noexcept = 0;
    [[nodiscard]] virtual std::uint64_t peak_device_bytes() const noexcept { return device_bytes(); }
    /// Fills `out_features` with [merged_tokens, out_hidden] FP32 rows.
    virtual Status encode(const VisionModel& model, const VisionImageInput& input,
                          std::vector<float>& out_features) = 0;
};

} // namespace udf::core
