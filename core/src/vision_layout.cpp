#include "udf/core/vision.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace udf::core {

namespace {
float rope_inv(std::uint32_t j, std::uint32_t rot_dim, float theta) noexcept {
    return 1.0f / std::pow(theta, static_cast<float>(2U * j) / static_cast<float>(rot_dim));
}
} // namespace

VisionLayout build_vision_layout(const VisionConfig& cfg, const ImageGrid& grid) {
    VisionLayout lay;
    const std::uint32_t m = cfg.spatial_merge_size;
    const std::uint32_t unit = cfg.merge_unit();
    const std::uint32_t llm_gh = grid.h / m;
    const std::uint32_t llm_gw = grid.w / m;
    const std::uint32_t total_units = grid.t * llm_gh * llm_gw;
    const std::uint32_t total_patches = total_units * unit;
    lay.head_dim = cfg.hidden_size / cfg.num_heads;

    // Window ordering operates on merged units (2x2 patch blocks) as in Qwen2.5-VL.
    const std::uint32_t win_cells = std::max(1U, cfg.window_cells());
    const std::uint32_t pad_h = win_cells - (llm_gh % win_cells);
    const std::uint32_t pad_w = win_cells - (llm_gw % win_cells);
    const std::uint32_t nwh = (llm_gh + pad_h) / win_cells;
    const std::uint32_t nww = (llm_gw + pad_w) / win_cells;
    lay.window_index.reserve(total_units);
    lay.cu_window_seqlens.push_back(0);
    for (std::uint32_t tt = 0; tt < grid.t; ++tt) {
        for (std::uint32_t wy = 0; wy < nwh; ++wy) {
            for (std::uint32_t wx = 0; wx < nww; ++wx) {
                std::uint32_t count = 0;
                for (std::uint32_t cy = 0; cy < win_cells; ++cy) {
                    const std::uint32_t y = wy * win_cells + cy;
                    if (y >= llm_gh) continue;
                    for (std::uint32_t cx = 0; cx < win_cells; ++cx) {
                        const std::uint32_t x = wx * win_cells + cx;
                        if (x >= llm_gw) continue;
                        const std::uint32_t id = (tt * llm_gh + y) * llm_gw + x;
                        lay.window_index.push_back(id);
                        ++count;
                    }
                }
                if (count > 0) {
                    lay.cu_window_seqlens.push_back(
                        lay.cu_window_seqlens.back() + count * unit);
                }
            }
        }
    }
    lay.reverse_index.resize(total_units);
    for (std::uint32_t p = 0; p < total_units; ++p) {
        lay.reverse_index[lay.window_index[p]] = p;
    }
    lay.cu_seqlens = {0U, total_patches};

    // 2-D vision RoPE frequencies in window order: [h_freq(20), w_freq(20)] per patch.
    const std::uint32_t half = lay.head_dim / 2U;
    const std::uint32_t quarter = half / 2U; // 20 for head_dim 80
    lay.rope_freqs.resize(static_cast<std::size_t>(total_patches) * half);
    std::vector<float> inv(quarter);
    for (std::uint32_t j = 0; j < quarter; ++j) {
        inv[j] = rope_inv(j, half, cfg.rope_theta);
    }
    std::size_t out_row = 0;
    for (std::uint32_t p = 0; p < total_units; ++p) {
        const std::uint32_t uid = lay.window_index[p];
        const std::uint32_t x = uid % llm_gw;
        const std::uint32_t rem = uid / llm_gw;
        const std::uint32_t y = rem % llm_gh;
        for (std::uint32_t sy = 0; sy < m; ++sy) {
            for (std::uint32_t sx = 0; sx < m; ++sx) {
                const std::uint32_t hpos = y * m + sy;
                const std::uint32_t wpos = x * m + sx;
                float* dst = lay.rope_freqs.data() + out_row * half;
                for (std::uint32_t j = 0; j < quarter; ++j) {
                    dst[j] = static_cast<float>(hpos) * inv[j];
                    dst[quarter + j] = static_cast<float>(wpos) * inv[j];
                }
                ++out_row;
            }
        }
    }
    return lay;
}

MropePositions build_mrope_positions(const std::vector<std::int32_t>& tokens,
                                     std::int32_t image_token_id,
                                     std::int32_t vision_start_id,
                                     const std::vector<ImageGrid>& image_grids,
                                     std::uint32_t spatial_merge_size) {
    MropePositions mp;
    const std::size_t n = tokens.size();
    mp.t.resize(n);
    mp.h.resize(n);
    mp.w.resize(n);
    (void)vision_start_id;
    if (n == 0) return mp;
    const std::uint32_t m = std::max(1U, spatial_merge_size);
    std::size_t pos = 0;
    std::size_t img_idx = 0;
    std::int32_t next_pos = 0;
    while (pos < n) {
        if (tokens[pos] == image_token_id && img_idx < image_grids.size()) {
            // First token of an image run: base position is the current sequential index.
            const ImageGrid& g = image_grids[img_idx++];
            const std::int32_t llm_gh = static_cast<std::int32_t>(g.h / m);
            const std::int32_t llm_gw = static_cast<std::int32_t>(g.w / m);
            const std::int32_t base = next_pos;
            std::int32_t max_pos = base;
            const std::int32_t total = static_cast<std::int32_t>(g.t) * llm_gh * llm_gw;
            for (std::int32_t i = 0; i < total && pos < n; ++i) {
                if (tokens[pos] != image_token_id) break;
                const std::int32_t y = (i / llm_gw) % llm_gh;
                const std::int32_t x = i % llm_gw;
                mp.t[pos] = base; // single-image temporal positions are constant
                mp.h[pos] = base + y;
                mp.w[pos] = base + x;
                max_pos = std::max(max_pos, base + std::max(y, x));
                ++pos;
            }
            next_pos = max_pos + 1;
            continue;
        }
        mp.t[pos] = next_pos;
        mp.h[pos] = next_pos;
        mp.w[pos] = next_pos;
        ++next_pos;
        ++pos;
    }
    std::int32_t max_pos = 0;
    for (std::size_t i = 0; i < n; ++i) {
        max_pos = std::max(max_pos, std::max(mp.t[i], std::max(mp.h[i], mp.w[i])));
    }
    mp.delta = max_pos + 1 - static_cast<std::int32_t>(n);
    return mp;
}

} // namespace udf::core
