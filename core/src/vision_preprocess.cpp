#include "udf/core/vision.hpp"

#include <cmath>
#include <cstring>

namespace udf::core {

namespace {

double round_half_even(double x) noexcept {
    const double f = std::floor(x);
    const double diff = x - f;
    if (diff < 0.5) return f;
    if (diff > 0.5) return f + 1.0;
    return (std::fmod(f, 2.0) == 0.0) ? f : f + 1.0;
}

std::vector<int> b64_lookup() {
    std::vector<int> t(256, -1);
    const char* chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) t[static_cast<unsigned char>(chars[i])] = i;
    return t;
}

bool base64_decode(std::string_view in, std::vector<std::uint8_t>& out) {
    static const std::vector<int> table = b64_lookup();
    out.clear();
    out.reserve(in.size() * 3 / 4 + 3);
    std::uint32_t acc = 0;
    int bits = 0;
    for (const char ch : in) {
        if (ch == '=' || ch == '\r' || ch == '\n' || ch == ' ' || ch == '\t') {
            if (ch == '=') break;
            continue;
        }
        const int v = table[static_cast<unsigned char>(ch)];
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>((acc >> bits) & 0xFFU));
        }
    }
    return !out.empty();
}

float cubic_weight(double x) noexcept {
    const double a = -0.5;
    x = std::fabs(x);
    if (x <= 1.0) return static_cast<float>(((a + 2.0) * x - (a + 3.0)) * x * x + 1.0);
    if (x < 2.0) return static_cast<float>((((a * x - 5.0 * a) * x + 8.0 * a) * x) - 4.0 * a);
    return 0.0f;
}

struct ResamplePlan {
    struct Tap {
        std::uint32_t idx;
        float w;
    };
    std::vector<std::uint32_t> start;
    std::vector<std::uint32_t> count;
    std::vector<Tap> taps;
};

ResamplePlan build_plan(std::uint32_t src, std::uint32_t dst) {
    ResamplePlan plan;
    plan.start.resize(dst);
    plan.count.resize(dst);
    const double ratio = static_cast<double>(src) / static_cast<double>(dst);
    const double filter_scale = ratio > 1.0 ? ratio : 1.0;
    const double support = 2.0 * filter_scale;
    std::vector<ResamplePlan::Tap> tmp;
    for (std::uint32_t i = 0; i < dst; ++i) {
        const double center = (static_cast<double>(i) + 0.5) * ratio - 0.5;
        int left = static_cast<int>(std::floor(center - support));
        int right = static_cast<int>(std::ceil(center + support));
        if (left < 0) left = 0;
        if (right >= static_cast<int>(src)) right = static_cast<int>(src) - 1;
        tmp.clear();
        double sum = 0.0;
        for (int j = left; j <= right; ++j) {
            const double w = cubic_weight((static_cast<double>(j) - center) / filter_scale);
            if (w == 0.0) continue;
            tmp.push_back(ResamplePlan::Tap{static_cast<std::uint32_t>(j), static_cast<float>(w)});
            sum += w;
        }
        plan.start[i] = static_cast<std::uint32_t>(plan.taps.size());
        plan.count[i] = static_cast<std::uint32_t>(tmp.size());
        if (sum == 0.0) {
            // Fallback to nearest neighbour.
            const int nearest = static_cast<int>(std::lround(center));
            const int clamped = nearest < 0 ? 0 : (nearest >= static_cast<int>(src) ? static_cast<int>(src) - 1 : nearest);
            plan.taps.push_back(ResamplePlan::Tap{static_cast<std::uint32_t>(clamped), 1.0f});
            plan.count[i] = 1;
        } else {
            const double inv = 1.0 / sum;
            for (const auto& tap : tmp) {
                plan.taps.push_back(ResamplePlan::Tap{tap.idx, static_cast<float>(tap.w * inv)});
            }
        }
    }
    return plan;
}

std::vector<std::uint8_t> resize_bicubic_rgb(const std::vector<std::uint8_t>& src,
                                             std::uint32_t sw, std::uint32_t sh,
                                             std::uint32_t dw, std::uint32_t dh) {
    if (sw == dw && sh == dh) return src;
    const ResamplePlan xp = build_plan(sw, dw);
    const ResamplePlan yp = build_plan(sh, dh);
    std::vector<float> horiz(static_cast<std::size_t>(dw) * sh * 3U, 0.0f);
    for (std::uint32_t y = 0; y < sh; ++y) {
        for (std::uint32_t x = 0; x < dw; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            const std::uint32_t st = xp.start[x], cnt = xp.count[x];
            for (std::uint32_t t = 0; t < cnt; ++t) {
                const auto& tap = xp.taps[st + t];
                const std::size_t p = (static_cast<std::size_t>(y) * sw + tap.idx) * 3U;
                r += tap.w * static_cast<float>(src[p]);
                g += tap.w * static_cast<float>(src[p + 1]);
                b += tap.w * static_cast<float>(src[p + 2]);
            }
            const std::size_t o = (static_cast<std::size_t>(y) * dw + x) * 3U;
            horiz[o] = r;
            horiz[o + 1] = g;
            horiz[o + 2] = b;
        }
    }
    std::vector<std::uint8_t> out(static_cast<std::size_t>(dw) * dh * 3U, 0);
    for (std::uint32_t y = 0; y < dh; ++y) {
        const std::uint32_t st = yp.start[y], cnt = yp.count[y];
        for (std::uint32_t x = 0; x < dw; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (std::uint32_t t = 0; t < cnt; ++t) {
                const auto& tap = yp.taps[st + t];
                const std::size_t p = (static_cast<std::size_t>(tap.idx) * dw + x) * 3U;
                r += tap.w * horiz[p];
                g += tap.w * horiz[p + 1];
                b += tap.w * horiz[p + 2];
            }
            auto clamp8 = [](float v) -> std::uint8_t {
                if (!(v > 0.0f)) return 0;
                if (v >= 255.0f) return 255;
                return static_cast<std::uint8_t>(std::lround(v));
            };
            const std::size_t o = (static_cast<std::size_t>(y) * dw + x) * 3U;
            out[o] = clamp8(r);
            out[o + 1] = clamp8(g);
            out[o + 2] = clamp8(b);
        }
    }
    return out;
}

std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t n, std::uint64_t seed) noexcept {
    std::uint64_t h = seed;
    for (std::size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

SmartResizeResult smart_resize(std::uint32_t height, std::uint32_t width, std::uint32_t factor,
                               std::uint64_t min_pixels, std::uint64_t max_pixels) {
    SmartResizeResult out{};
    if (factor == 0 || height < factor || width < factor) return out;
    const std::uint64_t hi = std::max(height, width);
    const std::uint64_t lo = std::min(height, width);
    if (lo == 0 || static_cast<double>(hi) / static_cast<double>(lo) > 200.0) return out;
    const double f = static_cast<double>(factor);
    double h_bar = round_half_even(static_cast<double>(height) / f) * f;
    double w_bar = round_half_even(static_cast<double>(width) / f) * f;
    if (h_bar <= 0.0) h_bar = f;
    if (w_bar <= 0.0) w_bar = f;
    if (h_bar * w_bar > static_cast<double>(max_pixels)) {
        const double beta = std::sqrt((static_cast<double>(height) * width) /
                                      static_cast<double>(max_pixels));
        h_bar = std::floor(static_cast<double>(height) / beta / f) * f;
        w_bar = std::floor(static_cast<double>(width) / beta / f) * f;
    } else if (h_bar * w_bar < static_cast<double>(min_pixels)) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                      (static_cast<double>(height) * width));
        h_bar = std::ceil(static_cast<double>(height) * beta / f) * f;
        w_bar = std::ceil(static_cast<double>(width) * beta / f) * f;
    }
    if (h_bar < f) h_bar = f;
    if (w_bar < f) w_bar = f;
    out.height = static_cast<std::uint32_t>(h_bar);
    out.width = static_cast<std::uint32_t>(w_bar);
    return out;
}

Result<VisionImageInput> preprocess_image_bytes(const std::uint8_t* bytes, std::size_t size,
                                                const VisionConfig& cfg) {
    std::uint32_t width = 0, height = 0;
    std::vector<std::uint8_t> rgb;
    if (!decode_image_rgb(bytes, size, width, height, rgb)) {
        return Status::InvalidArgument("Unsupported or corrupt image data (PNG/JPEG/GIF/BMP expected)");
    }
    if (cfg.patch_size == 0 || cfg.spatial_merge_size == 0) {
        return Status::InvalidArgument("Invalid vision config");
    }
    const std::uint32_t factor = cfg.patch_size * cfg.spatial_merge_size;
    const SmartResizeResult sz =
        smart_resize(height, width, factor, cfg.min_pixels, cfg.max_pixels);
    if (sz.height == 0 || sz.width == 0) {
        return Status::InvalidArgument("Image dimensions are out of range for smart_resize");
    }
    const std::vector<std::uint8_t> resized =
        resize_bicubic_rgb(rgb, width, height, sz.width, sz.height);
    const std::uint32_t p = cfg.patch_size;
    const std::uint32_t gh = sz.height / p;
    const std::uint32_t gw = sz.width / p;
    const std::uint32_t m = cfg.spatial_merge_size;
    if (gh % m != 0 || gw % m != 0) {
        return Status::InvalidArgument("Resized image grid is not divisible by spatial_merge_size");
    }
    VisionImageInput out;
    out.grid = ImageGrid{1, gh, gw};
    out.width = sz.width;
    out.height = sz.height;
    const std::size_t patch_elems = 3U * p * p;
    const std::size_t num_patches = static_cast<std::size_t>(gh) * gw;
    out.patches.resize(num_patches * patch_elems);
    std::size_t dst_patch = 0;
    const std::uint32_t gm_h = gh / m;
    const std::uint32_t gm_w = gw / m;
    for (std::uint32_t gy_m = 0; gy_m < gm_h; ++gy_m) {
        for (std::uint32_t gx_m = 0; gx_m < gm_w; ++gx_m) {
            for (std::uint32_t sy = 0; sy < m; ++sy) {
                for (std::uint32_t sx = 0; sx < m; ++sx) {
                    const std::uint32_t py = (gy_m * m + sy) * p;
                    const std::uint32_t px = (gx_m * m + sx) * p;
                    float* dst = out.patches.data() + dst_patch * patch_elems;
                    for (std::uint32_t c = 0; c < 3; ++c) {
                        for (std::uint32_t ph = 0; ph < p; ++ph) {
                            const std::size_t row = (static_cast<std::size_t>(py + ph) * sz.width + px) * 3U;
                            for (std::uint32_t pw = 0; pw < p; ++pw) {
                                const float pix = static_cast<float>(resized[row + static_cast<std::size_t>(pw) * 3U + c]) / 255.0f;
                                dst[(static_cast<std::size_t>(c) * p + ph) * p + pw] =
                                    (pix - cfg.image_mean[c]) / cfg.image_std[c];
                            }
                        }
                    }
                    ++dst_patch;
                }
            }
        }
    }
    std::uint64_t h = 1469598103934665603ULL;
    const std::uint8_t dims[8] = {
        static_cast<std::uint8_t>(width), static_cast<std::uint8_t>(width >> 8),
        static_cast<std::uint8_t>(width >> 16), static_cast<std::uint8_t>(width >> 24),
        static_cast<std::uint8_t>(height), static_cast<std::uint8_t>(height >> 8),
        static_cast<std::uint8_t>(height >> 16), static_cast<std::uint8_t>(height >> 24)};
    h = fnv1a64(dims, 8, h);
    h = fnv1a64(rgb.data(), rgb.size(), h);
    out.hash = h;
    return out;
}

Result<VisionImageInput> preprocess_image_data_url(const std::string& data_url,
                                                   const VisionConfig& cfg) {
    const std::size_t comma = data_url.find(',');
    if (comma == std::string::npos) {
        return Status::InvalidArgument("Image data URL is malformed");
    }
    const std::string_view header(data_url.data(), comma);
    if (header.rfind("data:image/", 0) != 0 || header.find(";base64") == std::string_view::npos) {
        return Status::InvalidArgument("Only base64 data:image/... URLs are supported");
    }
    std::vector<std::uint8_t> raw;
    if (!base64_decode(std::string_view(data_url.data() + comma + 1, data_url.size() - comma - 1), raw)) {
        return Status::InvalidArgument("Image data URL has invalid base64 payload");
    }
    return preprocess_image_bytes(raw.data(), raw.size(), cfg);
}

} // namespace udf::core
