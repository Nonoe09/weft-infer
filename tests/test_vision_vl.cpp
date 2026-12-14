#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "serve/protocol_openai.hpp"
#include "udf/backends/vision_runtime.hpp"
#include "udf/core/gguf_quant.hpp"
#include "udf/core/vision.hpp"

namespace {

int g_failures = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

struct Rng {
    std::uint64_t state;
    float next(float scale) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const float u = static_cast<float>((state >> 33U) & 0xFFFFFFU) / 8388608.0f - 1.0f;
        return u * scale;
    }
};

udf::core::VisionTensorF16 make_mat(std::uint32_t rows, std::uint32_t cols, std::uint64_t seed,
                                    float scale) {
    udf::core::VisionTensorF16 t;
    t.rows = rows;
    t.cols = cols;
    t.data.resize(static_cast<std::size_t>(rows) * cols);
    Rng r{seed};
    for (auto& v : t.data) v = udf::core::gguf_f32_to_fp16(r.next(scale));
    return t;
}

std::vector<float> make_vec(std::size_t n, std::uint64_t seed, float scale, float base) {
    std::vector<float> v(n);
    Rng r{seed};
    for (auto& x : v) x = base + r.next(scale);
    return v;
}

udf::core::VisionModel make_tiny_model() {
    using namespace udf::core;
    VisionModel m;
    VisionConfig& c = m.cfg;
    c.patch_size = 14;
    c.temporal_patch_size = 2;
    c.spatial_merge_size = 2;
    c.window_size = 112;
    c.hidden_size = 32;
    c.intermediate_size = 48;
    c.num_heads = 2; // head_dim = 16
    c.num_layers = 2;
    c.out_hidden_size = 24;
    c.fullatt_block_indexes = {1};
    c.eps = 1e-6f;
    c.rope_theta = 10000.0f;
    m.patch_w = make_mat(c.hidden_size, 3U * c.patch_size * c.patch_size, 11, 0.15f);
    m.layers.resize(c.num_layers);
    for (std::uint32_t i = 0; i < c.num_layers; ++i) {
        auto& lw = m.layers[i];
        const std::uint64_t base = 100 + i * 37;
        lw.attn_q_w = make_mat(c.hidden_size, c.hidden_size, base + 1, 0.2f);
        lw.attn_k_w = make_mat(c.hidden_size, c.hidden_size, base + 2, 0.2f);
        lw.attn_v_w = make_mat(c.hidden_size, c.hidden_size, base + 3, 0.2f);
        lw.attn_out_w = make_mat(c.hidden_size, c.hidden_size, base + 4, 0.2f);
        lw.attn_q_b = make_vec(c.hidden_size, base + 5, 0.1f, 0.0f);
        lw.attn_k_b = make_vec(c.hidden_size, base + 6, 0.1f, 0.0f);
        lw.attn_v_b = make_vec(c.hidden_size, base + 7, 0.1f, 0.0f);
        lw.attn_out_b = make_vec(c.hidden_size, base + 8, 0.1f, 0.0f);
        lw.ffn_gate_w = make_mat(c.intermediate_size, c.hidden_size, base + 9, 0.2f);
        lw.ffn_up_w = make_mat(c.intermediate_size, c.hidden_size, base + 10, 0.2f);
        lw.ffn_down_w = make_mat(c.hidden_size, c.intermediate_size, base + 11, 0.2f);
        lw.ffn_gate_b = make_vec(c.intermediate_size, base + 12, 0.1f, 0.0f);
        lw.ffn_up_b = make_vec(c.intermediate_size, base + 13, 0.1f, 0.0f);
        lw.ffn_down_b = make_vec(c.hidden_size, base + 14, 0.1f, 0.0f);
        lw.ln1_w = make_vec(c.hidden_size, base + 15, 0.05f, 1.0f);
        lw.ln2_w = make_vec(c.hidden_size, base + 16, 0.05f, 1.0f);
    }
    m.post_ln_w = make_vec(c.hidden_size, 901, 0.05f, 1.0f);
    const std::uint32_t merged = c.merge_unit() * c.hidden_size;
    m.mm0_w = make_mat(merged, merged, 902, 0.05f);
    m.mm0_b = make_vec(merged, 903, 0.1f, 0.0f);
    m.mm2_w = make_mat(c.out_hidden_size, merged, 904, 0.05f);
    m.mm2_b = make_vec(c.out_hidden_size, 905, 0.1f, 0.0f);
    return m;
}

udf::core::VisionImageInput make_tiny_image(const udf::core::VisionConfig& cfg) {
    udf::core::VisionImageInput in;
    in.grid = {1, 12, 12};
    in.width = 168;
    in.height = 168;
    in.hash = 0x1234567890abcdefULL;
    const std::size_t patch_elems = 3U * cfg.patch_size * cfg.patch_size;
    const std::size_t n = static_cast<std::size_t>(in.grid.t) * in.grid.h * in.grid.w;
    in.patches.resize(n * patch_elems);
    Rng r{77};
    for (auto& v : in.patches) v = r.next(1.5f);
    return in;
}

void test_smart_resize() {
    using udf::core::smart_resize;
    const std::uint64_t minp = 3136, maxp = 12845056;
    auto r = smart_resize(448, 448, 28, minp, maxp);
    expect(r.height == 448 && r.width == 448, "smart_resize 448x448");
    r = smart_resize(100, 100, 28, minp, maxp);
    expect(r.height == 112 && r.width == 112, "smart_resize 100x100 aligns to 112");
    r = smart_resize(28, 28, 28, minp, maxp);
    expect(r.height == 56 && r.width == 56, "smart_resize enforces min_pixels");
    r = smart_resize(112, 112, 28, minp, 3136);
    expect(r.height == 56 && r.width == 56, "smart_resize enforces max_pixels");
    r = smart_resize(300, 500, 28, minp, maxp);
    expect(r.height == 308 && r.width == 504, "smart_resize preserves aspect ratio");
    expect(r.height % 28 == 0 && r.width % 28 == 0, "smart_resize multiples of 28");
    r = smart_resize(10, 10, 28, minp, maxp);
    expect(r.height == 0 && r.width == 0, "smart_resize rejects below factor");
    r = smart_resize(10000, 10, 28, minp, maxp);
    expect(r.height == 0 && r.width == 0, "smart_resize rejects extreme aspect");
}

void test_layout_and_rope() {
    using namespace udf::core;
    VisionConfig cfg; // defaults: hidden 1280, heads 16, head_dim 80, patch 14, window 112
    auto lay = build_vision_layout(cfg, ImageGrid{1, 4, 4});
    expect(lay.window_index.size() == 4, "layout unit count");
    expect(lay.cu_seqlens.size() == 2 && lay.cu_seqlens[1] == 16, "layout full cu_seqlens");
    expect(lay.cu_window_seqlens.back() == 16, "layout window cu_seqlens end");
    expect(lay.rope_freqs.size() == static_cast<std::size_t>(16) * 40, "rope freqs size");
    // Grid 2x2 merged units, single window: window_index is identity.
    for (std::uint32_t i = 0; i < 4; ++i) {
        expect(lay.window_index[i] == i, "layout identity window index");
        expect(lay.reverse_index[i] == i, "layout identity reverse index");
    }
    // Patch 1 (sy=0,sx=1): hpos 0, wpos 1.
    const float* row1 = lay.rope_freqs.data() + 40;
    expect(std::fabs(row1[0]) < 1e-7f && std::fabs(row1[19]) < 1e-7f, "rope row1 h zeros");
    expect(std::fabs(row1[20] - 1.0f) < 1e-6f, "rope row1 w freq j=0 is 1");
    expect(std::fabs(row1[39] - std::pow(10000.0f, -38.0f / 40.0f)) < 1e-4f,
           "rope row1 w freq j=19");
    // Patch 2 (sy=1,sx=0): hpos 1, wpos 0.
    const float* row2 = lay.rope_freqs.data() + 80;
    expect(std::fabs(row2[0] - 1.0f) < 1e-6f, "rope row2 h freq j=0 is 1");
    expect(std::fabs(row2[20]) < 1e-7f, "rope row2 w zeros");

    auto lay2 = build_vision_layout(cfg, ImageGrid{1, 8, 12});
    expect(lay2.window_index.size() == 24, "layout 4x6 unit count");
    expect(lay2.cu_window_seqlens.size() >= 3 && lay2.cu_window_seqlens.back() == 96,
           "layout 4x6 window seqlens end");
    expect(lay2.window_index[16] == 4, "layout 4x6 second window starts at col4");
    std::vector<std::uint32_t> seen(24, 0);
    for (std::uint32_t p = 0; p < 24; ++p) {
        const std::uint32_t u = lay2.window_index[p];
        expect(u < 24 && seen[u] == 0, "layout permutation unique");
        seen[u] = 1;
        expect(lay2.reverse_index[u] == p, "layout reverse inverse");
    }
}

void test_mrope_positions() {
    using namespace udf::core;
    const std::int32_t img = 503, vs = 502;
    std::vector<std::int32_t> tokens = {100, 101, vs, img, img, img, img, 504, 102};
    std::vector<ImageGrid> grids = {ImageGrid{1, 4, 4}};
    auto mp = build_mrope_positions(tokens, img, vs, grids, 2);
    expect(mp.t.size() == tokens.size(), "mrope length");
    const std::int32_t exp_t[9] = {0, 1, 2, 3, 3, 3, 3, 5, 6};
    const std::int32_t exp_h[9] = {0, 1, 2, 3, 3, 4, 4, 5, 6};
    const std::int32_t exp_w[9] = {0, 1, 2, 3, 4, 3, 4, 5, 6};
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        expect(mp.t[i] == exp_t[i] && mp.h[i] == exp_h[i] && mp.w[i] == exp_w[i],
               "mrope position values");
    }
    expect(mp.delta == -2, "mrope delta single image");

    std::vector<std::int32_t> two = {10, vs, img, img, img, img, 504, 11,
                                     vs, img, img, img, img, 504, 12};
    std::vector<ImageGrid> grids2 = {ImageGrid{1, 4, 4}, ImageGrid{1, 4, 4}};
    auto mp2 = build_mrope_positions(two, img, vs, grids2, 2);
    expect(mp2.h[2] == 2 && mp2.w[2] == 2, "mrope two images first base");
    expect(mp2.h[9] == 7 && mp2.w[9] == 7, "mrope two images second base");
    expect(mp2.h[10] == 7 && mp2.w[10] == 8, "mrope two images second row");
    expect(mp2.t[14] == 10 && mp2.h[14] == 10 && mp2.w[14] == 10, "mrope two images tail");
    expect(mp2.delta == -4, "mrope delta two images");
}

void test_numeric_runtimes() {
    using namespace udf::core;
    const VisionModel model = make_tiny_model();
    const VisionImageInput image = make_tiny_image(model.cfg);
    std::vector<float> ref;
    const Status st = vision_encode_cpu(model, image, ref);
    expect(st.ok(), "cpu vision encode ok");
    expect(ref.size() == 36U * 24U, "cpu vision output size");
    float max_abs = 0.0f;
    for (float v : ref) max_abs = std::max(max_abs, std::fabs(v));
    expect(std::isfinite(max_abs) && max_abs > 1e-3f, "cpu vision output non-trivial");

    auto check_runtime = [&](std::unique_ptr<IVisionRuntime> rt, const char* tag) {
        if (!rt) return;
        const Status ls = rt->load(model);
        if (!ls.ok()) {
            std::fprintf(stderr, "FAIL: %s: %s\n", tag, ls.message().c_str());
            ++g_failures;
            return;
        }
        expect(rt->device_bytes() > 0, "runtime reports device bytes");
        std::vector<float> got;
        const Status es = rt->encode(model, image, got);
        if (!es.ok()) std::fprintf(stderr, "FAIL: %s encode: %s\n", tag, es.message().c_str());
        expect(es.ok(), "accelerated vision encode ok");
        if (es.ok() && got.size() == ref.size()) {
            float err = 0.0f;
            for (std::size_t i = 0; i < ref.size(); ++i) {
                err = std::max(err, std::fabs(ref[i] - got[i]));
            }
            std::cout << "  " << tag << " max_abs_err=" << err << "\n";
            expect(err < 1e-3f, "accelerated vision matches CPU within 1e-3");
        }
        expect(rt->peak_device_bytes() >= rt->device_bytes(), "peak device bytes tracked");
        rt->release();
        expect(rt->device_bytes() == 0, "release frees device bytes");
    };
    if (udf::backends::is_cuda_vision_available()) {
        check_runtime(udf::backends::create_cuda_vision_runtime(), "cuda vision runtime");
    } else {
        std::cout << "  [skip] CUDA vision runtime unavailable\n";
    }
    if (udf::backends::is_metal_vision_available()) {
        check_runtime(udf::backends::create_metal_vision_runtime(), "metal vision runtime");
    } else {
        std::cout << "  [skip] Metal vision runtime unavailable\n";
    }
}

void test_protocol_parsing() {
    using weft::ParsedOpenAiRequest;
    using weft::parse_openai_request;
    ParsedOpenAiRequest out;
    const std::string body =
        R"({"messages":[{"role":"user","content":[{"type":"text","text":"describe"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]})";
    expect(parse_openai_request(body, true, udf::core::ChatTemplateKind::ChatML, out),
           "openai parser accepts image_url");
    expect(out.has_images && out.image_urls.size() == 1, "openai parser records image");
    expect(out.image_urls[0] == "data:image/png;base64,AAAA", "openai parser preserves url");
    expect(out.prompt_text.find("<|vision_start|><|image_pad|><|vision_end|>") !=
               std::string::npos,
           "openai parser emits vision markers");

    ParsedOpenAiRequest out2;
    const std::string body2 =
        R"({"messages":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/jpeg;base64,BBBB"}]}]})";
    expect(parse_openai_request(body2, true, udf::core::ChatTemplateKind::ChatML, out2),
           "openai parser accepts input_image");
    expect(out2.has_images && out2.image_urls.size() == 1, "input_image recorded");

    ParsedOpenAiRequest out3;
    const std::string body3 = R"({"messages":[{"role":"user","content":"hello"}]})";
    expect(parse_openai_request(body3, true, udf::core::ChatTemplateKind::ChatML, out3),
           "text parser ok");
    expect(!out3.has_images && out3.prompt_text.find("<|im_start|>user\nhello<|im_end|>") !=
                                  std::string::npos,
           "text prompt unchanged");
}

} // namespace

int main() {
    test_smart_resize();
    test_layout_and_rope();
    test_mrope_positions();
    test_numeric_runtimes();
    test_protocol_parsing();
    if (g_failures != 0) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "[PASS] test_vision_vl\n";
    return 0;
}
