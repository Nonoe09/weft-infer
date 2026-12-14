// Single translation unit that instantiates the vendored stb_image decoder.
// The header lives under core/third_party and is included as a system header so
// its warnings never trip the project's -Werror build.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_GIF
#define STBI_ONLY_BMP
#include <stb_image.h>

#include "udf/core/vision.hpp"

namespace udf::core {

bool decode_image_rgb(const std::uint8_t* bytes, std::size_t size, std::uint32_t& width,
                      std::uint32_t& height, std::vector<std::uint8_t>& rgb) {
    if (!bytes || size == 0 || size > 0x7FFFFFFFU) return false;
    int w = 0, h = 0, comp = 0;
    unsigned char* pixels = stbi_load_from_memory(bytes, static_cast<int>(size), &w, &h, &comp, 3);
    if (!pixels || w <= 0 || h <= 0) {
        if (pixels) stbi_image_free(pixels);
        return false;
    }
    width = static_cast<std::uint32_t>(w);
    height = static_cast<std::uint32_t>(h);
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3U;
    rgb.assign(pixels, pixels + n);
    stbi_image_free(pixels);
    return true;
}

} // namespace udf::core
