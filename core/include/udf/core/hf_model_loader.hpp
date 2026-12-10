#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "udf/core/model_config.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/core/status.hpp"

namespace udf::core {

struct HfQuantMetadata {
    std::string quant_method; // "awq", "gptq", or ""
    std::uint32_t bits = 4;
    std::uint32_t group_size = 128;
    bool zero_point = true;
    bool sym = false;
    bool desc_act = false;
};

/// Parses HuggingFace `config.json` into pure C++20 `ModelConfig` and `HfQuantMetadata`.
Status parse_hf_config_json(std::string_view json_text,
                            ModelConfig& out_cfg,
                            HfQuantMetadata& out_quant);

/// Loads standard HuggingFace model directory (config.json + safetensors / index.json).
class HfModelLoader {
public:
    explicit HfModelLoader(ByteRegionOpener opener);

    Status open(const std::string& model_dir);

    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] const HfQuantMetadata& quant_metadata() const noexcept { return quant_; }
    [[nodiscard]] const SafetensorsWeightLoader& weights() const noexcept { return weights_; }

private:
    ByteRegionOpener opener_;
    ModelConfig config_;
    HfQuantMetadata quant_;
    SafetensorsWeightLoader weights_;
};

} // namespace udf::core
