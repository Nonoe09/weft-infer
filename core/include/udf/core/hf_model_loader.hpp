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

/// Which part of the model a pipeline stage owns. Layer indices are global; the
/// loader exposes them locally as `0 .. stage_end - stage_begin - 1` so arenas and
/// KV plans only size themselves for the local layers.
struct LayerSliceSpec {
    std::uint32_t stage_begin = 0;
    std::uint32_t stage_end = 0;
    bool load_embed = true;
    bool load_lm_head = true;
};

/// Loads standard HuggingFace model directory (config.json + safetensors / index.json).
class HfModelLoader {
public:
    explicit HfModelLoader(ByteRegionOpener opener);

    Status open(const std::string& model_dir);

    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] const HfQuantMetadata& quant_metadata() const noexcept { return quant_; }
    [[nodiscard]] const SafetensorsWeightLoader& weights() const noexcept { return weights_; }

    /// Restricts the loader to one stage. With `tie_word_embeddings` the shared
    /// `model.embed_tokens.weight` table is materialised whenever either the embed
    /// or the lm_head role is requested; a non-tied model that asks for lm_head
    /// without an `lm_head.weight` tensor is a hard error, never a silent alias.
    Status apply_layer_slice(const LayerSliceSpec& spec);
    [[nodiscard]] std::uint32_t local_layers() const noexcept { return local_layers_; }
    [[nodiscard]] std::uint32_t stage_begin() const noexcept { return stage_begin_; }
    [[nodiscard]] bool loads_embed() const noexcept { return load_embed_; }
    [[nodiscard]] bool loads_lm_head() const noexcept { return load_lm_head_; }

private:
    ByteRegionOpener opener_;
    ModelConfig config_;
    HfQuantMetadata quant_;
    SafetensorsWeightLoader weights_;
    std::uint32_t stage_begin_ = 0;
    std::uint32_t local_layers_ = 0;
    bool load_embed_ = true;
    bool load_lm_head_ = true;
};

} // namespace udf::core
