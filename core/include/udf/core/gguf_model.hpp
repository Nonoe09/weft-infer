#pragma once

// GGUF model-level adapter: ModelConfig extraction, tensor-name normalisation,
// per-stage layer slicing and embedded-tokenizer initialisation. File mapping and
// all OS concerns stay outside `core/`; this class only sees a byte view.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "udf/core/chat_template.hpp"
#include "udf/core/gguf.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/model_config.hpp"
#include "udf/core/status.hpp"
#include "udf/core/tokenizer.hpp"

namespace udf::core {

class GgufModelLoader {
public:
    GgufModelLoader() = default;

    /// Parses the GGUF, normalises every tensor name and derives `ModelConfig`.
    /// Known non-LM auxiliary tensors (`v.*`, `mm.*`, `vision.*`) are skipped safely.
    /// Unknown tensor names, unsupported architectures and unsupported tokenizer
    /// families are rejected explicitly.
    [[nodiscard]] Status open(const std::uint8_t* data, std::size_t size);

    /// Opens one or more GGUF shards in order (`00001-of-0000N` .. `0000N-of-0000N`).
    [[nodiscard]] Status open_sharded(const std::vector<GgufShardView>& shards,
                                      const std::vector<std::string>& shard_labels = {});

    [[nodiscard]] const GgufReader& reader() const noexcept { return reader_; }
    [[nodiscard]] const ModelConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] std::uint32_t total_layers() const noexcept { return total_layers_; }
    [[nodiscard]] std::size_t skipped_auxiliary_tensor_count() const noexcept {
        return skipped_aux_tensors_;
    }
    [[nodiscard]] ChatTemplateKind chat_template_kind() const noexcept { return chat_kind_; }
    [[nodiscard]] const std::string& architecture() const noexcept { return architecture_; }

    /// Initialises the existing byte-level BPE tokenizer from `tokenizer.ggml.*`.
    [[nodiscard]] Status init_tokenizer(BpeTokenizer& out) const;

    /// Mirrors `HfModelLoader::apply_layer_slice`, including the tied-embedding
    /// fallback: a stage that serves lm_head on a tied model loads the shared table.
    [[nodiscard]] Status apply_layer_slice(const LayerSliceSpec& spec);

    [[nodiscard]] std::uint32_t local_layers() const noexcept { return cfg_.num_hidden_layers; }
    [[nodiscard]] std::uint32_t stage_begin() const noexcept { return stage_begin_; }
    [[nodiscard]] bool loads_embed() const noexcept { return load_embed_; }
    [[nodiscard]] bool loads_lm_head() const noexcept { return load_lm_head_; }

    /// Looks up a canonical (engine-vocabulary) name, applying the active slice and
    /// splitting 3-D `ffn_*_exps` tensors per expert on demand.
    [[nodiscard]] const GgufTensorInfo* find_tensor(const std::string& normalized_name) const;
    [[nodiscard]] GgufTensorInfo tensor_info_or(const std::string& name,
                                                bool* found = nullptr) const;
    [[nodiscard]] Result<const std::uint8_t*> tensor_view(const std::string& name,
                                                         GgufTensorInfo* out = nullptr) const;

private:
    [[nodiscard]] Status init_from_reader();
    [[nodiscard]] const GgufTensorInfo* find_raw(const std::string& normalized_name) const noexcept;
    [[nodiscard]] std::string remap_layer_name(std::string_view name) const;
    [[nodiscard]] const GgufTensorInfo* find_expert_slice(const std::string& name) const;

    GgufReader reader_;
    ModelConfig cfg_;
    std::string architecture_;
    ChatTemplateKind chat_kind_ = ChatTemplateKind::Raw;
    std::uint32_t total_layers_ = 0;
    std::size_t skipped_aux_tensors_ = 0;
    std::vector<GgufTensorInfo> tensors_;
    std::vector<std::string> normalized_;
    std::unordered_map<std::string, std::size_t> name_to_idx_;

    std::uint32_t stage_begin_ = 0;
    bool sliced_ = false;
    bool load_embed_ = true;
    bool load_lm_head_ = true;
    mutable GgufTensorInfo expert_tmp_{};
};

} // namespace udf::core
