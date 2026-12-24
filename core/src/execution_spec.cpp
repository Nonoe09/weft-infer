#include "udf/core/execution_spec.hpp"

#include <algorithm>
#include <unordered_map>

namespace udf::core {

const char* layer_attn_kind_name(LayerAttnKind kind) noexcept {
    switch (kind) {
    case LayerAttnKind::FullAttention: return "FullAttention";
    case LayerAttnKind::LinearRecurrent: return "LinearRecurrent";
    case LayerAttnKind::SparseAttention: return "SparseAttention";
    }
    return "Unknown";
}

const char* kv_role_name(KvRole role) noexcept {
    switch (role) {
    case KvRole::None: return "None";
    case KvRole::ProduceAndConsume: return "ProduceAndConsume";
    case KvRole::ConsumeOnly: return "ConsumeOnly";
    }
    return "Unknown";
}

Status ModelExecutionSpec::validate() const {
    if (layers.empty()) {
        return Status::InvalidArgument("ModelExecutionSpec::layers must not be empty");
    }

    std::unordered_map<std::int32_t, std::uint32_t> producer_layer_by_group;
    std::int32_t expected_state_slot = 0;

    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& ls = layers[i];
        const std::string tag = "layer " + std::to_string(i);

        if (ls.attn_kind == LayerAttnKind::LinearRecurrent) {
            if (ls.kv_group_id != -1 || ls.kv_role != KvRole::None) {
                return Status::InvalidArgument(
                    "LinearRecurrent " + tag + " must have kv_group_id == -1 and kv_role == None");
            }
            if (ls.state_slot_idx != expected_state_slot) {
                return Status::InvalidArgument(
                    "LinearRecurrent " + tag + " must have contiguous state_slot_idx=" +
                    std::to_string(expected_state_slot) + " (got " +
                    std::to_string(ls.state_slot_idx) + ")");
            }
            ++expected_state_slot;
        } else {
            if (ls.state_slot_idx != -1 || ls.state_bytes_per_seq != 0ULL) {
                return Status::InvalidArgument(
                    std::string(layer_attn_kind_name(ls.attn_kind)) + " " + tag +
                    " must have state_slot_idx == -1 and state_bytes_per_seq == 0");
            }
            if (ls.kv_group_id < 0) {
                return Status::InvalidArgument(
                    std::string(layer_attn_kind_name(ls.attn_kind)) + " " + tag +
                    " must have kv_group_id >= 0");
            }
            if (ls.kv_role == KvRole::None) {
                return Status::InvalidArgument(
                    std::string(layer_attn_kind_name(ls.attn_kind)) + " " + tag +
                    " must have kv_role ProduceAndConsume or ConsumeOnly");
            }
            if (ls.kv_role == KvRole::ProduceAndConsume) {
                auto [it, inserted] =
                    producer_layer_by_group.emplace(ls.kv_group_id, static_cast<std::uint32_t>(i));
                if (!inserted) {
                    return Status::InvalidArgument(
                        "Duplicate ProduceAndConsume producer for kv_group_id=" +
                        std::to_string(ls.kv_group_id) + " at " + tag);
                }
            } else if (ls.kv_role == KvRole::ConsumeOnly) {
                if (producer_layer_by_group.find(ls.kv_group_id) == producer_layer_by_group.end()) {
                    return Status::InvalidArgument(
                        "ConsumeOnly " + tag + " references missing or forward kv_group_id=" +
                        std::to_string(ls.kv_group_id));
                }
            }
        }

        if (ls.lookup_table_idx < -1 ||
            (ls.lookup_table_idx >= 0 &&
             static_cast<std::size_t>(ls.lookup_table_idx) >= lookup_tables.size())) {
            return Status::InvalidArgument(
                "Out-of-range lookup_table_idx=" + std::to_string(ls.lookup_table_idx) +
                " at " + tag);
        }
    }

    for (std::size_t t = 0; t < lookup_tables.size(); ++t) {
        const auto& lt = lookup_tables[t];
        if (lt.total_bytes == 0ULL) {
            return Status::InvalidArgument(
                "HostLookupSpec[" + std::to_string(t) + "] total_bytes must be > 0");
        }
        if (lt.num_rows > 0U && lt.row_bytes > 0U) {
            const std::uint64_t expected =
                static_cast<std::uint64_t>(lt.num_rows) * static_cast<std::uint64_t>(lt.row_bytes);
            if (lt.total_bytes < expected) {
                return Status::InvalidArgument(
                    "HostLookupSpec[" + std::to_string(t) +
                    "] total_bytes is smaller than num_rows * row_bytes");
            }
        }
    }

    return Status::Ok();
}

std::uint32_t ModelExecutionSpec::num_kv_producer_layers() const noexcept {
    std::uint32_t count = 0U;
    for (const auto& ls : layers) {
        if (ls.kv_role == KvRole::ProduceAndConsume) {
            ++count;
        }
    }
    return count;
}

std::uint32_t ModelExecutionSpec::num_linear_recurrent_layers() const noexcept {
    std::uint32_t count = 0U;
    for (const auto& ls : layers) {
        if (ls.attn_kind == LayerAttnKind::LinearRecurrent) {
            ++count;
        }
    }
    return count;
}

std::uint64_t ModelExecutionSpec::total_state_bytes_per_seq() const noexcept {
    std::uint64_t total = 0ULL;
    for (const auto& ls : layers) {
        if (ls.attn_kind == LayerAttnKind::LinearRecurrent) {
            total += ls.state_bytes_per_seq;
        }
    }
    return total;
}

std::uint64_t ModelExecutionSpec::total_lookup_bytes() const noexcept {
    std::uint64_t total = 0ULL;
    for (const auto& lt : lookup_tables) {
        total += lt.total_bytes;
    }
    return total;
}

bool ModelExecutionSpec::has_cross_layer_kv_sharing() const noexcept {
    for (const auto& ls : layers) {
        if (ls.kv_role == KvRole::ConsumeOnly) {
            return true;
        }
    }
    return false;
}

std::vector<std::uint32_t> ModelExecutionSpec::kv_group_span_end() const {
    const std::size_t L = layers.size();
    std::vector<std::uint32_t> span_end(L, 0U);
    std::unordered_map<std::int32_t, std::uint32_t> last_layer_by_group;

    for (std::size_t i = 0; i < L; ++i) {
        if (layers[i].kv_group_id >= 0) {
            last_layer_by_group[layers[i].kv_group_id] = static_cast<std::uint32_t>(i);
        }
    }

    std::uint32_t running_max = 0U;
    for (std::size_t i = 0; i < L; ++i) {
        running_max = std::max(running_max, static_cast<std::uint32_t>(i + 1U));
        if (layers[i].kv_group_id >= 0) {
            const auto it = last_layer_by_group.find(layers[i].kv_group_id);
            if (it != last_layer_by_group.end()) {
                running_max = std::max(running_max, it->second + 1U);
            }
        }
        span_end[i] = running_max;
    }
    return span_end;
}

ModelExecutionSpec make_default_execution_spec(const ModelConfig& config) {
    ModelExecutionSpec spec;
    const std::uint32_t L = config.num_hidden_layers;
    spec.layers.reserve(L);
    for (std::uint32_t i = 0; i < L; ++i) {
        LayerSpec ls;
        ls.attn_kind = LayerAttnKind::FullAttention;
        ls.kv_role = KvRole::ProduceAndConsume;
        ls.kv_group_id = static_cast<std::int32_t>(i);
        ls.state_slot_idx = -1;
        ls.state_bytes_per_seq = 0ULL;
        ls.lookup_table_idx = -1;
        spec.layers.push_back(ls);
    }
    return spec;
}

} // namespace udf::core
