#pragma once

// Shared Split-GGUF discovery, multi-mmap management and auxiliary-tensor skip
// logging for `weft` CLI/serve/PP entry points. Single-file GGUFs take the
// zero-overhead `shards.size() == 1` path.

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "udf/core/gguf.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/status.hpp"
#include "udf/pal/mapped_file.hpp"

namespace weft {

struct GgufShardPlan {
    std::string primary_path;
    std::vector<std::string> shard_paths;
    std::vector<std::string> missing_paths;
    bool is_split = false;
    bool redirected_to_shard1 = false;
    std::uint32_t expected_count = 1;
};

/// Resolves a single `.gguf` path or any shard of `*-00001-of-0000N.gguf` into
/// an ordered list of shard paths and any missing shard paths.
[[nodiscard]] inline GgufShardPlan resolve_gguf_shard_paths(const std::string& input_path) {
    GgufShardPlan plan;
    const std::filesystem::path p(input_path);
    udf::core::GgufSplitFilename sf;
    if (!udf::core::parse_gguf_split_filename(p.filename().string(), sf)) {
        plan.primary_path = input_path;
        plan.shard_paths.push_back(input_path);
        std::error_code ec;
        if (!std::filesystem::exists(p, ec)) {
            plan.missing_paths.push_back(input_path);
        }
        return plan;
    }

    plan.is_split = true;
    plan.expected_count = sf.count;
    plan.redirected_to_shard1 = (sf.index_1based != 1U);
    const std::filesystem::path dir = p.parent_path();
    plan.shard_paths.reserve(sf.count);
    for (std::uint32_t i = 1; i <= sf.count; ++i) {
        const std::filesystem::path shard_path =
            dir / udf::core::format_gguf_split_filename(sf, i);
        const std::string sp = shard_path.string();
        if (i == 1U) {
            plan.primary_path = sp;
        }
        plan.shard_paths.push_back(sp);
        std::error_code ec;
        if (!std::filesystem::exists(shard_path, ec)) {
            plan.missing_paths.push_back(sp);
        }
    }
    return plan;
}

/// Sums the file sizes of all existing shards in `plan`.
[[nodiscard]] inline std::uint64_t gguf_shard_plan_total_bytes(const GgufShardPlan& plan) {
    std::uint64_t total = 0;
    for (const auto& sp : plan.shard_paths) {
        std::error_code ec;
        if (std::filesystem::exists(sp, ec)) {
            const auto sz = std::filesystem::file_size(sp, ec);
            if (!ec) {
                total += static_cast<std::uint64_t>(sz);
            }
        }
    }
    return total;
}

struct MappedGgufSet {
    std::vector<std::unique_ptr<udf::core::IByteRegion>> regions;
    std::vector<std::string> paths;
    std::vector<udf::core::GgufShardView> views;
    std::string primary_path;
    std::uint64_t total_bytes = 0;
    bool is_split = false;

    void clear() noexcept {
        views.clear();
        paths.clear();
        regions.clear();
        primary_path.clear();
        total_bytes = 0;
        is_split = false;
    }

    void advise_sequential() const {
        for (const auto& r : regions) {
            if (r) {
                r->advise_sequential(0, r->size());
            }
        }
    }
};

/// Maps a single GGUF or all shards of a Split-GGUF set read-only.
[[nodiscard]] inline udf::core::Status map_gguf_set_ro(const std::string& input_path,
                                                       MappedGgufSet& out,
                                                       bool log_redirect = true) {
    out.clear();
    const GgufShardPlan plan = resolve_gguf_shard_paths(input_path);
    if (!plan.missing_paths.empty()) {
        std::string msg = plan.is_split ? "Split-GGUF is missing shard(s): " : "GGUF file not found: ";
        for (std::size_t i = 0; i < plan.missing_paths.size(); ++i) {
            if (i > 0) msg += ", ";
            msg += plan.missing_paths[i];
        }
        return udf::core::Status::NotFound(std::move(msg));
    }
    if (plan.redirected_to_shard1 && log_redirect) {
        std::cerr << "[gguf] Non-first shard specified; resolved split set starting at "
                  << plan.primary_path << " (" << plan.expected_count << " shards)\n";
    }

    out.primary_path = plan.primary_path;
    out.is_split = plan.is_split;
    out.regions.reserve(plan.shard_paths.size());
    out.paths.reserve(plan.shard_paths.size());
    out.views.reserve(plan.shard_paths.size());
    for (const auto& sp : plan.shard_paths) {
        auto r = udf::pal::open_mapped_file_ro(sp);
        if (!r.ok()) {
            out.clear();
            return udf::core::Status(
                r.status().code(),
                "Failed to mmap GGUF shard '" + sp + "': " + r.status().message());
        }
        std::unique_ptr<udf::core::IByteRegion> reg = std::move(r.value());
        out.total_bytes += static_cast<std::uint64_t>(reg->size());
        out.views.push_back(udf::core::GgufShardView{reg->data(), reg->size()});
        out.paths.push_back(sp);
        out.regions.push_back(std::move(reg));
    }
    return udf::core::Status::Ok();
}

/// Opens a GGUF (single or split) into `out_loader` and logs a single summary
/// line if non-LM auxiliary tensors (`v.*`/`mm.*`/`vision.*`) were skipped.
[[nodiscard]] inline udf::core::Status open_gguf_model_from_set(
    const MappedGgufSet& set,
    udf::core::GgufModelLoader& out_loader,
    bool log_skipped = true) {
    if (auto st = out_loader.open_sharded(set.views, set.paths); !st.ok()) {
        return st;
    }
    if (log_skipped && out_loader.skipped_auxiliary_tensor_count() > 0) {
        std::cerr << "[gguf] Skipped " << out_loader.skipped_auxiliary_tensor_count()
                  << " non-LM auxiliary tensors (v.*/mm.*/vision.*)\n";
    }
    return udf::core::Status::Ok();
}

} // namespace weft
