#include "udf/core/multi_gpu_topology.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <unordered_set>

namespace udf::core {

namespace {

std::string trim_ascii(std::string_view s) {
    std::size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    std::size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    return std::string(s.substr(b, e - b));
}

std::string lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::string format_mib(std::uint64_t bytes) {
    const std::uint64_t mib = bytes / (1024ULL * 1024ULL);
    return std::to_string(mib) + " MiB";
}

bool parse_strict_nonneg_int(std::string_view token, int& out) {
    if (token.empty()) {
        return false;
    }
    std::uint64_t acc = 0;
    for (char ch : token) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        acc = acc * 10ULL + static_cast<std::uint64_t>(ch - '0');
        if (acc > 1000000ULL) {
            return false;
        }
    }
    out = static_cast<int>(acc);
    return true;
}

Status validate_and_normalize_split(const std::vector<double>& raw_split,
                                    std::size_t target_count,
                                    std::vector<double>& out_norm) {
    out_norm.clear();
    if (raw_split.empty()) {
        return Status::Ok();
    }
    if (raw_split.size() != target_count) {
        std::ostringstream oss;
        oss << "tensor_split length (" << raw_split.size()
            << ") does not match eligible device count (" << target_count << ")";
        return Status::InvalidArgument(oss.str());
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < raw_split.size(); ++i) {
        const double w = raw_split[i];
        if (!std::isfinite(w) || w <= 0.0) {
            return Status::InvalidArgument("tensor_split entries must be finite and > 0");
        }
        sum += w;
    }
    if (!std::isfinite(sum) || sum <= 0.0) {
        return Status::InvalidArgument("tensor_split sum must be > 0");
    }
    out_norm.reserve(raw_split.size());
    for (double w : raw_split) {
        out_norm.push_back(w / sum);
    }
    return Status::Ok();
}

} // namespace

bool is_p2p_disabled_by_env() noexcept {
    const char* raw = std::getenv("WEFT_DISABLE_P2P");
    if (!raw || !*raw) {
        return false;
    }
    const std::string val = lower_ascii(trim_ascii(raw));
    return val == "1" || val == "true" || val == "yes" || val == "on";
}

Result<std::vector<int>> parse_cuda_visible_devices(std::string_view raw,
                                                  bool& out_hide_all) {
    out_hide_all = false;
    const std::string trimmed = trim_ascii(raw);
    const std::string lowered = lower_ascii(trimmed);
    if (trimmed.empty() || lowered == "-1" || lowered == "none" || lowered == "nodevfiles") {
        out_hide_all = true;
        return std::vector<int>{};
    }

    std::vector<int> ids;
    std::size_t start = 0;
    while (start <= trimmed.size()) {
        const std::size_t comma = trimmed.find(',', start);
        const std::string tok = trim_ascii(
            comma == std::string::npos
                ? std::string_view(trimmed).substr(start)
                : std::string_view(trimmed).substr(start, comma - start));
        if (!tok.empty()) {
            if (tok == "-1") {
                out_hide_all = true;
                return std::vector<int>{};
            }
            int id = -1;
            if (!parse_strict_nonneg_int(tok, id)) {
                return Status::InvalidArgument(
                    "Unsupported CUDA_VISIBLE_DEVICES token '" + tok +
                    "' (expected comma-separated integer device IDs)");
            }
            if (std::find(ids.begin(), ids.end(), id) == ids.end()) {
                ids.push_back(id);
            }
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }

    if (ids.empty()) {
        out_hide_all = true;
    }
    return ids;
}

Result<DeviceSelectionResult> evaluate_device_eligibility(
    const std::vector<GpuDeviceInfo>& discovered,
    const MultiGpuPolicy& policy) {
    DeviceSelectionResult res;
    res.all_devices = discovered;
    res.p2p_enabled = !(policy.disable_p2p || is_p2p_disabled_by_env());

    if (policy.mode == MultiGpuSelectionMode::Explicit) {
        if (policy.explicit_device_ids.empty()) {
            return Status::InvalidArgument(
                "Explicit MultiGpuPolicy requires non-empty explicit_device_ids");
        }

        // Validate that every requested device ID exists in `discovered`.
        std::unordered_set<int> seen_requested;
        for (int req_id : policy.explicit_device_ids) {
            if (!policy.allow_virtual_multi_stage && !seen_requested.insert(req_id).second) {
                return Status::InvalidArgument(
                    "Duplicate device_id " + std::to_string(req_id) +
                    " in explicit_device_ids (enable allow_virtual_multi_stage for same-GPU stages)");
            }
            const auto it = std::find_if(
                discovered.begin(), discovered.end(),
                [req_id](const GpuDeviceInfo& d) { return d.device_id == req_id; });
            if (it == discovered.end()) {
                return Status::NotFound(
                    "Requested CUDA device_id " + std::to_string(req_id) + " not found");
            }
            GpuDeviceInfo selected = *it;
            selected.eligible = true;
            selected.exclude_reason.clear();
            res.eligible_devices.push_back(std::move(selected));
        }

        std::unordered_set<int> selected_set(
            policy.explicit_device_ids.begin(), policy.explicit_device_ids.end());
        for (auto& d : res.all_devices) {
            if (selected_set.count(d.device_id) > 0U) {
                d.eligible = true;
                d.exclude_reason.clear();
            } else {
                d.eligible = false;
                d.exclude_reason = "not in explicit device list";
            }
        }

        if (auto st = validate_and_normalize_split(
                policy.tensor_split, res.eligible_devices.size(), res.normalized_split);
            !st.ok()) {
            return st;
        }
        return res;
    }

    // Auto mode: optional CUDA_VISIBLE_DEVICES filtering + SM & free VRAM gates.
    bool filter_by_visible = false;
    bool hide_all = false;
    std::vector<int> visible_order;

    if (policy.respect_cuda_visible_devices) {
        std::optional<std::string> raw_visible = policy.cuda_visible_devices_override;
        if (!raw_visible.has_value()) {
            if (const char* env_vis = std::getenv("CUDA_VISIBLE_DEVICES"); env_vis != nullptr) {
                raw_visible = std::string(env_vis);
            }
        }
        if (raw_visible.has_value()) {
            auto parsed = parse_cuda_visible_devices(*raw_visible, hide_all);
            if (!parsed.ok()) {
                return parsed.status();
            }
            if (hide_all) {
                filter_by_visible = true;
            } else if (!policy.devices_already_filtered_by_runtime) {
                filter_by_visible = true;
                visible_order = std::move(parsed.value());
            }
        }
    }

    auto evaluate_one = [&](GpuDeviceInfo& d) {
        d.eligible = true;
        d.exclude_reason.clear();

        if (hide_all) {
            d.eligible = false;
            d.exclude_reason = "hidden by CUDA_VISIBLE_DEVICES";
            return;
        }
        if (filter_by_visible &&
            std::find(visible_order.begin(), visible_order.end(), d.device_id) ==
                visible_order.end()) {
            d.eligible = false;
            d.exclude_reason = "excluded by CUDA_VISIBLE_DEVICES";
            return;
        }

        std::vector<std::string> reasons;
        if (d.sm_version() < policy.min_sm_version) {
            std::ostringstream oss;
            oss << "compute capability sm_" << d.sm_major << d.sm_minor
                << " < minimum sm_" << (policy.min_sm_version / 10)
                << (policy.min_sm_version % 10);
            reasons.push_back(oss.str());
        }
        if (d.free_vram_bytes < policy.min_free_vram_bytes) {
            std::ostringstream oss;
            oss << "free VRAM " << format_mib(d.free_vram_bytes)
                << " < minimum " << format_mib(policy.min_free_vram_bytes);
            reasons.push_back(oss.str());
        }
        if (!reasons.empty()) {
            d.eligible = false;
            for (std::size_t i = 0; i < reasons.size(); ++i) {
                if (i > 0U) {
                    d.exclude_reason += "; ";
                }
                d.exclude_reason += reasons[i];
            }
        }
    };

    for (auto& d : res.all_devices) {
        evaluate_one(d);
    }

    if (filter_by_visible && !hide_all) {
        for (int vis_id : visible_order) {
            for (const auto& d : res.all_devices) {
                if (d.device_id == vis_id && d.eligible) {
                    res.eligible_devices.push_back(d);
                }
            }
        }
    } else {
        for (const auto& d : res.all_devices) {
            if (d.eligible) {
                res.eligible_devices.push_back(d);
            }
        }
    }

    if (!res.eligible_devices.empty()) {
        if (auto st = validate_and_normalize_split(
                policy.tensor_split, res.eligible_devices.size(), res.normalized_split);
            !st.ok()) {
            return st;
        }
    }
    return res;
}

Result<MultiGpuPolicy> parse_multi_gpu_cli_policy(
    std::string_view gpus_spec,
    std::string_view tensor_split_spec,
    bool disable_p2p) {
    MultiGpuPolicy policy;
    policy.disable_p2p = disable_p2p || is_p2p_disabled_by_env();

    const std::string g_trim = lower_ascii(trim_ascii(gpus_spec));
    if (g_trim.empty()) {
        return Status::InvalidArgument("Empty --gpus specification");
    }
    if (g_trim == "auto") {
        policy.mode = MultiGpuSelectionMode::Auto;
    } else {
        policy.mode = MultiGpuSelectionMode::Explicit;
        std::size_t start = 0;
        while (start <= g_trim.size()) {
            const std::size_t comma = g_trim.find(',', start);
            const std::string tok = trim_ascii(
                comma == std::string::npos
                    ? std::string_view(g_trim).substr(start)
                    : std::string_view(g_trim).substr(start, comma - start));
            int dev_id = -1;
            if (!parse_strict_nonneg_int(tok, dev_id)) {
                return Status::InvalidArgument(
                    "Invalid --gpus value '" + std::string(gpus_spec) +
                    "' (expected 'auto' or comma-separated non-negative integers like '0,1')");
            }
            if (std::find(policy.explicit_device_ids.begin(),
                          policy.explicit_device_ids.end(),
                          dev_id) != policy.explicit_device_ids.end()) {
                return Status::InvalidArgument(
                    "Duplicate GPU device ID in --gpus: " + std::to_string(dev_id));
            }
            policy.explicit_device_ids.push_back(dev_id);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        if (policy.explicit_device_ids.empty()) {
            return Status::InvalidArgument("Empty --gpus specification");
        }
    }

    const std::string s_trim = trim_ascii(tensor_split_spec);
    if (!s_trim.empty()) {
        std::size_t start = 0;
        while (start <= s_trim.size()) {
            const std::size_t comma = s_trim.find(',', start);
            const std::string tok = trim_ascii(
                comma == std::string::npos
                    ? std::string_view(s_trim).substr(start)
                    : std::string_view(s_trim).substr(start, comma - start));
            if (tok.empty()) {
                return Status::InvalidArgument(
                    "Invalid --tensor-split (empty weight in '" + s_trim + "')");
            }
            char* endp = nullptr;
            const double w = std::strtod(tok.c_str(), &endp);
            if (endp == tok.c_str() || *endp != '\0' || !std::isfinite(w) || w <= 0.0) {
                return Status::InvalidArgument(
                    "Invalid --tensor-split entry '" + tok + "' (expected positive finite numbers)");
            }
            policy.tensor_split.push_back(w);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        if (policy.mode == MultiGpuSelectionMode::Explicit &&
            policy.tensor_split.size() != policy.explicit_device_ids.size()) {
            std::ostringstream oss;
            oss << "--tensor-split length (" << policy.tensor_split.size()
                << ") does not match --gpus device count ("
                << policy.explicit_device_ids.size() << ")";
            return Status::InvalidArgument(oss.str());
        }
    }

    return policy;
}

Result<DeviceSelectionResult> select_eligible_devices(
    const std::vector<GpuDeviceInfo>& discovered,
    const MultiGpuPolicy& policy) {
    if (discovered.empty()) {
        return Status::NotFound("No GPU devices discovered");
    }
    auto evaluated = evaluate_device_eligibility(discovered, policy);
    if (!evaluated.ok()) {
        return evaluated.status();
    }
    if (evaluated.value().eligible_devices.empty()) {
        std::ostringstream oss;
        oss << "No eligible GPU devices passed selection policy ("
            << evaluated.value().all_devices.size() << " discovered): ";
        for (std::size_t i = 0; i < evaluated.value().all_devices.size(); ++i) {
            const auto& d = evaluated.value().all_devices[i];
            if (i > 0U) {
                oss << " | ";
            }
            oss << "gpu" << d.device_id << " (" << (d.name.empty() ? "unknown" : d.name)
                << "): " << d.exclude_reason;
        }
        return Status::NotFound(oss.str());
    }
    return evaluated;
}

} // namespace udf::core
