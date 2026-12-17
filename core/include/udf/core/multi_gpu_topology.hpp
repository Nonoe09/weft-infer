#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "udf/core/status.hpp"

namespace udf::core {

/// Per-device hardware capabilities relevant to kernel dispatch and cross-device links.
struct DeviceCaps {
    bool has_native_bf16 = false;
    bool has_dp4a = false;
    std::uint32_t max_shared_mem_bytes = 0;
};

/// Platform-agnostic descriptor for one GPU candidate in a heterogeneous pool.
struct GpuDeviceInfo {
    int device_id = 0;
    std::string name;
    int sm_major = 0;
    int sm_minor = 0;
    std::uint64_t total_vram_bytes = 0;
    std::uint64_t free_vram_bytes = 0;
    double est_bandwidth_gbps = 0.0;
    DeviceCaps caps{};
    /// Bitmask where bit `j` (for 0 <= j < 64) is set if this device has P2P access to `device_id == j`.
    std::uint64_t p2p_peer_mask = 0;
    bool eligible = true;
    std::string exclude_reason;

    [[nodiscard]] int sm_version() const noexcept {
        return sm_major * 10 + sm_minor;
    }

    [[nodiscard]] bool can_access_peer(int peer_device_id) const noexcept {
        if (peer_device_id < 0 || peer_device_id >= 64) {
            return false;
        }
        return (p2p_peer_mask & (1ULL << static_cast<unsigned>(peer_device_id))) != 0ULL;
    }
};

enum class MultiGpuSelectionMode : std::uint8_t {
    Auto = 0,     // Respects CUDA_VISIBLE_DEVICES and filters sm < 75 or free_vram < 2 GiB
    Explicit = 1, // Uses explicit_device_ids verbatim, bypassing auto SM/VRAM gates
};

inline constexpr int kDefaultMinSmVersion = 75;
inline constexpr std::uint64_t kDefaultMinFreeVramBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;

/// Policy controlling device filtering, split weights, and P2P behavior.
struct MultiGpuPolicy {
    MultiGpuSelectionMode mode = MultiGpuSelectionMode::Auto;
    std::vector<int> explicit_device_ids;
    std::vector<double> tensor_split;
    bool disable_p2p = false;
    bool allow_virtual_multi_stage = false;

    int min_sm_version = kDefaultMinSmVersion;
    std::uint64_t min_free_vram_bytes = kDefaultMinFreeVramBytes;

    /// If true, Auto mode honors CUDA_VISIBLE_DEVICES when `devices_already_filtered_by_runtime` is false.
    bool respect_cuda_visible_devices = true;
    /// Set true by CUDA runtime probes when CUDA already remapped CUDA_VISIBLE_DEVICES to [0, N).
    bool devices_already_filtered_by_runtime = false;
    /// Optional test override for CUDA_VISIBLE_DEVICES (if unset, reads process environment).
    std::optional<std::string> cuda_visible_devices_override;
};

/// Result of applying MultiGpuPolicy to a discovered device list.
struct DeviceSelectionResult {
    std::vector<GpuDeviceInfo> all_devices;      // Every input device with eligible/exclude_reason filled
    std::vector<GpuDeviceInfo> eligible_devices; // Selected devices in execution order
    std::vector<double> normalized_split;        // Normalized weights matching eligible_devices (if tensor_split set)
    bool p2p_enabled = true;                     // False if policy.disable_p2p or WEFT_DISABLE_P2P=1
};

/// Returns true if WEFT_DISABLE_P2P is set to a truthy value ("1", "true", "yes", "on").
[[nodiscard]] bool is_p2p_disabled_by_env() noexcept;

/// Parses CUDA_VISIBLE_DEVICES into an ordered list of integer device IDs.
/// Sets `out_hide_all = true` for empty / "-1" / "none" / "nodevfiles".
/// Returns an error if a non-integer token (such as an unmapped GPU UUID) cannot be parsed.
[[nodiscard]] Result<std::vector<int>> parse_cuda_visible_devices(std::string_view raw,
                                                                  bool& out_hide_all);

/// Evaluates all devices against `policy` and returns the full annotated list plus selected subset.
/// Unlike `select_eligible_devices()`, this does NOT fail when 0 devices are eligible, so callers
/// can still inspect `all_devices[i].exclude_reason` for diagnostics.
[[nodiscard]] Result<DeviceSelectionResult> evaluate_device_eligibility(
    const std::vector<GpuDeviceInfo>& discovered,
    const MultiGpuPolicy& policy);

/// Parses CLI `--gpus` ("auto" or comma-separated device IDs), optional `--tensor-split`
/// ("w0,w1,..."), and `--disable-p2p` into a validated MultiGpuPolicy.
[[nodiscard]] Result<MultiGpuPolicy> parse_multi_gpu_cli_policy(
    std::string_view gpus_spec,
    std::string_view tensor_split_spec,
    bool disable_p2p = false);

/// Filters `discovered` devices according to `policy` and validates `tensor_split`.
/// Returns a descriptive error status if zero devices are eligible or policy parameters are invalid.
[[nodiscard]] Result<DeviceSelectionResult> select_eligible_devices(
    const std::vector<GpuDeviceInfo>& discovered,
    const MultiGpuPolicy& policy);

} // namespace udf::core
