#include "udf/backends/compute_backend.hpp"
#include "udf/backends/execution_context.hpp"

#include <algorithm>
#include <numeric>

namespace udf::backends {

std::vector<std::unique_ptr<IComputeBackend>> create_all_backends() {
    std::vector<std::unique_ptr<IComputeBackend>> list;
    list.push_back(create_cpu_backend());
#if defined(UDF_HAS_CUDA)
    list.push_back(create_cuda_backend());
#endif
#if defined(UDF_HAS_METAL)
    list.push_back(create_metal_backend());
#endif
    list.push_back(create_vulkan_backend());
    return list;
}

core::Result<core::DeviceSelectionResult> resolve_cuda_gpu_selection(
    const core::MultiGpuPolicy& policy) {
    auto discovered = probe_cuda_gpu_topology();
    core::MultiGpuPolicy effective = policy;
    effective.devices_already_filtered_by_runtime = true;
    return core::select_eligible_devices(discovered, effective);
}

LiveHardwareInfo probe_live_hardware() {
    LiveHardwareInfo out;
#if defined(UDF_HAS_CUDA)
    auto cuda_topo = probe_cuda_gpu_topology();
    if (!cuda_topo.empty()) {
        core::MultiGpuPolicy policy;
        policy.mode = core::MultiGpuSelectionMode::Auto;
        policy.devices_already_filtered_by_runtime = true;
        auto evaluated = core::evaluate_device_eligibility(cuda_topo, policy);
        if (evaluated.ok()) {
            const auto& sel = evaluated.value();
            out.gpu_devices = sel.all_devices;
            out.gpu_count = static_cast<std::uint32_t>(sel.all_devices.size());
            out.eligible_gpu_count = static_cast<std::uint32_t>(sel.eligible_devices.size());
            out.p2p_enabled = sel.p2p_enabled;

            const auto& active_list =
                !sel.eligible_devices.empty() ? sel.eligible_devices : sel.all_devices;
            std::uint64_t total_sum = 0;
            std::uint64_t free_sum = 0;
            std::uint64_t safe_sum = 0;
            double bw_sum = 0.0;
            for (const auto& d : active_list) {
                total_sum += d.total_vram_bytes;
                free_sum += d.free_vram_bytes;
                const std::uint64_t reserve =
                    std::min<std::uint64_t>(512ULL * 1024ULL * 1024ULL, d.total_vram_bytes / 10ULL);
                const std::uint64_t safe =
                    (d.free_vram_bytes > reserve) ? (d.free_vram_bytes - reserve)
                                                  : (d.free_vram_bytes * 85ULL) / 100ULL;
                safe_sum += safe;
                bw_sum += d.est_bandwidth_gbps;
            }
            if (!active_list.empty() && !active_list.front().name.empty()) {
                out.available = true;
                out.backend = "cuda";
                if (active_list.size() > 1U) {
                    out.device_name = std::to_string(active_list.size()) + "x " +
                                      active_list.front().name;
                } else {
                    out.device_name = active_list.front().name;
                }
                out.total_bytes = total_sum;
                out.free_bytes = free_sum;
                out.safe_working_set_bytes = safe_sum;
                out.est_bandwidth_gbps = bw_sum;
                return out;
            }
        }
    }
#endif
    auto backends = create_all_backends();
    for (const auto& backend : backends) {
        if (!backend) continue;
        auto kind = backend->kind();
        if (kind != core::BackendKind::Cuda && kind != core::BackendKind::Metal) continue;
        auto devices = backend->discover_devices();
        if (!devices.ok() || devices.value().empty()) continue;
        const auto& dev = devices.value().front();
        if (dev.name.empty()) continue;
        out.available = true;
        out.backend = backend->name();
        out.device_name = dev.name;
        out.total_bytes = dev.total_vram_bytes;
        out.safe_working_set_bytes = dev.safe_working_set_bytes;
        out.free_bytes = dev.free_bytes;
        out.gpu_count = 1U;
        out.eligible_gpu_count = 1U;
        return out;
    }
    return out;
}

#if !defined(UDF_HAS_METAL)
std::unique_ptr<IComputeBackend> create_metal_backend() {
    return nullptr;
}

bool is_metal_device_available() noexcept {
    return false;
}

std::unique_ptr<IExecutionSession> create_metal_execution_session(const MetalSessionOptions&) {
    return nullptr;
}
#endif

#if !defined(UDF_HAS_CUDA)
std::unique_ptr<IComputeBackend> create_cuda_backend() {
    return nullptr;
}

bool is_cuda_device_available() noexcept {
    return false;
}

std::unique_ptr<IExecutionSession> create_cuda_execution_session(const CudaSessionOptions&) {
    return nullptr;
}

std::vector<core::GpuDeviceInfo> probe_cuda_gpu_topology() {
    return {};
}
#endif

} // namespace udf::backends
