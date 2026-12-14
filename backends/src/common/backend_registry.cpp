#include "udf/backends/compute_backend.hpp"
#include "udf/backends/execution_context.hpp"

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

LiveHardwareInfo probe_live_hardware() {
    LiveHardwareInfo out;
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
#endif

} // namespace udf::backends
