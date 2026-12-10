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
