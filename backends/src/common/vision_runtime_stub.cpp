#include "udf/backends/vision_runtime.hpp"

#include <atomic>

namespace udf::backends {

#if !defined(UDF_HAS_CUDA)
std::unique_ptr<core::IVisionRuntime> create_cuda_vision_runtime() { return nullptr; }
bool is_cuda_vision_available() noexcept { return false; }
#endif

#if !defined(UDF_HAS_METAL)
std::unique_ptr<core::IVisionRuntime> create_metal_vision_runtime() { return nullptr; }
bool is_metal_vision_available() noexcept { return false; }
#endif

} // namespace udf::backends
