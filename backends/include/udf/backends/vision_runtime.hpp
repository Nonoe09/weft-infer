#pragma once

#include <memory>

#include "udf/core/vision.hpp"

namespace udf::backends {

std::unique_ptr<udf::core::IVisionRuntime> create_cpu_vision_runtime();
std::unique_ptr<udf::core::IVisionRuntime> create_cuda_vision_runtime();
std::unique_ptr<udf::core::IVisionRuntime> create_cuda_vision_runtime_on_device(int device_id);
std::unique_ptr<udf::core::IVisionRuntime> create_metal_vision_runtime();
bool is_cuda_vision_available() noexcept;
bool is_metal_vision_available() noexcept;

} // namespace udf::backends
