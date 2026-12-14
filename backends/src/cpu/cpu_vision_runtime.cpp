#include "udf/backends/vision_runtime.hpp"

#include <atomic>

namespace udf::backends {

namespace {

class CpuVisionRuntime final : public core::IVisionRuntime {
public:
    const char* name() const noexcept override { return "cpu"; }
    core::Status load(const core::VisionModel& model) override {
        if (!model.is_valid()) return core::Status::InvalidArgument("Invalid vision model");
        bytes_ = 0;
        return core::Status::Ok();
    }
    void release() override { bytes_ = 0; }
    std::uint64_t device_bytes() const noexcept override { return bytes_; }
    std::uint64_t peak_device_bytes() const noexcept override { return bytes_; }
    core::Status encode(const core::VisionModel& model, const core::VisionImageInput& input,
                        std::vector<float>& out_features) override {
        return core::vision_encode_cpu(model, input, out_features);
    }

private:
    std::uint64_t bytes_ = 0;
};

} // namespace

std::unique_ptr<core::IVisionRuntime> create_cpu_vision_runtime() {
    return std::make_unique<CpuVisionRuntime>();
}

} // namespace udf::backends
