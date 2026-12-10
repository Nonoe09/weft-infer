#include "udf/backends/compute_backend.hpp"

#if defined(UDF_HAS_VULKAN)
#  include <vulkan/vulkan.h>
#endif

namespace udf::backends {

namespace {

class VulkanComputeBackendStub final : public IComputeBackend {
public:
    core::BackendKind kind() const override { return core::BackendKind::Vulkan; }
    std::string name() const override { return "vulkan"; }

    core::Result<std::vector<core::ComputeDeviceInfo>> discover_devices() override {
        std::vector<core::ComputeDeviceInfo> devices;
#if defined(UDF_HAS_VULKAN)
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "udf-profiler";
        app.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &app;

        VkInstance instance = VK_NULL_HANDLE;
        if (vkCreateInstance(&ci, nullptr, &instance) == VK_SUCCESS) {
            std::uint32_t count = 0;
            vkEnumeratePhysicalDevices(instance, &count, nullptr);
            std::vector<VkPhysicalDevice> phys(count);
            if (count > 0) {
                vkEnumeratePhysicalDevices(instance, &count, phys.data());
            }
            for (std::uint32_t i = 0; i < count; ++i) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(phys[i], &props);
                core::ComputeDeviceInfo info;
                info.device_index = i;
                info.backend = core::BackendKind::Vulkan;
                info.name = props.deviceName;
                info.probe_status = core::ProbeStatus::Stub;
                info.status_note = "Vulkan compute probe reserved for fallback backend stage";
                info.memory_architecture =
                    (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
                        ? core::MemoryArchitecture::Unified
                        : core::MemoryArchitecture::Discrete;
                devices.push_back(std::move(info));
            }
            vkDestroyInstance(instance, nullptr);
        }
#endif
        if (devices.empty()) {
            core::ComputeDeviceInfo stub;
            stub.device_index = 0;
            stub.backend = core::BackendKind::Vulkan;
            stub.name = "Vulkan Compute Stub";
            stub.probe_status = core::ProbeStatus::Stub;
            stub.status_note = "Vulkan fallback backend interface stub (Stage 1)";
            devices.push_back(std::move(stub));
        }
        return devices;
    }

    core::Result<core::GpuComputeBench> benchmark_device(std::uint32_t, std::size_t) override {
        return core::Status::NotSupported("Vulkan compute microbenchmarks are deferred");
    }

    core::Result<core::PcieTransferBench> benchmark_pcie_transfers(std::uint32_t) override {
        return core::Status::NotSupported("Vulkan PCIe microbenchmarks are deferred");
    }

    core::Result<double> benchmark_expert_latency_ms(
        std::uint32_t, const ExpertMatrixSpec&, std::uint32_t, bool) override {
        return core::Status::NotSupported("Vulkan expert sweep is deferred");
    }

    core::Result<core::CpuComputeBench> benchmark_cpu_group_int4(
        const core::CpuTopology&, const ExpertMatrixSpec&, const CpuBenchOptions&) override {
        return core::Status::NotSupported("Use CPU backend for CPU GEMV probes");
    }

    core::Result<double> benchmark_host_stream_bw_gbps(
        const core::CpuTopology&, std::size_t) override {
        return core::Status::NotSupported("Use CPU backend for host stream probes");
    }
};

} // namespace

std::unique_ptr<IComputeBackend> create_vulkan_backend() {
    return std::make_unique<VulkanComputeBackendStub>();
}

} // namespace udf::backends
