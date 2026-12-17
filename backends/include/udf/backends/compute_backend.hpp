#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "udf/core/multi_gpu_topology.hpp"
#include "udf/core/profile_schema.hpp"
#include "udf/core/status.hpp"

namespace udf::backends {

struct ExpertMatrixSpec {
    std::uint32_t hidden_dim = 4096;
    std::uint32_t intermediate_dim = 2048;
    std::uint32_t group_size = 128;
    std::uint32_t num_matrices = 3; // gate + up + down
};

struct CpuBenchOptions {
    bool performance_cores_only = true;
    bool benchmark_both_core_modes = true;
    std::uint32_t thread_count = 0; // 0 = derive from topology
    std::size_t working_set_bytes = 0; // 0 = auto (>= 4 * L3, min 128 MiB)
    std::uint32_t iterations = 5;
};

/// Unified compute backend abstraction across CPU, CUDA, Metal, and Vulkan stubs.
class IComputeBackend {
public:
    virtual ~IComputeBackend() = default;

    [[nodiscard]] virtual core::BackendKind kind() const = 0;
    [[nodiscard]] virtual std::string name() const = 0;

    virtual core::Result<std::vector<core::ComputeDeviceInfo>> discover_devices() = 0;
    virtual core::Result<core::GpuComputeBench> benchmark_device(
        std::uint32_t device_index, std::size_t working_set_bytes) = 0;
    virtual core::Result<core::PcieTransferBench> benchmark_pcie_transfers(
        std::uint32_t device_index) = 0;
    virtual core::Result<double> benchmark_expert_latency_ms(
        std::uint32_t device_index,
        const ExpertMatrixSpec& spec,
        std::uint32_t batch_size,
        bool include_h2d_weight_stream) = 0;

    virtual core::Result<core::CpuComputeBench> benchmark_cpu_group_int4(
        const core::CpuTopology& topo,
        const ExpertMatrixSpec& spec,
        const CpuBenchOptions& opts) = 0;

    virtual core::Result<double> benchmark_host_stream_bw_gbps(
        const core::CpuTopology& topo,
        std::size_t working_set_bytes) = 0;
};

[[nodiscard]] std::unique_ptr<IComputeBackend> create_cpu_backend();
[[nodiscard]] std::unique_ptr<IComputeBackend> create_cuda_backend();
[[nodiscard]] std::unique_ptr<IComputeBackend> create_metal_backend();
[[nodiscard]] std::unique_ptr<IComputeBackend> create_vulkan_backend();

/// Returns all backends active for the current platform/build configuration.
[[nodiscard]] std::vector<std::unique_ptr<IComputeBackend>> create_all_backends();

/// Live hardware snapshot used for idle telemetry and memory budgeting. Prefers an
/// available discrete/integrated GPU backend (CUDA, then Metal) and falls back to none.
struct LiveHardwareInfo {
    bool available = false;
    std::string backend;
    std::string device_name;
    std::uint64_t total_bytes = 0;
    std::uint64_t safe_working_set_bytes = 0;
    std::uint64_t free_bytes = 0;
    std::uint32_t gpu_count = 0;
    std::uint32_t eligible_gpu_count = 0;
    double est_bandwidth_gbps = 0.0;
    bool p2p_enabled = false;
    std::vector<core::GpuDeviceInfo> gpu_devices;
};

[[nodiscard]] std::vector<core::GpuDeviceInfo> probe_cuda_gpu_topology();
[[nodiscard]] core::Result<core::DeviceSelectionResult> resolve_cuda_gpu_selection(
    const core::MultiGpuPolicy& policy);
[[nodiscard]] LiveHardwareInfo probe_live_hardware();

} // namespace udf::backends
