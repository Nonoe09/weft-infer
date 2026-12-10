#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "udf/core/profile_schema.hpp"
#include "udf/core/status.hpp"

namespace udf::pal {

struct ThreadPinRequest {
    std::vector<std::uint32_t> logical_cpu_ids;
    bool prefer_performance_cores = true;
};

/// Platform-isolated interface for CPU, host memory, NUMA, and storage topology probes.
class ISysProbe {
public:
    virtual ~ISysProbe() = default;

    virtual core::Result<core::HostInfo> probe_host_info() = 0;
    virtual core::Result<core::CpuTopology> probe_cpu_topology() = 0;
    virtual core::Result<core::HostMemoryInfo> probe_host_memory() = 0;
    virtual core::Result<std::vector<core::StorageDeviceDescriptor>>
    discover_storage_targets(const std::vector<std::string>& probe_paths) = 0;

    virtual core::Status pin_current_thread(const ThreadPinRequest& req) = 0;
    virtual core::Result<std::uint64_t> query_process_memlock_limit_bytes() = 0;
};

[[nodiscard]] std::unique_ptr<ISysProbe> create_sys_probe();

} // namespace udf::pal
