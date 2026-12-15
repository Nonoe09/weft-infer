#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "udf/core/status.hpp"

namespace udf::core {

enum class MemoryArchitecture {
    Discrete,
    Unified,
};

enum class BackendKind {
    CpuX86,
    CpuArm64,
    Cuda,
    Metal,
    Vulkan,
};

enum class ProbeStatus {
    Measured,
    Stub,
    Unavailable,
};

enum class MediaType {
    Nvme,
    SataSsd,
    Hdd,
    NasOrVirtual,
    Unknown,
};

enum class TierPolicy {
    HotKvAllowed,
    SequentialSnapshotOnly,
};

struct IsaCapabilities {
    bool avx2 = false;
    bool avx_vnni = false;
    bool avx512f = false;
    bool avx512_vnni = false;
    bool amx_tile = false;
    bool amx_int8 = false;
    bool neon = false;
    bool arm_dotprod = false;
    bool arm_i8mm = false;
    bool arm_bf16 = false;
};

struct NumaNodeInfo {
    std::uint32_t node_id = 0;
    std::uint64_t memory_bytes = 0;
    std::vector<std::uint32_t> cpu_ids;
};

struct CpuTopology {
    std::string model_name;
    std::uint32_t physical_cores = 0;
    std::uint32_t logical_cores = 0;
    std::uint32_t performance_cores = 0;
    std::uint32_t efficiency_cores = 0;
    std::uint32_t ccd_or_package_count = 1;
    std::uint64_t l1d_cache_bytes = 0;
    std::uint64_t l2_cache_bytes = 0;
    std::uint64_t l3_cache_bytes = 0;
    std::uint32_t cache_line_bytes = 64;
    IsaCapabilities isa;
    std::vector<NumaNodeInfo> numa_nodes;
};

struct HostMemoryInfo {
    std::uint64_t total_ram_bytes = 0;
    std::uint64_t available_ram_bytes = 0;
    std::uint64_t page_size_bytes = 4096;
    std::uint64_t memlock_limit_bytes = 0;
    std::uint64_t unified_wired_limit_bytes = 0;
    double effective_stream_bw_gbps = 0.0;
};

struct CpuComputeBench {
    ProbeStatus probe_status = ProbeStatus::Unavailable;
    std::string active_isa_kernel = "scalar_fallback";
    std::uint32_t group_size = 128;
    double p_core_only_gemv_bw_gbps = 0.0;
    double all_core_gemv_bw_gbps = 0.0;
    std::uint32_t recommended_threads = 1;
    bool recommended_p_core_only = false;
};

struct ComputeDeviceInfo {
    std::uint32_t device_index = 0;
    BackendKind backend = BackendKind::Cuda;
    std::string name;
    ProbeStatus probe_status = ProbeStatus::Unavailable;
    std::string status_note;
    MemoryArchitecture memory_architecture = MemoryArchitecture::Discrete;
    std::uint64_t total_vram_bytes = 0;
    std::uint64_t safe_working_set_bytes = 0;
    /// Live free device memory reported by the backend probe (0 when unavailable).
    std::uint64_t free_bytes = 0;
    bool wddm_managed = false;
    std::uint64_t wddm_headroom_bytes = 0;
    std::uint64_t vmm_granularity_bytes = 0;
    std::string pcie_bus_id;
    std::int32_t numa_node = -1;
    bool supports_p2p = false;
};

struct GpuComputeBench {
    double effective_vram_bw_gbps = 0.0;
    double peak_fp16_tflops = 0.0;
    double peak_int4_tops = 0.0;
    double roofline_ridge_fp16_flop_per_byte = 0.0;
    double roofline_ridge_int4_op_per_byte = 0.0;
};

struct PcieTransferBench {
    double h2d_pinned_gbps = 0.0;
    double d2h_pinned_gbps = 0.0;
    double h2d_sync_latency_us = 0.0;
    double p2p_gbps = 0.0;
};

struct GpuDeviceReport {
    ComputeDeviceInfo info;
    GpuComputeBench compute;
};

struct ExpertShapeReport {
    std::uint32_t hidden_dim = 4096;
    std::uint32_t intermediate_dim = 2048;
    std::uint32_t group_size = 128;
    std::uint32_t num_matrices = 3;
    std::uint64_t weight_bytes = 0;
};

struct CrossoverBatchPoint {
    std::uint32_t batch_size = 1;
    double cpu_in_place_ms = 0.0;
    double gpu_with_h2d_ms = 0.0;
    double gpu_resident_ms = 0.0;
    std::string recommended_placement = "cpu_inplace";
};

struct PcieCrossoverReport {
    bool applicable = false;
    std::string skip_reason;
    double h2d_pinned_gbps = 0.0;
    double d2h_pinned_gbps = 0.0;
    double h2d_sync_latency_us = 0.0;
    ExpertShapeReport expert_spec;
    std::optional<std::uint32_t> crossover_batch_size;
    std::vector<CrossoverBatchPoint> batch_curve;
};

struct StorageDeviceDescriptor {
    std::string probe_path;
    std::string device_path;
    std::string filesystem;
    MediaType media_type = MediaType::Unknown;
    bool rotational = false;
    std::uint64_t free_bytes = 0;
    std::uint64_t total_bytes = 0;
};

struct RandomReadSample {
    std::uint32_t block_bytes = 4096;
    std::uint32_t queue_depth = 1;
    double throughput_mbps = 0.0;
    double iops = 0.0;
    double p50_latency_us = 0.0;
    double p99_latency_us = 0.0;
};

struct SequentialReadSample {
    std::uint32_t block_bytes = 4194304;
    std::uint32_t queue_depth = 4;
    double throughput_mbps = 0.0;
    double p50_latency_us = 0.0;
    double p99_latency_us = 0.0;
};

struct StorageDeviceReport {
    StorageDeviceDescriptor descriptor;
    bool direct_io_supported = false;
    std::string direct_io_mechanism = "posix_fallback";
    TierPolicy tier_policy = TierPolicy::SequentialSnapshotOnly;
    std::vector<RandomReadSample> random_reads;
    SequentialReadSample sequential_read_4mib;
};

struct NetworkPayloadSample {
    std::uint32_t payload_bytes = 8192;
    double rtt_p50_us = 0.0;
    double rtt_p99_us = 0.0;
    double effective_bandwidth_mbps = 0.0;
};

struct NetworkProbeReport {
    bool executed = false;
    std::string peer_endpoint;
    std::string transport = "tcp";
    bool remote_ep_eligible = false;
    std::string recommended_pp_activation_mode = "bf16_small_batch_fp8_prefill";
    std::vector<NetworkPayloadSample> payload_curves;
};

struct RooflineSummary {
    std::string recommended_single_node_mode = "discrete_hybrid_arena";
    bool cpu_cold_expert_offload_enabled = true;
    std::string default_pp_policy_hint = "capacity";
};

struct HostInfo {
    std::string hostname;
    std::string os;
    std::string arch;
    MemoryArchitecture memory_architecture = MemoryArchitecture::Discrete;
};

struct HardwareProfile {
    std::string schema_version = "1.0.0";
    std::string generated_at_utc;
    std::string hardware_fingerprint;
    HostInfo host;
    CpuTopology cpu_topology;
    HostMemoryInfo host_memory;
    CpuComputeBench cpu_compute;
    std::vector<GpuDeviceReport> gpu_devices;
    PcieCrossoverReport pcie_crossover;
    std::vector<StorageDeviceReport> storage_devices;
    NetworkProbeReport network_probe;
    RooflineSummary roofline_summary;
};

[[nodiscard]] std::string to_string(MemoryArchitecture v);
[[nodiscard]] std::string to_string(BackendKind v);
[[nodiscard]] std::string to_string(ProbeStatus v);
[[nodiscard]] std::string to_string(MediaType v);
[[nodiscard]] std::string to_string(TierPolicy v);

[[nodiscard]] std::string compute_hardware_fingerprint(const HardwareProfile& profile);
[[nodiscard]] std::string extract_json_string_field(std::string_view json, std::string_view key);
[[nodiscard]] std::string serialize_profile_to_json(const HardwareProfile& profile, bool pretty = true);
[[nodiscard]] Status validate_hardware_profile(const HardwareProfile& profile);

} // namespace udf::core
