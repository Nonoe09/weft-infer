#include "udf/core/profile_schema.hpp"

#include "udf/core/json_writer.hpp"

#include <cctype>
#include <cstdio>

namespace udf::core {

std::string to_string(MemoryArchitecture v) {
    switch (v) {
        case MemoryArchitecture::Discrete: return "discrete";
        case MemoryArchitecture::Unified: return "unified";
    }
    return "discrete";
}

std::string to_string(BackendKind v) {
    switch (v) {
        case BackendKind::CpuX86: return "cpu_x86";
        case BackendKind::CpuArm64: return "cpu_arm64";
        case BackendKind::Cuda: return "cuda";
        case BackendKind::Metal: return "metal";
        case BackendKind::Vulkan: return "vulkan";
    }
    return "unknown";
}

std::string to_string(ProbeStatus v) {
    switch (v) {
        case ProbeStatus::Measured: return "measured";
        case ProbeStatus::Stub: return "stub";
        case ProbeStatus::Unavailable: return "unavailable";
    }
    return "unavailable";
}

std::string to_string(MediaType v) {
    switch (v) {
        case MediaType::Nvme: return "nvme";
        case MediaType::SataSsd: return "sata_ssd";
        case MediaType::Hdd: return "hdd";
        case MediaType::NasOrVirtual: return "nas_or_virtual";
        case MediaType::Unknown: return "unknown";
    }
    return "unknown";
}

std::string to_string(TierPolicy v) {
    switch (v) {
        case TierPolicy::HotKvAllowed: return "hot_kv_allowed";
        case TierPolicy::SequentialSnapshotOnly: return "sequential_snapshot_only";
    }
    return "sequential_snapshot_only";
}

namespace {

void write_isa_capabilities(JsonWriter& jw, const IsaCapabilities& isa) {
    jw.begin_object();
    jw.field("avx2", isa.avx2);
    jw.field("avx_vnni", isa.avx_vnni);
    jw.field("avx512f", isa.avx512f);
    jw.field("avx512_vnni", isa.avx512_vnni);
    jw.field("amx_tile", isa.amx_tile);
    jw.field("amx_int8", isa.amx_int8);
    jw.field("neon", isa.neon);
    jw.field("arm_dotprod", isa.arm_dotprod);
    jw.field("arm_i8mm", isa.arm_i8mm);
    jw.field("arm_bf16", isa.arm_bf16);
    jw.end_object();
}

void write_cpu_topology(JsonWriter& jw, const CpuTopology& topo) {
    jw.begin_object();
    jw.field("model_name", topo.model_name);
    jw.field("physical_cores", topo.physical_cores);
    jw.field("logical_cores", topo.logical_cores);
    jw.field("performance_cores", topo.performance_cores);
    jw.field("efficiency_cores", topo.efficiency_cores);
    jw.field("ccd_or_package_count", topo.ccd_or_package_count);
    jw.field("l1d_cache_bytes", topo.l1d_cache_bytes);
    jw.field("l2_cache_bytes", topo.l2_cache_bytes);
    jw.field("l3_cache_bytes", topo.l3_cache_bytes);
    jw.field("cache_line_bytes", topo.cache_line_bytes);
    jw.key("isa");
    write_isa_capabilities(jw, topo.isa);
    jw.key("numa_nodes");
    jw.begin_array();
    for (const auto& node : topo.numa_nodes) {
        jw.begin_object();
        jw.field("node_id", node.node_id);
        jw.field("memory_bytes", node.memory_bytes);
        jw.key("cpu_ids");
        jw.begin_array();
        for (std::uint32_t cpu_id : node.cpu_ids) {
            jw.value_uint(cpu_id);
        }
        jw.end_array();
        jw.end_object();
    }
    jw.end_array();
    jw.end_object();
}

void write_gpu_devices(JsonWriter& jw, const std::vector<GpuDeviceReport>& devices) {
    jw.begin_array();
    for (const auto& dev : devices) {
        jw.begin_object();
        jw.field("device_index", dev.info.device_index);
        jw.field("backend", to_string(dev.info.backend));
        jw.field("name", dev.info.name);
        jw.field("probe_status", to_string(dev.info.probe_status));
        jw.field("status_note", dev.info.status_note);
        jw.field("memory_architecture", to_string(dev.info.memory_architecture));
        jw.field("total_vram_bytes", dev.info.total_vram_bytes);
        jw.field("safe_working_set_bytes", dev.info.safe_working_set_bytes);
        jw.field("wddm_managed", dev.info.wddm_managed);
        jw.field("wddm_headroom_bytes", dev.info.wddm_headroom_bytes);
        jw.field("vmm_granularity_bytes", dev.info.vmm_granularity_bytes);
        jw.field("pcie_bus_id", dev.info.pcie_bus_id);
        jw.field("numa_node", static_cast<std::int64_t>(dev.info.numa_node));
        jw.field("supports_p2p", dev.info.supports_p2p);
        jw.field("effective_vram_bw_gbps", dev.compute.effective_vram_bw_gbps, 2);
        jw.field("peak_fp16_tflops", dev.compute.peak_fp16_tflops, 3);
        jw.field("peak_int4_tops", dev.compute.peak_int4_tops, 3);
        jw.field("roofline_ridge_fp16_flop_per_byte",
                 dev.compute.roofline_ridge_fp16_flop_per_byte, 2);
        jw.field("roofline_ridge_int4_op_per_byte",
                 dev.compute.roofline_ridge_int4_op_per_byte, 2);
        jw.end_object();
    }
    jw.end_array();
}

void write_pcie_crossover(JsonWriter& jw, const PcieCrossoverReport& report) {
    jw.begin_object();
    jw.field("applicable", report.applicable);
    jw.field("skip_reason", report.skip_reason);
    jw.field("h2d_pinned_gbps", report.h2d_pinned_gbps, 2);
    jw.field("d2h_pinned_gbps", report.d2h_pinned_gbps, 2);
    jw.field("h2d_sync_latency_us", report.h2d_sync_latency_us, 2);

    jw.key("expert_spec");
    jw.begin_object();
    jw.field("hidden_dim", report.expert_spec.hidden_dim);
    jw.field("intermediate_dim", report.expert_spec.intermediate_dim);
    jw.field("group_size", report.expert_spec.group_size);
    jw.field("num_matrices", report.expert_spec.num_matrices);
    jw.field("weight_bytes", report.expert_spec.weight_bytes);
    jw.end_object();

    if (report.crossover_batch_size.has_value()) {
        jw.field("crossover_batch_size", *report.crossover_batch_size);
    } else {
        jw.field_null("crossover_batch_size");
    }

    jw.key("batch_curve");
    jw.begin_array();
    for (const auto& pt : report.batch_curve) {
        jw.begin_object();
        jw.field("batch_size", pt.batch_size);
        jw.field("cpu_in_place_ms", pt.cpu_in_place_ms, 4);
        jw.field("gpu_with_h2d_ms", pt.gpu_with_h2d_ms, 4);
        jw.field("gpu_resident_ms", pt.gpu_resident_ms, 4);
        jw.field("recommended_placement", pt.recommended_placement);
        jw.end_object();
    }
    jw.end_array();
    jw.end_object();
}

void write_storage_devices(JsonWriter& jw, const std::vector<StorageDeviceReport>& storage) {
    jw.begin_array();
    for (const auto& dev : storage) {
        jw.begin_object();
        jw.field("probe_path", dev.descriptor.probe_path);
        jw.field("device_path", dev.descriptor.device_path);
        jw.field("filesystem", dev.descriptor.filesystem);
        jw.field("media_type", to_string(dev.descriptor.media_type));
        jw.field("rotational", dev.descriptor.rotational);
        jw.field("free_bytes", dev.descriptor.free_bytes);
        jw.field("total_bytes", dev.descriptor.total_bytes);
        jw.field("direct_io_supported", dev.direct_io_supported);
        jw.field("direct_io_mechanism", dev.direct_io_mechanism);
        jw.field("tier_policy", to_string(dev.tier_policy));

        jw.key("random_reads");
        jw.begin_array();
        for (const auto& rr : dev.random_reads) {
            jw.begin_object();
            jw.field("block_bytes", rr.block_bytes);
            jw.field("queue_depth", rr.queue_depth);
            jw.field("throughput_mbps", rr.throughput_mbps, 2);
            jw.field("iops", rr.iops, 1);
            jw.field("p50_latency_us", rr.p50_latency_us, 2);
            jw.field("p99_latency_us", rr.p99_latency_us, 2);
            jw.end_object();
        }
        jw.end_array();

        jw.key("sequential_read_4mib");
        jw.begin_object();
        jw.field("block_bytes", dev.sequential_read_4mib.block_bytes);
        jw.field("queue_depth", dev.sequential_read_4mib.queue_depth);
        jw.field("throughput_mbps", dev.sequential_read_4mib.throughput_mbps, 2);
        jw.field("p50_latency_us", dev.sequential_read_4mib.p50_latency_us, 2);
        jw.field("p99_latency_us", dev.sequential_read_4mib.p99_latency_us, 2);
        jw.end_object();
        jw.end_object();
    }
    jw.end_array();
}

} // namespace

std::string compute_hardware_fingerprint(const HardwareProfile& profile) {
    std::uint64_t h = 14695981039346656037ULL;
    auto mix_u64 = [&](std::uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFU);
            h *= 1099511628211ULL;
        }
    };
    auto mix_str = [&](std::string_view s) {
        mix_u64(s.size());
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ULL;
        }
    };
    mix_str(profile.host.os);
    mix_str(profile.host.arch);
    mix_u64(static_cast<std::uint64_t>(profile.host.memory_architecture));
    mix_str(profile.cpu_topology.model_name);
    mix_u64(profile.cpu_topology.physical_cores);
    mix_u64(profile.cpu_topology.logical_cores);
    mix_u64(profile.host_memory.total_ram_bytes);
    mix_u64(profile.gpu_devices.size());
    for (const auto& g : profile.gpu_devices) {
        mix_u64(static_cast<std::uint64_t>(g.info.backend));
        mix_str(g.info.name);
        mix_u64(g.info.total_vram_bytes);
    }
    char buf[17] = {};
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

std::string extract_json_string_field(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    std::size_t pos = json.find(needle);
    while (pos != std::string_view::npos) {
        std::size_t cur = json.find(':', pos + needle.size());
        if (cur == std::string_view::npos) {
            return {};
        }
        ++cur;
        while (cur < json.size() && std::isspace(static_cast<unsigned char>(json[cur]))) {
            ++cur;
        }
        if (cur < json.size() && json[cur] == '"') {
            ++cur;
            std::string out;
            while (cur < json.size()) {
                const char c = json[cur++];
                if (c == '\\' && cur < json.size()) {
                    out.push_back(json[cur++]);
                } else if (c == '"') {
                    return out;
                } else {
                    out.push_back(c);
                }
            }
            return {};
        }
        pos = json.find(needle, pos + needle.size());
    }
    return {};
}

std::string serialize_profile_to_json(const HardwareProfile& profile, bool pretty) {
    JsonWriter jw(pretty);
    jw.begin_object();

    jw.field("schema_version", profile.schema_version);
    jw.field("generated_at_utc", profile.generated_at_utc);
    const std::string fp = profile.hardware_fingerprint.empty()
                               ? compute_hardware_fingerprint(profile)
                               : profile.hardware_fingerprint;
    jw.field("hardware_fingerprint", fp);

    jw.key("host");
    jw.begin_object();
    jw.field("hostname", profile.host.hostname);
    jw.field("os", profile.host.os);
    jw.field("arch", profile.host.arch);
    jw.field("memory_architecture", to_string(profile.host.memory_architecture));
    jw.end_object();

    jw.key("cpu_topology");
    write_cpu_topology(jw, profile.cpu_topology);

    jw.key("host_memory");
    jw.begin_object();
    jw.field("total_ram_bytes", profile.host_memory.total_ram_bytes);
    jw.field("available_ram_bytes", profile.host_memory.available_ram_bytes);
    jw.field("page_size_bytes", profile.host_memory.page_size_bytes);
    jw.field("memlock_limit_bytes", profile.host_memory.memlock_limit_bytes);
    jw.field("unified_wired_limit_bytes", profile.host_memory.unified_wired_limit_bytes);
    jw.field("effective_stream_bw_gbps", profile.host_memory.effective_stream_bw_gbps, 2);
    jw.end_object();

    jw.key("cpu_compute");
    jw.begin_object();
    jw.field("probe_status", to_string(profile.cpu_compute.probe_status));
    jw.field("active_isa_kernel", profile.cpu_compute.active_isa_kernel);
    jw.field("group_size", profile.cpu_compute.group_size);
    jw.field("p_core_only_gemv_bw_gbps", profile.cpu_compute.p_core_only_gemv_bw_gbps, 2);
    jw.field("all_core_gemv_bw_gbps", profile.cpu_compute.all_core_gemv_bw_gbps, 2);
    jw.field("recommended_threads", profile.cpu_compute.recommended_threads);
    jw.field("recommended_p_core_only", profile.cpu_compute.recommended_p_core_only);
    jw.end_object();

    jw.key("gpu_devices");
    write_gpu_devices(jw, profile.gpu_devices);

    jw.key("pcie_crossover");
    write_pcie_crossover(jw, profile.pcie_crossover);

    jw.key("storage_devices");
    write_storage_devices(jw, profile.storage_devices);

    jw.key("network_probe");
    jw.begin_object();
    jw.field("executed", profile.network_probe.executed);
    jw.field("peer_endpoint", profile.network_probe.peer_endpoint);
    jw.field("transport", profile.network_probe.transport);
    jw.field("remote_ep_eligible", profile.network_probe.remote_ep_eligible);
    jw.field("recommended_pp_activation_mode",
             profile.network_probe.recommended_pp_activation_mode);
    jw.key("payload_curves");
    jw.begin_array();
    for (const auto& net : profile.network_probe.payload_curves) {
        jw.begin_object();
        jw.field("payload_bytes", net.payload_bytes);
        jw.field("rtt_p50_us", net.rtt_p50_us, 2);
        jw.field("rtt_p99_us", net.rtt_p99_us, 2);
        jw.field("effective_bandwidth_mbps", net.effective_bandwidth_mbps, 2);
        jw.end_object();
    }
    jw.end_array();
    jw.end_object();

    jw.key("roofline_summary");
    jw.begin_object();
    jw.field("recommended_single_node_mode",
             profile.roofline_summary.recommended_single_node_mode);
    jw.field("cpu_cold_expert_offload_enabled",
             profile.roofline_summary.cpu_cold_expert_offload_enabled);
    jw.field("default_pp_policy_hint", profile.roofline_summary.default_pp_policy_hint);
    jw.end_object();

    jw.end_object();
    return jw.str();
}

Status validate_hardware_profile(const HardwareProfile& profile) {
    if (profile.schema_version.empty()) {
        return Status::InvalidArgument("schema_version must not be empty");
    }
    if (profile.cpu_topology.logical_cores == 0) {
        return Status::InvalidArgument("cpu_topology.logical_cores must be > 0");
    }
    if (profile.host_memory.total_ram_bytes == 0) {
        return Status::InvalidArgument("host_memory.total_ram_bytes must be > 0");
    }
    if (profile.host.memory_architecture == MemoryArchitecture::Unified &&
        profile.pcie_crossover.applicable) {
        return Status::InvalidArgument(
            "pcie_crossover.applicable must be false on unified memory architecture");
    }
    return Status::Ok();
}

} // namespace udf::core
