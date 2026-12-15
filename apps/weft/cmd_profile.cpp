#include "weft_commands.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "udf/backends/compute_backend.hpp"
#include "udf/core/profile_schema.hpp"
#include "udf/core/roofline.hpp"
#include "udf/pal/async_block_store.hpp"
#include "udf/pal/sys_probe.hpp"
#include "udf/pal/transport.hpp"

namespace weft {

namespace {

struct ProfileCliOptions {
    std::string output_path;
    std::string probe_dir = ".";
    std::uint64_t storage_mb = 64;
    bool quick = false;
    std::uint16_t net_listen_port = 0;
    std::string net_peer;
    bool show_help = false;
};

void print_profile_usage(const char* argv0, bool default_stdout) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --output <path>       Write JSON profile to file (default: "
              << (default_stdout ? "stdout" : default_cache_profile_path()) << ", use '-' for stdout)\n"
              << "  --probe-dir <dir>     Directory for storage I/O probe temp file (default: .)\n"
              << "  --storage-mb <N>      Temporary probe file size in MiB (default: 64)\n"
              << "  --quick               Use smaller working sets for rapid <2s probing\n"
              << "  --net-listen <port>   Listen as peer echo server for network probe\n"
              << "  --net-peer <h:port>   Measure LAN RTT/bandwidth against --net-listen peer\n"
              << "  --help                Show this help message\n";
}

bool parse_profile_cli(int argc, char** argv, ProfileCliOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            opts.show_help = true;
            return true;
        }
        if (arg == "--quick") {
            opts.quick = true;
            opts.storage_mb = 16;
            continue;
        }
        if (arg == "--output" && i + 1 < argc) {
            opts.output_path = argv[++i];
            continue;
        }
        if (arg == "--probe-dir" && i + 1 < argc) {
            opts.probe_dir = argv[++i];
            continue;
        }
        if (arg == "--storage-mb" && i + 1 < argc) {
            opts.storage_mb = std::max<std::uint64_t>(8, std::stoull(argv[++i]));
            continue;
        }
        if (arg == "--net-listen" && i + 1 < argc) {
            opts.net_listen_port = static_cast<std::uint16_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--net-peer" && i + 1 < argc) {
            opts.net_peer = argv[++i];
            continue;
        }
        std::cerr << "Unknown or incomplete argument: " << arg << "\n";
        return false;
    }
    return true;
}

std::string current_utc_iso8601() {
    const std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
#if defined(_WIN32)
    gmtime_s(&tm_utc, &now);
#else
    gmtime_r(&now, &tm_utc);
#endif
    char buf[32] = {};
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return std::string(buf);
}

struct AlignedBlockBuffer {
    void* ptr = nullptr;
    std::size_t size = 0;

    AlignedBlockBuffer(std::size_t bytes, std::size_t align) : size(bytes) {
        const std::size_t aligned_bytes = ((bytes + align - 1) / align) * align;
#if defined(_WIN32)
        ptr = _aligned_malloc(aligned_bytes, align);
#else
        ptr = std::aligned_alloc(align, aligned_bytes);
#endif
        if (ptr) {
            std::memset(ptr, 0xA5, aligned_bytes);
        }
    }

    ~AlignedBlockBuffer() {
        if (ptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
        }
    }

    AlignedBlockBuffer(const AlignedBlockBuffer&) = delete;
    AlignedBlockBuffer& operator=(const AlignedBlockBuffer&) = delete;
};

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

double percentile_us(std::vector<double> latencies_ns, double q) {
    if (latencies_ns.empty()) {
        return 0.0;
    }
    std::sort(latencies_ns.begin(), latencies_ns.end());
    const std::size_t idx = std::min<std::size_t>(
        latencies_ns.size() - 1,
        static_cast<std::size_t>(q * static_cast<double>(latencies_ns.size() - 1)));
    return latencies_ns[idx] / 1000.0;
}

udf::core::StorageDeviceReport run_storage_benchmark(
    const udf::core::StorageDeviceDescriptor& desc,
    std::uint64_t storage_mb,
    bool quick) {
    udf::core::StorageDeviceReport report;
    report.descriptor = desc;

    const std::filesystem::path dir = desc.probe_path;
    const std::filesystem::path tmp_file = dir / "weft_profiler_io_probe.tmp";
    TempFileGuard guard{tmp_file};

    const std::uint64_t file_bytes = storage_mb * 1024ULL * 1024ULL;
    constexpr std::size_t kChunkBytes = 4ULL * 1024ULL * 1024ULL;
    AlignedBlockBuffer write_buf(kChunkBytes, 4096);
    if (!write_buf.ptr) {
        return report;
    }

    {
        auto writer = udf::pal::create_async_block_store();
        udf::pal::BlockStoreConfig wcfg;
        wcfg.target_file_path = tmp_file.string();
        wcfg.create_if_missing = true;
        wcfg.require_direct_io = true;
        wcfg.queue_depth = 4;
        if (!writer || !writer->open(wcfg).ok()) {
            return report;
        }
        std::vector<udf::pal::BlockIoRequest> reqs;
        std::uint64_t req_id = 1;
        for (std::uint64_t off = 0; off < file_bytes; off += kChunkBytes) {
            reqs.push_back(udf::pal::BlockIoRequest{
                req_id++, udf::pal::BlockIoOp::Write, off, kChunkBytes, write_buf.ptr});
            if (reqs.size() == 4 || off + kChunkBytes >= file_bytes) {
                if (!writer->submit_batch(reqs).ok()) {
                    return report;
                }
                auto comp = writer->poll_completions(reqs.size(), 10000);
                if (!comp.ok()) {
                    return report;
                }
                reqs.clear();
            }
        }
        writer->close();
    }

    auto store = udf::pal::create_async_block_store();
    udf::pal::BlockStoreConfig rcfg;
    rcfg.target_file_path = tmp_file.string();
    rcfg.create_if_missing = false;
    rcfg.require_direct_io = true;
    rcfg.queue_depth = 32;
    if (!store || !store->open(rcfg).ok()) {
        return report;
    }
    report.direct_io_supported = store->is_direct_io_active();
    report.direct_io_mechanism = store->mechanism_name();

    constexpr std::size_t kMaxBlock = 4ULL * 1024ULL * 1024ULL;
    constexpr std::uint32_t kMaxQd = 32;
    std::vector<std::unique_ptr<AlignedBlockBuffer>> q_bufs;
    std::vector<std::pair<void*, std::size_t>> reg_bufs;
    for (std::uint32_t i = 0; i < kMaxQd; ++i) {
        auto b = std::make_unique<AlignedBlockBuffer>(262144, 4096);
        reg_bufs.emplace_back(b->ptr, 262144);
        q_bufs.push_back(std::move(b));
    }
    store->register_fixed_buffers(reg_bufs);

    auto measure_random = [&](std::uint32_t block_bytes, std::uint32_t qd) {
        const std::uint32_t total_ops = quick ? (qd * 4U) : (qd * 16U);
        const std::uint64_t num_slots = std::max<std::uint64_t>(1, file_bytes / block_bytes);
        std::vector<double> lats_ns;
        lats_ns.reserve(total_ops);

        std::uint64_t seed = 0x9E3779B97F4A7C15ULL ^ block_bytes;
        const auto t0 = std::chrono::steady_clock::now();
        std::uint32_t issued = 0;
        while (issued < total_ops) {
            const std::uint32_t batch = std::min<std::uint32_t>(qd, total_ops - issued);
            std::vector<udf::pal::BlockIoRequest> reqs;
            reqs.reserve(batch);
            for (std::uint32_t i = 0; i < batch; ++i) {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                const std::uint64_t slot = seed % num_slots;
                reqs.push_back(udf::pal::BlockIoRequest{
                    issued + i + 1,
                    udf::pal::BlockIoOp::Read,
                    slot * block_bytes,
                    block_bytes,
                    q_bufs[i]->ptr});
            }
            if (!store->submit_batch(reqs).ok()) {
                break;
            }
            auto comp = store->poll_completions(batch, 10000);
            if (!comp.ok()) {
                break;
            }
            for (const auto& c : comp.value()) {
                lats_ns.push_back(static_cast<double>(c.latency_ns));
            }
            issued += batch;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();

        udf::core::RandomReadSample sample;
        sample.block_bytes = block_bytes;
        sample.queue_depth = qd;
        if (sec > 0.0 && !lats_ns.empty()) {
            const double bytes = static_cast<double>(lats_ns.size()) * block_bytes;
            sample.throughput_mbps = (bytes / sec) / 1e6;
            sample.iops = static_cast<double>(lats_ns.size()) / sec;
            sample.p50_latency_us = percentile_us(lats_ns, 0.50);
            sample.p99_latency_us = percentile_us(lats_ns, 0.99);
        }
        report.random_reads.push_back(sample);
    };

    for (std::uint32_t bs : {4096U, 16384U, 65536U, 262144U}) {
        measure_random(bs, 32U);
        measure_random(bs, 1U);
    }

    AlignedBlockBuffer seq_buf(kMaxBlock, 4096);
    if (seq_buf.ptr) {
        std::vector<double> seq_lats_ns;
        const std::uint64_t total_chunks = std::max<std::uint64_t>(1, file_bytes / kMaxBlock);
        const auto t0 = std::chrono::steady_clock::now();
        for (std::uint64_t c = 0; c < total_chunks; ++c) {
            udf::pal::BlockIoRequest req{
                c + 1, udf::pal::BlockIoOp::Read, c * kMaxBlock, kMaxBlock, seq_buf.ptr};
            if (!store->submit_batch({req}).ok()) {
                break;
            }
            auto comp = store->poll_completions(1, 10000);
            if (!comp.ok() || comp.value().empty()) {
                break;
            }
            seq_lats_ns.push_back(static_cast<double>(comp.value()[0].latency_ns));
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        report.sequential_read_4mib.block_bytes = static_cast<std::uint32_t>(kMaxBlock);
        report.sequential_read_4mib.queue_depth = 1;
        if (sec > 0.0 && !seq_lats_ns.empty()) {
            const double bytes = static_cast<double>(seq_lats_ns.size()) * kMaxBlock;
            report.sequential_read_4mib.throughput_mbps = (bytes / sec) / 1e6;
            report.sequential_read_4mib.p50_latency_us = percentile_us(seq_lats_ns, 0.50);
            report.sequential_read_4mib.p99_latency_us = percentile_us(seq_lats_ns, 0.99);
        }
    }

    store->close();
    report.tier_policy = udf::core::evaluate_storage_tier_policy(
        report.descriptor.media_type,
        report.descriptor.rotational,
        report.direct_io_supported,
        report.random_reads);
    return report;
}

int run_net_listener(std::uint16_t port) {
    auto transport = udf::pal::create_tcp_transport();
    auto st = transport->listen(port);
    if (!st.ok()) {
        std::cerr << "Listen failed: " << st.message() << "\n";
        return 1;
    }
    std::cout << "weft profiler listening on port " << port << "...\n";
    st = transport->accept_once(60000);
    if (!st.ok()) {
        std::cerr << "Accept failed: " << st.message() << "\n";
        return 1;
    }

    std::vector<std::uint8_t> buf(65536);
    for (;;) {
        std::uint32_t header[2] = {};
        if (!transport->recv_bytes(header, sizeof(header)).ok()) {
            break;
        }
        const std::uint32_t size = header[0];
        const std::uint32_t iters = header[1];
        if (size == 0 || size > buf.size()) {
            break;
        }
        for (std::uint32_t i = 0; i < iters; ++i) {
            if (!transport->recv_bytes(buf.data(), size).ok()) {
                return 0;
            }
            if (!transport->send_bytes(buf.data(), size).ok()) {
                return 0;
            }
        }
    }
    return 0;
}

udf::core::NetworkProbeReport run_net_client(const std::string& peer_str, bool quick) {
    udf::core::NetworkProbeReport report;
    const auto colon = peer_str.rfind(':');
    if (colon == std::string::npos) {
        return report;
    }
    udf::pal::TransportEndpoint ep;
    ep.host = peer_str.substr(0, colon);
    ep.port = static_cast<std::uint16_t>(std::stoul(peer_str.substr(colon + 1)));

    auto transport = udf::pal::create_tcp_transport();
    if (!transport->connect(ep, 5000).ok()) {
        return report;
    }

    report.executed = true;
    report.peer_endpoint = peer_str;
    report.transport = transport->transport_name();
    report.remote_ep_eligible = false;

    const std::uint32_t iters = quick ? 30U : 150U;
    std::vector<std::uint8_t> send_buf(65536, 0x5A);
    std::vector<std::uint8_t> recv_buf(65536, 0);

    for (std::uint32_t sz : {8192U, 16384U, 32768U, 65536U}) {
        std::uint32_t header[2] = {sz, iters};
        if (!transport->send_bytes(header, sizeof(header)).ok()) {
            break;
        }
        std::vector<double> rtts_ns;
        rtts_ns.reserve(iters);
        for (std::uint32_t i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!transport->send_bytes(send_buf.data(), sz).ok() ||
                !transport->recv_bytes(recv_buf.data(), sz).ok()) {
                break;
            }
            const auto t1 = std::chrono::steady_clock::now();
            rtts_ns.push_back(static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
        }
        udf::core::NetworkPayloadSample sample;
        sample.payload_bytes = sz;
        sample.rtt_p50_us = percentile_us(rtts_ns, 0.50);
        sample.rtt_p99_us = percentile_us(rtts_ns, 0.99);
        if (sample.rtt_p50_us > 0.0) {
            const double sec = sample.rtt_p50_us * 1e-6;
            sample.effective_bandwidth_mbps = ((2.0 * sz) / sec) / 1e6;
        }
        report.payload_curves.push_back(sample);
    }

    std::uint32_t done_hdr[2] = {0, 0};
    transport->send_bytes(done_hdr, sizeof(done_hdr));
    transport->close();

    if (!report.payload_curves.empty() && report.payload_curves.front().rtt_p50_us < 50.0 &&
        transport->supports_remote_ep()) {
        report.remote_ep_eligible = true;
    }
    return report;
}

} // namespace

udf::core::HardwareProfile collect_hardware_profile(const std::string& probe_dir,
                                                    std::uint64_t storage_mb,
                                                    bool quick,
                                                    const std::string& net_peer) {
    auto sys_probe = udf::pal::create_sys_probe();
    auto cpu_backend = udf::backends::create_cpu_backend();

    udf::core::HardwareProfile profile;
    profile.schema_version = "1.0.0";
    profile.generated_at_utc = current_utc_iso8601();

    if (!sys_probe || !cpu_backend) {
        return profile;
    }

    if (auto host = sys_probe->probe_host_info(); host.ok()) {
        profile.host = host.value();
    }
    if (auto topo = sys_probe->probe_cpu_topology(); topo.ok()) {
        profile.cpu_topology = topo.value();
    }
    if (auto mem = sys_probe->probe_host_memory(); mem.ok()) {
        profile.host_memory = mem.value();
    }

    // Host-stream and GEMV bandwidth must exceed the last-level cache by a wide margin;
    // quick mode keeps iterations small but never shrinks the working set into L3.
    const std::size_t host_stream_ws = 0ULL;
    if (auto bw = cpu_backend->benchmark_host_stream_bw_gbps(
            profile.cpu_topology, host_stream_ws);
        bw.ok()) {
        profile.host_memory.effective_stream_bw_gbps = bw.value();
    }

    udf::backends::ExpertMatrixSpec expert_spec;
    udf::backends::CpuBenchOptions cpu_opts;
    cpu_opts.working_set_bytes = 0ULL;
    cpu_opts.iterations = quick ? 2U : 5U;
    if (auto cpu_bench = cpu_backend->benchmark_cpu_group_int4(
            profile.cpu_topology, expert_spec, cpu_opts);
        cpu_bench.ok()) {
        profile.cpu_compute = cpu_bench.value();
    }

    udf::backends::IComputeBackend* first_discrete_gpu = nullptr;
    std::uint32_t first_discrete_idx = 0;

    auto all_backends = udf::backends::create_all_backends();
    for (auto& backend : all_backends) {
        if (backend->kind() == udf::core::BackendKind::CpuX86 ||
            backend->kind() == udf::core::BackendKind::CpuArm64) {
            continue;
        }
        auto devs = backend->discover_devices();
        if (!devs.ok()) {
            continue;
        }
        for (const auto& dev : devs.value()) {
            udf::core::GpuDeviceReport report;
            report.info = dev;
            if (dev.probe_status == udf::core::ProbeStatus::Measured) {
                const std::size_t gpu_ws = quick ? (16ULL * 1024ULL * 1024ULL) : 0ULL;
                if (auto gbench = backend->benchmark_device(dev.device_index, gpu_ws);
                    gbench.ok()) {
                    report.compute = gbench.value();
                } else {
                    report.info.probe_status = udf::core::ProbeStatus::Stub;
                    report.info.status_note = gbench.status().message();
                }
                if (dev.memory_architecture == udf::core::MemoryArchitecture::Unified &&
                    dev.safe_working_set_bytes > 0) {
                    profile.host_memory.unified_wired_limit_bytes = dev.safe_working_set_bytes;
                }
                if (dev.memory_architecture == udf::core::MemoryArchitecture::Discrete &&
                    !first_discrete_gpu &&
                    report.info.probe_status == udf::core::ProbeStatus::Measured) {
                    first_discrete_gpu = backend.get();
                    first_discrete_idx = dev.device_index;
                }
            }
            profile.gpu_devices.push_back(std::move(report));
        }
    }

    udf::core::ExpertShapeReport expert_report;
    expert_report.hidden_dim = expert_spec.hidden_dim;
    expert_report.intermediate_dim = expert_spec.intermediate_dim;
    expert_report.group_size = expert_spec.group_size;
    expert_report.num_matrices = expert_spec.num_matrices;
    expert_report.weight_bytes = udf::core::compute_group_int4_weight_bytes(
        expert_spec.hidden_dim, expert_spec.intermediate_dim,
        expert_spec.group_size, expert_spec.num_matrices);

    if (profile.host.memory_architecture == udf::core::MemoryArchitecture::Unified) {
        profile.pcie_crossover.applicable = false;
        profile.pcie_crossover.skip_reason = "unified_memory_architecture";
        profile.pcie_crossover.expert_spec = expert_report;
    } else if (!first_discrete_gpu) {
        profile.pcie_crossover.applicable = false;
        profile.pcie_crossover.skip_reason = "no_measured_discrete_gpu";
        profile.pcie_crossover.expert_spec = expert_report;
    } else {
        udf::core::PcieTransferBench pcie_bench;
        if (auto pb = first_discrete_gpu->benchmark_pcie_transfers(first_discrete_idx); pb.ok()) {
            pcie_bench = pb.value();
        }
        std::vector<udf::core::CrossoverBatchPoint> curve;
        for (std::uint32_t bs : {1U, 2U, 4U, 8U, 16U, 32U, 64U}) {
            udf::core::CrossoverBatchPoint pt;
            pt.batch_size = bs;
            if (auto cm = cpu_backend->benchmark_expert_latency_ms(0, expert_spec, bs, false);
                cm.ok()) {
                pt.cpu_in_place_ms = cm.value();
            }
            if (auto gh = first_discrete_gpu->benchmark_expert_latency_ms(
                    first_discrete_idx, expert_spec, bs, true);
                gh.ok()) {
                pt.gpu_with_h2d_ms = gh.value();
            }
            if (auto gr = first_discrete_gpu->benchmark_expert_latency_ms(
                    first_discrete_idx, expert_spec, bs, false);
                gr.ok()) {
                pt.gpu_resident_ms = gr.value();
            }
            curve.push_back(pt);
        }
        profile.pcie_crossover =
            udf::core::build_pcie_crossover_report(pcie_bench, expert_report, curve);
    }

    if (auto targets = sys_probe->discover_storage_targets({probe_dir}); targets.ok()) {
        for (const auto& t : targets.value()) {
            profile.storage_devices.push_back(
                run_storage_benchmark(t, storage_mb, quick));
        }
    }

    if (!net_peer.empty()) {
        profile.network_probe = run_net_client(net_peer, quick);
    }

    profile.roofline_summary = udf::core::summarize_roofline(profile);
    profile.hardware_fingerprint = udf::core::compute_hardware_fingerprint(profile);
    return profile;
}

int cmd_profile(int argc, char** argv, bool default_stdout_for_legacy) {
    ProfileCliOptions opts;
    if (!parse_profile_cli(argc, argv, opts)) {
        print_profile_usage(argv[0], default_stdout_for_legacy);
        return 1;
    }
    if (opts.show_help) {
        print_profile_usage(argv[0], default_stdout_for_legacy);
        return 0;
    }
    if (opts.net_listen_port > 0) {
        return run_net_listener(opts.net_listen_port);
    }

    auto profile = collect_hardware_profile(
        opts.probe_dir, opts.storage_mb, opts.quick, opts.net_peer);
    if (auto st = udf::core::validate_hardware_profile(profile); !st.ok()) {
        std::cerr << "Profile validation error: " << st.message() << "\n";
        return 1;
    }

    std::string out_path = opts.output_path;
    if (out_path.empty() && !default_stdout_for_legacy) {
        out_path = default_cache_profile_path();
    }

    const std::string json = udf::core::serialize_profile_to_json(profile, true);
    if (out_path.empty() || out_path == "-") {
        std::cout << json << "\n";
    } else {
        std::error_code ec;
        const std::filesystem::path p(out_path);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path(), ec);
        }
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            std::cerr << "Failed to open output path: " << out_path << "\n";
            return 1;
        }
        ofs << json << "\n";
        if (!default_stdout_for_legacy) {
            std::cerr << "[weft] wrote hardware profile (fp=" << profile.hardware_fingerprint
                      << ") to " << out_path << "\n";
        }
    }
    return 0;
}

} // namespace weft
