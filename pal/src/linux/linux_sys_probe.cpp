#include "udf/pal/sys_probe.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64)
#  include <cpuid.h>
#endif
#if defined(__aarch64__)
#  include <sys/auxv.h>
#endif

namespace udf::pal {

namespace {

namespace fs = std::filesystem;

std::string read_trimmed_file(const fs::path& p) {
    std::ifstream ifs(p);
    if (!ifs.is_open()) {
        return {};
    }
    std::string line;
    std::getline(ifs, line);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ')) {
        line.pop_back();
    }
    return line;
}

std::vector<std::uint32_t> parse_cpu_list(const std::string& list_str) {
    std::vector<std::uint32_t> ids;
    std::stringstream ss(list_str);
    std::string token;
    while (std::getline(ss, token, ',')) {
        const auto dash = token.find('-');
        if (dash == std::string::npos) {
            if (!token.empty()) {
                ids.push_back(static_cast<std::uint32_t>(std::stoul(token)));
            }
        } else {
            const auto start = static_cast<std::uint32_t>(std::stoul(token.substr(0, dash)));
            const auto end = static_cast<std::uint32_t>(std::stoul(token.substr(dash + 1)));
            for (std::uint32_t i = start; i <= end; ++i) {
                ids.push_back(i);
            }
        }
    }
    return ids;
}

std::uint64_t parse_cache_size_kb_str(const std::string& s) {
    if (s.empty()) {
        return 0;
    }
    char suffix = s.back();
    if (suffix == 'K' || suffix == 'k') {
        return std::stoull(s.substr(0, s.size() - 1)) * 1024ULL;
    }
    if (suffix == 'M' || suffix == 'm') {
        return std::stoull(s.substr(0, s.size() - 1)) * 1024ULL * 1024ULL;
    }
    return std::stoull(s);
}

void detect_linux_isa(core::IsaCapabilities& isa) {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) && eax >= 7) {
        unsigned int max_leaf = eax;
        if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
            isa.avx2 = (ebx & (1U << 5)) != 0;
            isa.avx512f = (ebx & (1U << 16)) != 0;
            isa.avx512_vnni = (ecx & (1U << 11)) != 0;
            isa.amx_tile = (edx & (1U << 24)) != 0;
            isa.amx_int8 = (edx & (1U << 25)) != 0;
        }
        if (max_leaf >= 7 && __get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) {
            isa.avx_vnni = (eax & (1U << 4)) != 0;
        }
    }
#elif defined(__aarch64__)
    isa.neon = true;
    const unsigned long hwcap = ::getauxval(AT_HWCAP);
#  ifdef HWCAP_ASIMDDP
    isa.arm_dotprod = (hwcap & HWCAP_ASIMDDP) != 0;
#  endif
#  ifdef AT_HWCAP2
    const unsigned long hwcap2 = ::getauxval(AT_HWCAP2);
#    ifdef HWCAP2_I8MM
    isa.arm_i8mm = (hwcap2 & HWCAP2_I8MM) != 0;
#    endif
#    ifdef HWCAP2_BF16
    isa.arm_bf16 = (hwcap2 & HWCAP2_BF16) != 0;
#    endif
#  endif
#endif
}

std::string resolve_underlying_block_sysfs(dev_t dev_id) {
    fs::path sys_dev =
        fs::path("/sys/dev/block") / (std::to_string(major(dev_id)) + ":" + std::to_string(minor(dev_id)));
    std::error_code ec;
    // Walk slaves recursively for dm-crypt / LVM / mdadm stacked devices.
    for (int depth = 0; depth < 8; ++depth) {
        fs::path slaves_dir = sys_dev / "slaves";
        if (!fs::exists(slaves_dir, ec)) {
            break;
        }
        auto it = fs::directory_iterator(slaves_dir, ec);
        if (ec || it == fs::directory_iterator()) {
            break;
        }
        fs::path next = fs::canonical(it->path(), ec);
        if (ec) {
            break;
        }
        sys_dev = next;
    }
    fs::path resolved = fs::canonical(sys_dev, ec);
    if (ec) {
        return {};
    }
    // Partition sysfs directory contains a "partition" marker; parent is the whole block device.
    if (fs::exists(resolved / "partition", ec)) {
        resolved = resolved.parent_path();
    }
    return resolved.string();
}

std::pair<std::string, std::string> find_mount_source_and_fstype(const std::string& target_path) {
    struct stat target_st{};
    if (::stat(target_path.c_str(), &target_st) != 0) {
        return {};
    }
    std::ifstream mounts("/proc/self/mountinfo");
    std::string line;
    std::string best_mp;
    std::pair<std::string, std::string> best;

    fs::path abs_target = fs::weakly_canonical(target_path);
    const std::string target_str = abs_target.string();

    while (std::getline(mounts, line)) {
        std::istringstream iss(line);
        std::string mount_id, parent_id, maj_min, root, mount_point, mount_opts;
        if (!(iss >> mount_id >> parent_id >> maj_min >> root >> mount_point >> mount_opts)) {
            continue;
        }
        std::string sep;
        while (iss >> sep && sep != "-") {
        }
        std::string fstype, source;
        if (!(iss >> fstype >> source)) {
            continue;
        }
        if (target_str.rfind(mount_point, 0) == 0 && mount_point.size() >= best_mp.size()) {
            best_mp = mount_point;
            best = {source, fstype};
        }
    }
    return best;
}

class LinuxSysProbe final : public ISysProbe {
public:
    core::Result<core::HostInfo> probe_host_info() override {
        core::HostInfo info;
        char buf[256] = {};
        info.hostname = (::gethostname(buf, sizeof(buf)) == 0) ? buf : "linux-host";
        info.os = "linux";
#if defined(__aarch64__)
        info.arch = "arm64";
#else
        info.arch = "x86_64";
#endif
        info.memory_architecture = core::MemoryArchitecture::Discrete;
        return info;
    }

    core::Result<core::CpuTopology> probe_cpu_topology() override {
        core::CpuTopology topo;
        long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
        topo.logical_cores = static_cast<std::uint32_t>(std::max<long>(1, nprocs));

        std::ifstream cpuinfo("/proc/cpuinfo");
        std::string line;
        while (std::getline(cpuinfo, line)) {
            if (topo.model_name.empty() && line.rfind("model name", 0) == 0) {
                const auto colon = line.find(':');
                if (colon != std::string::npos) {
                    topo.model_name = line.substr(colon + 2);
                }
            }
        }
        if (topo.model_name.empty()) {
            topo.model_name = "linux-cpu";
        }

        // Probe hybrid P/E core counts if kernel exposes cpu_core / cpu_atom PMU lists.
        const std::string pcore_list = read_trimmed_file("/sys/devices/cpu_core/cpus");
        const std::string ecore_list = read_trimmed_file("/sys/devices/cpu_atom/cpus");
        if (!pcore_list.empty()) {
            topo.performance_cores = static_cast<std::uint32_t>(parse_cpu_list(pcore_list).size());
            topo.efficiency_cores = static_cast<std::uint32_t>(parse_cpu_list(ecore_list).size());
        } else {
            topo.performance_cores = topo.logical_cores;
        }

        std::set<std::string> core_ids;
        std::set<std::string> pkg_ids;
        std::error_code ec;
        for (std::uint32_t cpu = 0; cpu < topo.logical_cores; ++cpu) {
            fs::path topo_dir = fs::path("/sys/devices/system/cpu") / ("cpu" + std::to_string(cpu)) / "topology";
            const std::string cid = read_trimmed_file(topo_dir / "core_id");
            const std::string pid = read_trimmed_file(topo_dir / "physical_package_id");
            if (!cid.empty()) {
                core_ids.insert(pid + ":" + cid);
            }
            if (!pid.empty()) {
                pkg_ids.insert(pid);
            }
        }
        topo.physical_cores = core_ids.empty()
                                  ? topo.logical_cores
                                  : static_cast<std::uint32_t>(core_ids.size());
        topo.ccd_or_package_count = std::max<std::uint32_t>(1, static_cast<std::uint32_t>(pkg_ids.size()));

        const fs::path cache_root("/sys/devices/system/cpu/cpu0/cache");
        if (fs::exists(cache_root, ec)) {
            for (const auto& entry : fs::directory_iterator(cache_root, ec)) {
                const std::string lvl = read_trimmed_file(entry.path() / "level");
                const std::string typ = read_trimmed_file(entry.path() / "type");
                const std::string sz = read_trimmed_file(entry.path() / "size");
                if (lvl == "1" && typ == "Data") {
                    topo.l1d_cache_bytes = parse_cache_size_kb_str(sz);
                } else if (lvl == "2") {
                    topo.l2_cache_bytes = parse_cache_size_kb_str(sz);
                } else if (lvl == "3") {
                    topo.l3_cache_bytes = parse_cache_size_kb_str(sz);
                }
            }
        }
        const std::string line_sz = read_trimmed_file("/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size");
        if (!line_sz.empty()) {
            topo.cache_line_bytes = static_cast<std::uint32_t>(std::stoul(line_sz));
        }

        detect_linux_isa(topo.isa);

        const fs::path node_root("/sys/devices/system/node");
        if (fs::exists(node_root, ec)) {
            for (const auto& entry : fs::directory_iterator(node_root, ec)) {
                const std::string name = entry.path().filename().string();
                if (name.rfind("node", 0) != 0) {
                    continue;
                }
                core::NumaNodeInfo ni;
                ni.node_id = static_cast<std::uint32_t>(std::stoul(name.substr(4)));
                ni.cpu_ids = parse_cpu_list(read_trimmed_file(entry.path() / "cpulist"));
                std::ifstream meminfo(entry.path() / "meminfo");
                std::string mline;
                while (std::getline(meminfo, mline)) {
                    if (mline.find("MemTotal:") != std::string::npos) {
                        std::istringstream iss(mline);
                        std::string dummy, key;
                        std::uint64_t kb = 0;
                        if (iss >> dummy >> ni.node_id >> key >> kb) {
                            ni.memory_bytes = kb * 1024ULL;
                        }
                        break;
                    }
                }
                topo.numa_nodes.push_back(std::move(ni));
            }
        }
        if (topo.numa_nodes.empty()) {
            core::NumaNodeInfo ni;
            ni.node_id = 0;
            for (std::uint32_t i = 0; i < topo.logical_cores; ++i) {
                ni.cpu_ids.push_back(i);
            }
            topo.numa_nodes.push_back(std::move(ni));
        }
        return topo;
    }

    core::Result<core::HostMemoryInfo> probe_host_memory() override {
        core::HostMemoryInfo mem;
        const long page_sz = ::sysconf(_SC_PAGESIZE);
        mem.page_size_bytes = static_cast<std::uint64_t>(std::max<long>(4096, page_sz));

        std::ifstream meminfo("/proc/meminfo");
        std::string line;
        while (std::getline(meminfo, line)) {
            std::istringstream iss(line);
            std::string key;
            std::uint64_t kb = 0;
            if (!(iss >> key >> kb)) {
                continue;
            }
            if (key == "MemTotal:") {
                mem.total_ram_bytes = kb * 1024ULL;
            } else if (key == "MemAvailable:") {
                mem.available_ram_bytes = kb * 1024ULL;
            }
        }

        struct rlimit rl{};
        if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
            mem.memlock_limit_bytes =
                (rl.rlim_cur == RLIM_INFINITY) ? mem.total_ram_bytes : rl.rlim_cur;
        }
        return mem;
    }

    core::Result<std::vector<core::StorageDeviceDescriptor>> discover_storage_targets(
        const std::vector<std::string>& probe_paths) override {
        std::vector<core::StorageDeviceDescriptor> out;
        for (const auto& path : probe_paths) {
            core::StorageDeviceDescriptor desc;
            desc.probe_path = path;
            const auto [src, fstype] = find_mount_source_and_fstype(path);
            desc.device_path = src;
            desc.filesystem = fstype;
            struct statvfs vfs{};
            if (::statvfs(path.c_str(), &vfs) == 0) {
                desc.free_bytes = static_cast<std::uint64_t>(vfs.f_bavail) *
                                  static_cast<std::uint64_t>(vfs.f_frsize);
                desc.total_bytes = static_cast<std::uint64_t>(vfs.f_blocks) *
                                   static_cast<std::uint64_t>(vfs.f_frsize);
            }

            if (fstype == "nfs" || fstype == "cifs" || fstype == "smb3" ||
                fstype == "fuse.sshfs" || fstype == "tmpfs") {
                desc.media_type = core::MediaType::NasOrVirtual;
            } else {
                struct stat st{};
                if (!src.empty() && ::stat(src.c_str(), &st) == 0 && S_ISBLK(st.st_mode)) {
                    const std::string sys_blk = resolve_underlying_block_sysfs(st.st_rdev);
                    if (!sys_blk.empty()) {
                        const std::string rot =
                            read_trimmed_file(fs::path(sys_blk) / "queue" / "rotational");
                        desc.rotational = (rot == "1");
                        const std::string blk_name = fs::path(sys_blk).filename().string();
                        if (desc.rotational) {
                            desc.media_type = core::MediaType::Hdd;
                        } else if (blk_name.rfind("nvme", 0) == 0) {
                            desc.media_type = core::MediaType::Nvme;
                        } else {
                            desc.media_type = core::MediaType::SataSsd;
                        }
                    }
                }
            }
            out.push_back(std::move(desc));
        }
        return out;
    }

    core::Status pin_current_thread(const ThreadPinRequest& req) override {
        if (req.logical_cpu_ids.empty()) {
            return core::Status::Ok();
        }
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        for (std::uint32_t cpu : req.logical_cpu_ids) {
            if (cpu < CPU_SETSIZE) {
                CPU_SET(cpu, &cpuset);
            }
        }
        if (::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset) != 0) {
            return core::Status::InternalError("pthread_setaffinity_np failed");
        }
        return core::Status::Ok();
    }

    core::Result<std::uint64_t> query_process_memlock_limit_bytes() override {
        struct rlimit rl{};
        if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
            return core::Status::IoError("getrlimit(RLIMIT_MEMLOCK) failed");
        }
        return static_cast<std::uint64_t>(rl.rlim_cur);
    }
};

} // namespace

std::unique_ptr<ISysProbe> create_linux_sys_probe() {
    return std::make_unique<LinuxSysProbe>();
}

} // namespace udf::pal
