#include "udf/pal/sys_probe.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOBSD.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/storage/IOStorageDeviceCharacteristics.h>
#include <mach/mach.h>
#include <pthread.h>
#include <sys/mount.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>

namespace udf::pal {

namespace {

template <typename T>
bool read_sysctl_int(const char* name, T& out) {
    T val{};
    std::size_t len = sizeof(val);
    if (::sysctlbyname(name, &val, &len, nullptr, 0) == 0) {
        out = val;
        return true;
    }
    return false;
}

std::string read_sysctl_string(const char* name) {
    std::size_t len = 0;
    if (::sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) {
        return {};
    }
    std::string buf(len, '\0');
    if (::sysctlbyname(name, buf.data(), &len, nullptr, 0) != 0) {
        return {};
    }
    while (!buf.empty() && buf.back() == '\0') {
        buf.pop_back();
    }
    return buf;
}

struct CfRefGuard {
    CFTypeRef ref = nullptr;
    ~CfRefGuard() {
        if (ref) {
            CFRelease(ref);
        }
    }
};

struct IoObjGuard {
    io_object_t obj = IO_OBJECT_NULL;
    ~IoObjGuard() {
        if (obj != IO_OBJECT_NULL) {
            IOObjectRelease(obj);
        }
    }
};

std::string cfstring_to_std(CFStringRef str) {
    if (!str) {
        return {};
    }
    const char* ptr = CFStringGetCStringPtr(str, kCFStringEncodingUTF8);
    if (ptr) {
        return std::string(ptr);
    }
    char buf[256];
    if (CFStringGetCString(str, buf, sizeof(buf), kCFStringEncodingUTF8)) {
        return std::string(buf);
    }
    return {};
}

std::string extract_whole_bsd_disk(const std::string& device_path) {
    std::string name = device_path;
    const auto slash = name.rfind('/');
    if (slash != std::string::npos) {
        name = name.substr(slash + 1);
    }
    // Strip slice suffix such as disk3s1 -> disk3 (or disk3s1s1 -> disk3).
    if (name.rfind("disk", 0) == 0) {
        std::size_t pos = 4;
        while (pos < name.size() && std::isdigit(static_cast<unsigned char>(name[pos]))) {
            ++pos;
        }
        return name.substr(0, pos);
    }
    return name;
}

void inspect_iokit_disk(const std::string& bsd_name,
                        core::MediaType& media_type,
                        bool& rotational) {
    if (bsd_name.empty()) {
        return;
    }
    CFMutableDictionaryRef matching = IOBSDNameMatching(kIOMainPortDefault, 0, bsd_name.c_str());
    if (!matching) {
        return;
    }
    IoObjGuard service{IOServiceGetMatchingService(kIOMainPortDefault, matching)};
    if (service.obj == IO_OBJECT_NULL) {
        return;
    }

    io_registry_entry_t cur = service.obj;
    IOObjectRetain(cur);
    for (int depth = 0; depth < 16 && cur != IO_OBJECT_NULL; ++depth) {
        CfRefGuard dev_chars{IORegistryEntryCreateCFProperty(
            cur, CFSTR(kIOPropertyDeviceCharacteristicsKey), kCFAllocatorDefault, 0)};
        if (dev_chars.ref && CFGetTypeID(dev_chars.ref) == CFDictionaryGetTypeID()) {
            auto* dict = static_cast<CFDictionaryRef>(dev_chars.ref);
            if (auto* med = static_cast<CFStringRef>(
                    CFDictionaryGetValue(dict, CFSTR(kIOPropertyMediumTypeKey)))) {
                const std::string m = cfstring_to_std(med);
                if (m == kIOPropertyMediumTypeSolidStateKey) {
                    rotational = false;
                } else if (m == kIOPropertyMediumTypeRotationalKey) {
                    rotational = true;
                    media_type = core::MediaType::Hdd;
                }
            }
        }

        CfRefGuard proto_chars{IORegistryEntryCreateCFProperty(
            cur, CFSTR(kIOPropertyProtocolCharacteristicsKey), kCFAllocatorDefault, 0)};
        if (proto_chars.ref && CFGetTypeID(proto_chars.ref) == CFDictionaryGetTypeID()) {
            auto* dict = static_cast<CFDictionaryRef>(proto_chars.ref);
            if (auto* ic = static_cast<CFStringRef>(
                    CFDictionaryGetValue(dict, CFSTR(kIOPropertyPhysicalInterconnectTypeKey)))) {
                const std::string proto = cfstring_to_std(ic);
                if (!rotational) {
                    if (proto.find("NVMe") != std::string::npos ||
                        proto.find("PCI") != std::string::npos ||
                        proto.find("Apple Fabric") != std::string::npos) {
                        media_type = core::MediaType::Nvme;
                    } else if (proto.find("SATA") != std::string::npos ||
                               proto.find("USB") != std::string::npos) {
                        media_type = core::MediaType::SataSsd;
                    }
                }
            }
        }

        io_registry_entry_t parent = IO_OBJECT_NULL;
        const kern_return_t kr = IORegistryEntryGetParentEntry(cur, kIOServicePlane, &parent);
        IOObjectRelease(cur);
        if (kr != KERN_SUCCESS) {
            cur = IO_OBJECT_NULL;
            break;
        }
        cur = parent;
    }
    if (cur != IO_OBJECT_NULL) {
        IOObjectRelease(cur);
    }
}

class MacOsSysProbe final : public ISysProbe {
public:
    core::Result<core::HostInfo> probe_host_info() override {
        core::HostInfo info;
        char hostname_buf[256] = {};
        if (::gethostname(hostname_buf, sizeof(hostname_buf)) == 0) {
            info.hostname = hostname_buf;
        } else {
            info.hostname = "macos-host";
        }
        info.os = "macos";
#if defined(__aarch64__) || defined(__arm64__)
        info.arch = "arm64";
        info.memory_architecture = core::MemoryArchitecture::Unified;
#else
        info.arch = "x86_64";
        info.memory_architecture = core::MemoryArchitecture::Discrete;
#endif
        return info;
    }

    core::Result<core::CpuTopology> probe_cpu_topology() override {
        core::CpuTopology topo;
        topo.model_name = read_sysctl_string("machdep.cpu.brand_string");
        if (topo.model_name.empty()) {
            topo.model_name = read_sysctl_string("hw.model");
        }

        std::uint32_t phys = 0;
        std::uint32_t logi = 0;
        read_sysctl_int("hw.physicalcpu", phys);
        read_sysctl_int("hw.logicalcpu", logi);
        topo.physical_cores = std::max<std::uint32_t>(1, phys);
        topo.logical_cores = std::max<std::uint32_t>(topo.physical_cores, logi);

        std::uint32_t pcores = 0;
        std::uint32_t ecores = 0;
        if (read_sysctl_int("hw.perflevel0.physicalcpu", pcores)) {
            topo.performance_cores = pcores;
        } else {
            topo.performance_cores = topo.physical_cores;
        }
        if (read_sysctl_int("hw.perflevel1.physicalcpu", ecores)) {
            topo.efficiency_cores = ecores;
        }

        std::uint64_t l1d = 0;
        std::uint64_t l2 = 0;
        std::uint64_t l3 = 0;
        std::uint64_t line = 64;
        read_sysctl_int("hw.l1dcachesize", l1d);
        if (!read_sysctl_int("hw.perflevel0.l2cachesize", l2)) {
            read_sysctl_int("hw.l2cachesize", l2);
        }
        read_sysctl_int("hw.l3cachesize", l3);
        read_sysctl_int("hw.cachelinesize", line);
        topo.l1d_cache_bytes = l1d;
        topo.l2_cache_bytes = l2;
        topo.l3_cache_bytes = l3;
        topo.cache_line_bytes = static_cast<std::uint32_t>(std::max<std::uint64_t>(32, line));

#if defined(__aarch64__) || defined(__arm64__)
        topo.isa.neon = true;
        int flag = 0;
        if (read_sysctl_int("hw.optional.arm.FEAT_DotProd", flag)) {
            topo.isa.arm_dotprod = (flag != 0);
        }
        if (read_sysctl_int("hw.optional.arm.FEAT_I8MM", flag)) {
            topo.isa.arm_i8mm = (flag != 0);
        }
        if (read_sysctl_int("hw.optional.arm.FEAT_BF16", flag)) {
            topo.isa.arm_bf16 = (flag != 0);
        }
#else
        int flag = 0;
        if (read_sysctl_int("hw.optional.avx2_0", flag)) {
            topo.isa.avx2 = (flag != 0);
        }
        if (read_sysctl_int("hw.optional.avx512f", flag)) {
            topo.isa.avx512f = (flag != 0);
        }
        if (read_sysctl_int("hw.optional.avx512vnni", flag)) {
            topo.isa.avx512_vnni = (flag != 0);
        }
#endif

        std::uint64_t memsize = 0;
        read_sysctl_int("hw.memsize", memsize);
        core::NumaNodeInfo node;
        node.node_id = 0;
        node.memory_bytes = memsize;
        node.cpu_ids.resize(topo.logical_cores);
        std::iota(node.cpu_ids.begin(), node.cpu_ids.end(), 0);
        topo.numa_nodes.push_back(std::move(node));
        return topo;
    }

    core::Result<core::HostMemoryInfo> probe_host_memory() override {
        core::HostMemoryInfo mem;
        read_sysctl_int("hw.memsize", mem.total_ram_bytes);
        std::uint64_t pagesize = 4096;
        read_sysctl_int("hw.pagesize", pagesize);
        mem.page_size_bytes = pagesize;

        vm_statistics64_data_t vm_stat{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                              reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
            const std::uint64_t avail_pages =
                static_cast<std::uint64_t>(vm_stat.free_count) +
                static_cast<std::uint64_t>(vm_stat.inactive_count) +
                static_cast<std::uint64_t>(vm_stat.purgeable_count);
            mem.available_ram_bytes = std::min(mem.total_ram_bytes, avail_pages * pagesize);
        }

        struct rlimit rl{};
        if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
            mem.memlock_limit_bytes =
                (rl.rlim_cur == RLIM_INFINITY) ? mem.total_ram_bytes : rl.rlim_cur;
        }

#if defined(__aarch64__) || defined(__arm64__)
        // Conservative 67% RAM fallback when iogpu.wired_limit_mb is unset (0) or Metal is unavailable.
        const std::uint64_t default_wired = (mem.total_ram_bytes * 67ULL) / 100ULL;
        const std::uint64_t hard_cap = (mem.total_ram_bytes * 85ULL) / 100ULL;
        std::uint32_t wired_mb = 0;
        if (read_sysctl_int("iogpu.wired_limit_mb", wired_mb) && wired_mb > 0) {
            const std::uint64_t wired_bytes = static_cast<std::uint64_t>(wired_mb) * 1024ULL * 1024ULL;
            mem.unified_wired_limit_bytes = std::min(wired_bytes, hard_cap);
        } else {
            mem.unified_wired_limit_bytes = default_wired;
        }
#endif
        return mem;
    }

    core::Result<std::vector<core::StorageDeviceDescriptor>> discover_storage_targets(
        const std::vector<std::string>& probe_paths) override {
        std::vector<core::StorageDeviceDescriptor> out;
        for (const auto& p : probe_paths) {
            core::StorageDeviceDescriptor desc;
            desc.probe_path = p;
            struct statfs st{};
            if (::statfs(p.c_str(), &st) == 0) {
                desc.device_path = st.f_mntfromname;
                desc.filesystem = st.f_fstypename;
                desc.free_bytes = static_cast<std::uint64_t>(st.f_bavail) *
                                  static_cast<std::uint64_t>(st.f_bsize);
                desc.total_bytes = static_cast<std::uint64_t>(st.f_blocks) *
                                   static_cast<std::uint64_t>(st.f_bsize);
                if ((st.f_flags & MNT_LOCAL) == 0) {
                    desc.media_type = core::MediaType::NasOrVirtual;
                } else {
                    const std::string disk = extract_whole_bsd_disk(desc.device_path);
                    inspect_iokit_disk(disk, desc.media_type, desc.rotational);
                    if (desc.media_type == core::MediaType::Unknown && !desc.rotational &&
                        desc.filesystem == "apfs") {
                        // Apple Silicon internal APFS volumes sit on internal NVMe/Apple Fabric SSDs.
                        desc.media_type = core::MediaType::Nvme;
                    }
                }
            }
            out.push_back(std::move(desc));
        }
        return out;
    }

    core::Status pin_current_thread(const ThreadPinRequest& req) override {
        const qos_class_t qos =
            req.prefer_performance_cores ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_USER_INITIATED;
        if (::pthread_set_qos_class_self_np(qos, 0) != 0) {
            return core::Status::InternalError("pthread_set_qos_class_self_np failed");
        }
        return core::Status::Ok();
    }

    core::Result<std::uint64_t> query_process_memlock_limit_bytes() override {
        struct rlimit rl{};
        if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
            return core::Status::IoError("getrlimit(RLIMIT_MEMLOCK) failed");
        }
        if (rl.rlim_cur == RLIM_INFINITY) {
            std::uint64_t memsize = 0;
            read_sysctl_int("hw.memsize", memsize);
            return memsize;
        }
        return static_cast<std::uint64_t>(rl.rlim_cur);
    }
};

} // namespace

std::unique_ptr<ISysProbe> create_macos_sys_probe() {
    return std::make_unique<MacOsSysProbe>();
}

} // namespace udf::pal
