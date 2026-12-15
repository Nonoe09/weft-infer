#include "udf/pal/sys_probe.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winioctl.h>
#include <intrin.h>

#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

namespace udf::pal {

namespace {

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) {
        return {};
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring out(static_cast<std::size_t>(std::max(0, n - 1)), L'\0');
    if (n > 1) {
        MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), n);
    }
    return out;
}

void detect_windows_isa(core::IsaCapabilities& isa) {
    int info[4] = {};
    __cpuid(info, 0);
    const int max_leaf = info[0];
    if (max_leaf >= 7) {
        __cpuidex(info, 7, 0);
        isa.avx2 = (info[1] & (1 << 5)) != 0;
        isa.avx512f = (info[1] & (1 << 16)) != 0;
        isa.avx512_vnni = (info[2] & (1 << 11)) != 0;
        isa.amx_tile = (info[3] & (1 << 24)) != 0;
        isa.amx_int8 = (info[3] & (1 << 25)) != 0;

        __cpuidex(info, 7, 1);
        isa.avx_vnni = (info[0] & (1 << 4)) != 0;
    }
}

class WindowsSysProbe final : public ISysProbe {
public:
    core::Result<core::HostInfo> probe_host_info() override {
        core::HostInfo info;
        char buf[256] = {};
        DWORD sz = sizeof(buf);
        info.hostname = GetComputerNameA(buf, &sz) ? buf : "windows-host";
        info.os = "windows";
        info.arch = "x86_64";
        info.memory_architecture = core::MemoryArchitecture::Discrete;
        return info;
    }

    core::Result<core::CpuTopology> probe_cpu_topology() override {
        core::CpuTopology topo;
        int regs[4] = {};
        char brand[64] = {};
        __cpuid(regs, static_cast<int>(0x80000000));
        if (static_cast<unsigned>(regs[0]) >= 0x80000004U) {
            __cpuid(reinterpret_cast<int*>(brand), static_cast<int>(0x80000002));
            __cpuid(reinterpret_cast<int*>(brand + 16), static_cast<int>(0x80000003));
            __cpuid(reinterpret_cast<int*>(brand + 32), static_cast<int>(0x80000004));
            topo.model_name = brand;
        } else {
            topo.model_name = "x86_64-windows-cpu";
        }

        SYSTEM_INFO sys{};
        GetSystemInfo(&sys);
        topo.logical_cores = std::max<std::uint32_t>(1, sys.dwNumberOfProcessors);

        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
        std::vector<BYTE> buf(len);
        if (len > 0 && GetLogicalProcessorInformationEx(
                           RelationAll,
                           reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                           &len)) {
            std::uint32_t phys = 0;
            std::uint32_t pcores = 0;
            std::uint32_t ecores = 0;
            BYTE max_eff = 0;
            std::vector<std::uint32_t> eff_classes;

            for (DWORD off = 0; off < len;) {
                auto* ptr = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                if (ptr->Relationship == RelationProcessorCore) {
                    ++phys;
                    max_eff = std::max(max_eff, ptr->Processor.EfficiencyClass);
                    eff_classes.push_back(ptr->Processor.EfficiencyClass);
                } else if (ptr->Relationship == RelationCache) {
                    if (ptr->Cache.Level == 1 && ptr->Cache.Type == CacheData) {
                        topo.l1d_cache_bytes = ptr->Cache.CacheSize;
                        topo.cache_line_bytes = ptr->Cache.LineSize;
                    } else if (ptr->Cache.Level == 2) {
                        topo.l2_cache_bytes = ptr->Cache.CacheSize;
                    } else if (ptr->Cache.Level == 3) {
                        topo.l3_cache_bytes = ptr->Cache.CacheSize;
                    }
                }
                off += ptr->Size;
            }
            topo.physical_cores = std::max<std::uint32_t>(1, phys);
            if (max_eff > 0) {
                for (auto ec : eff_classes) {
                    if (ec == max_eff) {
                        ++pcores;
                    } else {
                        ++ecores;
                    }
                }
                topo.performance_cores = pcores;
                topo.efficiency_cores = ecores;
            } else {
                topo.performance_cores = topo.physical_cores;
            }
        } else {
            topo.physical_cores = topo.logical_cores;
            topo.performance_cores = topo.logical_cores;
        }

        detect_windows_isa(topo.isa);
        core::NumaNodeInfo node;
        node.node_id = 0;
        node.cpu_ids.resize(topo.logical_cores);
        std::iota(node.cpu_ids.begin(), node.cpu_ids.end(), 0);
        topo.numa_nodes.push_back(std::move(node));
        return topo;
    }

    core::Result<core::HostMemoryInfo> probe_host_memory() override {
        core::HostMemoryInfo mem;
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            mem.total_ram_bytes = ms.ullTotalPhys;
            mem.available_ram_bytes = ms.ullAvailPhys;
        }
        SYSTEM_INFO sys{};
        GetSystemInfo(&sys);
        mem.page_size_bytes = sys.dwPageSize;
        mem.memlock_limit_bytes = mem.total_ram_bytes;
        return mem;
    }

    core::Result<std::vector<core::StorageDeviceDescriptor>> discover_storage_targets(
        const std::vector<std::string>& probe_paths) override {
        std::vector<core::StorageDeviceDescriptor> out;
        for (const auto& path : probe_paths) {
            core::StorageDeviceDescriptor desc;
            desc.probe_path = path;
            wchar_t volume_root[MAX_PATH] = {};
            const std::wstring wpath = utf8_to_wide(path);
            ULARGE_INTEGER avail{}, total{};
            if (GetDiskFreeSpaceExW(wpath.c_str(), &avail, &total, nullptr)) {
                desc.free_bytes = static_cast<std::uint64_t>(avail.QuadPart);
                desc.total_bytes = static_cast<std::uint64_t>(total.QuadPart);
            }
            if (GetVolumePathNameW(wpath.c_str(), volume_root, MAX_PATH)) {
                const UINT dtype = GetDriveTypeW(volume_root);
                if (dtype == DRIVE_REMOTE) {
                    desc.media_type = core::MediaType::NasOrVirtual;
                } else {
                    std::wstring vol_name = volume_root;
                    if (!vol_name.empty() && vol_name.back() == L'\\') {
                        vol_name.pop_back();
                    }
                    const std::wstring dev_path = L"\\\\.\\" + vol_name;
                    HANDLE h = CreateFileW(dev_path.c_str(), 0,
                                           FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                           OPEN_EXISTING, 0, nullptr);
                    if (h != INVALID_HANDLE_VALUE) {
                        STORAGE_PROPERTY_QUERY q{};
                        q.PropertyId = StorageDeviceSeekPenaltyProperty;
                        q.QueryType = PropertyStandardQuery;
                        DEVICE_SEEK_PENALTY_DESCRIPTOR spd{};
                        DWORD bytes_ret = 0;
                        if (DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof(q),
                                            &spd, sizeof(spd), &bytes_ret, nullptr)) {
                            desc.rotational = (spd.IncursSeekPenalty != FALSE);
                        }

                        q.PropertyId = StorageDeviceProperty;
                        BYTE buf[1024] = {};
                        if (DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof(q),
                                            buf, sizeof(buf), &bytes_ret, nullptr)) {
                            auto* sdd = reinterpret_cast<STORAGE_DEVICE_DESCRIPTOR*>(buf);
                            if (desc.rotational) {
                                desc.media_type = core::MediaType::Hdd;
                            } else if (sdd->BusType == BusTypeNvme) {
                                desc.media_type = core::MediaType::Nvme;
                            } else {
                                desc.media_type = core::MediaType::SataSsd;
                            }
                        }
                        CloseHandle(h);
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
        DWORD_PTR mask = 0;
        for (std::uint32_t cpu : req.logical_cpu_ids) {
            if (cpu < sizeof(DWORD_PTR) * 8) {
                mask |= (static_cast<DWORD_PTR>(1) << cpu);
            }
        }
        if (mask != 0 && SetThreadAffinityMask(GetCurrentThread(), mask) == 0) {
            return core::Status::InternalError("SetThreadAffinityMask failed");
        }
        return core::Status::Ok();
    }

    core::Result<std::uint64_t> query_process_memlock_limit_bytes() override {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (!GlobalMemoryStatusEx(&ms)) {
            return core::Status::IoError("GlobalMemoryStatusEx failed");
        }
        return static_cast<std::uint64_t>(ms.ullTotalPhys);
    }
};

} // namespace

std::unique_ptr<ISysProbe> create_windows_sys_probe() {
    return std::make_unique<WindowsSysProbe>();
}

} // namespace udf::pal
