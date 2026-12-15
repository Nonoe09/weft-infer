#include "weft_commands.hpp"

#include "udf/backends/compute_backend.hpp"
#include "udf/pal/sys_probe.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>

namespace weft {

std::string resolve_or_auto_profile_uncached(bool verbose);

bool read_text_file(const std::filesystem::path& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    ifs.seekg(0, std::ios::end);
    const auto sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<std::size_t>(std::max<std::streamoff>(0, sz)));
    if (sz > 0) {
        ifs.read(out.data(), sz);
    }
    return true;
}

double extract_json_number_field(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    const std::size_t pos = json.find(needle);
    if (pos == std::string_view::npos) {
        return 0.0;
    }
    std::size_t cur = json.find(':', pos + needle.size());
    if (cur == std::string_view::npos) {
        return 0.0;
    }
    ++cur;
    while (cur < json.size() && (json[cur] == ' ' || json[cur] == '\t')) {
        ++cur;
    }
    return std::strtod(std::string(json.substr(cur, 32)).c_str(), nullptr);
}

double extract_gpu_vram_bw_for_backend(std::string_view json, std::string_view backend_name) {
    const std::string tag = "\"backend\": \"" + std::string(backend_name) + "\"";
    std::size_t pos = json.find(tag);
    if (pos == std::string_view::npos) {
        std::size_t cur = 0;
        const std::string b_needle = "\"" + std::string(backend_name) + "\"";
        while ((cur = json.find("\"backend\"", cur)) != std::string_view::npos) {
            const std::size_t q = json.find(b_needle, cur + 9);
            if (q != std::string_view::npos && q - cur < 20) {
                pos = cur;
                break;
            }
            cur += 9;
        }
    }
    if (pos == std::string_view::npos) {
        return 0.0;
    }
    const std::size_t win_end = std::min(json.size(), pos + 700);
    return extract_json_number_field(json.substr(pos, win_end - pos), "effective_vram_bw_gbps");
}

std::string default_cache_profile_path() {
#if defined(_WIN32)
    if (const char* appdata = std::getenv("LOCALAPPDATA"); appdata && appdata[0] != '\0') {
        return (std::filesystem::path(appdata) / "weft" / "profile.json").string();
    }
    return "weft_profile.json";
#else
    if (const char* weft_cache = std::getenv("WEFT_PROFILE_CACHE_DIR");
        weft_cache && weft_cache[0] != '\0') {
        return (std::filesystem::path(weft_cache) / "profile.json").string();
    }
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0') {
        return (std::filesystem::path(xdg) / "weft" / "profile.json").string();
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return (std::filesystem::path(home) / ".cache" / "weft" / "profile.json").string();
    }
    return "/tmp/weft_profile.json";
#endif
}

std::string compute_current_hardware_fingerprint() {
    udf::core::HardwareProfile light;
    auto sys = udf::pal::create_sys_probe();
    if (sys) {
        if (auto h = sys->probe_host_info(); h.ok()) {
            light.host = h.value();
        }
        if (auto t = sys->probe_cpu_topology(); t.ok()) {
            light.cpu_topology = t.value();
        }
        if (auto m = sys->probe_host_memory(); m.ok()) {
            light.host_memory = m.value();
        }
    }
    auto all_backends = udf::backends::create_all_backends();
    for (auto& b : all_backends) {
        if (b->kind() == udf::core::BackendKind::CpuX86 ||
            b->kind() == udf::core::BackendKind::CpuArm64) {
            continue;
        }
        auto devs = b->discover_devices();
        if (!devs.ok()) {
            continue;
        }
        for (const auto& d : devs.value()) {
            udf::core::GpuDeviceReport rep;
            rep.info = d;
            light.gpu_devices.push_back(std::move(rep));
        }
    }
    return udf::core::compute_hardware_fingerprint(light);
}

std::string resolve_or_auto_profile(const std::string& explicit_path, bool verbose) {
    if (!explicit_path.empty()) {
        return explicit_path;
    }
    // Cold-start cost is dominated by a full hardware probe, and a single serve
    // process asks several times (tail stage, head stage, supervisor). Cache the
    // answer for the life of the process so the probe runs at most once — and make
    // concurrent callers *wait* for the first probe instead of each benchmarking the
    // GPU/CPU at the same time, which used to starve the tail handshake on a busy
    // 102 and left two writers racing the same cache file.
    static std::mutex memo_mu;
    static std::condition_variable memo_cv;
    static std::optional<std::string> memo;
    static bool probing = false;
    std::unique_lock<std::mutex> lk(memo_mu);
    if (memo) {
        return *memo;
    }
    if (probing) {
        memo_cv.wait(lk, [] { return !probing; });
        return memo.value_or(std::string());
    }
    probing = true;
    lk.unlock();
    std::string resolved = resolve_or_auto_profile_uncached(verbose);
    lk.lock();
    memo = resolved;
    probing = false;
    lk.unlock();
    memo_cv.notify_all();
    return resolved;
}

std::string resolve_or_auto_profile_uncached(bool verbose) {
    if (const char* we = std::getenv("WEFT_PROFILE_PATH"); we && we[0] != '\0') {
        std::string txt;
        if (read_text_file(we, txt)) {
            return std::string(we);
        }
    }
    if (const char* ue = std::getenv("UDF_PROFILE_PATH"); ue && ue[0] != '\0') {
        std::string txt;
        if (read_text_file(ue, txt)) {
            return std::string(ue);
        }
    }

    const std::string cache_path = default_cache_profile_path();
    const std::string cur_fp = compute_current_hardware_fingerprint();
    const std::string rev_path = cache_path + ".rev";
    auto cache_revision_ok = [&]() {
        std::string rev;
        return read_text_file(rev_path, rev) && rev.find("probe-rev=2") != std::string::npos;
    };
    {
        std::string txt;
        if (read_text_file(cache_path, txt)) {
            const std::string cached_fp =
                udf::core::extract_json_string_field(txt, "hardware_fingerprint");
            if (!cached_fp.empty() && cached_fp == cur_fp && cache_revision_ok()) {
                return cache_path;
            }
            if (verbose) {
                std::cerr << "[weft] hardware fingerprint changed (" << cached_fp << " -> "
                          << cur_fp << "), refreshing profile...\n";
            }
        }
    }

    if (const char* no_auto = std::getenv("WEFT_NO_AUTO_PROFILE");
        no_auto && std::string_view(no_auto) == "1") {
        std::string tmp;
        if (read_text_file("profile.json", tmp)) {
            return "profile.json";
        }
        return {};
    }

    // Also accept CWD ./profile.json only if fingerprint matches.
    {
        std::string txt;
        if (read_text_file("profile.json", txt)) {
            const std::string fp =
                udf::core::extract_json_string_field(txt, "hardware_fingerprint");
            if (!fp.empty() && fp == cur_fp) {
                return "profile.json";
            }
        }
    }

    if (verbose) {
        std::cerr << "[weft] auto-profiling hardware (" << cache_path << ")...\n";
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::error_code ec;
    const std::filesystem::path cp(cache_path);
    if (cp.has_parent_path()) {
        std::filesystem::create_directories(cp.parent_path(), ec);
    }
    const std::string probe_dir = cp.has_parent_path() ? cp.parent_path().string() : ".";
    auto prof = collect_hardware_profile(probe_dir, 16ULL, /*quick=*/true, {});
    if (udf::core::validate_hardware_profile(prof).ok()) {
        std::ofstream ofs(cp, std::ios::binary | std::ios::trunc);
        if (ofs.is_open()) {
            ofs << udf::core::serialize_profile_to_json(prof, true) << "\n";
            {
                std::ofstream rev(rev_path, std::ios::binary | std::ios::trunc);
                rev << "probe-rev=2\n";
            }
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                    .count();
            if (verbose) {
                std::cerr << "[weft] cached hardware profile (fp=" << prof.hardware_fingerprint
                          << ") in " << static_cast<int>(ms) << " ms\n";
            }
            return cache_path;
        }
    }
    return {};
}

double resolve_baseline_bw_gbps(const std::string& profile_path, std::string_view active_backend) {
    const bool is_gpu = (active_backend == "metal" || active_backend == "cuda");
    if (!profile_path.empty()) {
        std::string txt;
        if (read_text_file(profile_path, txt)) {
            if (is_gpu) {
                const double gpu_bw = extract_gpu_vram_bw_for_backend(txt, active_backend);
                if (gpu_bw > 0.0) {
                    return gpu_bw;
                }
            }
            const double stream_bw = extract_json_number_field(txt, "effective_stream_bw_gbps");
            if (stream_bw > 0.0) {
                return stream_bw;
            }
        }
    }
    if (active_backend == "cuda") {
        if (auto cuda = udf::backends::create_cuda_backend()) {
            auto bench = cuda->benchmark_device(0, 128ULL * 1024ULL * 1024ULL);
            if (bench.ok() && bench.value().effective_vram_bw_gbps > 0.0) {
                return bench.value().effective_vram_bw_gbps;
            }
        }
    }
    if (active_backend == "metal") {
        if (auto metal = udf::backends::create_metal_backend()) {
            auto bench = metal->benchmark_device(0, 64ULL * 1024ULL * 1024ULL);
            if (bench.ok() && bench.value().effective_vram_bw_gbps > 0.0) {
                return bench.value().effective_vram_bw_gbps;
            }
        }
    }
    auto sys = udf::pal::create_sys_probe();
    auto cpu = udf::backends::create_cpu_backend();
    if (sys && cpu) {
        auto topo = sys->probe_cpu_topology();
        if (topo.ok()) {
            auto bw = cpu->benchmark_host_stream_bw_gbps(topo.value(), 32ULL * 1024ULL * 1024ULL);
            if (bw.ok() && bw.value() > 0.0) {
                return bw.value();
            }
        }
    }
    return 0.0;
}

} // namespace weft
