#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>
#include <thread>

#if defined(_WIN32)
#  include <process.h>
#else
#  include <unistd.h>
#endif

namespace test_support {

inline std::uint64_t current_process_id() noexcept {
#if defined(_WIN32)
    return static_cast<std::uint64_t>(::_getpid());
#else
    return static_cast<std::uint64_t>(::getpid());
#endif
}

/// Creates a fresh, collision-free temp directory for one test invocation.
/// Concurrent runs of the same test binary never share paths, and no throwing
/// filesystem overload is allowed to escape and abort the test process.
inline std::filesystem::path make_unique_temp_dir(const char* prefix) {
    std::error_code ec;
    std::filesystem::path root = std::filesystem::temp_directory_path(ec);
    if (ec || root.empty()) {
        ec.clear();
        root = std::filesystem::current_path(ec);
        if (ec || root.empty()) {
            return {};
        }
    }
    static std::atomic<std::uint64_t> sequence{0};
    const std::uint64_t pid = current_process_id();
    const std::uint64_t stamp = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    for (int attempt = 0; attempt < 128; ++attempt) {
        const std::uint64_t seq = sequence.fetch_add(1, std::memory_order_relaxed);
        const std::filesystem::path dir =
            root / (std::string(prefix) + "_" + std::to_string(pid) + "_" +
                    std::to_string(stamp) + "_" + std::to_string(seq));
        std::error_code create_ec;
        if (std::filesystem::create_directory(dir, create_ec) && !create_ec) {
            return dir;
        }
        if (create_ec && create_ec != std::errc::file_exists) {
            return {};
        }
    }
    return {};
}

/// Best-effort non-throwing recursive cleanup with brief retries for transient
/// file handles on virtualized or Windows filesystems.
inline void remove_test_path(const std::filesystem::path& path) noexcept {
    if (path.empty()) {
        return;
    }
    for (int attempt = 0; attempt < 20; ++attempt) {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        if (!ec) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    std::error_code ignored;
    std::filesystem::remove_all(path, ignored);
}

inline bool reset_empty_dir(const std::filesystem::path& path) noexcept {
    remove_test_path(path);
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
    return !ec;
}

class ScopedTempDir {
public:
    explicit ScopedTempDir(const char* prefix) : path_(make_unique_temp_dir(prefix)) {}
    ~ScopedTempDir() { remove_test_path(path_); }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;

    [[nodiscard]] bool ok() const noexcept { return !path_.empty(); }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

} // namespace test_support
