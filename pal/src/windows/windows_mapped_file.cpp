#include "udf/pal/mapped_file.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>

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

class WindowsMappedFile final : public IMappedFile {
public:
    WindowsMappedFile(std::string path, HANDLE file, HANDLE mapping, void* view, std::size_t size)
        : path_(std::move(path)), file_(file), mapping_(mapping), view_(view), size_(size) {}

    ~WindowsMappedFile() override {
        if (view_) {
            UnmapViewOfFile(view_);
        }
        if (mapping_) {
            CloseHandle(mapping_);
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_);
        }
    }

    const std::string& path() const noexcept override { return path_; }

    const std::uint8_t* data() const noexcept override {
        return static_cast<const std::uint8_t*>(view_);
    }

    std::size_t size() const noexcept override { return size_; }

    void advise_sequential(std::size_t offset, std::size_t length) const noexcept override {
        if (!view_ || offset >= size_) {
            return;
        }
        WIN32_MEMORY_RANGE_ENTRY entry;
        entry.VirtualAddress = static_cast<std::uint8_t*>(view_) + offset;
        entry.NumberOfBytes = std::min(length, size_ - offset);
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
    }

    void release_pages(std::size_t /*offset*/, std::size_t /*length*/) const noexcept override {}

private:
    std::string path_;
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
    void* view_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace

core::Result<std::unique_ptr<IMappedFile>> open_mapped_file_ro(const std::string& file_path) {
    const std::wstring wpath = utf8_to_wide(file_path);
    HANDLE file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        return core::Status::NotFound("Failed to open file: " + file_path);
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(file, &li)) {
        CloseHandle(file);
        return core::Status::IoError("GetFileSizeEx failed");
    }
    const std::size_t size = static_cast<std::size_t>(li.QuadPart);
    if (size == 0) {
        return std::unique_ptr<IMappedFile>(
            std::make_unique<WindowsMappedFile>(file_path, file, nullptr, nullptr, 0));
    }
    HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) {
        CloseHandle(file);
        return core::Status::IoError("CreateFileMappingW failed");
    }
    void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mapping);
        CloseHandle(file);
        return core::Status::IoError("MapViewOfFile failed");
    }
    return std::unique_ptr<IMappedFile>(
        std::make_unique<WindowsMappedFile>(file_path, file, mapping, view, size));
}

} // namespace udf::pal
