#include "udf/pal/mapped_file.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace udf::pal {

namespace {

class PosixMappedFile final : public IMappedFile {
public:
    PosixMappedFile(std::string path, int fd, void* mapped, std::size_t size, std::size_t page_sz)
        : path_(std::move(path)), fd_(fd), mapped_(mapped), size_(size), page_size_(page_sz) {}

    ~PosixMappedFile() override {
        if (mapped_ && mapped_ != MAP_FAILED && size_ > 0) {
            ::munmap(mapped_, size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    const std::string& path() const noexcept override { return path_; }

    const std::uint8_t* data() const noexcept override {
        return static_cast<const std::uint8_t*>(mapped_);
    }

    std::size_t size() const noexcept override { return size_; }

    void advise_sequential(std::size_t offset, std::size_t length) const noexcept override {
        if (!mapped_ || size_ == 0 || offset >= size_) {
            return;
        }
        const std::size_t aligned_off = (offset / page_size_) * page_size_;
        const std::size_t len = std::min(length + (offset - aligned_off), size_ - aligned_off);
        if (len > 0) {
            ::madvise(static_cast<std::uint8_t*>(mapped_) + aligned_off, len, MADV_SEQUENTIAL);
        }
    }

    void release_pages(std::size_t offset, std::size_t length) const noexcept override {
        if (!mapped_ || size_ == 0 || offset >= size_) {
            return;
        }
        const std::size_t aligned_off = (offset / page_size_) * page_size_;
        const std::size_t len = std::min(length + (offset - aligned_off), size_ - aligned_off);
        if (len >= page_size_) {
            ::madvise(static_cast<std::uint8_t*>(mapped_) + aligned_off, len, MADV_DONTNEED);
        }
    }

private:
    std::string path_;
    int fd_ = -1;
    void* mapped_ = nullptr;
    std::size_t size_ = 0;
    std::size_t page_size_ = 4096;
};

} // namespace

core::Result<std::unique_ptr<IMappedFile>> open_mapped_file_ro(const std::string& file_path) {
    const int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        return core::Status::NotFound("Failed to open mapped file: " + file_path + " (" +
                                      std::strerror(errno) + ")");
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        return core::Status::IoError("fstat failed: " + std::string(std::strerror(err)));
    }
    const std::size_t size = static_cast<std::size_t>(st.st_size);
    void* ptr = nullptr;
    if (size > 0) {
        ptr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            const int err = errno;
            ::close(fd);
            return core::Status::IoError("mmap failed: " + std::string(std::strerror(err)));
        }
    }
    const long ps = ::sysconf(_SC_PAGESIZE);
    const std::size_t page_sz = static_cast<std::size_t>(ps > 0 ? ps : 4096);
    return std::unique_ptr<IMappedFile>(
        std::make_unique<PosixMappedFile>(file_path, fd, ptr, size, page_sz));
}

} // namespace udf::pal
