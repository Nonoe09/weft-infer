#pragma once

#include <memory>
#include <string>

#include "udf/core/status.hpp"
#include "udf/core/tensor_layout.hpp"

namespace udf::pal {

/// Platform-isolated zero-copy read-only memory-mapped file implementing core::IByteRegion.
class IMappedFile : public core::IByteRegion {
public:
    ~IMappedFile() override = default;
    [[nodiscard]] virtual const std::string& path() const noexcept = 0;
};

[[nodiscard]] core::Result<std::unique_ptr<IMappedFile>> open_mapped_file_ro(
    const std::string& file_path);

} // namespace udf::pal
