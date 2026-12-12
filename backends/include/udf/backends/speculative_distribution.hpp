#pragma once

#include <cstddef>
#include <cstdint>

namespace udf::backends {

// Host descriptor for an opaque, backend-resident normalized distribution.
// Sessions own both this descriptor and its probability storage for their lifetime.
struct SpeculativeDistribution {
    static constexpr std::uint64_t kMagic = 0x5544465350454334ULL;
    enum Backend : std::uint32_t { Cpu = 0, Cuda = 1, Metal = 2 };
    std::uint64_t magic = kMagic;
    Backend backend = Cpu;
    std::uint32_t vocab = 0; // Normalized active vocabulary; excludes padded model rows.
    void* probabilities = nullptr;
    void* device = nullptr;
};

} // namespace udf::backends
