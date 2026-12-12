#!/usr/bin/env python3
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "backends" / "src" / "metal" / "metal_kernels.metal"
DST = ROOT / "backends" / "src" / "metal" / "metal_kernels_embedded.hpp"

metal_src = SRC.read_text(encoding="utf-8")
sha256 = hashlib.sha256(metal_src.encode("utf-8")).hexdigest()

delimiter = "UDF_METAL_SRC"
assert delimiter not in metal_src

# Split into adjacent literals: a single literal must stay below the 64 KiB
# minimum the C++ standard guarantees (large vocab kernels exceed it).
CHUNK = 30000
chunks, cur = [], ""
for line in metal_src.splitlines(keepends=True):
    if cur and len(cur) + len(line) > CHUNK:
        chunks.append(cur)
        cur = ""
    cur += line
if cur:
    chunks.append(cur)
# The concatenated length still trips -Woverlength-strings, so keep each part as
# its own literal and join once into a std::string at static-init time.
parts = "\n".join(
    f'inline constexpr const char* kMetalKernelsSourcePart{i} = R"{delimiter}({c}){delimiter}";'
    for i, c in enumerate(chunks, 1))
sum_expr = " + ".join(f"std::string(kMetalKernelsSourcePart{i})" for i in range(1, len(chunks) + 1))
header = f"""#pragma once
// Auto-generated from backends/src/metal/metal_kernels.metal by scripts/embed_metal_kernels.py
// SHA-256: {sha256}

#include <string>

namespace udf::backends::detail {{

{parts}

inline const std::string kMetalKernelsSourceStorage = {sum_expr};
inline const char* const kMetalKernelsSource = kMetalKernelsSourceStorage.c_str();

}} // namespace udf::backends::detail
"""

DST.write_text(header, encoding="utf-8")
print(f"Embedded {SRC} ({len(metal_src)} bytes, sha256={sha256[:12]}) -> {DST}")
