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

header = f"""#pragma once
// Auto-generated from backends/src/metal/metal_kernels.metal by scripts/embed_metal_kernels.py
// SHA-256: {sha256}

namespace udf::backends::detail {{

inline constexpr const char* kMetalKernelsSource = R"{delimiter}({metal_src}){delimiter}";

}} // namespace udf::backends::detail
"""

DST.write_text(header, encoding="utf-8")
print(f"Embedded {SRC} ({len(metal_src)} bytes, sha256={sha256[:12]}) -> {DST}")
