#!/usr/bin/env python3
"""Stage a built `weft` executable for Tauri's `bundle.externalBin` on Unix targets.

Tauri expects the sidecar at `studio/src-tauri/binaries/weft-<target-triple>` before
`tauri build`. Windows packages skip the sidecar (no downloaded binary is required), so
this script is only used by macOS/Linux jobs and local desktop builds.

    python3 scripts/stage_sidecar.py
    python3 scripts/stage_sidecar.py --binary build/m4b/weft --triple aarch64-apple-darwin
"""

from __future__ import annotations

import argparse
import pathlib
import platform
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def host_triple() -> str:
    try:
        output = subprocess.check_output(["rustc", "-vV"], text=True)
        for line in output.splitlines():
            if line.startswith("host:"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    arch = platform.machine().lower()
    arch = {"arm64": "aarch64", "amd64": "x86_64"}.get(arch, arch)
    if sys.platform == "darwin":
        return f"{arch}-apple-darwin"
    if sys.platform.startswith("linux"):
        return f"{arch}-unknown-linux-gnu"
    if sys.platform == "win32":
        return f"{arch}-pc-windows-msvc"
    return f"{arch}-unknown"


def find_binary(explicit: str | None) -> pathlib.Path:
    if explicit:
        path = pathlib.Path(explicit)
        if not path.is_file():
            raise SystemExit(f"weft binary not found: {path}")
        return path
    names = ["weft.exe", "weft"] if sys.platform == "win32" else ["weft"]
    for directory in ("build", "build/m4b", "build_m4b"):
        for name in names:
            candidate = ROOT / directory / name
            if candidate.is_file():
                return candidate
    raise SystemExit("no built weft binary found; build the engine first or pass --binary")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", help="path to a built weft executable")
    parser.add_argument("--triple", help="Rust target triple (defaults to the host triple)")
    args = parser.parse_args()

    triple = args.triple or host_triple()
    source = find_binary(args.binary)
    target_dir = ROOT / "studio" / "src-tauri" / "binaries"
    target_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".exe" if "windows" in triple else ""
    target = target_dir / f"weft-{triple}{suffix}"
    shutil.copy2(source, target)
    if not suffix:
        target.chmod(0o755)
    print(f"staged {source} -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
