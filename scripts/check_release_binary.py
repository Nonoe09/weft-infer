#!/usr/bin/env python3
"""Verify a release Studio binary contains zero QA-harness strings.

Checks the raw binary bytes so the gate works on macOS, Linux and Windows without
depending on binutils `strings`. Exits non-zero when any match is found.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

PATTERN = re.compile(rb"(?i)weft_qa|qa_harness|qa-script")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=pathlib.Path)
    args = parser.parse_args()
    if not args.binary.is_file():
        print(f"missing release binary: {args.binary}", file=sys.stderr)
        return 1
    match = PATTERN.search(args.binary.read_bytes())
    if match:
        found = match.group(0).decode("utf-8", errors="replace")
        print(f"QA harness strings must not appear in release binary ({found})", file=sys.stderr)
        return 1
    print(f"QA harness strings in {args.binary}: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
