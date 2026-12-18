#!/usr/bin/env python3
"""Verify 100% C-ABI FFI link parity between cuda/include/barbatos_cuda.h and metal/src/*.mm."""

import glob
import pathlib
import re
import sys


def parse_header_symbols(header_text: str) -> set[str]:
    symbols: set[str] = set()
    stmt = ""
    in_block = False
    for raw_line in header_text.splitlines():
        line = raw_line
        if in_block:
            if "*/" in line:
                line = line.split("*/", 1)[1]
                in_block = False
            else:
                continue
        if "/*" in line:
            if "*/" in line:
                line = re.sub(r"/\*.*?\*/", "", line)
            else:
                line = line.split("/*", 1)[0]
                in_block = True
        code = line.split("//", 1)[0].strip()
        if (
            not code
            or code.startswith("#")
            or code in ('extern "C" {', "}")
            or code.startswith(("typedef ", "struct "))
        ):
            if code.endswith(";"):
                stmt = ""
            continue
        stmt = (stmt + " " + code).strip() if stmt else code
        if not code.endswith(";"):
            continue
        decl = stmt[:-1].strip()
        stmt = ""
        if "(" not in decl:
            continue
        prefix = decl.split("(", 1)[0].strip()
        fn = prefix.split()[-1].lstrip("*")
        if fn.startswith("barbatos_") and "static " not in decl and "inline " not in decl:
            symbols.add(fn)
    return symbols


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    header_files = sorted(glob.glob(str(root / "cuda/include/barbatos_*.h")))
    expected: set[str] = set()
    for hf in header_files:
        expected |= parse_header_symbols(pathlib.Path(hf).read_text())

    metal_text = "\n".join(
        pathlib.Path(p).read_text()
        for p in sorted(glob.glob(str(root / "metal/src/*.mm")))
    )
    defined = set(re.findall(r"\b(barbatos_[a-zA-Z0-9_]+)\s*\(", metal_text))
    missing = sorted(expected - defined)
    if missing:
        print(
            f"ERROR: {len(missing)}/{len(expected)} header symbols missing from metal/src/*.mm:",
            file=sys.stderr,
        )
        for name in missing:
            print(f"  - {name}", file=sys.stderr)
        return 1
    print(f"OK: Metal FFI parity verified ({len(expected)}/{len(expected)} symbols defined)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
