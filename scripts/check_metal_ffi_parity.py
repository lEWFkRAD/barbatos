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
        out_chars: list[str] = []
        i = 0
        n = len(line)
        while i < n:
            if in_block:
                end = line.find("*/", i)
                if end == -1:
                    i = n
                else:
                    in_block = False
                    i = end + 2
            else:
                if i + 1 < n and line[i : i + 2] == "//":
                    break
                if i + 1 < n and line[i : i + 2] == "/*":
                    in_block = True
                    i += 2
                else:
                    out_chars.append(line[i])
                    i += 1
        code = "".join(out_chars).strip()
        if not code or code.startswith("#"):
            continue
        if "{" in code or "}" in code or code.startswith(("typedef ", "struct ", "enum ")):
            stmt = ""
            continue
        stmt = (stmt + " " + code).strip() if stmt else code
        if not code.endswith(";"):
            continue
        decl = stmt[:-1].strip()
        stmt = ""
        if "(" not in decl or not decl.endswith(")"):
            continue
        prefix = decl.split("(", 1)[0].strip()
        fn = prefix.split()[-1].lstrip("*")
        if (
            fn.startswith(("barbatos_", "dsv41_", "dspark_"))
            and "static " not in decl
            and "inline " not in decl
        ):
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
    defined = set(re.findall(r"\b((?:barbatos_|dsv41_|dspark_)[a-zA-Z0-9_]+)\s*\(", metal_text))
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
