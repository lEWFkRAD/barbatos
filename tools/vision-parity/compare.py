#!/usr/bin/env python3
"""Compare two VDMP embedding dumps (reference vs Barbatos).

Usage: compare.py <label> <ref.bin> <barb.bin>

VDMP format: char[4] magic, u32 rows, u32 width, u32 grid_nx,
u32 grid_ny, then rows*width f32 row-major.

Prints one summary line per metric set and exits 0 iff the token
counts and widths agree (numeric verdicts are for the human report).
"""
import struct
import sys

import numpy as np


def load(path: str) -> tuple[np.ndarray, tuple[int, int]]:
    with open(path, "rb") as f:
        data = f.read()
    magic, rows, width, nx, ny = struct.unpack_from("<4sIIII", data, 0)
    if magic != b"VDMP":
        raise SystemExit(f"{path}: bad magic {magic!r}")
    arr = np.frombuffer(data, dtype=np.float32, offset=20).reshape(rows, width)
    return arr, (nx, ny)


def main() -> None:
    label, ref_path, barb_path = sys.argv[1], sys.argv[2], sys.argv[3]
    ref, ref_grid = load(ref_path)
    barb, barb_grid = load(barb_path)
    print(f"[{label}] ref rows={ref.shape[0]} width={ref.shape[1]} grid={ref_grid[0]}x{ref_grid[1]}"
          f" | barb rows={barb.shape[0]} width={barb.shape[1]} grid={barb_grid[0]}x{barb_grid[1]}")
    if ref.shape != barb.shape:
        print(f"[{label}] SHAPE MISMATCH — token-count gate FAILED")
        sys.exit(2)
    if ref_grid != barb_grid:
        print(f"[{label}] GRID MISMATCH {ref_grid} vs {barb_grid} — token-count gate FAILED")
        sys.exit(2)
    print(f"[{label}] token count + grid agree: {ref.shape[0]} tokens")

    diff = np.abs(ref - barb)
    dot = np.sum(ref * barb, axis=1)
    cos = dot / (np.linalg.norm(ref, axis=1) * np.linalg.norm(barb, axis=1) + 1e-30)
    rel_l2 = np.linalg.norm(ref - barb, axis=1) / (np.linalg.norm(ref, axis=1) + 1e-30)
    rms_ref = float(np.sqrt(np.mean(ref.astype(np.float64) ** 2)))
    print(f"[{label}] ref RMS={rms_ref:.4f} max|ref|={np.abs(ref).max():.4f}")
    print(f"[{label}] cosine: mean={cos.mean():.6f} min={cos.min():.6f} "
          f"frac>=0.999: {(cos >= 0.999).mean():.4f} frac>=0.99: {(cos >= 0.99).mean():.4f}")
    print(f"[{label}] abs diff: max={diff.max():.6f} mean={diff.mean():.6f} p99={np.percentile(diff, 99):.6f}")
    print(f"[{label}] per-token rel L2: mean={rel_l2.mean():.6f} max={rel_l2.max():.6f}")
    worst = np.argsort(cos)[:5]
    print(f"[{label}] worst tokens by cosine: {[(int(i), round(float(cos[i]), 6)) for i in worst]}")


if __name__ == "__main__":
    main()
