#!/usr/bin/env python3
"""Deterministic synthetic test images for the Phase 5 tower gate.

Pure stdlib (zlib PNG writer, filter type 0 per row) so the bytes are
reproducible anywhere. Sizes are multiples of 32 in both axes and the
pixel counts sit inside the reference's default budget
[8192, 4194304], so the reference resize is the identity on both
implementations and the .rgb route feeds byte-identical pixels.

Outputs (into the given directory):
  checker-256x192.png / .rgb  — 16px checkerboard (patch-aligned),
      with a red 32x32 block at (64,64) and a green one at (160,96)
      to break symmetry.
  gradient-320x256.png / .rgb — R ramps with x, G ramps with y,
      B ramps with x+y.
"""
import struct
import sys
import zlib


def png_bytes(rgb: bytes, w: int, h: int) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8-bit RGB
    raw = bytearray()
    stride = w * 3
    for y in range(h):
        raw.append(0)  # filter: none
        raw += rgb[y * stride:(y + 1) * stride]
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )


def checker(w: int, h: int) -> bytes:
    px = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * 3
            if 64 <= x < 96 and 64 <= y < 96:
                px[i:i + 3] = (255, 0, 0)
            elif 160 <= x < 192 and 96 <= y < 128:
                px[i:i + 3] = (0, 255, 0)
            else:
                v = 255 if ((x // 16) + (y // 16)) % 2 == 0 else 0
                px[i:i + 3] = (v, v, v)
    return bytes(px)


def gradient(w: int, h: int) -> bytes:
    px = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * 3
            px[i] = x * 255 // (w - 1)
            px[i + 1] = y * 255 // (h - 1)
            px[i + 2] = (x + y) * 255 // (w + h - 2)
    return bytes(px)


def main() -> None:
    outdir = sys.argv[1]
    cases = [("checker-256x192", 256, 192, checker), ("gradient-320x256", 320, 256, gradient)]
    for name, w, h, fn in cases:
        rgb = fn(w, h)
        with open(f"{outdir}/{name}.rgb", "wb") as f:
            f.write(rgb)
        with open(f"{outdir}/{name}.png", "wb") as f:
            f.write(png_bytes(rgb, w, h))
        print(f"{name}: {w}x{h} ({w * h} px)")


if __name__ == "__main__":
    main()
