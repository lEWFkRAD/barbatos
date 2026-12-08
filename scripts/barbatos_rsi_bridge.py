#!/usr/bin/env python3
"""Barbatos Surgical MoE RSI Bridge — CLI & Library.

Converts PyTorch specialist MoE expert-delta dictionaries (e.g. from RSI-v6/v7/v8
`run_rsi_v8_tir_kernel.py`), raw FP32 expert matrices, or `.basalt` (`BASALTMF` v2)
experts directly into Barbatos's single-file `BARBRSI1` binary bundle format, and
optionally live-mounts them onto a running Barbatos server (`POST /v1/rsi/overlays/load`),
runs Shadow A/B comparisons (`X-Barbatos-Overlay: <tag>` vs base), and promotes or rolls
back with zero restart.

Exact `BARBRSI1` binary layout (mirrors `crates/barbatos-rsi/src/bundle.rs`):
  Header (little-endian):
    magic:       8 bytes  b"BARBRSI1"
    version:     u32      1
    flags:       u32      0
    tag_len:     u32      UTF-8 tag byte length (1..=4096, cannot be "base")
    meta_len:    u32      UTF-8 JSON metadata byte length (0..=16 MiB)
    num_patches: u32      Number of expert patch records (0..=3072)
    tag:         [u8; tag_len]
    metadata:    [u8; meta_len]
  Repeated `num_patches` times:
    layer:       u16      0..24
    expert:      u16      0..128
    format:      u8       1=Nvfp4 (4,478,992 B, L0..19),
                          2=Q8_0  (8,460,288 B, L20..23),
                          3=F32   (31,850,496 B, [gate|up|down] LE f32)
    reserved:    [u8; 3]  [0, 0, 0]
    byte_len:    u64      Exact payload length in bytes
    payload:     [u8; byte_len]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Inkling-2-Mini & BARBRSI1 Binary Format Constants
# (must stay byte-for-byte consistent with crates/barbatos-rsi/src/{bundle,quant}.rs)
# ---------------------------------------------------------------------------

BARBATOS_RSI_MAGIC = b"BARBRSI1"
BARBATOS_RSI_VERSION = 1

NUM_LAYERS = 24
EXPERTS_PER_LAYER = 128
NVFP4_LAYER_END = 20  # Layers 0..=19 are NVFP4; layers 20..=23 are Q8_0.
N_EMBD = 2304
N_FF_EXP = 1152

EXPERT_MATRIX_ELEMS = N_FF_EXP * N_EMBD  # 2,654,208
EXPERT_TOTAL_ELEMS = 3 * EXPERT_MATRIX_ELEMS  # 7,962,624

FMT_NVFP4 = 1
FMT_Q8_0 = 2
FMT_F32 = 3

FMT_NAMES = {
    FMT_NVFP4: "nvfp4",
    FMT_Q8_0: "q8_0",
    FMT_F32: "f32",
}
NAME_TO_FMT = {v: k for k, v in FMT_NAMES.items()}

NVFP4_BLOCK_BYTES = 36
NVFP4_TAIL_BYTES = 16
NVFP4_MATRIX_BYTES = (EXPERT_MATRIX_ELEMS // 64) * NVFP4_BLOCK_BYTES  # 1,492,992
NVFP4_EXPERT_BLOB_BYTES = 3 * NVFP4_MATRIX_BYTES + NVFP4_TAIL_BYTES  # 4,478,992

Q8_0_BLOCK_BYTES = 34
Q8_0_MATRIX_BYTES = (EXPERT_MATRIX_ELEMS // 32) * Q8_0_BLOCK_BYTES  # 2,820,096
Q8_0_EXPERT_BLOB_BYTES = 3 * Q8_0_MATRIX_BYTES  # 8,460,288

F32_MATRIX_BYTES = EXPERT_MATRIX_ELEMS * 4  # 10,616,832
F32_EXPERT_BLOB_BYTES = EXPERT_TOTAL_ELEMS * 4  # 31,850,496

EXPECTED_BLOB_BYTES = {
    FMT_NVFP4: NVFP4_EXPERT_BLOB_BYTES,
    FMT_Q8_0: Q8_0_EXPERT_BLOB_BYTES,
    FMT_F32: F32_EXPERT_BLOB_BYTES,
}

BASALT_TYPE_Q8_0 = 8
BASALT_TYPE_NVFP4 = 40

DEFAULT_TOKEN_FILE = Path.home() / "model-tests/basalt-inkling-20261121/.tir_kernel_token"
DEFAULT_AB_PROMPTS = [
    "What is 17 * 23? Answer with just the integer.",
    "Write a one-line Python expression to reverse a list `xs`.",
]

HEADER_STRUCT = struct.Struct("<8sIIIII")
RECORD_STRUCT = struct.Struct("<HHB3xQ")


def target_format_for_layer(layer: int) -> int:
    """Return the native quantized format code for an Inkling-2 physical layer."""
    if not (0 <= layer < NUM_LAYERS):
        raise ValueError(f"layer {layer} out of range 0..{NUM_LAYERS}")
    return FMT_NVFP4 if layer < NVFP4_LAYER_END else FMT_Q8_0


# ---------------------------------------------------------------------------
# Core Data Structures & BARBRSI1 Binary Codec (stdlib-only)
# ---------------------------------------------------------------------------


@dataclass
class ExpertPatch:
    layer: int
    expert: int
    fmt: int
    payload: bytes

    def validate(self, *, check_exact_bytes: bool = True) -> None:
        if not (0 <= self.layer < NUM_LAYERS):
            raise ValueError(f"patch layer {self.layer} out of range 0..{NUM_LAYERS}")
        if not (0 <= self.expert < EXPERTS_PER_LAYER):
            raise ValueError(f"patch expert {self.expert} out of range 0..{EXPERTS_PER_LAYER}")
        if self.fmt not in EXPECTED_BLOB_BYTES:
            raise ValueError(f"unknown BARBRSI1 expert format code: {self.fmt}")
        expected_quant = target_format_for_layer(self.layer)
        if self.fmt != FMT_F32 and self.fmt != expected_quant:
            raise ValueError(
                f"layer {self.layer} expert {self.expert} requires {FMT_NAMES[expected_quant]} "
                f"(or f32), got {FMT_NAMES[self.fmt]}"
            )
        if check_exact_bytes:
            expected = EXPECTED_BLOB_BYTES[self.fmt]
            if len(self.payload) != expected:
                raise ValueError(
                    f"layer {self.layer} expert {self.expert} ({FMT_NAMES[self.fmt]}) "
                    f"expected {expected} bytes, got {len(self.payload)}"
                )
        elif not self.payload:
            raise ValueError(f"layer {self.layer} expert {self.expert} has empty payload")


@dataclass
class DeltaBundle:
    tag: str
    patches: list[ExpertPatch] = field(default_factory=list)
    metadata: dict[str, Any] | None = None

    def validate(self, *, check_exact_bytes: bool = True) -> None:
        if not self.tag or not self.tag.strip():
            raise ValueError("DeltaBundle tag must not be empty")
        if self.tag == "base":
            raise ValueError("DeltaBundle tag 'base' is reserved for OverlayId(0)")
        tag_bytes = self.tag.encode("utf-8")
        if len(tag_bytes) > 4096:
            raise ValueError(f"DeltaBundle tag exceeds 4096 bytes ({len(tag_bytes)})")
        if len(self.patches) > NUM_LAYERS * EXPERTS_PER_LAYER:
            raise ValueError(f"too many patches ({len(self.patches)})")
        seen: set[tuple[int, int]] = set()
        for patch in self.patches:
            patch.validate(check_exact_bytes=check_exact_bytes)
            key = (patch.layer, patch.expert)
            if key in seen:
                raise ValueError(
                    f"duplicate expert patch for (layer={patch.layer}, expert={patch.expert}) "
                    f"in bundle '{self.tag}'"
                )
            seen.add(key)

    def write_stream(self, out: BinaryIO, *, check_exact_bytes: bool = True) -> int:
        self.validate(check_exact_bytes=check_exact_bytes)
        tag_bytes = self.tag.encode("utf-8")
        meta_bytes = (
            json.dumps(self.metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if self.metadata is not None
            else b""
        )
        if len(meta_bytes) > 16 * 1024 * 1024:
            raise ValueError(f"metadata JSON exceeds 16 MiB ({len(meta_bytes)} bytes)")

        written = 0
        hdr = HEADER_STRUCT.pack(
            BARBATOS_RSI_MAGIC,
            BARBATOS_RSI_VERSION,
            0,  # flags
            len(tag_bytes),
            len(meta_bytes),
            len(self.patches),
        )
        out.write(hdr)
        out.write(tag_bytes)
        out.write(meta_bytes)
        written += len(hdr) + len(tag_bytes) + len(meta_bytes)

        for patch in self.patches:
            rec_hdr = RECORD_STRUCT.pack(patch.layer, patch.expert, patch.fmt, len(patch.payload))
            out.write(rec_hdr)
            out.write(patch.payload)
            written += len(rec_hdr) + len(patch.payload)
        return written

    def save(self, path: str | Path, *, check_exact_bytes: bool = True) -> int:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
        try:
            with open(tmp_path, "wb") as f:
                nbytes = self.write_stream(f, check_exact_bytes=check_exact_bytes)
            os.replace(tmp_path, out_path)
            return nbytes
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def to_bytes(self, *, check_exact_bytes: bool = True) -> bytes:
        buf = io.BytesIO()
        self.write_stream(buf, check_exact_bytes=check_exact_bytes)
        return buf.getvalue()

    @classmethod
    def read_stream(cls, inp: BinaryIO, *, check_exact_bytes: bool = True) -> "DeltaBundle":
        raw_hdr = inp.read(HEADER_STRUCT.size)
        if len(raw_hdr) != HEADER_STRUCT.size:
            raise ValueError(f"truncated BARBRSI1 header: got {len(raw_hdr)} bytes")
        magic, version, flags, tag_len, meta_len, num_patches = HEADER_STRUCT.unpack(raw_hdr)
        if magic != BARBATOS_RSI_MAGIC:
            raise ValueError(f"invalid BARBRSI1 magic: expected {BARBATOS_RSI_MAGIC!r}, got {magic!r}")
        if version != BARBATOS_RSI_VERSION:
            raise ValueError(f"unsupported BARBRSI1 version {version} (expected {BARBATOS_RSI_VERSION})")
        if flags != 0:
            raise ValueError(f"unsupported BARBRSI1 flags 0x{flags:08X}")
        if not (1 <= tag_len <= 4096):
            raise ValueError(f"invalid BARBRSI1 tag_len {tag_len}")
        if meta_len > 16 * 1024 * 1024:
            raise ValueError(f"BARBRSI1 meta_len too large: {meta_len}")
        if num_patches > NUM_LAYERS * EXPERTS_PER_LAYER:
            raise ValueError(f"BARBRSI1 num_patches {num_patches} exceeds total experts")

        tag_bytes = inp.read(tag_len)
        if len(tag_bytes) != tag_len:
            raise ValueError("truncated BARBRSI1 tag")
        tag = tag_bytes.decode("utf-8")

        metadata: dict[str, Any] | None = None
        if meta_len > 0:
            meta_bytes = inp.read(meta_len)
            if len(meta_bytes) != meta_len:
                raise ValueError("truncated BARBRSI1 metadata")
            metadata = json.loads(meta_bytes.decode("utf-8"))

        patches: list[ExpertPatch] = []
        for idx in range(num_patches):
            rec_raw = inp.read(RECORD_STRUCT.size)
            if len(rec_raw) != RECORD_STRUCT.size:
                raise ValueError(f"truncated header for patch {idx}")
            # Also explicitly verify the 3 reserved bytes are zero.
            if rec_raw[5:8] != b"\x00\x00\x00":
                raise ValueError(f"non-zero reserved bytes in patch {idx}: {rec_raw[5:8]!r}")
            layer, expert, fmt, byte_len = RECORD_STRUCT.unpack(rec_raw)
            if fmt not in EXPECTED_BLOB_BYTES:
                raise ValueError(f"unknown BARBRSI1 expert format code: {fmt}")
            if check_exact_bytes:
                expected = EXPECTED_BLOB_BYTES[fmt]
                if byte_len != expected:
                    raise ValueError(
                        f"patch {idx} (L{layer} E{expert} {FMT_NAMES[fmt]}) "
                        f"byte_len {byte_len} != expected {expected}"
                    )
            elif byte_len > 64 * 1024 * 1024:
                raise ValueError(f"patch {idx} byte_len {byte_len} exceeds 64 MiB limit")
            payload = inp.read(byte_len)
            if len(payload) != byte_len:
                raise ValueError(
                    f"truncated payload for patch {idx} (L{layer} E{expert}): "
                    f"expected {byte_len}, got {len(payload)}"
                )
            patches.append(ExpertPatch(layer=layer, expert=expert, fmt=fmt, payload=payload))

        trailing = inp.read(1)
        if trailing:
            raise ValueError("unexpected trailing bytes after final BARBRSI1 patch record")

        bundle = cls(tag=tag, patches=patches, metadata=metadata)
        bundle.validate(check_exact_bytes=check_exact_bytes)
        return bundle

    @classmethod
    def load(cls, path: str | Path, *, check_exact_bytes: bool = True) -> "DeltaBundle":
        with open(path, "rb") as f:
            return cls.read_stream(f, check_exact_bytes=check_exact_bytes)

    @classmethod
    def from_bytes(cls, data: bytes, *, check_exact_bytes: bool = True) -> "DeltaBundle":
        return cls.read_stream(io.BytesIO(data), check_exact_bytes=check_exact_bytes)


# ---------------------------------------------------------------------------
# Pure-Numpy Inkling-2 NVFP4 & Q8_0 Quantizer / Dequantizer
# (exact match to crates/barbatos-rsi/src/quant.rs & basalt_patch.py)
# ---------------------------------------------------------------------------


def _require_numpy():
    try:
        import numpy as np  # type: ignore

        return np
    except ImportError as exc:
        raise RuntimeError(
            "numpy is required for NVFP4/Q8_0 quantization and FP32 tensor packing"
        ) from exc


def _build_ue4m3_table(np):
    lut = np.zeros(128, dtype=np.float32)
    for c in range(1, 127):
        e = (c >> 3) & 0xF
        m = c & 0x7
        if e == 0:
            lut[c] = float(m) / 512.0
        else:
            lut[c] = (1.0 + float(m) * 0.125) * (2.0 ** (e - 7))
    lut[127] = 0.0
    # Mirror to 128..255 because bit 7 is ignored (unsigned UE4M3)
    full = np.concatenate([lut, lut])
    return full


def decode_q8_0_matrix(raw: bytes, rows: int, cols: int):
    np = _require_numpy()
    nb = (rows * cols) // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    d = np.ascontiguousarray(arr[:, :2]).view("<f2").reshape(nb, 1).astype(np.float32)
    q = arr[:, 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(rows, cols)


def encode_q8_0_matrix(mat) -> bytes:
    np = _require_numpy()
    flat = np.ascontiguousarray(mat, dtype=np.float32).reshape(-1)
    if flat.size % 32 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got {flat.size}")
    nb = flat.size // 32
    blocks = flat.reshape(nb, 32)
    amax = np.abs(blocks).max(axis=1)
    scales = (amax / np.float32(127.0)).astype(np.float32)
    scales_f16 = scales.astype("<f2")
    scales_eff = scales_f16.astype(np.float32)
    inv = np.where(scales_eff > 0.0, np.float32(1.0) / np.where(scales_eff > 0.0, scales_eff, np.float32(1.0)), np.float32(0.0))
    q = np.clip(np.rint(blocks * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, :2] = scales_f16.view(np.uint8).reshape(nb, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def decode_nvfp4_matrix(raw: bytes, rows: int, cols: int, tensor_scale: float):
    np = _require_numpy()
    e4m3_tbl = _build_ue4m3_table(np)
    e2m1_tbl = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    nb = cols // 64
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 36)
    sc = e4m3_tbl[blk[:, :, :4]]
    cd = blk[:, :, 4:].reshape(rows, nb, 4, 8)
    vals = np.empty((rows, nb, 4, 16), dtype=np.float32)
    vals[..., :8] = e2m1_tbl[cd & 15]
    vals[..., 8:] = e2m1_tbl[cd >> 4]
    return (vals * sc[..., None] * np.float32(tensor_scale)).reshape(rows, cols)


def encode_nvfp4_matrix(mat, tensor_scale: float) -> bytes:
    np = _require_numpy()
    e4m3_tbl = _build_ue4m3_table(np)
    pos_e4m3 = e4m3_tbl[:127].astype(np.float32)
    pos_mids = 0.5 * (pos_e4m3[:-1] + pos_e4m3[1:])
    e2m1_mids = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

    rows, cols = mat.shape
    if cols % 64 != 0:
        raise ValueError(f"NVFP4 requires cols % 64 == 0, got {cols}")
    nb = cols // 64
    ts = float(tensor_scale)
    if not (np.isfinite(ts) and ts > 0.0):
        ts = 1e-12

    x = np.ascontiguousarray(mat, dtype=np.float32).reshape(rows, nb, 4, 16)
    amax16 = np.abs(x).max(axis=-1)
    raw_sc = amax16 / np.float32(6.0 * ts)
    sc_idx = np.searchsorted(pos_mids, raw_sc).astype(np.uint8)
    sc_val = pos_e4m3[sc_idx]

    denom = sc_val * np.float32(ts)
    safe_denom = np.where(denom > 0.0, denom, np.float32(1.0))
    scaled = np.where(denom[..., None] > 0.0, x / safe_denom[..., None], np.float32(0.0))

    sign_bit = (scaled < 0.0).astype(np.uint8) << 3
    mag_code = np.searchsorted(e2m1_mids, np.abs(scaled)).astype(np.uint8)
    codes = sign_bit | mag_code

    out = np.empty((rows, nb, 36), dtype=np.uint8)
    out[:, :, :4] = sc_idx
    out[:, :, 4:] = (codes[..., :8] | (codes[..., 8:] << 4)).reshape(rows, nb, 32)
    return out.tobytes()


def decode_expert_blob(raw: bytes, fmt: int):
    """Decode one Inkling-2 expert blob (NVFP4, Q8_0, or F32) -> (gate, up, down) FP32 arrays."""
    np = _require_numpy()
    h, ff = N_EMBD, N_FF_EXP
    if fmt == FMT_F32:
        if len(raw) != F32_EXPERT_BLOB_BYTES:
            raise ValueError(f"F32 blob size {len(raw)} != {F32_EXPERT_BLOB_BYTES}")
        arr = np.frombuffer(raw, dtype="<f4")
        gate = arr[:EXPERT_MATRIX_ELEMS].reshape(ff, h).copy()
        up = arr[EXPERT_MATRIX_ELEMS : 2 * EXPERT_MATRIX_ELEMS].reshape(ff, h).copy()
        down = arr[2 * EXPERT_MATRIX_ELEMS :].reshape(h, ff).copy()
        return gate, up, down
    if fmt == FMT_Q8_0:
        if len(raw) != Q8_0_EXPERT_BLOB_BYTES:
            raise ValueError(f"Q8_0 blob size {len(raw)} != {Q8_0_EXPERT_BLOB_BYTES}")
        m = Q8_0_MATRIX_BYTES
        gate = decode_q8_0_matrix(raw[:m], ff, h)
        up = decode_q8_0_matrix(raw[m : 2 * m], ff, h)
        down = decode_q8_0_matrix(raw[2 * m : 3 * m], h, ff)
        return gate, up, down
    if fmt == FMT_NVFP4:
        if len(raw) != NVFP4_EXPERT_BLOB_BYTES:
            raise ValueError(f"NVFP4 blob size {len(raw)} != {NVFP4_EXPERT_BLOB_BYTES}")
        m = NVFP4_MATRIX_BYTES
        tail = np.frombuffer(raw[-16:], dtype="<f4")
        gate = decode_nvfp4_matrix(raw[:m], ff, h, float(tail[0]))
        up = decode_nvfp4_matrix(raw[m : 2 * m], ff, h, float(tail[1]))
        down = decode_nvfp4_matrix(raw[2 * m : 3 * m], h, ff, float(tail[2]))
        return gate, up, down
    raise ValueError(f"unsupported expert format code: {fmt}")


def encode_expert_blob(gate, up, down, fmt: int) -> bytes:
    """Encode (gate[1152,2304], up[1152,2304], down[2304,1152]) FP32 -> BARBRSI1 payload."""
    np = _require_numpy()
    gate_f = np.ascontiguousarray(gate, dtype="<f4")
    up_f = np.ascontiguousarray(up, dtype="<f4")
    down_f = np.ascontiguousarray(down, dtype="<f4")
    if gate_f.shape != (N_FF_EXP, N_EMBD):
        raise ValueError(f"gate shape {gate_f.shape} != {(N_FF_EXP, N_EMBD)}")
    if up_f.shape != (N_FF_EXP, N_EMBD):
        raise ValueError(f"up shape {up_f.shape} != {(N_FF_EXP, N_EMBD)}")
    if down_f.shape != (N_EMBD, N_FF_EXP):
        raise ValueError(f"down shape {down_f.shape} != {(N_EMBD, N_FF_EXP)}")
    if not (np.isfinite(gate_f).all() and np.isfinite(up_f).all() and np.isfinite(down_f).all()):
        raise ValueError("non-finite values in expert weight matrices")

    if fmt == FMT_F32:
        return gate_f.tobytes() + up_f.tobytes() + down_f.tobytes()
    if fmt == FMT_Q8_0:
        return encode_q8_0_matrix(gate_f) + encode_q8_0_matrix(up_f) + encode_q8_0_matrix(down_f)
    if fmt == FMT_NVFP4:
        denom = 448.0 * 6.0
        s_gate = max(1e-12, float(np.abs(gate_f).max()) / denom)
        s_up = max(1e-12, float(np.abs(up_f).max()) / denom)
        s_down = max(1e-12, float(np.abs(down_f).max()) / denom)
        tail = np.array([s_gate, s_up, s_down, 0.0], dtype="<f4").tobytes()
        return (
            encode_nvfp4_matrix(gate_f, s_gate)
            + encode_nvfp4_matrix(up_f, s_up)
            + encode_nvfp4_matrix(down_f, s_down)
            + tail
        )
    raise ValueError(f"unsupported expert format code: {fmt}")


# ---------------------------------------------------------------------------
# BASALTMF v2 (.basalt) Zero-Copy Expert Extractor
# ---------------------------------------------------------------------------


class BasaltExpertReader:
    """Lightweight read-only accessor for expert blobs inside a `.basalt` (`BASALTMF` v2) pack."""

    def __init__(self, path: str | Path, *, max_experts: int = 256) -> None:
        self.path = Path(path)
        self.max_experts = max_experts
        self.sections: dict[str, tuple[int, int]] = {}
        self.layout: dict[int, tuple[int, int, int, int]] = {}
        self._parse_header()

    def _parse_header(self) -> None:
        with open(self.path, "rb") as f:
            hdr = f.read(64)
            if len(hdr) < 24:
                raise ValueError(f"truncated .basalt header in {self.path}")
            magic, _ver, nsec, _ = struct.unpack("<8sIIQ", hdr[:24])
            if not magic.startswith(b"BASALTMF"):
                raise ValueError(f"invalid .basalt magic {magic!r} in {self.path}")
            for _ in range(nsec):
                ent = f.read(128)
                if len(ent) != 128:
                    raise ValueError(f"truncated section table entry in {self.path}")
                name = ent[:64].split(b"\0", 1)[0].decode("utf-8", errors="replace")
                off, sz = struct.unpack("<QQ", ent[64:80])
                self.sections[name] = (off, sz)

            if "experts.layout" not in self.sections or "experts" not in self.sections:
                raise ValueError(f"{self.path} missing 'experts' or 'experts.layout' section")
            l_off, l_sz = self.sections["experts.layout"]
            f.seek(l_off)
            layout_text = f.read(l_sz).decode("utf-8")
            for line in layout_text.splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                layer, gu_ty, d_ty, layer_off, blob_bytes = map(int, s.split())
                self.layout[layer] = (gu_ty, d_ty, layer_off, blob_bytes)

    def read_expert(self, layer: int, expert: int) -> tuple[int, bytes]:
        """Return `(barbatos_fmt_code, raw_bytes)` for `(layer, expert)`."""
        if layer not in self.layout:
            raise KeyError(f"layer {layer} not present in {self.path} experts.layout")
        if not (0 <= expert < self.max_experts):
            raise ValueError(f"expert {expert} out of range 0..{self.max_experts}")
        gu_ty, d_ty, layer_off, blob_bytes = self.layout[layer]
        if gu_ty != d_ty:
            raise ValueError(f"layer {layer}: mixed gu_type={gu_ty} vs d_type={d_ty} unsupported")
        if gu_ty == BASALT_TYPE_NVFP4:
            fmt = FMT_NVFP4
        elif gu_ty == BASALT_TYPE_Q8_0:
            fmt = FMT_Q8_0
        else:
            raise ValueError(f"layer {layer}: unsupported Basalt expert quant type {gu_ty}")
        exp_sec_off, _ = self.sections["experts"]
        with open(self.path, "rb") as f:
            f.seek(exp_sec_off + layer_off + expert * blob_bytes)
            blob = f.read(blob_bytes)
        if len(blob) != blob_bytes:
            raise EOFError(f"truncated expert blob L{layer}E{expert} in {self.path}")
        return fmt, blob


# ---------------------------------------------------------------------------
# Converters: PyTorch .pt Deltas, Raw FP32 Directories, and .basalt Extracts
# ---------------------------------------------------------------------------


def parse_layer_expert_key(raw_key: Any) -> tuple[int, int]:
    """Normalize `(layer, expert)` keys from PyTorch dicts or CLI strings (`6:0`, `L6E0`, `6,0`)."""
    if isinstance(raw_key, (tuple, list)) and len(raw_key) == 2:
        return int(raw_key[0]), int(raw_key[1])
    if isinstance(raw_key, str):
        s = raw_key.strip()
        m = re.match(r"^[Ll]?(\d+)\s*[,:_./\s-]+\s*[Ee]?(\d+)$", s)
        if m:
            return int(m.group(1)), int(m.group(2))
        m2 = re.match(r"^[Ll](\d+)[Ee](\d+)$", s)
        if m2:
            return int(m2.group(1)), int(m2.group(2))
    raise ValueError(f"cannot parse (layer, expert) key from {raw_key!r}")


def _to_numpy_f32(tensor_like: Any):
    np = _require_numpy()
    if hasattr(tensor_like, "detach"):
        return tensor_like.detach().float().cpu().numpy()
    return np.asarray(tensor_like, dtype=np.float32)


def _extract_gate_up_down(entry: Mapping[str, Any]):
    """Extract optional `(gate, up, down)` FP32 numpy arrays from a PyTorch expert dict entry."""
    gate = up = down = None
    if "gate_up" in entry and entry["gate_up"] is not None:
        gu = _to_numpy_f32(entry["gate_up"])
        if gu.shape != (2 * N_FF_EXP, N_EMBD):
            raise ValueError(f"expected gate_up shape {(2 * N_FF_EXP, N_EMBD)}, got {gu.shape}")
        gate = gu[:N_FF_EXP]
        up = gu[N_FF_EXP:]
    else:
        for k in ("gate", "gate_proj", "w1"):
            if k in entry and entry[k] is not None:
                gate = _to_numpy_f32(entry[k])
                break
        for k in ("up", "up_proj", "w3"):
            if k in entry and entry[k] is not None:
                up = _to_numpy_f32(entry[k])
                break
    for k in ("down", "down_proj", "w2"):
        if k in entry and entry[k] is not None:
            down = _to_numpy_f32(entry[k])
            break
    return gate, up, down


def convert_pt_deltas(
    pt_path: str | Path,
    *,
    tag: str,
    base_basalt: str | Path | None = None,
    scale: float = 1.0,
    absolute: bool = False,
    output_format: str = "auto",
    metadata: dict[str, Any] | None = None,
) -> DeltaBundle:
    """Convert a PyTorch `.pt` specialist expert-delta dict into a `DeltaBundle`.

    Supports RSI-v6/v7/v8 `{(layer, expert): {"gate_up": [2304,2304], "down": [2304,1152]}}`
    as well as separate `{"gate", "up", "down"}` dicts.
    When `base_basalt` is provided and `absolute=False`, decodes each targeted base expert
    from `.basalt`, adds `scale * delta`, and re-encodes to `output_format`.
    """
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to read .pt files (hint: use --from-basalt, --raw-f32-dir, or --self-test)"
        ) from exc

    np = _require_numpy()
    raw = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    if not isinstance(raw, Mapping):
        raise ValueError(f"expected dict in {pt_path}, got {type(raw).__name__}")
    # Support nested {"expert_deltas": {...}} wrappers if present.
    if "expert_deltas" in raw and isinstance(raw["expert_deltas"], Mapping):
        raw = raw["expert_deltas"]

    reader = BasaltExpertReader(base_basalt) if (base_basalt and not absolute) else None
    patches: list[ExpertPatch] = []

    for raw_key, entry in raw.items():
        layer, expert = parse_layer_expert_key(raw_key)
        if not isinstance(entry, Mapping):
            raise ValueError(f"entry for L{layer}E{expert} must be a dict, got {type(entry).__name__}")
        d_gate, d_up, d_down = _extract_gate_up_down(entry)

        if reader is not None:
            base_fmt, base_blob = reader.read_expert(layer, expert)
            is_zero = (
                (d_gate is None or float(np.abs(d_gate).max()) == 0.0)
                and (d_up is None or float(np.abs(d_up).max()) == 0.0)
                and (d_down is None or float(np.abs(d_down).max()) == 0.0)
            )
            want_fmt = _resolve_output_format(output_format, layer)
            if is_zero and want_fmt == base_fmt:
                patches.append(ExpertPatch(layer=layer, expert=expert, fmt=base_fmt, payload=base_blob))
                continue
            gate, up, down = decode_expert_blob(base_blob, base_fmt)
            if d_gate is not None:
                gate = gate + np.float32(scale) * d_gate
            if d_up is not None:
                up = up + np.float32(scale) * d_up
            if d_down is not None:
                down = down + np.float32(scale) * d_down
        else:
            if d_gate is None or d_up is None or d_down is None:
                raise ValueError(
                    f"L{layer}E{expert} is missing gate/up/down tensors and --base-basalt was not provided"
                )
            gate = np.float32(scale) * d_gate
            up = np.float32(scale) * d_up
            down = np.float32(scale) * d_down
            want_fmt = _resolve_output_format(output_format, layer)

        payload = encode_expert_blob(gate, up, down, want_fmt)
        patches.append(ExpertPatch(layer=layer, expert=expert, fmt=want_fmt, payload=payload))

    patches.sort(key=lambda p: (p.layer, p.expert))
    meta = dict(metadata or {})
    meta.setdefault("source", str(Path(pt_path).name))
    meta.setdefault("scale", float(scale))
    meta.setdefault("mode", "absolute" if (absolute or reader is None) else "basalt_delta")
    bundle = DeltaBundle(tag=tag, patches=patches, metadata=meta)
    bundle.validate(check_exact_bytes=True)
    return bundle


def convert_raw_f32_dir(
    raw_dir: str | Path,
    *,
    tag: str,
    output_format: str = "auto",
    metadata: dict[str, Any] | None = None,
) -> DeltaBundle:
    """Convert raw FP32 expert `.bin` files (`L06_E000_f32.bin` or `L06_E000_{gate,up,down}.bin`) to `DeltaBundle`."""
    d = Path(raw_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"raw FP32 directory not found: {d}")

    combined_re = re.compile(r"^[Ll](\d+)[_-]?[Ee](\d+)(?:[_-]?f32)?\.bin$")
    split_re = re.compile(r"^[Ll](\d+)[_-]?[Ee](\d+)[_-](gate|up|down)\.bin$")

    combined: dict[tuple[int, int], Path] = {}
    split_parts: dict[tuple[int, int], dict[str, Path]] = {}

    for p in sorted(d.iterdir()):
        if not p.is_file():
            continue
        m_sp = split_re.match(p.name)
        if m_sp:
            key = (int(m_sp.group(1)), int(m_sp.group(2)))
            split_parts.setdefault(key, {})[m_sp.group(3)] = p
            continue
        m_cb = combined_re.match(p.name)
        if m_cb:
            key = (int(m_cb.group(1)), int(m_cb.group(2)))
            combined[key] = p

    all_keys = sorted(set(combined.keys()) | set(split_parts.keys()))
    if not all_keys:
        raise ValueError(f"no L<layer>_E<expert>[_f32|_gate|_up|_down].bin files found in {d}")

    patches: list[ExpertPatch] = []
    for layer, expert in all_keys:
        want_fmt = _resolve_output_format(output_format, layer)
        if (layer, expert) in combined:
            raw_f32 = combined[(layer, expert)].read_bytes()
        else:
            parts = split_parts[(layer, expert)]
            for req_part in ("gate", "up", "down"):
                if req_part not in parts:
                    raise ValueError(f"L{layer}E{expert}: missing {req_part}.bin in {d}")
            raw_f32 = (
                parts["gate"].read_bytes()
                + parts["up"].read_bytes()
                + parts["down"].read_bytes()
            )
        if len(raw_f32) != F32_EXPERT_BLOB_BYTES:
            raise ValueError(
                f"L{layer}E{expert}: expected {F32_EXPERT_BLOB_BYTES} FP32 bytes, got {len(raw_f32)}"
            )
        if want_fmt == FMT_F32:
            payload = raw_f32
        else:
            gate, up, down = decode_expert_blob(raw_f32, FMT_F32)
            payload = encode_expert_blob(gate, up, down, want_fmt)
        patches.append(ExpertPatch(layer=layer, expert=expert, fmt=want_fmt, payload=payload))

    meta = dict(metadata or {})
    meta.setdefault("source", str(d))
    meta.setdefault("mode", "raw_f32_dir")
    bundle = DeltaBundle(tag=tag, patches=patches, metadata=meta)
    bundle.validate(check_exact_bytes=True)
    return bundle


def extract_basalt_experts(
    basalt_path: str | Path,
    experts: Iterable[tuple[int, int]],
    *,
    tag: str,
    output_format: str = "auto",
    metadata: dict[str, Any] | None = None,
) -> DeltaBundle:
    """Extract raw experts directly from a `.basalt` container into a `BARBRSI1` `DeltaBundle`."""
    reader = BasaltExpertReader(basalt_path)
    patches: list[ExpertPatch] = []
    for layer, expert in sorted(set(experts)):
        src_fmt, raw = reader.read_expert(layer, expert)
        want_fmt = _resolve_output_format(output_format, layer)
        if want_fmt == src_fmt:
            payload = raw
        else:
            gate, up, down = decode_expert_blob(raw, src_fmt)
            payload = encode_expert_blob(gate, up, down, want_fmt)
        patches.append(ExpertPatch(layer=layer, expert=expert, fmt=want_fmt, payload=payload))

    if not patches:
        raise ValueError("at least one (layer, expert) pair must be specified for --from-basalt")

    meta = dict(metadata or {})
    meta.setdefault("source", str(Path(basalt_path).name))
    meta.setdefault("mode", "basalt_extract")
    bundle = DeltaBundle(tag=tag, patches=patches, metadata=meta)
    bundle.validate(check_exact_bytes=True)
    return bundle


def _resolve_output_format(output_format: str, layer: int) -> int:
    key = output_format.strip().lower()
    if key == "auto":
        return target_format_for_layer(layer)
    if key == "f32":
        return FMT_F32
    if key == "nvfp4":
        if layer >= NVFP4_LAYER_END:
            raise ValueError(f"layer {layer} requires Q8_0 (or F32), cannot force NVFP4")
        return FMT_NVFP4
    if key == "q8_0":
        if layer < NVFP4_LAYER_END:
            raise ValueError(f"layer {layer} requires NVFP4 (or F32), cannot force Q8_0")
        return FMT_Q8_0
    raise ValueError(f"unsupported output format {output_format!r} (expected auto|f32|nvfp4|q8_0)")


# ---------------------------------------------------------------------------
# Live Barbatos Overlay HTTP Client (Mount / Shadow A/B / Promote / Rollback)
# ---------------------------------------------------------------------------


def read_kernel_token(token_file: str | Path | None) -> str | None:
    if token_file:
        p = Path(token_file).expanduser()
        if p.is_file():
            tok = p.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    env_tok = os.environ.get("BARBATOS_KERNEL_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if token_file is None and DEFAULT_TOKEN_FILE.is_file():
        tok = DEFAULT_TOKEN_FILE.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    return None


class BarbatosOverlayClient:
    """Zero-dependency HTTP client for Barbatos's `/v1/rsi/overlays/*` control plane."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if self.token:
            hdrs["X-Basalt-Kernel-Token"] = self.token
        if extra:
            hdrs.update(extra)
        return hdrs

    def _request_json(
        self,
        path: str,
        *,
        method: str = "GET",
        body: dict[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, dict[str, Any], float]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = self._headers(extra_headers)
        if data is not None:
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=hdrs,
            method=method,
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return resp.status, (json.loads(raw) if raw.strip() else {}), elapsed_ms
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {"raw": raw}
            return err.code, parsed, elapsed_ms

    def list_overlays(self) -> tuple[list[dict[str, Any]], float]:
        code, body, ms = self._request_json("/v1/rsi/overlays")
        if code != 200:
            raise RuntimeError(f"GET /v1/rsi/overlays failed ({code}): {body}")
        return list(body.get("overlays", [])), ms

    def load_overlay(self, bundle_path: str | Path) -> tuple[dict[str, Any], float]:
        abs_path = str(Path(bundle_path).expanduser().resolve())
        code, body, ms = self._request_json(
            "/v1/rsi/overlays/load",
            method="POST",
            body={"path": abs_path},
        )
        if code != 200 or not body.get("ok"):
            raise RuntimeError(f"POST /v1/rsi/overlays/load failed ({code}): {body}")
        return dict(body["overlay"]), ms

    def promote_overlay(self, overlay_id: int) -> tuple[dict[str, Any], float]:
        code, body, ms = self._request_json(
            f"/v1/rsi/overlays/{overlay_id}/promote",
            method="POST",
        )
        if code != 200 or not body.get("ok"):
            raise RuntimeError(f"POST /v1/rsi/overlays/{overlay_id}/promote failed ({code}): {body}")
        return body, ms

    def rollback_to_base(self) -> tuple[dict[str, Any], float]:
        code, body, ms = self._request_json("/v1/rsi/overlays/rollback", method="POST")
        if code != 200 or not body.get("ok"):
            raise RuntimeError(f"POST /v1/rsi/overlays/rollback failed ({code}): {body}")
        return body, ms

    def unload_overlay(self, overlay_id: int) -> tuple[dict[str, Any], float]:
        code, body, ms = self._request_json(
            f"/v1/rsi/overlays/{overlay_id}",
            method="DELETE",
        )
        if code != 200 or not body.get("ok"):
            raise RuntimeError(f"DELETE /v1/rsi/overlays/{overlay_id} failed ({code}): {body}")
        return body, ms

    def chat_completion(
        self,
        prompt: str,
        *,
        overlay_tag: str | None = None,
        max_tokens: int = 96,
        temperature: float = 0.0,
        reasoning_effort: str = "low",
        model: str = "inkling2-mini",
    ) -> dict[str, Any]:
        extra = {"X-Basalt-TIR": "off"}
        if overlay_tag:
            extra["X-Barbatos-Overlay"] = overlay_tag
        code, body, ms = self._request_json(
            "/v1/chat/completions",
            method="POST",
            extra_headers=extra,
            body={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "reasoning_effort": reasoning_effort,
            },
        )
        if code != 200:
            raise RuntimeError(f"POST /v1/chat/completions failed ({code}): {body}")
        msg = body["choices"][0]["message"]
        usage = body.get("usage", {})
        return {
            "content": (msg.get("content") or "").strip(),
            "reasoning": (msg.get("reasoning_content") or "").strip(),
            "elapsed_ms": round(ms, 2),
            "completion_tokens": usage.get("completion_tokens", 0),
            "decode_tps": usage.get("barbatos_decode_tps"),
        }

    def shadow_ab_compare(
        self,
        tag: str,
        prompts: Sequence[str],
        *,
        max_tokens: int = 96,
        temperature: float = 0.0,
        reasoning_effort: str = "low",
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for idx, prompt in enumerate(prompts):
            base_res = self.chat_completion(
                prompt,
                overlay_tag=None,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            )
            ov_res = self.chat_completion(
                prompt,
                overlay_tag=tag,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            )
            results.append(
                {
                    "index": idx,
                    "prompt": prompt,
                    "exact_match": base_res["content"] == ov_res["content"],
                    "base": base_res,
                    "overlay": ov_res,
                }
            )
        return results


# ---------------------------------------------------------------------------
# Self-Test (Works Without PyTorch — Validates Binary Layout Byte-for-Byte)
# ---------------------------------------------------------------------------


def run_self_test() -> int:
    """Validate BARBRSI1 binary serialization, parsing, and constraints without PyTorch."""
    t0 = time.perf_counter()
    tag = "selftest_v1_synthetic"
    meta = {"pipeline": "barbatos_rsi_bridge", "step": 42, "synthetic": True}

    # Build deterministic synthetic F32 (L6,E0), NVFP4 (L12,E42), and Q8_0 (L22,E7) payloads
    # purely with stdlib `bytes` multiplication (zero PyTorch required).
    f32_unit = struct.pack("<ffff", 0.125, -0.25, 0.5, -0.75)
    f32_payload = f32_unit * (F32_EXPERT_BLOB_BYTES // len(f32_unit))
    assert len(f32_payload) == F32_EXPERT_BLOB_BYTES

    nvfp4_body = (b"\x38\x38\x38\x38" + b"\x12\x34\x56\x78" * 8) * (
        (NVFP4_EXPERT_BLOB_BYTES - NVFP4_TAIL_BYTES) // NVFP4_BLOCK_BYTES
    )
    nvfp4_tail = struct.pack("<ffff", 1.0 / 2688.0, 1.0 / 2688.0, 1.0 / 2688.0, 0.0)
    nvfp4_payload = nvfp4_body + nvfp4_tail
    assert len(nvfp4_payload) == NVFP4_EXPERT_BLOB_BYTES

    q8_block = struct.pack("<H", 0x3C00) + bytes([1, 2, 3, 4] * 8)  # f16(1.0) + 32 i8
    q8_payload = q8_block * (Q8_0_EXPERT_BLOB_BYTES // Q8_0_BLOCK_BYTES)
    assert len(q8_payload) == Q8_0_EXPERT_BLOB_BYTES

    bundle = DeltaBundle(
        tag=tag,
        metadata=meta,
        patches=[
            ExpertPatch(layer=6, expert=0, fmt=FMT_F32, payload=f32_payload),
            ExpertPatch(layer=12, expert=42, fmt=FMT_NVFP4, payload=nvfp4_payload),
            ExpertPatch(layer=22, expert=7, fmt=FMT_Q8_0, payload=q8_payload),
        ],
    )

    with tempfile.TemporaryDirectory(prefix="barbatos-rsi-selftest-") as td:
        out_file = Path(td) / "synthetic.krsi"
        n_written = bundle.save(out_file)
        raw = out_file.read_bytes()
        assert len(raw) == n_written

        # 1. Byte-level header verification against crates/barbatos-rsi/src/bundle.rs
        magic, ver, flags, tag_len, meta_len, num_patches = HEADER_STRUCT.unpack_from(raw, 0)
        assert magic == b"BARBRSI1", f"bad magic {magic!r}"
        assert ver == 1, f"bad version {ver}"
        assert flags == 0, f"bad flags {flags}"
        assert num_patches == 3, f"bad num_patches {num_patches}"
        off = HEADER_STRUCT.size
        assert raw[off : off + tag_len].decode("utf-8") == tag
        off += tag_len
        parsed_meta = json.loads(raw[off : off + meta_len].decode("utf-8"))
        assert parsed_meta == meta
        off += meta_len

        expected_specs = [
            (6, 0, FMT_F32, F32_EXPERT_BLOB_BYTES),
            (12, 42, FMT_NVFP4, NVFP4_EXPERT_BLOB_BYTES),
            (22, 7, FMT_Q8_0, Q8_0_EXPERT_BLOB_BYTES),
        ]
        for exp_l, exp_e, exp_fmt, exp_len in expected_specs:
            l_val, e_val, f_val, blen = RECORD_STRUCT.unpack_from(raw, off)
            assert raw[off + 5 : off + 8] == b"\x00\x00\x00", "reserved bytes not zero"
            assert (l_val, e_val, f_val, blen) == (exp_l, exp_e, exp_fmt, exp_len)
            off += RECORD_STRUCT.size + blen
        assert off == len(raw), f"expected exact EOF {len(raw)}, stopped at {off}"

        # 2. Full round-trip parse check
        loaded = DeltaBundle.load(out_file, check_exact_bytes=True)
        assert loaded.tag == tag
        assert loaded.metadata == meta
        assert len(loaded.patches) == 3
        assert loaded.patches[0].payload[:16] == f32_payload[:16]
        assert loaded.patches[1].payload[-16:] == nvfp4_tail
        assert loaded.patches[2].payload[:34] == q8_block

    # 3. Negative constraint checks (must fail cleanly)
    neg_cases = [
        ("reserved_base_tag", DeltaBundle(tag="base", patches=[])),
        (
            "nvfp4_on_coda_layer",
            DeltaBundle(
                tag="bad_layer",
                patches=[ExpertPatch(layer=20, expert=0, fmt=FMT_NVFP4, payload=nvfp4_payload)],
            ),
        ),
        (
            "q8_on_nvfp4_layer",
            DeltaBundle(
                tag="bad_q8_layer",
                patches=[ExpertPatch(layer=6, expert=0, fmt=FMT_Q8_0, payload=q8_payload)],
            ),
        ),
        (
            "duplicate_patch",
            DeltaBundle(
                tag="dup_patch",
                patches=[
                    ExpertPatch(layer=6, expert=0, fmt=FMT_NVFP4, payload=nvfp4_payload),
                    ExpertPatch(layer=6, expert=0, fmt=FMT_NVFP4, payload=nvfp4_payload),
                ],
            ),
        ),
        (
            "truncated_payload",
            DeltaBundle(
                tag="short_payload",
                patches=[ExpertPatch(layer=6, expert=0, fmt=FMT_NVFP4, payload=b"\x00" * 1024)],
            ),
        ),
    ]
    for name, bad_bundle in neg_cases:
        try:
            bad_bundle.validate(check_exact_bytes=True)
        except ValueError:
            pass
        else:
            raise AssertionError(f"negative self-test case {name!r} unexpectedly passed")

    # 4. Optional numpy quantize/dequantize round-trip check if numpy is installed
    quant_status = "skipped (numpy not installed)"
    try:
        import numpy as np  # type: ignore

        rng = np.random.default_rng(1234)
        g = (rng.standard_normal((N_FF_EXP, N_EMBD)) * 0.05).astype(np.float32)
        u = (rng.standard_normal((N_FF_EXP, N_EMBD)) * 0.05).astype(np.float32)
        d = (rng.standard_normal((N_EMBD, N_FF_EXP)) * 0.05).astype(np.float32)

        nv_blob = encode_expert_blob(g, u, d, FMT_NVFP4)
        assert len(nv_blob) == NVFP4_EXPERT_BLOB_BYTES
        g2, u2, d2 = decode_expert_blob(nv_blob, FMT_NVFP4)
        nv_err = float(np.mean(np.abs(g - g2)))
        assert nv_err < 0.02, f"NVFP4 MAE too large: {nv_err}"

        q8_blob = encode_expert_blob(g, u, d, FMT_Q8_0)
        assert len(q8_blob) == Q8_0_EXPERT_BLOB_BYTES
        g3, u3, d3 = decode_expert_blob(q8_blob, FMT_Q8_0)
        q8_err = float(np.mean(np.abs(d - d3)))
        assert q8_err < 0.002, f"Q8_0 MAE too large: {q8_err}"
        quant_status = f"PASS (NVFP4 MAE={nv_err:.5f}, Q8_0 MAE={q8_err:.6f})"
    except ImportError:
        pass

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[SELF-TEST PASS] BARBRSI1 v{BARBATOS_RSI_VERSION} binary layout validated "
        f"(3 patches: F32={F32_EXPERT_BLOB_BYTES}B, NVFP4={NVFP4_EXPERT_BLOB_BYTES}B, "
        f"Q8_0={Q8_0_EXPERT_BLOB_BYTES}B, {len(neg_cases)} negative checks OK, "
        f"codec={quant_status}) in {elapsed_ms:.1f} ms"
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_metadata_arg(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(raw)


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Barbatos Surgical MoE RSI Bridge: pack BARBRSI1 bundles & live-mount overlays with zero restart."
    )
    src = ap.add_argument_group("Bundle input / inspection")
    src.add_argument("--self-test", action="store_true", help="Run standalone BARBRSI1 layout self-test (no PyTorch required)")
    src.add_argument("--inspect", type=Path, help="Inspect and validate an existing BARBRSI1 bundle file")
    src.add_argument("--pt", type=Path, help="PyTorch .pt expert-delta dictionary (e.g. rsi_v8_tir_step_exp.pt)")
    src.add_argument("--base-basalt", type=Path, help="Base .basalt pack to add PyTorch deltas onto before packing")
    src.add_argument("--scale", type=float, default=1.0, help="Delta scale factor for --pt (default: 1.0)")
    src.add_argument("--absolute", action="store_true", help="Treat --pt tensors as full replacement weights instead of deltas")
    src.add_argument("--raw-f32-dir", type=Path, help="Directory of L<l>_E<e>[_f32|_gate|_up|_down].bin FP32 files")
    src.add_argument("--from-basalt", type=Path, help="Extract selected experts directly from a .basalt container")
    src.add_argument(
        "--experts",
        type=str,
        default="",
        help="Comma-separated layer:expert list for --from-basalt (e.g. 6:0,6:1,22:7)",
    )
    src.add_argument("--bundle", type=Path, help="Use an already-built BARBRSI1 .krsi bundle for --push")

    out = ap.add_argument_group("Bundle output")
    out.add_argument("--out", type=Path, help="Output .krsi file path")
    out.add_argument("--tag", type=str, default=None, help="Overlay tag name (default: derived from input filename)")
    out.add_argument(
        "--format",
        choices=("auto", "f32", "nvfp4", "q8_0"),
        default="auto",
        help="Target patch format: auto (NVFP4 L0..19 / Q8_0 L20..23), f32, nvfp4, or q8_0",
    )
    out.add_argument("--meta-json", type=str, default=None, help="Optional JSON string or path for bundle metadata")

    live = ap.add_argument_group("Live Barbatos server control plane")
    live.add_argument("--push", type=str, default=None, help="Barbatos server URL (e.g. http://127.0.0.1:8012)")
    live.add_argument("--token-file", type=Path, default=None, help="Kernel HMAC token file (X-Basalt-Kernel-Token)")
    live.add_argument("--list-overlays", action="store_true", help="List currently mounted overlays on --push server")
    live.add_argument("--shadow-ab", action="store_true", help="Run Shadow A/B comparison (X-Barbatos-Overlay vs base)")
    live.add_argument("--ab-prompt", action="append", default=[], help="Prompt for --shadow-ab (repeatable)")
    live.add_argument("--ab-max-tokens", type=int, default=96, help="Max tokens per --shadow-ab probe")
    live.add_argument("--ab-reasoning-effort", default="low", help="Reasoning effort for --shadow-ab")
    live.add_argument("--promote", action="store_true", help="Promote mounted overlay to active default (zero restart)")
    live.add_argument("--rollback", action="store_true", help="Rollback active overlay to base OverlayId(0) (zero restart)")
    live.add_argument("--unload", action="store_true", help="Unload the mounted overlay after push/shadow-ab")
    live.add_argument("--timeout", type=float, default=60.0, help="HTTP request timeout in seconds")
    live.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.inspect:
        b = DeltaBundle.load(args.inspect, check_exact_bytes=True)
        summary = {
            "path": str(args.inspect.resolve()),
            "bytes": args.inspect.stat().st_size,
            "tag": b.tag,
            "metadata": b.metadata,
            "num_patches": len(b.patches),
            "patches": [
                {
                    "layer": p.layer,
                    "expert": p.expert,
                    "format": FMT_NAMES[p.fmt],
                    "bytes": len(p.payload),
                }
                for p in b.patches
            ],
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"BARBRSI1 v{BARBATOS_RSI_VERSION}: tag={b.tag!r}, patches={len(b.patches)}, "
                f"size={summary['bytes'] / (1024 * 1024):.2f} MiB"
            )
            if b.metadata:
                print(f"  metadata: {json.dumps(b.metadata, ensure_ascii=False)}")
            for p in b.patches:
                print(f"  - L{p.layer:02d} E{p.expert:03d}: {FMT_NAMES[p.fmt]:<5} ({len(p.payload):,} B)")
        return 0

    meta = _parse_metadata_arg(args.meta_json)
    bundle_path: Path | None = args.bundle
    bundle_obj: DeltaBundle | None = None
    tmp_dir_ctx: tempfile.TemporaryDirectory[str] | None = None

    try:
        # 1. Build bundle if a conversion input was provided
        if args.pt:
            tag = args.tag or f"{args.pt.stem}_s{int(round(args.scale * 10))}"
            bundle_obj = convert_pt_deltas(
                args.pt,
                tag=tag,
                base_basalt=args.base_basalt,
                scale=args.scale,
                absolute=args.absolute,
                output_format=args.format,
                metadata=meta,
            )
        elif args.raw_f32_dir:
            tag = args.tag or args.raw_f32_dir.name
            bundle_obj = convert_raw_f32_dir(
                args.raw_f32_dir,
                tag=tag,
                output_format=args.format,
                metadata=meta,
            )
        elif args.from_basalt:
            if not args.experts.strip():
                ap.error("--from-basalt requires --experts (e.g. --experts 6:0,6:1)")
            pairs = [parse_layer_expert_key(tok) for tok in args.experts.split(",") if tok.strip()]
            tag = args.tag or f"{args.from_basalt.stem}_extract"
            bundle_obj = extract_basalt_experts(
                args.from_basalt,
                pairs,
                tag=tag,
                output_format=args.format,
                metadata=meta,
            )

        report: dict[str, Any] = {}

        if bundle_obj is not None:
            if args.out:
                bundle_path = args.out
            elif args.push:
                tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="barbatos-rsi-push-")
                bundle_path = Path(tmp_dir_ctx.name) / f"{bundle_obj.tag}.krsi"
            else:
                ap.error("specify --out <file.krsi> or --push <url> when converting inputs")
            nbytes = bundle_obj.save(bundle_path)
            report["bundle"] = {
                "path": str(bundle_path.resolve()),
                "tag": bundle_obj.tag,
                "patches": len(bundle_obj.patches),
                "bytes": nbytes,
            }
            if not args.json:
                print(
                    f"[barbatos-rsi] Packed {len(bundle_obj.patches)} expert(s) -> {bundle_path} "
                    f"({nbytes / (1024 * 1024):.2f} MiB, tag={bundle_obj.tag!r})"
                )

        # 2. Live control-plane actions if --push was provided
        if args.push:
            token = read_kernel_token(args.token_file)
            client = BarbatosOverlayClient(args.push, token=token, timeout=args.timeout)

            if args.list_overlays and bundle_path is None and not args.rollback:
                ovs, ms = client.list_overlays()
                report["overlays"] = ovs
                if args.json:
                    print(json.dumps(report, indent=2))
                else:
                    print(f"[barbatos-rsi] Mounted overlays on {args.push} ({ms:.1f} ms):")
                    for ov in ovs:
                        flag = " [ACTIVE]" if ov.get("active_default") else ""
                        print(
                            f"  id={ov['id']} tag={ov['tag']!r} experts={ov['patched_experts']} "
                            f"vram={ov.get('vram_bytes', 0) / (1024 * 1024):.2f} MiB refs={ov.get('active_refs', 0)}{flag}"
                        )
                return 0

            mounted: dict[str, Any] | None = None
            if bundle_path is not None:
                ov_info, mount_ms = client.load_overlay(bundle_path)
                mounted = ov_info
                report["mount"] = {"overlay": ov_info, "elapsed_ms": round(mount_ms, 2)}
                if not args.json:
                    print(
                        f"[barbatos-rsi] Live-mounted overlay id={ov_info['id']} tag={ov_info['tag']!r} "
                        f"({ov_info['patched_experts']} experts, "
                        f"{ov_info.get('vram_bytes', 0) / (1024 * 1024):.2f} MiB VRAM) in {mount_ms:.1f} ms"
                    )

            if args.shadow_ab:
                ab_tag = (mounted["tag"] if mounted else args.tag)
                if not ab_tag:
                    ap.error("--shadow-ab requires a mounted bundle or --tag")
                prompts = args.ab_prompt or DEFAULT_AB_PROMPTS
                ab_rows = client.shadow_ab_compare(
                    ab_tag,
                    prompts,
                    max_tokens=args.ab_max_tokens,
                    reasoning_effort=args.ab_reasoning_effort,
                )
                report["shadow_ab"] = ab_rows
                if not args.json:
                    print(f"[barbatos-rsi] Shadow A/B comparison (base vs X-Barbatos-Overlay: {ab_tag}):")
                    for r in ab_rows:
                        status = "MATCH" if r["exact_match"] else "DIFF"
                        print(
                            f"  [{r['index'] + 1}/{len(ab_rows)}] {status} | "
                            f"base={r['base']['elapsed_ms']}ms ({r['base']['content'][:60]!r}) | "
                            f"overlay={r['overlay']['elapsed_ms']}ms ({r['overlay']['content'][:60]!r})"
                        )

            if args.promote:
                if mounted is None:
                    ap.error("--promote requires loading a bundle via --pt/--from-basalt/--raw-f32-dir/--bundle")
                p_res, p_ms = client.promote_overlay(int(mounted["id"]))
                report["promote"] = {"response": p_res, "elapsed_ms": round(p_ms, 2)}
                if not args.json:
                    print(f"[barbatos-rsi] Promoted overlay id={mounted['id']} to active default in {p_ms:.2f} ms (zero restart)")

            if args.rollback:
                rb_res, rb_ms = client.rollback_to_base()
                report["rollback"] = {"response": rb_res, "elapsed_ms": round(rb_ms, 2)}
                if not args.json:
                    print(f"[barbatos-rsi] Rolled back active overlay to base OverlayId(0) in {rb_ms:.2f} ms (zero restart)")

            if args.unload:
                if mounted is None:
                    ap.error("--unload requires a bundle mounted in this invocation")
                u_res, u_ms = client.unload_overlay(int(mounted["id"]))
                report["unload"] = {"response": u_res, "elapsed_ms": round(u_ms, 2)}
                if not args.json:
                    print(f"[barbatos-rsi] Unloaded overlay id={mounted['id']} in {u_ms:.2f} ms")

            if args.list_overlays:
                ovs, _ = client.list_overlays()
                report["overlays"] = ovs

        elif bundle_obj is None:
            ap.print_help()
            return 2

        if args.json:
            print(json.dumps(report, indent=2))
        return 0
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()


# ---------------------------------------------------------------------------
# BARBRSI2 Geometry-Parameterized Codec (Qwen4-35B-A3B & Arbitrary MoE)
# ---------------------------------------------------------------------------

BARBATOS_RSI2_MAGIC = b"BARBRSI2"
BARBATOS_RSI2_VERSION = 2
HEADER2_STRUCT = struct.Struct("<8sIIHHIIHHIII")


@dataclass(frozen=True)
class RsiGeometry:
    num_layers: int
    experts_per_layer: int
    n_embd: int
    n_ff_exp: int
    nvfp4_layer_end: int

    @property
    def matrix_elems(self) -> int:
        return self.n_embd * self.n_ff_exp

    @property
    def nvfp4_matrix_bytes(self) -> int:
        return (self.matrix_elems // 64) * NVFP4_BLOCK_BYTES

    @property
    def nvfp4_blob_bytes(self) -> int:
        return 3 * self.nvfp4_matrix_bytes + NVFP4_TAIL_BYTES

    @property
    def q8_0_matrix_bytes(self) -> int:
        return (self.matrix_elems // 32) * Q8_0_BLOCK_BYTES

    @property
    def q8_0_blob_bytes(self) -> int:
        return 3 * self.q8_0_matrix_bytes

    @property
    def f32_blob_bytes(self) -> int:
        return 3 * self.matrix_elems * 4

    def target_format_for_layer(self, layer: int) -> int:
        if not (0 <= layer < self.num_layers):
            raise ValueError(f"layer {layer} out of range 0..{self.num_layers}")
        return FMT_NVFP4 if layer < self.nvfp4_layer_end else FMT_Q8_0

    def expected_blob_bytes(self, fmt: int) -> int:
        if fmt == FMT_NVFP4:
            return self.nvfp4_blob_bytes
        if fmt == FMT_Q8_0:
            return self.q8_0_blob_bytes
        if fmt == FMT_F32:
            return self.f32_blob_bytes
        raise ValueError(f"unknown format code {fmt}")


GEOM_INKLING2 = RsiGeometry(24, 128, 2304, 1152, 20)
GEOM_QWEN4_35B = RsiGeometry(40, 256, 2048, 512, 36)


@dataclass
class DynamicDeltaBundle:
    """Geometry-tagged BARBRSI2 delta bundle (byte-for-byte compatible with barbatos-rsi::qwen4)."""

    geometry: RsiGeometry
    tag: str
    patches: list[ExpertPatch] = field(default_factory=list)
    metadata: dict[str, Any] | None = None

    def validate(self, *, check_exact_bytes: bool = True) -> None:
        if not self.tag or not self.tag.strip() or self.tag == "base":
            raise ValueError(f"invalid BARBRSI2 tag: {self.tag!r}")
        seen: set[tuple[int, int]] = set()
        g = self.geometry
        for p in self.patches:
            if not (0 <= p.layer < g.num_layers):
                raise ValueError(f"layer {p.layer} out of range 0..{g.num_layers}")
            if not (0 <= p.expert < g.experts_per_layer):
                raise ValueError(f"expert {p.expert} out of range 0..{g.experts_per_layer}")
            expected_q = g.target_format_for_layer(p.layer)
            if p.fmt != FMT_F32 and p.fmt != expected_q:
                raise ValueError(f"L{p.layer}E{p.expert} expects fmt={expected_q} or F32, got {p.fmt}")
            if (p.layer, p.expert) in seen:
                raise ValueError(f"duplicate patch (L{p.layer}, E{p.expert})")
            seen.add((p.layer, p.expert))
            if check_exact_bytes:
                exp = g.expected_blob_bytes(p.fmt)
                if len(p.payload) != exp:
                    raise ValueError(f"L{p.layer}E{p.expert} expected {exp} bytes, got {len(p.payload)}")

    def to_bytes(self, *, check_exact_bytes: bool = True) -> bytes:
        self.validate(check_exact_bytes=check_exact_bytes)
        g = self.geometry
        tag_b = self.tag.encode("utf-8")
        meta_b = json.dumps(self.metadata, separators=(",", ":")).encode("utf-8") if self.metadata is not None else b""
        buf = io.BytesIO()
        buf.write(
            HEADER2_STRUCT.pack(
                BARBATOS_RSI2_MAGIC,
                BARBATOS_RSI2_VERSION,
                0,
                g.num_layers,
                g.experts_per_layer,
                g.n_embd,
                g.n_ff_exp,
                g.nvfp4_layer_end,
                0,
                len(tag_b),
                len(meta_b),
                len(self.patches),
            )
        )
        buf.write(tag_b)
        buf.write(meta_b)
        for p in self.patches:
            buf.write(RECORD_STRUCT.pack(p.layer, p.expert, p.fmt, len(p.payload)))
            buf.write(p.payload)
        return buf.getvalue()

    def save(self, path: str | Path, *, check_exact_bytes: bool = True) -> int:
        raw = self.to_bytes(check_exact_bytes=check_exact_bytes)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, p)
        return len(raw)

    @classmethod
    def from_bytes(cls, data: bytes, *, check_exact_bytes: bool = True) -> "DynamicDeltaBundle":
        if len(data) < HEADER2_STRUCT.size:
            raise ValueError("truncated BARBRSI2 header")
        (
            magic,
            ver,
            flags,
            n_layers,
            n_exp,
            n_embd,
            n_ff,
            nvfp4_end,
            _res,
            tag_len,
            meta_len,
            n_patches,
        ) = HEADER2_STRUCT.unpack_from(data, 0)
        if magic != BARBATOS_RSI2_MAGIC or ver != BARBATOS_RSI2_VERSION or flags != 0:
            raise ValueError(f"invalid BARBRSI2 header: magic={magic!r} ver={ver} flags={flags}")
        g = RsiGeometry(n_layers, n_exp, n_embd, n_ff, nvfp4_end)
        off = HEADER2_STRUCT.size
        tag = data[off : off + tag_len].decode("utf-8")
        off += tag_len
        meta = json.loads(data[off : off + meta_len].decode("utf-8")) if meta_len > 0 else None
        off += meta_len
        patches: list[ExpertPatch] = []
        for _ in range(n_patches):
            layer, expert, fmt, blen = RECORD_STRUCT.unpack_from(data, off)
            off += RECORD_STRUCT.size
            payload = data[off : off + blen]
            off += blen
            patches.append(ExpertPatch(layer, expert, fmt, payload))
        bundle = cls(geometry=g, tag=tag, patches=patches, metadata=meta)
        bundle.validate(check_exact_bytes=check_exact_bytes)
        return bundle


def extract_qwen4_basalt_bundle(
    basalt_path: str | Path,
    experts: Sequence[tuple[int, int]],
    *,
    tag: str,
    metadata: dict[str, Any] | None = None,
) -> DynamicDeltaBundle:
    """Extract exact quantized Qwen4-35B-A3B experts straight from a `.basalt` pack into a BARBRSI2 bundle."""
    reader = BasaltExpertReader(basalt_path, max_experts=GEOM_QWEN4_35B.experts_per_layer)
    patches = []
    for layer, expert in experts:
        fmt, blob = reader.read_expert(int(layer), int(expert))
        patches.append(ExpertPatch(int(layer), int(expert), fmt, blob))
    return DynamicDeltaBundle(geometry=GEOM_QWEN4_35B, tag=tag, patches=patches, metadata=metadata)


if __name__ == "__main__":
    raise SystemExit(main())
