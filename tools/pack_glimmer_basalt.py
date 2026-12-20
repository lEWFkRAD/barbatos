#!/usr/bin/env python3
"""Pack Muse-Glimmer-1.5-30B ModelOpt NVFP4 into BASALTMF v2 (.basalt) packs.

Two pack modes share the same standalone BASALTMF v2 container writer:

  --mode text       Muse-Glimmer-1.5-30B-NVFP4 text model (+ optional runtime
                    directional-ablation tensors) -> .basalt
  --mode dflash2    Muse-Glimmer-1.5-30B-NVFP4-assistant DFlash-2 drafter ->
                    standalone sidecar .basalt
  --mode check-nibble-order
                    Inspect a real ModelOpt NVFP4 tensor and confirm the FP4
                    nibble order (lo=even col / hi=odd col vs the reverse),
                    optionally against a BF16 reference tensor.

NVFP4 repack (lossless, NO re-quantization):
  ModelOpt / NVIDIA ModelOpt FP4 stores *.weight as uint8 [out_dim, in_dim/2]
  (standard layout: low nibble = even column 2k, high nibble = odd column
  2k+1), *.weight_scale as float8_e4m3fn raw uint8 [out_dim, in_dim/16], and
  *.weight_scale_2 as a float32 per-tensor global scale scalar.

  Barbatos's 36-byte split-half NVFP4 block (ggml_type = 40) stores
  [out_dim, in_dim/64, 36]:
    bytes 0..3  : four positive UE4M3 scales (one per 16-value subblock)
    bytes 4..35 : four subblocks x 8 bytes; byte 4 + 8*sb + j has
                  lo nibble = val[16*sb + j], hi nibble = val[16*sb + j + 8]
  Exact decoded value = E2M1(nibble) * UE4M3(scale) * w_global_scale
  (w_global_scale = weight_scale_2, recorded in meta.nvfp4_scales).

The repack is vectorized in pure NumPy and streams one tensor at a time in
bounded row chunks, so packing ~17 GB uses well under 1 GiB RAM and runs in
tens of seconds on NVMe.

Norm convention (meta.geometry.norms_pre_shifted = true):
  * The four per-layer norms (input_layernorm, post_attention_layernorm,
    pre_feedforward_layernorm, post_feedforward_layernorm) are stored ALREADY
    SHIFTED as F32: 1.0 + bf16_to_f32(w).
  * The final model.language_model.norm.weight is stored UNSHIFTED as F32:
    bf16_to_f32(w) (NO +1).

Runtime ablation (meta.geometry.ablation_rank / ablation_recipe):
  * none            rank 0, no ablation tensors
  * openuncensored  rank 1 from openuncensored_abliteration_edit.safetensors
                    (V.layers.i.{attn,mlp}.{V,s}; V is already the unit
                    post-norm-rotated direction v = (1+w)r / |(1+w)r|)
  * mrfakename      rank 2 from mrfakename_abliteration_edit.npz
                    (Q [hidden,k], G [layers,2,hidden], scales [layers,2];
                     P = qr_orthonormal(G[i,k] * Q), rows are unit
                     orthonormal F32 [k, hidden], strengths [k] F32)

Only the standard library + NumPy are required (no safetensors package).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import struct
import sys
import time
import uuid
from collections import OrderedDict

import numpy as np

# ------------------------------------------------------------------ BASALTMF v2 container
MAGIC = b"BASALTMF"
VERSION = 2
HEADER_BYTES = 64 << 10
SECTION_ALIGN = 2 << 20
TENSOR_ALIGN = 4096
COPY_CHUNK = 64 << 20
DEFAULT_CHUNK_BYTES = 1 << 20
HEADER = struct.Struct("<8sIIQ40s")
ENTRY = struct.Struct("<64sQQ32s16s")
MAX_SECTIONS = (HEADER_BYTES - HEADER.size) // ENTRY.size

DEFAULT_ABLATION_DIR = pathlib.Path("/data/models/Muse-Glimmer-1.5-30B-abliteration")
OPENUNCENSORED_FILE = "openuncensored_abliteration_edit.safetensors"
MRFAKENAME_FILE = "mrfakename_abliteration_edit.npz"

# ggml/Barbatos types
T_F32 = (0, "F32")
T_BF16 = (30, "BF16")
T_NVFP4 = (40, "NVFP4")
NVFP4_BLOCK_ELEMS = 64
NVFP4_BLOCK_BYTES = 36


class ConvertError(Exception):
    pass


# ------------------------------------------------------------------ FP4/FP8 tables
def _e4m3_table():
    t = np.zeros(256, np.float32)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        v = m / 8.0 * 2.0 ** -6 if e == 0 else (1.0 + m / 8.0) * 2.0 ** (e - 7)
        t[b] = -v if b >> 7 else v
    t[0x7F] = t[0xFF] = np.nan
    return t


E4M3 = _e4m3_table()
UE4M3 = E4M3[:127].astype(np.float32)
E2M1 = np.array(
    [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32
)
NIBBLE_ORDERS = ("lo-even", "hi-even")


def bf16_to_f32(u16):
    u16 = np.asarray(u16, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(arr):
    a = np.asarray(arr, dtype=np.float32)
    bits = a.view(np.uint32)
    # round-to-nearest-even
    lsb = (bits >> 16) & 1
    rounded = bits + 0x7FFF + lsb
    return (rounded >> 16).astype(np.uint16)


# ------------------------------------------------------------------ NVFP4 repack / decode
def _repack_nvfp4_core(w, s, rows, nb, nibble_order):
    """Hot path: assumes validated 2D uint8 weight/scale arrays."""
    if nibble_order == "hi-even":
        w = ((w >> 4) | ((w & 0x0F) << 4)).astype(np.uint8)
    if not w.flags["C_CONTIGUOUS"]:
        w = np.ascontiguousarray(w)
    # Each 8-byte subblock is 2 little-endian uint32 words A=[s0..s3],
    # B=[s4..s7]. Destination bytes d[2m] = lo(s_m) | lo(s_{m+4})<<4 and
    # d[2m+1] = hi(s_m) | hi(s_{m+4})<<4, so one uint32 mask/shift pass
    # produces every even/odd destination byte; strided assignment writes
    # them straight into the 36-byte blocks (no LUT gather, cache-friendly).
    x = w.reshape(-1).view(np.uint32).reshape(rows, nb, 4, 2)
    a = x[..., 0]
    b = x[..., 1]
    m = np.uint32(0x0F0F0F0F)
    de = ((a & m) | ((b & m) << np.uint32(4))).view(np.uint8).reshape(rows, nb, 16)
    do = (((a >> np.uint32(4)) & m) | (b & np.uint32(0xF0F0F0F0))).view(
        np.uint8
    ).reshape(rows, nb, 16)
    out = np.empty((rows, nb, NVFP4_BLOCK_BYTES), np.uint8)
    out[:, :, :4] = s.reshape(rows, nb, 4)
    body = out[:, :, 4:]
    body[:, :, 0::2] = de
    body[:, :, 1::2] = do
    return out


def repack_nvfp4(weight_u8, scale_u8, in_dim=None, nibble_order="lo-even"):
    """Repack ModelOpt FP4 [rows, in_dim/2] + FP8 scales [rows, in_dim/16]
    into Barbatos 36-byte split-half blocks [rows, in_dim/64, 36].

    Bit-exact: no values are re-quantized; nibbles and scale bytes are only
    permuted into Barbatos's block layout.
    """
    if nibble_order not in NIBBLE_ORDERS:
        raise ConvertError(f"unknown nibble order {nibble_order!r} (expected {NIBBLE_ORDERS})")
    w = np.asarray(weight_u8)
    s = np.asarray(scale_u8)
    if w.dtype != np.uint8 or s.dtype != np.uint8:
        raise ConvertError(f"NVFP4 weight/scale must be uint8, got {w.dtype}/{s.dtype}")
    if w.ndim != 2 or s.ndim != 2:
        raise ConvertError(
            f"NVFP4 weight/scale must be 2D, got weight {w.shape} scale {s.shape}"
        )
    rows = w.shape[0]
    if rows <= 0 or s.shape[0] != rows:
        raise ConvertError(
            f"NVFP4 weight/scale row mismatch: weight {w.shape}, scale {s.shape}"
        )
    if in_dim is None:
        in_dim = 2 * w.shape[1]
    if in_dim <= 0 or in_dim % NVFP4_BLOCK_ELEMS:
        raise ConvertError(
            f"NVFP4 in_dim {in_dim} must be a positive multiple of {NVFP4_BLOCK_ELEMS}"
        )
    if w.shape[1] != in_dim // 2:
        raise ConvertError(
            f"NVFP4 weight shape {w.shape} does not match in_dim {in_dim} "
            f"(expected [{rows}, {in_dim // 2}])"
        )
    if s.shape[1] != in_dim // 16:
        raise ConvertError(
            f"NVFP4 scale shape {s.shape} does not match in_dim {in_dim} "
            f"(expected [{rows}, {in_dim // 16}])"
        )
    if int(s.max(initial=0)) > 0x7E:
        # fp8_e4m3fn 0x7F is NaN; sign bit must be clear (positive UE4M3 scales)
        raise ConvertError("NVFP4 weight_scale contains a negative/NaN float8_e4m3fn byte")

    nb = in_dim // NVFP4_BLOCK_ELEMS
    return _repack_nvfp4_core(w, s, rows, nb, nibble_order)


def decode_barbatos_nvfp4(blocks, rows, cols, global_scale):
    """Reference decoder for Barbatos's 36-byte split-half NVFP4 blocks."""
    if cols <= 0 or cols % NVFP4_BLOCK_ELEMS:
        raise ConvertError(f"NVFP4 cols {cols} must be a positive multiple of 64")
    b = np.asarray(blocks, dtype=np.uint8)
    nb = cols // NVFP4_BLOCK_ELEMS
    if b.size != rows * nb * NVFP4_BLOCK_BYTES:
        raise ConvertError(
            f"NVFP4 block bytes {b.size} != rows {rows} * nb {nb} * 36"
        )
    b = b.reshape(rows, nb, NVFP4_BLOCK_BYTES)
    scales = UE4M3[b[:, :, :4].astype(np.int32)].astype(np.float32)
    sc = scales * np.float32(global_scale)
    codes = b[:, :, 4:].reshape(rows, nb, 4, 8)
    vals = np.empty((rows, nb, 4, 16), np.int32)
    vals[..., :8] = codes & 0x0F
    vals[..., 8:] = codes >> 4
    out = E2M1[vals] * sc[..., None]
    return out.reshape(rows, cols)


def decode_modelopt_nvfp4(weight_u8, scale_u8, global_scale, nibble_order="lo-even"):
    """Reference ModelOpt NVFP4 decoder (for parity tests / nibble-order check)."""
    w = np.asarray(weight_u8, dtype=np.uint8)
    s = np.asarray(scale_u8, dtype=np.uint8)
    if w.ndim != 2 or s.ndim != 2:
        raise ConvertError(f"NVFP4 weight/scale must be 2D, got {w.shape}/{s.shape}")
    rows, half = w.shape
    cols = half * 2
    if s.shape != (rows, cols // 16):
        raise ConvertError(f"NVFP4 scale shape {s.shape} != {(rows, cols // 16)}")
    lo = w & 0x0F
    hi = w >> 4
    vals = np.empty((rows, cols), np.uint8)
    if nibble_order == "hi-even":
        vals[:, 0::2] = hi
        vals[:, 1::2] = lo
    else:
        vals[:, 0::2] = lo
        vals[:, 1::2] = hi
    sc = E4M3[s.astype(np.int32)].astype(np.float32) * np.float32(global_scale)
    q = E2M1[vals.astype(np.int32)]
    return (q.reshape(rows, cols // 16, 16) * sc[:, :, None]).reshape(rows, cols)


def check_nibble_order(weight_u8, scale_u8, global_scale, reference_f32=None):
    """Check which ModelOpt FP4 nibble order matches a BF16/F32 reference.

    Returns a dict with both orders' MSE against reference (when supplied),
    the detected order, and a small structural description of the first block.
    Without a reference the nibble order is statistically indistinguishable
    (both orders preserve the per-subblock multiset), so `detected` is None.
    """
    w = np.asarray(weight_u8, dtype=np.uint8)
    if w.ndim != 2:
        raise ConvertError("check_nibble_order expects a 2D uint8 weight array")
    s = np.asarray(scale_u8, dtype=np.uint8)
    out = {
        "shape": [int(w.shape[0]), int(w.shape[1] * 2)],
        "first_block_hex": bytes(w[0, : min(8, w.shape[1])]).hex(),
        "first_scale_bytes": [int(x) for x in s[0, : min(4, s.shape[1])]],
        "mse": {},
        "detected": None,
    }
    if reference_f32 is not None:
        ref = np.asarray(reference_f32, dtype=np.float32)
        if ref.shape != (w.shape[0], w.shape[1] * 2):
            raise ConvertError(
                f"reference shape {ref.shape} != decoded shape {(w.shape[0], w.shape[1] * 2)}"
            )
        best = None
        for order in NIBBLE_ORDERS:
            dec = decode_modelopt_nvfp4(w, s, global_scale, order)
            mse = float(np.mean((dec - ref) ** 2))
            out["mse"][order] = mse
            if best is None or mse < best[1]:
                best = (order, mse)
        out["detected"] = best[0]
        other = [o for o in NIBBLE_ORDERS if o != best[0]][0]
        if out["mse"][other] == 0.0 and out["mse"][best[0]] == 0.0:
            out["tie"] = True
        else:
            out["tie"] = False
    return out


# ------------------------------------------------------------------ Safetensors reader
SAFETENSORS_DTYPES = {
    "F32": 4, "F64": 8, "F16": 2, "BF16": 2,
    "F8_E4M3": 1, "F8_E5M2": 1,
    "U8": 1, "I8": 1, "U16": 2, "I16": 2, "U32": 4, "I32": 4, "U64": 8, "I64": 8,
    "BOOL": 1,
}


def _pread_exact(fd, offset, nbytes):
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    got = 0
    while got < nbytes:
        chunk = os.pread(fd, nbytes - got, offset + got)
        if not chunk:
            raise ConvertError(f"short read at file offset {offset + got}")
        k = len(chunk)
        mv[got:got + k] = chunk
        got += k
    return bytes(buf)


class SafetensorsFile:
    """Minimal standalone safetensors reader (header JSON + positional reads)."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        self._fd = None
        self.file_size = self.path.stat().st_size
        with self.path.open("rb") as fh:
            head = fh.read(8)
            if len(head) != 8:
                raise ConvertError(f"{self.path}: truncated safetensors header")
            (hdr_len,) = struct.unpack("<Q", head)
            if hdr_len == 0 or hdr_len > self.file_size - 8:
                raise ConvertError(f"{self.path}: invalid safetensors header length {hdr_len}")
            raw = fh.read(hdr_len)
        if len(raw) != hdr_len:
            raise ConvertError(f"{self.path}: truncated safetensors header")
        try:
            header = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise ConvertError(f"{self.path}: invalid safetensors JSON header: {e}") from e
        if not isinstance(header, dict):
            raise ConvertError(f"{self.path}: safetensors header is not an object")
        self.data_start = 8 + hdr_len
        md = header.get("__metadata__")
        self.metadata = md if isinstance(md, dict) else ({str(md): True} if md is not None else {})
        self.entries = {}
        for name, ent in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(ent, dict) or "dtype" not in ent or "shape" not in ent \
                    or "data_offsets" not in ent:
                raise ConvertError(f"{self.path}: malformed tensor entry {name!r}")
            dtype = ent["dtype"]
            if dtype not in SAFETENSORS_DTYPES:
                raise ConvertError(f"{self.path}: unsupported dtype {dtype} for {name}")
            off0, off1 = int(ent["data_offsets"][0]), int(ent["data_offsets"][1])
            if off0 < 0 or off1 < off0 or self.data_start + off1 > self.file_size:
                raise ConvertError(f"{self.path}: tensor {name} data offsets out of range")
            nbytes = off1 - off0
            shape = [int(d) for d in ent["shape"]]
            elems = math.prod(shape) if shape else 1
            if elems * SAFETENSORS_DTYPES[dtype] != nbytes:
                raise ConvertError(
                    f"{self.path}: tensor {name} shape {shape} dtype {dtype} bytes mismatch"
                )
            self.entries[name] = {
                "dtype": dtype, "shape": shape, "offset": off0, "nbytes": nbytes,
            }

    def _fd_open(self):
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY)
        return self._fd

    def close(self):
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None

    def names(self):
        return list(self.entries)

    def info(self, name):
        try:
            e = self.entries[name]
        except KeyError:
            raise ConvertError(f"{self.path}: missing tensor {name}") from None
        return {"dtype": e["dtype"], "shape": list(e["shape"]), "nbytes": e["nbytes"]}

    def data_abs_offset(self, name):
        return self.data_start + self.entries[name]["offset"]

    def read_slice(self, name, rel_offset, nbytes):
        e = self.entries[name]
        if rel_offset < 0 or nbytes < 0 or rel_offset + nbytes > e["nbytes"]:
            raise ConvertError(
                f"{self.path}: slice {rel_offset}:{rel_offset + nbytes} outside {name} "
                f"({e['nbytes']} bytes)"
            )
        return _pread_exact(self._fd_open(), self.data_start + e["offset"] + rel_offset, nbytes)

    def read_bytes(self, name):
        e = self.entries[name]
        return self.read_slice(name, 0, e["nbytes"])

    def read_array(self, name):
        e = self.entries[name]
        raw = self.read_bytes(name)
        dt = e["dtype"]
        if dt == "F32":
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        elif dt == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dt == "BF16":
            arr = bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
        elif dt == "F64":
            arr = np.frombuffer(raw, dtype="<f8").astype(np.float32)
        else:
            arr = np.frombuffer(raw, dtype=np.uint8).copy()
        return arr.reshape(e["shape"])

    def read_scalar_f32(self, name):
        arr = self.read_array(name)
        if arr.size != 1:
            raise ConvertError(
                f"{self.path}: tensor {name} is not a scalar (shape {list(arr.shape)})"
            )
        return float(np.float32(arr.reshape(-1)[0]))


class SafetensorsCollection:
    """Safetensors shard collection for a HF model directory or a single file."""

    def __init__(self, source):
        self.source = pathlib.Path(source)
        self._files = {}
        self._weight_map = {}
        if self.source.is_dir():
            idx = self.source / "model.safetensors.index.json"
            if idx.is_file():
                data = json.loads(idx.read_text(encoding="utf-8"))
                wm = data.get("weight_map")
                if not isinstance(wm, dict):
                    raise ConvertError(f"{idx}: missing weight_map")
                self._weight_map = {k: self.source / v for k, v in wm.items()}
            else:
                shards = sorted(self.source.glob("*.safetensors"))
                if not shards:
                    raise ConvertError(f"{self.source}: no safetensors shards found")
                for shard in shards:
                    st = self._get_file(shard)
                    for name in st.names():
                        self._weight_map.setdefault(name, shard)
        elif self.source.is_file():
            st = self._get_file(self.source)
            for name in st.names():
                self._weight_map[name] = self.source
        else:
            raise ConvertError(f"missing model directory/file: {self.source}")

    def _get_file(self, path):
        key = str(path)
        if key not in self._files:
            self._files[key] = SafetensorsFile(path)
        return self._files[key]

    def close(self):
        for st in self._files.values():
            st.close()

    def names(self):
        return list(self._weight_map)

    def has(self, name):
        return name in self._weight_map

    def _resolve(self, name):
        if name not in self._weight_map:
            raise ConvertError(f"missing tensor {name}")
        path = self._weight_map[name]
        if not path.is_file():
            raise ConvertError(f"shard for tensor {name} is missing on disk: {path}")
        st = self._get_file(path)
        if name not in st.entries:
            raise ConvertError(f"tensor {name} listed in index but absent from {path}")
        return st

    def info(self, name):
        return self._resolve(name).info(name)

    def file_for(self, name):
        return self._resolve(name)

    def read_bytes(self, name):
        return self._resolve(name).read_bytes(name)

    def read_array(self, name):
        return self._resolve(name).read_array(name)

    def read_scalar_f32(self, name):
        return self._resolve(name).read_scalar_f32(name)


# ------------------------------------------------------------------ BASALTMF v2 writer
def align_up(n, a):
    return (n + a - 1) // a * a


class ModelWriter:
    def __init__(self, path, exclusive=False):
        self.path = str(path)
        self.f = open(self.path, "xb" if exclusive else "wb")
        try:
            self.f.write(b"\0" * HEADER_BYTES)
        except BaseException:
            self.f.close()
            raise
        self.entries = []

    def _start(self, name):
        if not name or len(name.encode("utf-8")) >= 64:
            raise ConvertError(f"invalid section name: {name!r}")
        if any(e[0] == name for e in self.entries):
            raise ConvertError(f"duplicate section: {name}")
        if len(self.entries) >= MAX_SECTIONS:
            raise ConvertError("too many sections")
        off = align_up(self.f.tell(), SECTION_ALIGN)
        self.f.write(b"\0" * (off - self.f.tell()))
        return off

    def add_bytes(self, name, data):
        return self.add_stream(name, len(data), [data])

    def add_stream(self, name, planned_bytes, chunks):
        off = self._start(name)
        h = hashlib.sha256()
        n = 0
        for b in chunks:
            if not b:
                continue
            b = bytes(b) if not isinstance(b, (bytes, bytearray)) else b
            h.update(b)
            self.f.write(b)
            n += len(b)
        if n != planned_bytes:
            raise ConvertError(
                f"section {name}: wrote {n} bytes, planned {planned_bytes}"
            )
        self.entries.append((name, off, n, h.digest()))
        return n

    def close(self):
        end = self.f.tell()
        self.f.seek(0)
        self.f.write(HEADER.pack(MAGIC, VERSION, len(self.entries), end, b"\0" * 40))
        for name, off, n, digest in self.entries:
            self.f.write(ENTRY.pack(name.encode("utf-8"), off, n, digest, b"\0" * 16))
        self.f.close()


# ------------------------------------------------------------------ pack plan helpers
class TensorPlan:
    __slots__ = ("name", "type_name", "type_id", "shape", "nbytes", "offset",
                 "data", "chunks_fn")

    def __init__(self, name, type_name, type_id, shape, nbytes, data=None, chunks_fn=None):
        self.name = name
        self.type_name = type_name
        self.type_id = type_id
        self.shape = [int(d) for d in shape]
        self.nbytes = int(nbytes)
        self.offset = 0
        self.data = data
        self.chunks_fn = chunks_fn

    def chunks(self):
        if self.data is not None:
            yield self.data
        else:
            yield from self.chunks_fn()


def assign_tensor_offsets(plans):
    pos = 0
    for p in plans:
        off = align_up(pos, TENSOR_ALIGN)
        p.offset = off
        pos = off + p.nbytes
    return pos


def weights_stream(plans, total_bytes):
    cur = 0
    for p in plans:
        pad = p.offset - cur
        if pad:
            yield b"\0" * pad
            cur += pad
        for b in p.chunks():
            if b:
                yield b
                cur += len(b)
        if cur != p.offset + p.nbytes:
            raise ConvertError(
                f"tensor {p.name}: produced {cur - p.offset} bytes, planned {p.nbytes}"
            )
    if cur != total_bytes:
        raise ConvertError(f"weights stream produced {cur} bytes, planned {total_bytes}")


def prefetch_chunks(iterable, depth=2):
    """Bounded background prefetch so I/O + NumPy repack overlaps SHA-256/write.

    NumPy array ops and hashlib release the GIL, so one worker thread hides
    per-chunk read/repack latency while the writer hashes and writes the
    previous 1 MiB chunk. Peak extra RAM is (depth * chunk_bytes).
    """
    import queue
    import threading

    q = queue.Queue(maxsize=max(1, depth))
    stop = threading.Event()

    def put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def worker():
        try:
            for item in iterable:
                if stop.is_set() or not put(("item", item)):
                    break
            put(("end", None))
        except BaseException as exc:  # propagate producer errors to consumer
            put(("error", exc))

    t = threading.Thread(target=worker, daemon=True, name="glimmer-pack-prefetch")
    t.start()
    try:
        while True:
            kind, val = q.get()
            if kind == "item":
                yield val
            elif kind == "end":
                return
            else:
                raise val
    finally:
        stop.set()
        t.join(timeout=10)


def _iter_nvfp4_chunks(coll, src_weight, rows, in_dim, chunk_bytes, nibble_order):
    """Stream one NVFP4 matrix from safetensors in bounded row chunks."""
    scale_name = src_weight.removesuffix(".weight") + ".weight_scale"
    st_w = coll.file_for(src_weight)
    st_s = coll.file_for(scale_name)
    w_row_bytes = in_dim // 2
    s_row_bytes = in_dim // 16
    chunk_rows = max(1, chunk_bytes // max(1, w_row_bytes))
    total = 0
    for r0 in range(0, rows, chunk_rows):
        n = min(chunk_rows, rows - r0)
        w_raw = st_w.read_slice(src_weight, r0 * w_row_bytes, n * w_row_bytes)
        s_raw = st_s.read_slice(scale_name, r0 * s_row_bytes, n * s_row_bytes)
        w2d = np.frombuffer(w_raw, dtype=np.uint8).reshape(n, in_dim // 2)
        s2d = np.frombuffer(s_raw, dtype=np.uint8).reshape(n, in_dim // 16)
        if int(s2d.max(initial=0)) > 0x7E:
            raise ConvertError(f"{scale_name}: invalid float8_e4m3fn scale byte")
        packed = _repack_nvfp4_core(
            w2d, s2d, n, in_dim // NVFP4_BLOCK_ELEMS, nibble_order
        )
        b = packed.tobytes()
        total += len(b)
        yield b
    if total != rows * (in_dim // NVFP4_BLOCK_ELEMS) * NVFP4_BLOCK_BYTES:
        raise ConvertError(f"NVFP4 stream for {src_weight} produced wrong byte count")


def _read_norm_f32(coll, src_name, n_embd):
    st = coll.file_for(src_name)
    info = st.info(src_name)
    if list(info["shape"]) != [n_embd]:
        raise ConvertError(
            f"norm {src_name} has shape {info['shape']}, expected [{n_embd}]"
        )
    arr = st.read_array(src_name).astype(np.float32).reshape(-1)
    if arr.size != n_embd:
        raise ConvertError(f"norm {src_name} has {arr.size} values, expected {n_embd}")
    if not np.isfinite(arr).all():
        raise ConvertError(f"norm {src_name} contains non-finite values")
    return arr


def _add_norm_plan(plans, canonical, data_f32):
    data = np.ascontiguousarray(data_f32, dtype="<f4").tobytes()
    plans.append(TensorPlan(
        canonical, "F32", T_F32[0], [len(data_f32)], len(data), data=data,
    ))


def _add_ablation_plans(plans, abl, n_layers, n_embd):
    if abl is None or abl["rank"] == 0:
        return
    for i in range(n_layers):
        entry = abl["layers"].get(i)
        if entry is None:
            raise ConvertError(f"ablation is missing layer {i}")
        for comp, tag in (("attn", "ablate_attn"), ("mlp", "ablate_mlp")):
            v, s = entry[comp]
            v = np.ascontiguousarray(v, dtype="<f4")
            s = np.ascontiguousarray(s, dtype="<f4")
            rank = abl["rank"]
            if v.shape != (rank, n_embd):
                raise ConvertError(
                    f"ablation layer {i} {comp} V has shape {v.shape}, expected {(rank, n_embd)}"
                )
            if s.shape != (rank,):
                raise ConvertError(
                    f"ablation layer {i} {comp} s has shape {s.shape}, expected {(rank,)}"
                )
            if not (np.isfinite(v).all() and np.isfinite(s).all()):
                raise ConvertError(f"ablation layer {i} {comp} contains non-finite values")
            vb = v.tobytes()
            sb = s.tobytes()
            plans.append(TensorPlan(
                f"blk.{i}.{tag}.v", "F32", T_F32[0], [rank, n_embd], len(vb), data=vb,
            ))
            plans.append(TensorPlan(
                f"blk.{i}.{tag}.s", "F32", T_F32[0], [rank], len(sb), data=sb,
            ))


# ------------------------------------------------------------------ ablation loaders
def _check_ablation_dims(layers, n_layers, n_embd, label):
    inferred_l = len(layers)
    if inferred_l == 0:
        raise ConvertError(f"{label}: no ablation layers found")
    if sorted(layers) != list(range(inferred_l)):
        raise ConvertError(f"{label}: ablation layers are not contiguous 0..{inferred_l - 1}")
    if n_layers is not None and inferred_l != n_layers:
        raise ConvertError(f"{label}: has {inferred_l} layers, expected {n_layers}")
    if n_embd is not None:
        for i, entry in layers.items():
            for comp in ("attn", "mlp"):
                v = entry[comp][0]
                if v.shape[1] != n_embd:
                    raise ConvertError(
                        f"{label}: layer {i} {comp} direction has dim {v.shape[1]}, "
                        f"expected {n_embd}"
                    )
    return inferred_l


def load_ablation_openuncensored(path, n_layers=None, n_embd=None):
    p = pathlib.Path(path)
    if not p.is_file():
        raise ConvertError(f"missing OpenUncensored ablation file: {p}")
    st = SafetensorsFile(p)
    try:
        pat = re.compile(r"^V\.layers\.(\d+)\.(attn|mlp)\.(V|s)$")
        found = {}
        for name in st.names():
            m = pat.match(name)
            if not m:
                continue
            i, comp, what = int(m.group(1)), m.group(2), m.group(3)
            found.setdefault(i, {}).setdefault(comp, {})[what] = name
        if not found:
            raise ConvertError(f"{p}: no V.layers.* ablation tensors found")
        first_layer = found[min(found)]
        first_v = st.info(first_layer["attn"]["V"])["shape"]
        hidden = int(first_v[0]) if len(first_v) == 2 else None
        if hidden is None:
            raise ConvertError(f"{p}: unexpected V shape {first_v}")
        layers = {}
        for i in sorted(found):
            entry = {}
            for comp in ("attn", "mlp"):
                names = found[i].get(comp)
                if not names or "V" not in names or "s" not in names:
                    raise ConvertError(f"{p}: layer {i} {comp} missing V or s")
                v_info = st.info(names["V"])
                if len(v_info["shape"]) != 2 or int(v_info["shape"][0]) != hidden \
                        or int(v_info["shape"][1]) != 1:
                    raise ConvertError(
                        f"{p}: layer {i} {comp} V shape {v_info['shape']}, expected [{hidden}, 1]"
                    )
                v = st.read_array(names["V"]).astype(np.float32).reshape(1, hidden)
                s_arr = st.read_array(names["s"]).astype(np.float32).reshape(-1)
                if s_arr.size != 1:
                    raise ConvertError(
                        f"{p}: layer {i} {comp} s has {s_arr.size} values, expected 1"
                    )
                entry[comp] = (np.ascontiguousarray(v), np.array([s_arr[0]], dtype=np.float32))
            layers[i] = entry
        _check_ablation_dims(layers, n_layers, n_embd, str(p))
        recipe = str(st.metadata.get("recipe", "rmean28_s1.0"))
        if not recipe.startswith("openuncensored_"):
            recipe = "openuncensored_" + recipe
        return {
            "kind": "openuncensored", "rank": 1, "recipe": recipe,
            "layers": layers, "source": str(p),
            "metadata": dict(st.metadata),
        }
    finally:
        st.close()


def _qr_orthonormal_rows(m):
    """Orthonormalize the columns of m (float64), returned as rows f32."""
    q, _ = np.linalg.qr(m, mode="reduced")
    p = q.T.astype(np.float32)
    # Re-orthonormalize once (modified Gram-Schmidt style) for numerical safety.
    g = p.astype(np.float64) @ p.astype(np.float64).T
    if not np.allclose(g, np.eye(p.shape[0]), atol=1e-5):
        p = np.linalg.qr(p.astype(np.float64).T, mode="reduced")[0].T.astype(np.float32)
    return np.ascontiguousarray(p, dtype=np.float32)


def load_ablation_mrfakename(path, n_layers=None, n_embd=None):
    p = pathlib.Path(path)
    if not p.is_file():
        raise ConvertError(f"missing mrfakename ablation file: {p}")
    z = np.load(str(p), allow_pickle=False)
    try:
        for key in ("Q", "G", "scales", "comps"):
            if key not in z.files:
                raise ConvertError(f"{p}: missing {key} array in npz")
        q = np.asarray(z["Q"])
        g_arr = np.asarray(z["G"])
        scales = np.asarray(z["scales"])
        comps = [str(x) for x in np.asarray(z["comps"]).reshape(-1)]
        if q.ndim != 2:
            raise ConvertError(f"{p}: Q must be [hidden, rank], got {q.shape}")
        if g_arr.ndim != 3:
            raise ConvertError(f"{p}: G must be [layers, comps, hidden], got {g_arr.shape}")
        hidden, rank = int(q.shape[0]), int(q.shape[1])
        n_l, n_c = int(g_arr.shape[0]), int(g_arr.shape[1])
        if rank <= 0:
            raise ConvertError(f"{p}: empty ablation rank")
        if int(g_arr.shape[2]) != hidden:
            raise ConvertError(
                f"{p}: G hidden dim {g_arr.shape[2]} != Q hidden dim {hidden}"
            )
        if n_c != len(comps):
            raise ConvertError(f"{p}: G has {n_c} comps but comps={comps}")
        if scales.shape != (n_l, n_c):
            raise ConvertError(f"{p}: scales shape {scales.shape} != {(n_l, n_c)}")
        if "attn" not in comps or "mlp" not in comps:
            raise ConvertError(f"{p}: comps {comps} must include 'attn' and 'mlp'")
        comp_idx = {name: comps.index(name) for name in ("attn", "mlp")}
        q64 = q.astype(np.float64)
        layers = {}
        for i in range(n_l):
            entry = {}
            for comp in ("attn", "mlp"):
                ci = comp_idx[comp]
                m = g_arr[i, ci].astype(np.float64)[:, None] * q64
                p_rows = _qr_orthonormal_rows(m)
                s_val = np.float32(scales[i, ci])
                entry[comp] = (
                    p_rows,
                    np.full(rank, s_val, dtype=np.float32),
                )
            layers[i] = entry
        _check_ablation_dims(layers, n_layers, n_embd, str(p))
        return {
            "kind": "mrfakename", "rank": rank, "recipe": "mrfakename_rank2",
            "layers": layers, "source": str(p),
            "metadata": {
                "trial": int(np.asarray(z["trial"]).reshape(-1)[0]) if "trial" in z.files else None,
                "params": str(np.asarray(z["params"]).reshape(-1)[0]) if "params" in z.files else None,
                "families": [str(x) for x in np.asarray(z["families"]).reshape(-1)]
                if "families" in z.files else None,
            },
        }
    finally:
        z.close()


def load_ablation(kind, path=None, n_layers=None, n_embd=None, ablation_dir=None):
    if kind == "none":
        return {"kind": "none", "rank": 0, "recipe": "none", "layers": {}, "source": None}
    base = pathlib.Path(ablation_dir) if ablation_dir else DEFAULT_ABLATION_DIR
    if kind == "openuncensored":
        p = pathlib.Path(path) if path else base / OPENUNCENSORED_FILE
        return load_ablation_openuncensored(p, n_layers, n_embd)
    if kind == "mrfakename":
        p = pathlib.Path(path) if path else base / MRFAKENAME_FILE
        return load_ablation_mrfakename(p, n_layers, n_embd)
    raise ConvertError(f"unknown ablation kind {kind!r}")


# ------------------------------------------------------------------ text model geometry
def build_text_geometry(config):
    if "text_config" not in config:
        raise ConvertError("config.json has no text_config")
    tc = config["text_config"]
    try:
        n_layers = int(tc["num_hidden_layers"])
        n_embd = int(tc["hidden_size"])
        n_ff = int(tc["intermediate_size"])
        n_vocab = int(tc["vocab_size"])
        n_head = int(tc["num_attention_heads"])
        n_head_kv = int(tc["num_key_value_heads"])
        head_dim = int(tc["head_dim"])
        sliding_window = int(tc["sliding_window"])
    except (KeyError, TypeError, ValueError) as e:
        raise ConvertError(f"config.json text_config missing/invalid field: {e}") from e
    layer_types = tc.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) == n_layers:
        swa_pattern = [str(lt) != "full_attention" for lt in layer_types]
    else:
        swa_pattern = [l % 4 != 3 for l in range(n_layers)]
    layer_rope_theta = tc.get("layer_rope_theta")
    if isinstance(layer_rope_theta, list) and len(layer_rope_theta) == n_layers:
        layer_rope_theta = [float(x) for x in layer_rope_theta]
    else:
        base_theta = float((tc.get("rope_parameters") or {}).get("rope_theta", 500000.0))
        layer_rope_theta = [0.0 if l % 4 == 3 else base_theta for l in range(n_layers)]
    geom = {
        "n_layers": n_layers,
        "n_embd": n_embd,
        "n_ff": n_ff,
        "n_vocab": n_vocab,
        "n_head": n_head,
        "n_head_kv": n_head_kv,
        "head_dim": head_dim,
        "sliding_window": sliding_window,
        "swa_pattern": swa_pattern,
        "layer_rope_theta": layer_rope_theta,
        "rms_norm_eps": float(tc["rms_norm_eps"]),
        "post_norm_eps": float(tc["post_norm_eps"]),
        "qk_scale_factor": float(tc["qk_scale_factor"]),
        "output_multiplier": float(tc["output_multiplier"]),
        "final_logit_softcapping": float(tc["final_logit_softcapping"]),
        "bos_token_id": int(tc.get("bos_token_id", config.get("bos_token_id", 200000))),
        "eos_token_id": int(tc.get("eos_token_id", config.get("eos_token_id", 200001))),
        "eom_token_id": int(tc.get("eom_token_id", config.get("eom_token_id", 200007))),
        "eot_token_id": int(tc.get("eot_token_id", config.get("eot_token_id", 200008))),
        "pad_token_id": int(tc.get("pad_token_id", config.get("pad_token_id", 200018))),
        "context_length": int(tc.get("max_position_embeddings", 1048576)),
        "tie_word_embeddings": bool(tc.get("tie_word_embeddings", False)),
        "norms_pre_shifted": True,
        "ablation_rank": 0,
        "ablation_recipe": "none",
    }
    return geom


def _require_source(coll, name):
    if not coll.has(name):
        raise ConvertError(f"missing source tensor {name}")
    return name


def _plan_nvfp4_from_source(plans, coll, canonical, src_weight, expected_out,
                            expected_in, nibble_order, chunk_bytes):
    base = src_weight.removesuffix(".weight")
    scale_name = base + ".weight_scale"
    gs_name = base + ".weight_scale_2"
    _require_source(coll, src_weight)
    _require_source(coll, scale_name)
    _require_source(coll, gs_name)
    w_info = coll.info(src_weight)
    s_info = coll.info(scale_name)
    if w_info["dtype"] != "U8":
        raise ConvertError(
            f"{src_weight}: ModelOpt FP4 weight dtype is {w_info['dtype']}, expected U8"
        )
    if s_info["dtype"] not in ("U8", "F8_E4M3"):
        raise ConvertError(
            f"{scale_name}: ModelOpt FP8 scale dtype is {s_info['dtype']}, expected U8 or F8_E4M3"
        )
    if len(w_info["shape"]) != 2:
        raise ConvertError(f"{src_weight}: weight must be 2D, got {w_info['shape']}")
    rows, half = int(w_info["shape"][0]), int(w_info["shape"][1])
    in_dim = 2 * half
    if rows != expected_out:
        raise ConvertError(
            f"{canonical}: source {src_weight} out_dim {rows} != expected {expected_out}"
        )
    if in_dim != expected_in:
        raise ConvertError(
            f"{canonical}: source {src_weight} in_dim {in_dim} != expected {expected_in}"
        )
    if in_dim % NVFP4_BLOCK_ELEMS:
        raise ConvertError(
            f"{canonical}: in_dim {in_dim} is not a multiple of {NVFP4_BLOCK_ELEMS}"
        )
    if list(s_info["shape"]) != [rows, in_dim // 16]:
        raise ConvertError(
            f"{canonical}: weight_scale shape {s_info['shape']} != [{rows}, {in_dim // 16}]"
        )
    gs = coll.read_scalar_f32(gs_name)
    if not math.isfinite(gs) or gs <= 0.0:
        raise ConvertError(f"{canonical}: invalid global scale {gs} in {gs_name}")
    nb = in_dim // NVFP4_BLOCK_ELEMS
    nbytes = rows * nb * NVFP4_BLOCK_BYTES
    plan = TensorPlan(
        canonical, "NVFP4", T_NVFP4[0], [rows, in_dim], nbytes,
        chunks_fn=lambda: _iter_nvfp4_chunks(
            coll, src_weight, rows, in_dim, chunk_bytes, nibble_order
        ),
    )
    plans.append(plan)
    return gs


def _add_text_model_plans(plans, coll, geom, nibble_order, chunk_bytes,
                          nvfp4_scales, mlp_input_scales):
    L = geom["n_layers"]
    hidden = geom["n_embd"]
    inter = geom["n_ff"]
    vocab = geom["n_vocab"]
    q_out = geom["n_head"] * geom["head_dim"]
    kv_out = geom["n_head_kv"] * geom["head_dim"]

    def add_nv(canonical, src_module, out_dim, in_dim):
        src_weight = src_module + ".weight"
        gs = _plan_nvfp4_from_source(
            plans, coll, canonical, src_weight, out_dim, in_dim, nibble_order, chunk_bytes
        )
        nvfp4_scales[canonical] = gs
        in_scale_name = src_module + ".input_scale"
        if coll.has(in_scale_name):
            v = coll.read_scalar_f32(in_scale_name)
            if not math.isfinite(v):
                raise ConvertError(f"{in_scale_name}: non-finite input_scale")
            mlp_input_scales[canonical] = v

    # Globals
    add_nv("token_embd.weight", "model.language_model.embed_tokens", vocab, hidden)
    add_nv("output.weight", "lm_head", vocab, hidden)
    final_norm_src = "model.language_model.norm.weight"
    _require_source(coll, final_norm_src)
    final_w = _read_norm_f32(coll, final_norm_src, hidden)
    _add_norm_plan(plans, "output_norm.weight", final_w)  # UNSHIFTED final norm

    for i in range(L):
        pfx = f"model.language_model.layers.{i}."
        # 4 per-layer norms, stored ALREADY SHIFTED (1 + w) as F32.
        for canon_suffix, src_suffix in (
            ("attn_norm", "input_layernorm"),
            ("post_attn_norm", "post_attention_layernorm"),
            ("ffn_norm", "pre_feedforward_layernorm"),
            ("post_ffn_norm", "post_feedforward_layernorm"),
        ):
            src = pfx + src_suffix + ".weight"
            _require_source(coll, src)
            w = _read_norm_f32(coll, src, hidden)
            shifted = (w.astype(np.float32) + np.float32(1.0)).astype(np.float32)
            _add_norm_plan(plans, f"blk.{i}.{canon_suffix}.weight", shifted)

        add_nv(f"blk.{i}.attn_q.weight", pfx + "self_attn.q_proj", q_out, hidden)
        add_nv(f"blk.{i}.attn_k.weight", pfx + "self_attn.k_proj", kv_out, hidden)
        add_nv(f"blk.{i}.attn_v.weight", pfx + "self_attn.v_proj", kv_out, hidden)
        add_nv(f"blk.{i}.attn_gate.weight", pfx + "self_attn.gate_proj", q_out, hidden)
        add_nv(f"blk.{i}.attn_output.weight", pfx + "self_attn.o_proj", hidden, q_out)
        add_nv(f"blk.{i}.ffn_gate.weight", pfx + "mlp.gate_proj", inter, hidden)
        add_nv(f"blk.{i}.ffn_up.weight", pfx + "mlp.up_proj", inter, hidden)
        add_nv(f"blk.{i}.ffn_down.weight", pfx + "mlp.down_proj", hidden, inter)


# ------------------------------------------------------------------ pack: text model
def pack_text_model(model_dir, out, ablation="none", ablation_path=None,
                    ablation_dir=None, nibble_order="lo-even", name=None,
                    force=False, chunk_bytes=DEFAULT_CHUNK_BYTES, quiet=False,
                    extra_meta=None):
    if nibble_order not in NIBBLE_ORDERS:
        raise ConvertError(f"unknown nibble order {nibble_order!r}")
    t_start = time.time()
    model_dir = pathlib.Path(model_dir)
    out = pathlib.Path(out)
    if out.exists() and not force:
        raise ConvertError(f"{out} exists (use --force to overwrite)")
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise ConvertError(f"missing {cfg_path}")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    geom = build_text_geometry(config)

    tok_path = model_dir / "tokenizer.json"
    if not tok_path.is_file():
        raise ConvertError(f"missing tokenizer.json at {tok_path}")
    tok_bytes = tok_path.read_bytes()
    tpl_path = model_dir / "chat_template.jinja"
    tpl_bytes = tpl_path.read_bytes() if tpl_path.is_file() else None

    abl = load_ablation(ablation, ablation_path, geom["n_layers"], geom["n_embd"], ablation_dir)
    geom["ablation_rank"] = int(abl["rank"])
    geom["ablation_recipe"] = abl["recipe"]

    coll = SafetensorsCollection(model_dir)
    smoke_cfg = None
    try:
        plans = []
        nvfp4_scales = OrderedDict()
        mlp_input_scales = OrderedDict()
        _add_text_model_plans(
            plans, coll, geom, nibble_order, chunk_bytes, nvfp4_scales, mlp_input_scales
        )
        _add_ablation_plans(plans, abl, geom["n_layers"], geom["n_embd"])
        weights_bytes = assign_tensor_offsets(plans)

        # Write tokenizer sections before weights.
        tok_sections = [("tokenizer.json", tok_bytes)]
        if tpl_bytes is not None:
            tok_sections.append(("chat_template.jinja", tpl_bytes))
        # Optionally pass tokenizer_config.json if next to tokenizer (useful metadata).
        tok_cfg_path = model_dir / "tokenizer_config.json"
        if tok_cfg_path.is_file():
            tok_sections.append(("tokenizer_config.json", tok_cfg_path.read_bytes()))

        partial = out.with_name(f".{out.name}.{uuid.uuid4().hex}.partial")
        writer = ModelWriter(str(partial), exclusive=True)
        try:
            for sec_name, data in tok_sections:
                writer.add_bytes(sec_name, data)
            writer.add_stream(
                "weights", weights_bytes,
                prefetch_chunks(weights_stream(plans, weights_bytes)),
            )

            tensors_meta = {}
            for p in plans:
                tensors_meta[p.name] = {
                    "type": p.type_name,
                    "type_id": p.type_id,
                    "shape": p.shape,
                    "bytes": p.nbytes,
                    "offset": p.offset,
                    "section": "weights",
                }
            meta = OrderedDict()
            meta["format"] = "basalt"
            meta["version"] = 2
            meta["name"] = name or "Muse-Glimmer-1.5-30B-NVFP4"
            meta["converter"] = {"tool": "tools/pack_glimmer_basalt.py", "nibble_order": nibble_order}
            meta["arch"] = "muse_glimmer"
            meta["geometry"] = geom
            meta["tensors"] = tensors_meta
            meta["sections"] = {
                "weights": {"bytes": weights_bytes, "tensor_align": TENSOR_ALIGN},
                "tokenizer": {"section": "tokenizer.json", "bytes": len(tok_bytes)},
            }
            if tpl_bytes is not None:
                meta["sections"]["tokenizer"]["chat_template_section"] = "chat_template.jinja"
            meta["tokenizer"] = {
                "section": "tokenizer.json",
                "chat_template_section": "chat_template.jinja" if tpl_bytes is not None else None,
                "vocab_size": geom["n_vocab"],
                "bos_token_id": geom["bos_token_id"],
                "eos_token_id": geom["eos_token_id"],
                "eom_token_id": geom["eom_token_id"],
                "pad_token_id": geom["pad_token_id"],
                "eos_token_ids": [200001, 200008],
            }
            meta["nvfp4_scales"] = nvfp4_scales
            meta["mlp_input_scales"] = mlp_input_scales
            meta["ablation"] = {
                "kind": abl["kind"],
                "rank": abl["rank"],
                "recipe": abl["recipe"],
                "source": abl.get("source"),
                "metadata": abl.get("metadata"),
            }
            meta["source"] = {
                "model_dir": str(model_dir),
                "files": sorted(p.name for p in model_dir.glob("model-*.safetensors"))
                or [f.name for f in model_dir.glob("*.safetensors")],
            }
            if extra_meta:
                meta.update(extra_meta)
            writer.add_bytes(
                "meta",
                json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            )
            writer.close()
            os.replace(partial, out)
        except BaseException:
            try:
                writer.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
            raise
    finally:
        coll.close()
    if not quiet:
        size_gib = out.stat().st_size / (1 << 30)
        print(
            f"done: {len(plans)} tensors, {len(writer.entries)} sections, "
            f"{size_gib:.3f} GiB, {time.time() - t_start:.1f} s -> {out}",
            flush=True,
        )
    return out


# ------------------------------------------------------------------ pack: DFlash-2 assistant
def build_dflash2_geometry(config):
    try:
        hidden = int(config["hidden_size"])
        inter = int(config["intermediate_size"])
        n_layers = int(config["num_hidden_layers"])
        n_head = int(config["num_attention_heads"])
        n_head_kv = int(config["num_key_value_heads"])
        head_dim = int(config["head_dim"])
        vocab = int(config["vocab_size"])
    except (KeyError, TypeError, ValueError) as e:
        raise ConvertError(f"assistant config.json missing/invalid field: {e}") from e
    dfc = config.get("dflash_config") or {}
    eos = config.get("eos_token_id", 200001)
    geom = {
        "n_layers": n_layers,
        "n_embd": hidden,
        "n_ff": inter,
        "n_vocab": vocab,
        "n_head": n_head,
        "n_head_kv": n_head_kv,
        "head_dim": head_dim,
        "sliding_window": int(config.get("sliding_window", 2048)),
        "rms_norm_eps": float(config.get("rms_norm_eps", 1e-5)),
        "rope_theta": float((config.get("rope_parameters") or {}).get("rope_theta", 500000.0)),
        "layer_types": config.get("layer_types"),
        "is_causal": bool(config.get("is_causal", False)),
        "num_target_layers": int(config.get("num_target_layers", 52)),
        "block_size": int(dfc.get("block_size", 16)),
        "mask_token_id": int(dfc.get("mask_token_id", 201818)),
        "target_layer_ids": [int(x) for x in dfc.get("target_layer_ids", [1, 13, 25, 37, 49])],
        "conv_kernel_size": int(dfc.get("conv_kernel_size", 2)),
        "conv_group_size": int(dfc.get("conv_group_size", 16)),
        "selector_rank": int(dfc.get("selector_rank", 256)),
        "selector_top_k": int(dfc.get("selector_top_k", 16)),
        "bos_token_id": int(config.get("bos_token_id", 200000)),
        "eos_token_id": eos if isinstance(eos, list) else int(eos),
        "pad_token_id": int(config.get("pad_token_id", 200018)),
        "norms_pre_shifted": False,
        "quant_algo": (config.get("quantization_config") or {}).get("quant_algo",
                                                                    "W4A16_NVFP4"),
        "role": "dflash2_assistant",
    }
    return geom


def _iter_raw_tensor_chunks(st, name, chunk_bytes):
    e = st.entries[name]
    off = 0
    while off < e["nbytes"]:
        take = min(chunk_bytes, e["nbytes"] - off)
        yield st.read_slice(name, off, take)
        off += take


def pack_dflash2_model(model_dir, out, nibble_order="lo-even", name=None,
                       force=False, chunk_bytes=DEFAULT_CHUNK_BYTES, quiet=False):
    if nibble_order not in NIBBLE_ORDERS:
        raise ConvertError(f"unknown nibble order {nibble_order!r}")
    t_start = time.time()
    model_dir = pathlib.Path(model_dir)
    out = pathlib.Path(out)
    if out.exists() and not force:
        raise ConvertError(f"{out} exists (use --force to overwrite)")
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise ConvertError(f"missing {cfg_path}")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    geom = build_dflash2_geometry(config)

    coll = SafetensorsCollection(model_dir)
    try:
        names = sorted(coll.names())
        internal = set()
        nvfp4_scales = OrderedDict()
        mlp_input_scales = OrderedDict()
        plans = []
        for src_name in names:
            if src_name.endswith(".weight_scale") or src_name.endswith(".weight_scale_2") \
                    or src_name.endswith(".input_scale"):
                internal.add(src_name)
        for src_name in names:
            if src_name in internal:
                continue
            base = src_name.removesuffix(".weight")
            if src_name.endswith(".weight") and coll.has(base + ".weight_scale") \
                    and coll.has(base + ".weight_scale_2"):
                scale_name = base + ".weight_scale"
                gs_name = base + ".weight_scale_2"
                w_info = coll.info(src_name)
                s_info = coll.info(scale_name)
                if w_info["dtype"] != "U8":
                    raise ConvertError(
                        f"{src_name}: NVFP4 weight dtype is {w_info['dtype']}, expected U8"
                    )
                if s_info["dtype"] not in ("U8", "F8_E4M3"):
                    raise ConvertError(
                        f"{scale_name}: NVFP4 scale dtype is {s_info['dtype']}, expected U8 or F8_E4M3"
                    )
                if len(w_info["shape"]) != 2:
                    raise ConvertError(f"{src_name}: weight must be 2D, got {w_info['shape']}")
                rows, half = int(w_info["shape"][0]), int(w_info["shape"][1])
                in_dim = 2 * half
                if in_dim % NVFP4_BLOCK_ELEMS:
                    raise ConvertError(
                        f"{src_name}: in_dim {in_dim} is not a multiple of {NVFP4_BLOCK_ELEMS}"
                    )
                if list(s_info["shape"]) != [rows, in_dim // 16]:
                    raise ConvertError(
                        f"{src_name}: weight_scale shape {s_info['shape']} != "
                        f"[{rows}, {in_dim // 16}]"
                    )
                gs = coll.read_scalar_f32(gs_name)
                if not math.isfinite(gs) or gs <= 0.0:
                    raise ConvertError(f"{src_name}: invalid global scale {gs}")
                nvfp4_scales[src_name] = gs
                nb = in_dim // NVFP4_BLOCK_ELEMS
                nbytes = rows * nb * NVFP4_BLOCK_BYTES
                plans.append(TensorPlan(
                    src_name, "NVFP4", T_NVFP4[0], [rows, in_dim], nbytes,
                    chunks_fn=lambda n=src_name, r=rows, d=in_dim: _iter_nvfp4_chunks(
                        coll, n, r, d, chunk_bytes, nibble_order
                    ),
                ))
                in_scale_name = base + ".input_scale"
                if coll.has(in_scale_name):
                    v = coll.read_scalar_f32(in_scale_name)
                    if not math.isfinite(v):
                        raise ConvertError(f"{in_scale_name}: non-finite input_scale")
                    mlp_input_scales[src_name] = v
                continue

            # Non-NVFP4 tensor (conv kernels, selector, norms, base_kernel, codebooks).
            info = coll.info(src_name)
            st = coll.file_for(src_name)
            dtype = info["dtype"]
            shape = info["shape"]
            nbytes_src = info["nbytes"]
            if dtype == "BF16":
                type_name, type_id, shape_out, nbytes_out = "BF16", T_BF16[0], shape, nbytes_src
                chunks_fn = lambda n=src_name: _iter_raw_tensor_chunks(
                    coll.file_for(n), n, chunk_bytes
                )
            elif dtype == "F32":
                type_name, type_id, shape_out, nbytes_out = "F32", T_F32[0], shape, nbytes_src
                chunks_fn = lambda n=src_name: _iter_raw_tensor_chunks(
                    coll.file_for(n), n, chunk_bytes
                )
            elif dtype in ("F16", "F64"):
                arr = st.read_array(src_name).astype(np.float32)
                data = np.ascontiguousarray(arr, dtype="<f4").tobytes()
                type_name, type_id, shape_out, nbytes_out = "F32", T_F32[0], shape, len(data)
                chunks_fn = (lambda d=data: iter([d]))
            else:
                raise ConvertError(
                    f"unsupported non-quantized tensor dtype {dtype} for {src_name}"
                )
            plans.append(TensorPlan(
                src_name, type_name, type_id, shape_out, nbytes_out,
                chunks_fn=chunks_fn,
            ))
        for s in internal:
            base = s.removesuffix(".weight_scale").removesuffix(".weight_scale_2")
            if s.endswith(".input_scale"):
                base = s.removesuffix(".input_scale")
            if s.endswith("weight_scale") or s.endswith("weight_scale_2"):
                if not coll.has(base + ".weight"):
                    raise ConvertError(f"{s}: orphan quantized scale (no matching weight)")

        weights_bytes = assign_tensor_offsets(plans)
        tok_sections = []
        if (model_dir / "tokenizer.json").is_file():
            tok_sections.append(("tokenizer.json", (model_dir / "tokenizer.json").read_bytes()))
        if (model_dir / "chat_template.jinja").is_file():
            tok_sections.append(("chat_template.jinja",
                                 (model_dir / "chat_template.jinja").read_bytes()))

        partial = out.with_name(f".{out.name}.{uuid.uuid4().hex}.partial")
        writer = ModelWriter(str(partial), exclusive=True)
        try:
            for sec_name, data in tok_sections:
                writer.add_bytes(sec_name, data)
            writer.add_stream(
                "weights", weights_bytes,
                prefetch_chunks(weights_stream(plans, weights_bytes)),
            )
            tensors_meta = {}
            for p in plans:
                tensors_meta[p.name] = {
                    "type": p.type_name, "type_id": p.type_id,
                    "shape": p.shape, "bytes": p.nbytes,
                    "offset": p.offset, "section": "weights",
                }
            meta = OrderedDict()
            meta["format"] = "basalt"
            meta["version"] = 2
            meta["name"] = name or "Muse-Glimmer-1.5-30B-DFlash2-NVFP4"
            meta["converter"] = {"tool": "tools/pack_glimmer_basalt.py",
                                 "mode": "dflash2", "nibble_order": nibble_order}
            meta["arch"] = "muse_glimmer_dflash2"
            meta["role"] = "dflash2_assistant"
            meta["sidecar_for"] = "muse_glimmer"
            meta["geometry"] = geom
            meta["tensors"] = tensors_meta
            meta["nvfp4_scales"] = nvfp4_scales
            meta["mlp_input_scales"] = mlp_input_scales
            meta["sections"] = {"weights": {"bytes": weights_bytes,
                                            "tensor_align": TENSOR_ALIGN}}
            meta["source"] = {"model_dir": str(model_dir),
                              "files": sorted(p.name for p in model_dir.glob("*.safetensors"))}
            writer.add_bytes(
                "meta",
                json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            )
            writer.close()
            os.replace(partial, out)
        except BaseException:
            try:
                writer.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
            raise
    finally:
        coll.close()
    if not quiet:
        size_gib = out.stat().st_size / (1 << 30)
        print(
            f"done (dflash2): {len(plans)} tensors, {len(writer.entries)} sections, "
            f"{size_gib:.3f} GiB, {time.time() - t_start:.1f} s -> {out}",
            flush=True,
        )
    return out


# ------------------------------------------------------------------ nibble-order check CLI
def run_nibble_order_check(model_dir, tensor=None, rows=64, reference_dir=None,
                           nibble_order="lo-even"):
    coll = SafetensorsCollection(model_dir)
    ref_coll = SafetensorsCollection(reference_dir) if reference_dir else None
    try:
        if tensor is None:
            # Pick the first quantized weight found in the index.
            for n in sorted(coll.names()):
                base = n.removesuffix(".weight")
                if n.endswith(".weight") and coll.has(base + ".weight_scale") \
                        and coll.has(base + ".weight_scale_2"):
                    tensor = n
                    break
            if tensor is None:
                raise ConvertError(f"{model_dir}: no NVFP4 quantized tensor found")
        base = tensor.removesuffix(".weight")
        for req in (tensor, base + ".weight_scale", base + ".weight_scale_2"):
            if not coll.has(req):
                raise ConvertError(f"missing {req}")
        w_info = coll.info(tensor)
        s_info = coll.info(base + ".weight_scale")
        rows = max(1, min(int(rows), int(w_info["shape"][0])))
        in_dim = 2 * int(w_info["shape"][1])
        w_raw = coll.file_for(tensor).read_slice(tensor, 0, rows * (in_dim // 2))
        s_raw = coll.file_for(base + ".weight_scale").read_slice(
            base + ".weight_scale", 0, rows * (in_dim // 16)
        )
        w = np.frombuffer(w_raw, np.uint8).reshape(rows, in_dim // 2)
        s = np.frombuffer(s_raw, np.uint8).reshape(rows, in_dim // 16)
        gs = coll.read_scalar_f32(base + ".weight_scale_2")
        ref = None
        ref_info = None
        if ref_coll is not None:
            ref_name = tensor if ref_coll.has(tensor) else base + ".weight"
            if ref_coll.has(ref_name):
                rinfo = ref_coll.info(ref_name)
                if rinfo["shape"] == [rows, in_dim] or rinfo["shape"] == [
                    int(w_info["shape"][0]), in_dim
                ]:
                    ref = ref_coll.file_for(ref_name).read_array(ref_name).astype(np.float32)
                    if ref.shape[0] > rows:
                        ref = ref[:rows]
                    ref_info = ref_name
        report = check_nibble_order(w, s, gs, ref)
        report["tensor"] = tensor
        report["global_scale"] = gs
        report["rows_checked"] = rows
        report["full_shape"] = [int(w_info["shape"][0]), in_dim]
        report["reference_tensor"] = ref_info
        report["pack_nibble_order"] = nibble_order
        print(json.dumps(report, indent=2, sort_keys=True))
        return report
    finally:
        coll.close()
        if ref_coll is not None:
            ref_coll.close()


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mode", choices=["text", "dflash2", "check-nibble-order"],
                    default="text")
    ap.add_argument("--model-dir", required=True,
                    help="HF model directory (or a single .safetensors file for checks)")
    ap.add_argument("--out", default=None, help="output .basalt pack")
    ap.add_argument("--name", default=None)
    ap.add_argument("--ablation", choices=["none", "openuncensored", "mrfakename"],
                    default="none")
    ap.add_argument("--ablation-path", default=None,
                    help="override ablation file path")
    ap.add_argument("--ablation-dir", default=None,
                    help=f"ablation directory (default {DEFAULT_ABLATION_DIR})")
    ap.add_argument("--nibble-order", choices=list(NIBBLE_ORDERS), default="lo-even",
                    help="ModelOpt FP4 nibble order (default lo-even: lo=even col)")
    ap.add_argument("--chunk-bytes", type=int, default=DEFAULT_CHUNK_BYTES,
                    help="streaming chunk target in bytes (default 32 MiB)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tensor", default=None,
                    help="tensor name for --mode check-nibble-order")
    ap.add_argument("--rows", type=int, default=64,
                    help="rows to inspect in --mode check-nibble-order")
    ap.add_argument("--reference-dir", default=None,
                    help="optional BF16/F32 reference model dir for nibble-order check")
    a = ap.parse_args(argv)
    try:
        if a.mode == "check-nibble-order":
            run_nibble_order_check(
                a.model_dir, tensor=a.tensor, rows=a.rows,
                reference_dir=a.reference_dir, nibble_order=a.nibble_order,
            )
            return
        if not a.out:
            raise ConvertError("--out is required for packing")
        if a.chunk_bytes <= 0:
            raise ConvertError("--chunk-bytes must be positive")
        if a.mode == "text":
            pack_text_model(
                a.model_dir, a.out, ablation=a.ablation,
                ablation_path=a.ablation_path, ablation_dir=a.ablation_dir,
                nibble_order=a.nibble_order, name=a.name,
                force=a.force, chunk_bytes=a.chunk_bytes,
            )
        else:
            pack_dflash2_model(
                a.model_dir, a.out, nibble_order=a.nibble_order, name=a.name,
                force=a.force, chunk_bytes=a.chunk_bytes,
            )
    except ConvertError as e:
        raise SystemExit(f"pack_glimmer_basalt: {e}")


if __name__ == "__main__":
    main()
