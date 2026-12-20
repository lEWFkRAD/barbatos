#!/usr/bin/env python3
"""Pack AtomicChat/GSQ-RCO DeepSeek-V4.1-Flash GGUF shards into BASALTMF v2 (.basalt).

The packer is standalone (no Barbatos or Basalt install needed) and writes:
  tokenizer/*       tokenizer assets extracted from shard 1 metadata
  dense             float tensors (F32/F16/BF16), 64-byte aligned
  dense.index       dense index v3 rows for every non-expert/non-engram tensor
  experts           routed experts, raw bytes copied with ZERO re-quantization
  experts.layout    v5/v7 per-layer types, or v8 per-expert types in hybrid mode
  gguf              every non-expert/non-engram tensor, 4096-byte aligned
  engram            per_layer_token_embd.weight, 2 MiB/4096-byte aligned, streamed
  vision/mmproj     optional projector GGUF
  dspark/gguf       optional DSpark drafter GGUF (original, or rebuilt without experts)
  dspark/experts    optional NVFP4 repacked DSpark routed experts (type 40)
  dspark/experts.layout
  meta              JSON manifest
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
DENSE_ALIGN = 64
HEADER = struct.Struct("<8sIIQ40s")
ENTRY = struct.Struct("<64sQQ32s16s")
MAX_SECTIONS = (HEADER_BYTES - HEADER.size) // ENTRY.size

# ------------------------------------------------------------------ GGUF v3 reader
GGUF_MAGIC = 0x46554747
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 31: "Q4_0_4_4", 32: "Q4_0_4_8", 33: "Q4_0_8_8",
    34: "TQ1_0", 35: "TQ2_0", 36: "IQ4_NL_4_4", 37: "IQ4_NL_4_8", 38: "IQ4_NL_8_8",
    39: "MXFP4", 40: "NVFP4", 41: "Q4_0_8_8", 42: "Q2_0", 43: "F8_E4M3_RAW", 44: "F8_E4M3",
    45: "NVFP4_PLANES", 46: "MXFP8",
}
GGUF_META = {
    0: ("u8", 1), 1: ("i8", 1), 2: ("u16", 2), 3: ("i16", 2), 4: ("u32", 4), 5: ("i32", 4),
    6: ("f32", 4), 7: ("bool", 1), 8: ("string", None), 9: ("array", None),
    10: ("u64", 8), 11: ("i64", 8), 12: ("f64", 8),
}
BLOCK_GEOMETRY = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "F64": (1, 8),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q8_1": (32, 36),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176),
    "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98), "IQ1_S": (256, 50),
    "IQ4_NL": (32, 18), "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136),
    "IQ1_M": (256, 56), "Q2_0": (64, 18), "MXFP4": (32, 17), "NVFP4": (64, 36),
    "F8_E4M3": (1, 1), "F8_E4M3_RAW": (1, 1), "NVFP4_PLANES": (64, 36), "MXFP8": (128, 132),
}
FLOAT_TYPES = frozenset({"F32", "F16", "BF16"})
TYPE_ID = {
    "F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 8, "Q5_K": 13, "Q6_K": 14,
    "IQ2_XXS": 16, "IQ2_XS": 17, "IQ1_S": 19, "IQ4_NL": 20, "IQ2_S": 22,
    "IQ1_M": 29, "BF16": 30, "MXFP4": 39, "NVFP4": 40, "F8_E4M3_RAW": 43,
}
DENSE_KIND = {"BF16": "4", "F16": "5", "F32": "2"}


class ConvertError(Exception):
    pass


class TensorInfo:
    __slots__ = ("name", "shape", "type_id", "type_name", "offset")

    def __init__(self, name, shape, type_id, offset):
        self.name = name
        self.shape = list(shape)
        self.type_id = type_id
        self.type_name = GGML_TYPES.get(type_id, f"type{type_id}")
        self.offset = offset

    @property
    def elements(self):
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    def expected_bytes(self):
        geom = BLOCK_GEOMETRY.get(self.type_name)
        if geom is None:
            return None
        elems, nbytes = geom
        if self.elements % elems:
            return None
        return self.elements // elems * nbytes


class GGUFFile:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.metadata = OrderedDict()
        self.meta_types = {}
        self.tensors = []
        self.version = 0
        self.n_kv = 0
        self.alignment = 32
        self.metadata_raw = b""
        self.metadata_end = 0
        self.tensor_info_end = 0
        self.data_start = 0
        with self.path.open("rb") as fh:
            self._parse(fh)

    def _str(self, fh):
        (n,) = struct.unpack("<Q", fh.read(8))
        return fh.read(n).decode("utf-8", "replace")

    def _value(self, fh):
        (t,) = struct.unpack("<I", fh.read(4))
        name, size = GGUF_META[t]
        if name == "string":
            return self._str(fh), name
        if name == "array":
            (et,) = struct.unpack("<I", fh.read(4))
            (count,) = struct.unpack("<Q", fh.read(8))
            ename, esize = GGUF_META[et]
            if ename == "string":
                return [self._str(fh) for _ in range(count)], "array:string"
            fmt = {"u8": "B", "i8": "b", "u16": "H", "i16": "h", "u32": "I", "i32": "i",
                   "f32": "f", "bool": "?", "u64": "Q", "i64": "q", "f64": "d"}[ename]
            raw = fh.read(esize * count)
            return list(struct.unpack(f"<{count}{fmt}", raw)), "array:" + ename
        fmt = {"u8": "B", "i8": "b", "u16": "H", "i16": "h", "u32": "I", "i32": "i",
               "f32": "f", "bool": "?", "u64": "Q", "i64": "q", "f64": "d"}[name]
        return struct.unpack(f"<{fmt}", fh.read(size))[0], name

    def _parse(self, fh):
        magic = struct.unpack("<I", fh.read(4))[0]
        if magic != GGUF_MAGIC:
            raise ConvertError(f"{self.path.name}: not a GGUF file (magic {magic:#x})")
        self.version, n_tensors, self.n_kv = struct.unpack("<IQQ", fh.read(20))
        if self.version != 3:
            raise ConvertError(f"{self.path.name}: GGUF v{self.version}, this reader handles v3")
        for _ in range(self.n_kv):
            key = self._str(fh)
            val, ty = self._value(fh)
            self.metadata[key] = val
            self.meta_types[key] = ty
        self.metadata_end = fh.tell()
        fh.seek(24)
        self.metadata_raw = fh.read(self.metadata_end - 24)
        fh.seek(self.metadata_end)
        for _ in range(n_tensors):
            name = self._str(fh)
            (n_dims,) = struct.unpack("<I", fh.read(4))
            shape = list(struct.unpack(f"<{n_dims}Q", fh.read(8 * n_dims)))
            type_id, offset = struct.unpack("<IQ", fh.read(12))
            self.tensors.append(TensorInfo(name, shape, type_id, offset))
        self.tensor_info_end = fh.tell()
        align = self.metadata.get("general.alignment")
        if isinstance(align, int) and align > 0:
            self.alignment = align
        pos = self.tensor_info_end
        self.data_start = (pos + self.alignment - 1) // self.alignment * self.alignment


# ------------------------------------------------------------------ shards and source model
def expand_shards(first):
    p = pathlib.Path(first)
    if p.is_dir():
        cands = sorted(p.glob("*-00001-of-*.gguf"))
        if len(cands) == 1:
            p = cands[0]
        else:
            gs = sorted(x for x in p.glob("*.gguf") if x.is_file())
            if len(gs) == 1:
                p = gs[0]
            else:
                raise ConvertError(f"{p}: expected one shard set, found {len(gs)} .gguf files")
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", p.name)
    if not m:
        return [p]
    total = int(m.group(2))
    base = p.name[:m.start()]
    paths = [p.with_name(base + f"-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]
    missing = [str(x) for x in paths if not x.is_file()]
    if missing:
        raise ConvertError("missing model shards: " + ", ".join(missing))
    return paths


def check_split(files):
    n = len(files)
    meta0 = files[0].metadata
    if n == 1:
        if int(meta0.get("split.count", 1)) > 1:
            raise ConvertError(f"{files[0].path.name} is shard 1 of {meta0['split.count']}, but its name has no "
                               "-00001-of-0000N.gguf to find the others by")
        return
    if "general.architecture" not in meta0:
        raise ConvertError(f"{files[0].path.name} has no general.architecture; the first shard of a split model "
                           "carries the metadata")
    total = meta0.get("split.tensors.count")
    for i, g in enumerate(files):
        md = g.metadata
        if md.get("split.count") != n or md.get("split.no") != i or \
                (total is not None and md.get("split.tensors.count") != total):
            raise ConvertError(f"{g.path.name} does not declare itself shard {i + 1} of {n} of this model "
                               "(split.count / split.no / split.tensors.count)")
    if total is not None and sum(len(g.tensors) for g in files) != total:
        raise ConvertError(f"the {n} shards hold {sum(len(g.tensors) for g in files)} tensors, but "
                           f"split.tensors.count is {total}")


class SourceModel:
    def __init__(self, paths, size_of=None):
        self.paths = [pathlib.Path(p) for p in paths]
        self.files = [GGUFFile(p) for p in self.paths]
        self.sizes = [p.stat().st_size for p in self.paths]
        check_split(self.files)
        self.size_of = size_of or (lambda name, t: t.expected_bytes())
        self.where = {}
        for p, g, size in zip(self.paths, self.files, self.sizes):
            for t in g.tensors:
                n = self.size_of(t.name, t)
                if n is None or g.data_start + t.offset + n > size:
                    raise ConvertError(f"{p.name}: unsupported or truncated tensor {t.name}")
                if t.name in self.where:
                    raise ConvertError(f"{p.name}: duplicate tensor {t.name}")
                self.where[t.name] = (g, t, p)

    def abs_range(self, name):
        g, t, p = self.where[name]
        return p, g.data_start + t.offset, self.size_of(name, t)


# ------------------------------------------------------------------ byte I/O helpers
def _read_exact_fd(fd, off, n):
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    if hasattr(os, "preadv"):
        while got < n:
            k = os.preadv(fd, [mv[got:]], off + got)
            if k <= 0:
                raise IOError(f"short read at {off + got}")
            got += k
    else:
        os.lseek(fd, off, os.SEEK_SET)
        while got < n:
            k = os.read(fd, n - got)
            if not k:
                raise IOError(f"short read at {off + got}")
            buf[got:got + k] = k
            got += k
    return bytes(buf)


def pread_exact(path, off, n):
    fd = os.open(path, os.O_RDONLY)
    try:
        return _read_exact_fd(fd, off, n)
    finally:
        os.close(fd)


def pread_chunks(path, off, size, chunk=COPY_CHUNK):
    fd = os.open(path, os.O_RDONLY)
    try:
        pos, left = off, size
        while left > 0:
            take = min(chunk, left)
            buf = _read_exact_fd(fd, pos, take)
            if hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(fd, pos, take, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            yield buf
            pos += take
            left -= take
    finally:
        os.close(fd)


def align_up(n, a):
    return (n + a - 1) // a * a


# ------------------------------------------------------------------ BASALTMF v2 writer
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
        if len(name.encode()) >= 64:
            raise ConvertError(f"section name too long: {name}")
        if any(e[0] == name for e in self.entries):
            raise ConvertError(f"duplicate section: {name}")
        if len(self.entries) >= MAX_SECTIONS:
            raise ConvertError("too many sections")
        off = align_up(self.f.tell(), SECTION_ALIGN)
        self.f.write(b"\0" * (off - self.f.tell()))
        return off

    def add_bytes(self, name, data):
        off = self._start(name)
        self.f.write(data)
        self.entries.append((name, off, len(data), hashlib.sha256(data).digest()))

    def add_chunks(self, name, chunks):
        off = self._start(name)
        h = hashlib.sha256()
        n = 0
        for b in chunks:
            if not b:
                continue
            h.update(b)
            self.f.write(b)
            n += len(b)
        self.entries.append((name, off, n, h.digest()))
        return n

    def add_copy(self, name, src, offset, size, chunk=COPY_CHUNK):
        off = self._start(name)
        h = hashlib.sha256()
        n = 0
        for b in pread_chunks(src, offset, size, chunk):
            h.update(b)
            self.f.write(b)
            n += len(b)
        if n != size:
            raise ConvertError(f"section {name}: copied {n} bytes, expected {size}")
        self.entries.append((name, off, n, h.digest()))
        return n

    def add_parts(self, name, parts, align=TENSOR_ALIGN):
        off = self._start(name)
        h = hashlib.sha256()
        pos, offsets = 0, []

        def put(b):
            nonlocal pos
            if b:
                h.update(b)
                self.f.write(b)
                pos += len(b)

        for part in parts:
            pad = (-pos) % align
            if pad:
                put(b"\0" * pad)
            offsets.append(pos)
            if isinstance(part, (bytes, bytearray)):
                put(bytes(part))
                continue
            src, o, size = part
            for b in pread_chunks(src, o, size):
                put(b)
        self.entries.append((name, off, pos, h.digest()))
        return offsets

    def close(self):
        end = self.f.tell()
        self.f.seek(0)
        self.f.write(HEADER.pack(MAGIC, VERSION, len(self.entries), end, b"\0" * 40))
        for name, off, n, digest in self.entries:
            self.f.write(ENTRY.pack(name.encode(), off, n, digest, b"\0" * 16))
        self.f.close()


# ------------------------------------------------------------------ DeepSeek-V4.1 rules
ENGRAM_TENSOR = "per_layer_token_embd.weight"
ENGRAM_SECTION = "engram"
ENGRAM_ROW_VALUES = 256
IQ4_NL, Q5_K, Q6_K, MXFP4, MXFP8 = 20, 13, 14, 39, 43
ENGRAM_BLOCKS = {IQ4_NL: (32, 18), Q5_K: (256, 176), Q6_K: (256, 210), MXFP4: (32, 17), MXFP8: (32, 33)}
ENGRAM_TYPES = "IQ4_NL, Q5_K, Q6_K, MXFP4 or MXFP8"
P = "deepseek41."
GEOMETRY_KEYS = (
    "block_count", "context_length", "embedding_length", "attention.head_count", "attention.head_count_kv",
    "attention.key_length", "attention.value_length", "attention.q_lora_rank", "attention.sliding_window",
    "attention.output_group_count", "attention.output_lora_rank", "rope.dimension_count", "rope.freq_base",
    "attention.compress_rope_freq_base", "rope.scaling.factor", "rope.scaling.original_context_length",
    "attention.layer_norm_rms_epsilon",
    "expert_count", "expert_used_count", "expert_shared_count", "expert_feed_forward_length",
    "expert_gating_func", "expert_weights_scale", "expert_weights_norm", "swiglu_clamp_exp", "swiglu_clamp_shexp",
    "attention.indexer.head_count", "attention.indexer.key_length", "attention.indexer.top_k",
    "attention.compress_ratios", "hyper_connection.count", "hyper_connection.sinkhorn_iterations",
    "hyper_connection.epsilon", "embedding_length_out", "hash_layer_count",
)
ENGRAM_KEYS = (
    "ple.layers", "ple.ngram_size", "ple.heads_per_ngram", "ple.layer_multipliers", "ple.head_offsets",
    "ple.head_vocab_sizes", "embedding_length_per_layer_input", "engram.vocab_size", "engram.pad_token_id",
    "engram.compressed_vocab_size",
)
MIT = """MIT License

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
ROLES = ("gate", "up", "down")
EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")


def engram_row_bytes(type_id, row_values=ENGRAM_ROW_VALUES):
    block = ENGRAM_BLOCKS.get(type_id)
    if block is None or row_values <= 0 or row_values % block[0]:
        return 0
    return row_values // block[0] * block[1]


def engram_size_of(name, t):
    if name == ENGRAM_TENSOR and t.type_id in ENGRAM_BLOCKS:
        rb = engram_row_bytes(t.type_id)
        if rb and len(t.shape) == 2 and int(t.shape[0]) == ENGRAM_ROW_VALUES:
            return int(t.shape[1]) * rb
    return t.expected_bytes()


def json_safe(v):
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    if isinstance(v, list):
        return [json_safe(x) for x in v]
    return v


def fingerprint(path):
    path = pathlib.Path(path)
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(COPY_CHUNK))
        f.seek(max(0, size - COPY_CHUNK))
        h.update(f.read(COPY_CHUNK))
    h.update(struct.pack("<Q", size))
    return h.hexdigest()


def source_record(path):
    path = pathlib.Path(path)
    return {"path": path.name, "size": path.stat().st_size,
            "fingerprint_sha256_first_last_64mib_and_size": fingerprint(path)}


def tokenizer_sections(kv):
    tokens = kv.get("tokenizer.ggml.tokens") or []
    merges = kv.get("tokenizer.ggml.merges") or []
    types = kv.get("tokenizer.ggml.token_type")
    pre = kv.get("tokenizer.ggml.pre", "qwen35")
    special = {k: int(v) for k, v in kv.items()
               if k.startswith("tokenizer.ggml.") and k.endswith("_token_id") and isinstance(v, int)}
    cfg = {
        "model": "gpt2", "pre": pre, "vocab_size": len(tokens), "n_merges": len(merges),
        "special_ids": special, "add_bos_token": False,
    }
    out = {
        "tokenizer/vocab.json": json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False).encode("utf-8"),
        "tokenizer/merges.txt": "\n".join(str(m) for m in merges).encode("utf-8"),
        "tokenizer/token_type.json": json.dumps(types or []).encode("utf-8"),
        "tokenizer/tokenizer.json": json.dumps(cfg, ensure_ascii=False, indent=1).encode("utf-8"),
    }
    tpl = kv.get("tokenizer.chat_template")
    if tpl:
        out["tokenizer/chat_template.jinja"] = tpl.encode("utf-8")
    return out


def collect_kv(model):
    kv = OrderedDict()
    for g in model.files:
        for k, v in g.metadata.items():
            kv.setdefault(k, json_safe(v))
    return kv


# ------------------------------------------------------------------ dense + gguf sections
def dense_plan(model, skip):
    todos = []
    for name, (g, t, p) in model.where.items():
        if name in skip:
            continue
        todos.append((name, t, p))
    return todos


def dense_chunks_and_rows(model, todos):
    rows = []

    def chunks():
        at = 0
        for name, t, p in todos:
            ne0 = int(t.shape[0])
            ne1 = math.prod(int(d) for d in t.shape[1:]) if len(t.shape) > 1 else 0
            if t.type_name in FLOAT_TYPES:
                kind = DENSE_KIND[t.type_name]
                src, off, size = model.abs_range(name)
                rows.append([name, "0", kind, str(at), str(size), "0", str(size),
                             str(ne0), str(ne1), "0", "0", "1"] + ["0"] * 7)
                for b in pread_chunks(src, off, size):
                    yield b
                pad = (-size) % DENSE_ALIGN
                if pad:
                    yield b"\0" * pad
                    at += size + pad
                else:
                    at += size
            else:
                rows.append([name, "0", "0", "0", "0", "0", "0",
                             str(ne0), str(ne1), "8", "0", "32"] + ["0"] * 7)

    return chunks(), rows


def dense_index_text(rows):
    at = 0
    for r in rows:
        r[5] = str(at)
        at += (int(r[6]) + DENSE_ALIGN - 1) // DENSE_ALIGN * DENSE_ALIGN
    out = ["# dense index v3\n", f"# align {DENSE_ALIGN} pool {at} tensors {len(rows)}\n"]
    out += [" ".join(r) + "\n" for r in rows]
    return "".join(out)


# ------------------------------------------------------------------ experts
def expert_layer_tensors(model, l):
    names = [f"blk.{l}.ffn_{r}_exps.weight" for r in ROLES]
    missing = [n for n in names if n not in model.where]
    if missing:
        raise ConvertError(f"layer {l}: missing {', '.join(missing)}")
    return names


def n_experts_for(model, n_layers):
    for l in range(n_layers):
        for n in expert_layer_tensors(model, l):
            t = model.where[n][1]
            if len(t.shape) == 3 and int(t.shape[2]) > 0:
                return int(t.shape[2])
    raise ConvertError("no routed expert tensors found")


def role_per_expert(t, n_expert, label):
    if len(t.shape) != 3 or int(t.shape[2]) != n_expert:
        raise ConvertError(f"{label} is {t.type_name} {t.shape}, expected [*, *, {n_expert}]")
    eb = t.expected_bytes()
    if eb is None or eb % n_expert:
        raise ConvertError(f"{label}: {t.type_name} {t.shape} is not whole blocks per expert")
    return eb // n_expert


def build_experts_plain(model, n_layers, n_expert, writer):
    layout = []
    off = 0
    for l in range(n_layers):
        names = expert_layer_tensors(model, l)
        ts = [model.where[n][1] for n in names]
        per = [role_per_expert(t, n_expert, n) for t, n in zip(ts, names)]
        blob = sum(per)
        layout.append((l, ts[0].type_id, ts[2].type_id, off, blob, ts[1].type_id, names, per))
        off += blob * n_expert

    def chunks():
        group = 16
        for l, gt, dt, loff, blob, ut, names, per in layout:
            ranges = [model.abs_range(n) for n in names]
            for s in range(0, n_expert, group):
                n = min(group, n_expert - s)
                blocks = []
                for (path, a, _size), pb in zip(ranges, per):
                    blocks.append(pread_exact(path, a + s * pb, n * pb))
                for e in range(n):
                    parts = []
                    for block, pb in zip(blocks, per):
                        parts.append(block[e * pb:(e + 1) * pb])
                    yield b"".join(parts)

    size = writer.add_chunks("experts", chunks())
    if size != off:
        raise ConvertError(f"experts: wrote {size} bytes, planned {off}")
    mixed = any(gt != ut for _, gt, _, _, _, ut, _, _ in layout)
    if mixed:
        head = (f"# experts v7: layer gu_type d_type offset blob_bytes up_type "
                f"(n_expert {n_expert}, total {off})\n")
        text = head + "".join(f"{l} {gt} {dt} {loff} {blob} {ut}\n"
                              for l, gt, dt, loff, blob, ut, _, _ in layout)
        version = 7
    else:
        head = (f"# experts v5: layer gu_type d_type offset blob_bytes "
                f"(n_expert {n_expert}, total {off})\n")
        text = head + "".join(f"{l} {gt} {dt} {loff} {blob}\n"
                              for l, gt, dt, loff, blob, _, _, _ in layout)
        version = 5
    writer.add_bytes("experts.layout", text.encode("utf-8"))
    return {"version": version, "n_expert": n_expert, "total": off,
            "columns": ["layer", "gu_type", "d_type", "offset", "blob_bytes"]
                       + (["up_type"] if mixed else [])}


def load_hot_profile(path, n_layers, n_expert):
    raw = pathlib.Path(path).read_text(encoding="utf-8")
    data = None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            if "hot_experts" in obj:
                data = obj["hot_experts"]
            elif "layers" in obj:
                data = obj["layers"]
            elif "hot" in obj:
                data = obj["hot"]
            else:
                data = {k: v for k, v in obj.items()}
        else:
            data = obj
    except json.JSONDecodeError:
        data = {}
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r"^(\d+)\s*[: ]\s*(.*)$", line)
            if not m:
                raise ConvertError(f"{path}: malformed hot-profile line {line!r}")
            ids = [int(x) for x in re.findall(r"\d+", m.group(2))]
            data[int(m.group(1))] = ids
    if isinstance(data, list):
        if len(data) != n_layers:
            raise ConvertError(f"{path}: hot profile has {len(data)} layers, expected {n_layers}")
        sets = []
        for l, v in enumerate(data):
            if not isinstance(v, list):
                raise ConvertError(f"{path}: layer {l} hot list is not a list")
            sets.append({int(x) for x in v})
    elif isinstance(data, dict):
        sets = [set() for _ in range(n_layers)]
        for k, v in data.items():
            l = int(k)
            if l < 0 or l >= n_layers:
                raise ConvertError(f"{path}: hot-profile layer {l} out of range")
            if not isinstance(v, list):
                raise ConvertError(f"{path}: layer {l} hot list is not a list")
            sets[l] = {int(x) for x in v}
    else:
        raise ConvertError(f"{path}: unsupported hot profile format")
    for l, s in enumerate(sets):
        bad = [e for e in s if e < 0 or e >= n_expert]
        if bad:
            raise ConvertError(f"{path}: layer {l} hot expert ids out of range: {bad[:4]}")
    return sets


def hybrid_expert_chunks(hot, cold, n_layers, n_expert, hot_sets, layout_holder, info_holder):
    layout = []
    info = []
    off = 0
    # Precompute layout first so the section size is known before streaming.
    for l in range(n_layers):
        hot_names = expert_layer_tensors(hot, l)
        cold_names = expert_layer_tensors(cold, l)
        hts = [hot.where[n][1] for n in hot_names]
        cts = [cold.where[n][1] for n in cold_names]
        hper = [role_per_expert(t, n_expert, n) for t, n in zip(hts, hot_names)]
        cper = [role_per_expert(t, n_expert, n) for t, n in zip(cts, cold_names)]
        htypes = [t.type_id for t in hts]
        ctypes = [t.type_id for t in cts]
        for e in range(n_expert):
            use_hot = e in hot_sets[l]
            per = hper if use_hot else cper
            types = htypes if use_hot else ctypes
            blob = sum(per)
            layout.append((l, e, types[0], types[1], types[2], off, blob))
            off += blob
        info.append({"layer": l, "hot": sorted(hot_sets[l]),
                     "cold": sorted(set(range(n_expert)) - hot_sets[l]),
                     "hot_types": htypes, "cold_types": ctypes})

    def chunks():
        for l in range(n_layers):
            hot_names = expert_layer_tensors(hot, l)
            cold_names = expert_layer_tensors(cold, l)
            hranges = [hot.abs_range(n) for n in hot_names]
            cranges = [cold.abs_range(n) for n in cold_names]
            hper = [role_per_expert(hot.where[n][1], n_expert, n) for n in hot_names]
            cper = [role_per_expert(cold.where[n][1], n_expert, n) for n in cold_names]
            fds = {}
            try:
                for e in range(n_expert):
                    use_hot = e in hot_sets[l]
                    names = hot_names if use_hot else cold_names
                    ranges = hranges if use_hot else cranges
                    per = hper if use_hot else cper
                    parts = []
                    for n, (path, a, _sz), pb in zip(names, ranges, per):
                        key = str(path)
                        if key not in fds:
                            fds[key] = os.open(path, os.O_RDONLY)
                        parts.append(_read_exact_fd(fds[key], a + e * pb, pb))
                    yield b"".join(parts)
            finally:
                for fd in fds.values():
                    os.close(fd)

    layout_holder.extend(layout)
    info_holder.extend(info)
    return chunks(), off


def hybrid_layout_text(layout, n_expert, total):
    head = (f"# experts v8: layer expert gate_type up_type down_type offset blob_bytes "
            f"(n_expert {n_expert}, total {total})\n")
    return head + "".join(f"{l} {e} {gt} {ut} {dt} {off} {blob}\n"
                          for l, e, gt, ut, dt, off, blob in layout)


# ------------------------------------------------------------------ Engram
def write_engram(model, kv, writer, chunk_bytes):
    if ENGRAM_TENSOR not in model.where:
        raise ConvertError(f"the model has no {ENGRAM_TENSOR} (the Engram table)")
    t = model.where[ENGRAM_TENSOR][1]
    rb = engram_row_bytes(t.type_id)
    if rb == 0 or len(t.shape) != 2 or int(t.shape[0]) != ENGRAM_ROW_VALUES:
        raise ConvertError(f"{ENGRAM_TENSOR} is {t.type_name} {list(t.shape)}; expected rows of "
                           f"{ENGRAM_ROW_VALUES} {ENGRAM_TYPES} values")
    want = kv.get(P + "embedding_length_per_layer_input")
    if want is not None and int(want) != ENGRAM_ROW_VALUES:
        raise ConvertError(f"embedding_length_per_layer_input is {want}, Engram rows hold {ENGRAM_ROW_VALUES}")
    sizes = kv.get(P + "ple.head_vocab_sizes")
    if sizes and sum(int(x) for x in sizes) != int(t.shape[1]):
        raise ConvertError(f"Engram heads hold {sum(int(x) for x in sizes)} rows, table {int(t.shape[1])}")
    rows = int(t.shape[1])
    size = rows * rb
    src, off, _src_size = model.abs_range(ENGRAM_TENSOR)
    if chunk_bytes % 4096:
        raise ConvertError("engram chunk bytes must be a multiple of 4096")
    n = writer.add_copy(ENGRAM_SECTION, src, off, size, chunk_bytes)
    sec_off = writer.entries[-1][1]
    if sec_off % 4096:
        raise ConvertError(f"engram section offset {sec_off} is not 4096-byte aligned")
    if n != size:
        raise ConvertError(f"engram: copied {n} bytes, expected {size}")
    meta = {
        "section": ENGRAM_SECTION, "tensor": ENGRAM_TENSOR, "type": t.type_name,
        "type_id": t.type_id, "rows": rows, "row_values": ENGRAM_ROW_VALUES,
        "row_bytes": rb, "bytes": size, "align": 4096,
        **{k: kv[P + k] for k in ENGRAM_KEYS if P + k in kv},
        "token_map": "gguf_kv:" + P + "engram.token_map",
    }
    entry = {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.shape],
             "bytes": size, "offset": 0, "section": ENGRAM_SECTION}
    return meta, entry


# ------------------------------------------------------------------ NVFP4 quantizer (pure numpy)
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
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
MXFP4_VALUES = E2M1.copy()
FP4Q_STEPS = range(-8, 17)


def ue4m3_round(x):
    x = np.minimum(x, np.float32(448))
    i = np.clip(np.searchsorted(UE4M3, x), 1, 126)
    lo, hi = UE4M3[i - 1], UE4M3[i]
    up = (x - lo > hi - x) | ((x - lo == hi - x) & (i % 2 == 0))
    return np.where(up, i, i - 1).astype(np.uint8)


def e2m1_round(x):
    a = np.abs(x)
    c = ((a > 0.25).astype(np.uint8) + (a >= 0.75) + (a > 1.25) + (a >= 1.75) +
         (a > 2.5) + (a >= 3.5) + (a > 5.0)).astype(np.uint8)
    return c | np.where((x < 0) & (c > 0), 8, 0).astype(np.uint8)


def fp4q_global(amax):
    return np.float32(amax) / np.float32(6.0 * 448.0) if amax > 0 else np.float32(1)


def fp4q_rows(x, gs):
    rows, k = x.shape
    g = x.reshape(rows, k // 16, 16)
    c0 = ue4m3_round(np.abs(g).max(-1) / (np.float32(6) * gs)).astype(np.int32)
    best_err = best_code = None
    for d in sorted(FP4Q_STEPS, key=abs):
        c = np.clip(c0 + d, 0, 126)
        sd = UE4M3[c] * gs
        inv = np.where(sd > 0, np.float32(1) / np.where(sd > 0, sd, 1), 0).astype(np.float32)
        q = e2m1_round(g * inv[..., None])
        err = ((E2M1[q].astype(np.float32) * sd[..., None] - g) ** 2).sum(-1)
        if best_err is None:
            best_err, best_code = err, c
        else:
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_code = np.where(better, c, best_code)
    sd = UE4M3[best_code] * gs
    inv = np.where(sd > 0, np.float32(1) / np.where(sd > 0, sd, 1), 0).astype(np.float32)
    q = e2m1_round(g * inv[..., None]).reshape(rows, k)
    codes = (q[:, 0::2].astype(np.uint16) | (q[:, 1::2].astype(np.uint16) << 4)).astype(np.uint8)
    return codes, best_code.astype(np.uint8)


def pack_nvfp4(codes, scales):
    rows, half = codes.shape
    cols = half * 2
    nb = cols // 64
    c = np.empty((rows, cols), np.uint8)
    c[:, 0::2] = codes & 15
    c[:, 1::2] = codes >> 4
    c = c.reshape(rows, nb, 4, 16)
    out = np.empty((rows, nb, 36), np.uint8)
    out[:, :, :4] = scales.reshape(rows, nb, 4)
    packed = c[:, :, :, :8] | (c[:, :, :, 8:].astype(np.uint16) << 4).astype(np.uint8)
    out[:, :, 4:] = packed.reshape(rows, nb, 32)
    return out.reshape(-1)


def nvfp4_matrix(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ConvertError(f"NVFP4 expects a 2D matrix, got {x.shape}")
    rows, cols = x.shape
    if cols == 0 or cols % 64:
        raise ConvertError(f"NVFP4 row of {cols} values is not whole 64-value blocks")
    if not np.isfinite(x).all():
        raise ConvertError("NVFP4 received non-finite values")
    amax = float(np.max(np.abs(x))) if x.size else 0.0
    gs = fp4q_global(amax)
    codes, scales = fp4q_rows(x, gs)
    return pack_nvfp4(codes, scales).tobytes(), float(gs)


def dequant_q8_0(raw, rows, cols):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols // 32, 34)
    d = b[:, :, :2].copy().view("<f2").astype(np.float32).reshape(rows, cols // 32)
    q = b[:, :, 2:].copy().view(np.int8).astype(np.float32)
    return (d[:, :, None] * q).reshape(rows, cols)


def dequant_mxfp4(raw, rows, cols):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols // 32, 17)
    scale = np.ldexp(np.float32(1), b[:, :, 0].astype(np.int32) - 127).astype(np.float32)
    q = b[:, :, 1:]
    low = MXFP4_VALUES[q & 15]
    high = MXFP4_VALUES[q >> 4]
    vals = np.concatenate([low, high], axis=-1) * scale[:, :, None]
    return vals.reshape(rows, cols)


# ------------------------------------------------------------------ DSpark
DSPARK_DENSE_LINEARS = tuple(
    f"blk.{stage}.{role}.weight" for stage in range(3)
    for role in ("attn_kv", "attn_output_a", "attn_output_b", "attn_q_a", "attn_q_b",
                 "ffn_gate_shexp", "ffn_down_shexp", "ffn_up_shexp")
) + ("fc.weight",)

# First 32 entries per stage of deepseek41-40x384-dspark.prof (1017, not calibrated on 1214).
DSPARK_SEED = (
    [97,8,19,33,85,43,36,117,68,47,67,93,92,17,72,5,95,123,3,61,2,101,121,110,62,27,14,65,71,24,73,70],
    [121,98,109,61,113,126,58,78,24,56,114,82,26,79,63,62,29,100,25,52,10,66,76,49,89,122,115,90,32,19,28,11],
    [19,101,58,98,97,81,17,103,127,78,6,80,9,122,16,53,12,39,120,102,111,27,83,82,96,84,88,14,49,15,93,51],
)


def load_dspark_ranking(path, stages=3, experts=128):
    path = pathlib.Path(path)
    raw = path.read_bytes()
    count = stages * experts
    if raw.lstrip().startswith((b'[', b'{')):
        try:
            rows = json.loads(raw)
        except ValueError as e:
            raise ConvertError(f"invalid DSpark JSON: {e}") from e
        if isinstance(rows, dict):
            rows = rows.get('stages')
        if not isinstance(rows, list) or len(rows) != stages or not all(isinstance(r, list) for r in rows):
            raise ConvertError(f"expected {stages} DSpark ranking lists")
        pairs = [(s, e) for s, row in enumerate(rows) for e in row]
    else:
        if len(raw) != 20 + count * 8 or struct.unpack_from('<5I', raw) != (1, stages, experts, count, count):
            raise ConvertError(f"invalid DSpark profile header or size: {path}")
        pairs = list(struct.iter_unpack('<HH', raw[20:20 + count * 4]))
    if (any(type(e) is not int or not 0 <= e < experts or s >= stages for s, e in pairs)
            or len(set(pairs)) != len(pairs)):
        raise ConvertError(f"duplicate or invalid DSpark ranking entry: {path}")
    return pairs


def q8_0_soa_matrix(x):
    if x.ndim != 2 or not x.shape[1] or x.shape[1] % 32 or not np.isfinite(x).all():
        raise ConvertError('expected finite Q8_0 matrix with whole blocks')
    blocks = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    d = np.max(np.abs(blocks), axis=1) / np.float32(127)
    inv = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d > 0)
    y = blocks * inv[:, None]
    a = np.abs(y)
    whole = np.floor(a)
    q = np.copysign(whole + (a - whole >= 0.5), y).clip(-127, 127)
    return q.astype(np.int8).tobytes() + d.astype('<f2').tobytes()


def dspark_dense_matrix(raw, t, rows, cols):
    if t.type_name == 'BF16':
        return (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32).reshape(rows, cols)
    if t.type_name in ('F16', 'F32'):
        return np.frombuffer(raw, '<f2' if t.type_name == 'F16' else '<f4').astype(np.float32).reshape(rows, cols)
    if t.type_name == 'Q8_0':
        return dequant_q8_0(raw, rows, cols)
    # GGML K blocks: unpack each group of 32 in logical column order.
    q5 = t.type_name == 'Q5_K'
    b = np.frombuffer(raw, np.uint8).reshape(-1, 176 if q5 else 210)
    out = np.empty((len(b), 256), np.float32)
    if q5:
        d, dm = b[:, :4].view('<f2').astype(np.float32).T
        sc = b[:, 4:16]
        for j in range(8):
            scale = sc[:, j] & 63 if j < 4 else (sc[:, j+4] & 15) | ((sc[:, j-4] >> 6) << 4)
            minimum = sc[:, j+4] & 63 if j < 4 else (sc[:, j+4] >> 4) | ((sc[:, j] >> 6) << 4)
            k = 48 + 32 * (j // 2)
            q = ((b[:, k:k+32] >> (4 * (j % 2))) & 15) | (((b[:, 16:48] >> j) & 1) << 4)
            out[:, j*32:j*32+32] = (d * scale)[:, None] * q - (dm * minimum)[:, None]
    else:
        d = b[:, 208:].view('<f2').astype(np.float32)
        scales = b[:, 192:208].view(np.int8)
        for j in range(8):
            k = 64 * (j // 4) + 32 * (j % 2)
            h = 128 + 32 * (j // 4)
            q = ((b[:, k:k+32] >> (4 * ((j // 2) % 2))) & 15) | (((b[:, h:h+32] >> (2 * (j % 4))) & 3) << 4)
            out[:, j*32:j*32+32] = (d * scales[:, 2*j:2*j+2]).repeat(16, axis=1) * (q.astype(np.int16) - 32)
    return out.reshape(rows, cols)


def write_dspark_dense(g, writer):
    tensors = {t.name: t for t in g.tensors}
    entries = []

    def chunks():
        pos = 0
        for name in DSPARK_DENSE_LINEARS:
            t = tensors[name]
            cols, rows = t.shape
            off = align_up(pos, 256)
            if off > pos:
                yield bytes(off - pos)
            size = rows * cols * 34 // 32
            entries.append(dict(name=name, rows=rows, cols=cols, offset=off, bytes=size))
            pos = off + size
            scales = bytearray()
            stride = t.expected_bytes() // rows
            for first in range(0, rows, 128):
                n = min(128, rows - first)
                raw = pread_exact(g.path, g.data_start + t.offset + first * stride, n * stride)
                if t.type_name == 'Q8_0':
                    blocks = np.frombuffer(raw, np.uint8).reshape(-1, 34)
                    yield blocks[:, 2:].tobytes()
                    scales.extend(blocks[:, :2].tobytes())
                else:
                    packed = q8_0_soa_matrix(dspark_dense_matrix(raw, t, n, cols))
                    yield packed[:n * cols]
                    scales.extend(packed[n * cols:])
            yield bytes(scales)

    size = writer.add_chunks('dspark/dense', chunks())
    if size != entries[-1]['offset'] + entries[-1]['bytes']:
        raise ConvertError('DSpark dense size mismatch')
    layout = f'# dspark dense v1: name rows cols offset bytes (count {len(entries)}, total {size})\n'
    layout += ''.join('{name} {rows} {cols} {offset} {bytes}\n'.format(**e) for e in entries)
    writer.add_bytes('dspark/dense.layout', layout.encode())
    return dict(section='dspark/dense', layout='dspark/dense.layout', type='Q8_0_SOA', align=256,
                count=len(entries), bytes=size, tensors=entries)


def check_dspark(path):
    if not pathlib.Path(path).is_file():
        raise ConvertError(f"missing input: {path}")
    try:
        g = GGUFFile(path)
    except (ValueError, KeyError, struct.error) as e:
        raise ConvertError(f"{path}: {e}")
    if g.metadata.get("general.architecture") != "dflash":
        raise ConvertError(f"{path} is not a DSpark (dflash) drafter GGUF")
    tensors = {t.name: t for t in g.tensors}
    # Older small Q8 drafters retain their original nested dense tensors.
    if g.metadata.get('dflash.block_count') != 3 and g.metadata.get('dflash.expert_count') != 128 and not any(
            t.name in DSPARK_DENSE_LINEARS and t.type_name != 'Q8_0' for t in g.tensors):
        return g
    for key, value in {'dflash.block_count': 3, 'dflash.expert_count': 128, 'dflash.expert_used_count': 3,
                       'dflash.block_size': 5, 'dflash.embedding_length': 5120, 'dflash.expert_feed_forward_length': 2304,
                       'dflash.target_layers': [37, 38, 39], 'tokenizer.ggml.mask_token_id': 128799}.items():
        if g.metadata.get(key) != value:
            raise ConvertError(f'{path}: expected {key}={value}')
    for name in DSPARK_DENSE_LINEARS:
        t = tensors.get(name)
        if (not t or len(t.shape) != 2 or min(t.shape) <= 0 or t.type_name not in ('Q8_0', 'Q5_K', 'Q6_K', 'BF16', 'F32', 'F16')
                or t.shape[0] % (256 if t.type_name in ('Q5_K', 'Q6_K') else 32)):
            raise ConvertError(f"invalid DSpark {name}: {getattr(t, 'type_name', 'missing')}")
    for name in ('markov_w1.weight', 'markov_w2.weight'):
        t = tensors.get(name)
        if not t or t.type_name != 'BF16' or len(t.shape) != 2 or t.shape[0] != 256:
            raise ConvertError(f'{name} must be rank-256 BF16')
    return g


def dspark_record(path, nvfp4=None):
    rec = {"section": "dspark/gguf", "bytes": pathlib.Path(path).stat().st_size, "architecture": "dflash"}
    if nvfp4 is not None:
        rec["nvfp4"] = nvfp4
    return rec


def _gguf_without_tensors(g, drop, writer):
    keep = [t for t in g.tensors if not drop(t.name)]
    align = g.alignment
    offsets = []
    pos = 0
    for t in keep:
        pos = align_up(pos, align)
        offsets.append(pos)
        pos += t.expected_bytes()
    info_parts = []
    for t, off in zip(keep, offsets):
        nb = t.name.encode("utf-8")
        info_parts.append(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t.shape)))
        info_parts.append(struct.pack(f"<{len(t.shape)}Q", *[int(d) for d in t.shape]))
        info_parts.append(struct.pack("<IQ", t.type_id, off))
    header = struct.pack("<I", GGUF_MAGIC) + struct.pack("<IQQ", 3, len(keep), g.n_kv)
    header += g.metadata_raw + b"".join(info_parts)
    data_start = align_up(len(header), align)
    header += b"\0" * (data_start - len(header))
    new_size = data_start + pos

    def chunks():
        yield header
        cur = 0
        for t, off in zip(keep, offsets):
            pad = off - cur
            if pad:
                yield b"\0" * pad
                cur += pad
            src_off = g.data_start + t.offset
            size = t.expected_bytes()
            for b in pread_chunks(g.path, src_off, size):
                yield b
            cur += size

    n = writer.add_chunks("dspark/gguf", chunks())
    if n != new_size:
        raise ConvertError(f"dspark/gguf: wrote {n} bytes, planned {new_size}")
    return new_size, keep


def write_dspark_nvfp4(g, writer, keep=None, profile=None):
    expert_re = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
    stages = sorted({int(m.group(1)) for t in g.tensors if (m := expert_re.match(t.name))})
    if not stages:
        raise ConvertError("DSpark GGUF has no blk.N.ffn_{gate,up,down}_exps.weight tensors")
    by_name = {t.name: t for t in g.tensors}
    stage_plan = []
    n_expert = None
    original_expert_bytes = 0
    for l in stages:
        roles = []
        for role in ROLES:
            name = f"blk.{l}.ffn_{role}_exps.weight"
            if name not in by_name:
                raise ConvertError(f"DSpark lacks {name}")
            t = by_name[name]
            if len(t.shape) != 3:
                raise ConvertError(f"DSpark {name} is {t.shape}, expected 3D [cols, rows, experts]")
            ne = int(t.shape[2])
            if ne <= 0:
                raise ConvertError(f'{name}: empty expert axis')
            if n_expert is None:
                n_expert = ne
            if ne != n_expert:
                raise ConvertError(f"DSpark {name} has {ne} experts, expected {n_expert}")
            if t.type_name not in ("Q8_0", "MXFP4", "BF16", "F32"):
                raise ConvertError(f"DSpark {name} is {t.type_name}; expected Q8_0 or MXFP4")
            rows, cols = int(t.shape[1]), int(t.shape[0])
            if cols % 64:
                raise ConvertError(f"DSpark {name}: {cols} columns are not whole NVFP4 64-value blocks")
            eb = t.expected_bytes()
            if eb is None or eb % n_expert:
                raise ConvertError(f"DSpark {name}: not whole blocks per expert")
            original_expert_bytes += eb
            roles.append((name, t, rows, cols, eb // n_expert))
        stage_plan.append((l, roles))

    full = g.metadata.get('dflash.block_count') == 3
    if full and (stages != [0, 1, 2] or n_expert != 128):
        raise ConvertError('expected 3 DSpark stages with 128 experts each')
    if n_expert is None:
        raise ConvertError('missing DSpark expert count')
    orig = n_expert
    if keep is None:
        keep = 32 if full else orig
    n_expert = keep or orig
    if not min(3, orig) <= n_expert <= orig:
        raise ConvertError(f'invalid DSpark keep count: {keep}')
    if profile:
        pairs = load_dspark_ranking(profile, len(stages), orig)
        ranked = [[e for s, e in pairs if s == l] for l in stages]
        source = str(profile)
        seed = 'basalt-shipped-1017' if pathlib.Path(profile).name == 'deepseek41-40x384-dspark.prof' else 'user-supplied'
    elif n_expert == orig:
        ranked = [list(range(orig)) for _ in stages]
        source = seed = 'all'
    elif full and n_expert <= 32:
        ranked = DSPARK_SEED
        source, seed = 'embedded:deepseek41-40x384-dspark.prof', 'basalt-shipped-1017'
    else:
        raise ConvertError('supply --dspark-profile for this expert count')
    if any(len(row) < n_expert for row in ranked):
        raise ConvertError('insufficient ranked experts in --dspark-profile')
    kept_ids = [sorted(row[:n_expert]) for row in ranked]
    source_bytes = original_expert_bytes
    original_expert_bytes = source_bytes // orig * n_expert

    def role_matrix(raw, t, rows, cols):
        if t.type_name == "Q8_0":
            return dequant_q8_0(raw, rows, cols)
        if t.type_name == "MXFP4":
            return dequant_mxfp4(raw, rows, cols)
        if t.type_name == "BF16":
            u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return u.view(np.float32).reshape(rows, cols)
        return np.frombuffer(raw, dtype="<f4").reshape(rows, cols)

    layout = []
    blob_sizes = []
    nvfp4_expert_bytes = 0
    for l, roles in stage_plan:
        per_role = [rows * (cols // 64) * 36 for _n, _t, rows, cols, _pb in roles]
        blob = sum(per_role) + 16
        blob_sizes.append(blob)
        nvfp4_expert_bytes += blob * n_expert
        layout.append((l, blob))

    def chunks():
        for l, roles in stage_plan:
            for e in kept_ids[stages.index(l)]:
                parts = []
                tail = []
                for name, t, rows, cols, pb in roles:
                    src = g.data_start + t.offset
                    raw = pread_exact(g.path, src + e * pb, pb)
                    x = role_matrix(raw, t, rows, cols)
                    packed, gs = nvfp4_matrix(x)
                    parts.append(packed)
                    tail.append(gs)
                yield b"".join(parts) + struct.pack("<4f", tail[0], tail[1], tail[2], 0.0)

    size = writer.add_chunks("dspark/experts", chunks())
    if size != nvfp4_expert_bytes:
        raise ConvertError(f"dspark/experts: wrote {size} bytes, planned {nvfp4_expert_bytes}")
    off = 0
    lines = []
    for l, blob in layout:
        lines.append(f"{l} 40 40 40 {off} {blob}\n")
        off += blob * n_expert
    head = (f"# dspark experts v1: stage gate_type up_type down_type offset blob_bytes "
            f"(n_expert {n_expert}, total {size})\n")
    writer.add_bytes("dspark/experts.layout", (head + "".join(lines)).encode("utf-8"))
    def drop(name):
        return expert_re.match(name) or (full and name in DSPARK_DENSE_LINEARS)

    new_gguf_bytes, keep = _gguf_without_tensors(g, drop, writer)
    return {
        "section": "dspark/experts", "layout": "dspark/experts.layout",
        "type": "NVFP4", "type_id": 40, "stages": stages, "n_expert": n_expert,
        "blob_bytes": blob_sizes[0] if len(set(blob_sizes)) == 1 else blob_sizes,
        "tail": "fp32 {s_gate, s_up, s_down, 0} per expert",
        "original_expert_bytes": original_expert_bytes,
        "nvfp4_expert_bytes": nvfp4_expert_bytes,
        "saved_bytes": max(0, original_expert_bytes - nvfp4_expert_bytes),
        "n_expert_orig": orig, "kept_experts": kept_ids, "source_expert_bytes_all": source_bytes,
        "ranking_source": source, "ranking_seed": seed,
        "byte_delta_nvfp4_minus_source": nvfp4_expert_bytes - original_expert_bytes,
        "dspark_gguf_bytes": new_gguf_bytes,
        "kept_tensors": [t.name for t in keep],
    }


# ------------------------------------------------------------------ build
def build_pack(args):
    t_start = time.time()
    gguf_paths = []
    for item in args.gguf:
        gguf_paths.extend(expand_shards(item))
    hot_model = SourceModel(gguf_paths, size_of=engram_size_of)
    kv = collect_kv(hot_model)
    if kv.get("general.architecture") != "deepseek41":
        raise ConvertError(f"source architecture is {kv.get('general.architecture')!r}, not deepseek41")
    n_layers = int(kv.get(P + "block_count", 0))
    if n_layers <= 0:
        raise ConvertError("missing deepseek41.block_count")
    n_expert = n_experts_for(hot_model, n_layers)
    want_expert = kv.get(P + "expert_count")
    if want_expert is not None and int(want_expert) != n_expert:
        raise ConvertError(f"expert_count is {want_expert}, expert tensors hold {n_expert}")

    cold_model = None
    hot_sets = None
    if args.hybrid_cold_gguf or args.hot_profile:
        if not args.hybrid_cold_gguf or not args.hot_profile:
            raise ConvertError("--hybrid-cold-gguf and --hot-profile must be given together")
        cold_paths = []
        for item in args.hybrid_cold_gguf:
            cold_paths.extend(expand_shards(item))
        cold_model = SourceModel(cold_paths, size_of=engram_size_of)
        ckv = collect_kv(cold_model)
        if ckv.get("general.architecture") != "deepseek41":
            raise ConvertError(f"cold architecture is {ckv.get('general.architecture')!r}, not deepseek41")
        if int(ckv.get(P + "block_count", 0)) != n_layers:
            raise ConvertError("hot and cold GGUFs disagree on block_count")
        if n_experts_for(cold_model, n_layers) != n_expert:
            raise ConvertError("hot and cold GGUFs disagree on expert_count")
        hot_sets = load_hot_profile(args.hot_profile, n_layers, n_expert)

    keep = getattr(args, 'dspark_top_experts', getattr(args, 'dspark_keep', None))
    profile = getattr(args, 'dspark_profile', None)
    repack = args.dspark_nvfp4 or keep is not None or bool(profile)
    if repack and not args.dspark:
        raise ConvertError("--dspark-nvfp4 needs --dspark FILE")
    dspark_g = check_dspark(args.dspark) if args.dspark else None
    mmproj = pathlib.Path(args.mmproj) if args.mmproj else None
    if mmproj is not None:
        if not mmproj.is_file():
            raise ConvertError(f"missing input: {mmproj}")
        with mmproj.open("rb") as f:
            head = f.read(1 << 20)
        if head[:4] != b"GGUF" or b"deepseek41v" not in head:
            raise ConvertError(f"{mmproj} is not a deepseek41v projector GGUF")

    out = pathlib.Path(args.out)
    if out.exists() and not args.force:
        raise ConvertError(f"{out} exists (use --force to overwrite)")
    partial = out.with_name(f".{out.name}.{uuid.uuid4().hex}.partial")
    writer = ModelWriter(str(partial), exclusive=True)
    try:
        # 1. tokenizer
        for name, data in tokenizer_sections(kv).items():
            writer.add_bytes(name, data)

        # 2. dense + gguf
        skip = {ENGRAM_TENSOR} | {n for n in hot_model.where if EXPERT_RE.match(n)}
        todos = dense_plan(hot_model, skip)
        chunks, rows = dense_chunks_and_rows(hot_model, todos)
        dense_size = writer.add_chunks("dense", chunks)
        writer.add_bytes("dense.index", dense_index_text(rows).encode("utf-8"))

        parts, names = [], []
        for name, t, p in todos:
            src, off, size = hot_model.abs_range(name)
            parts.append((str(src), off, size))
            names.append(name)
        offs = writer.add_parts("gguf", parts, TENSOR_ALIGN)
        tensors_meta = {}
        for (name, t, p), off in zip(todos, offs):
            tensors_meta[name] = {
                "type": t.type_name, "type_id": t.type_id,
                "shape": [int(d) for d in t.shape],
                "bytes": hot_model.size_of(name, t), "offset": off,
            }

        # 3. experts
        if cold_model is None:
            exp_layout_meta = build_experts_plain(hot_model, n_layers, n_expert, writer)
            hybrid_meta = None
        else:
            layout_holder, info_holder = [], []
            exp_chunks, total = hybrid_expert_chunks(
                hot_model, cold_model, n_layers, n_expert, hot_sets, layout_holder, info_holder)
            size = writer.add_chunks("experts", exp_chunks)
            if size != total:
                raise ConvertError(f"experts: wrote {size} bytes, planned {total}")
            writer.add_bytes("experts.layout",
                             hybrid_layout_text(layout_holder, n_expert, total).encode("utf-8"))
            exp_layout_meta = {
                "version": 8, "n_expert": n_expert, "total": total,
                "columns": ["layer", "expert", "gate_type", "up_type", "down_type", "offset", "blob_bytes"],
            }
            hot_count = sum(len(s) for s in hot_sets)
            hybrid_meta = {
                "enabled": True,
                "hot_gguf": [p.name for p in hot_model.paths],
                "cold_gguf": [p.name for p in cold_model.paths],
                "hot_profile": pathlib.Path(args.hot_profile).name,
                "hot_experts": [sorted(s) for s in hot_sets],
                "hot_count": hot_count,
                "cold_count": n_layers * n_expert - hot_count,
                "layers": info_holder,
            }

        # 4. engram
        engram_meta, engram_entry = write_engram(hot_model, kv, writer, args.engram_chunk_bytes)
        tensors_meta[ENGRAM_TENSOR] = engram_entry

        # 5. vision
        vision_meta = None
        if mmproj is not None:
            writer.add_copy("vision/mmproj", mmproj, 0, mmproj.stat().st_size)
            vision_meta = {"mmproj": "vision/mmproj", "mmproj_bytes": mmproj.stat().st_size, "extra": []}

        # 6. DSpark
        dspark_meta = None
        if dspark_g is not None:
            if repack:
                nv = write_dspark_nvfp4(dspark_g, writer, keep, profile)
                dspark_meta = {"section": "dspark/gguf", "bytes": nv["dspark_gguf_bytes"],
                               "architecture": "dflash", "nvfp4": nv}
                if dspark_g.metadata.get('dflash.block_count') == 3:
                    dspark_meta['dense'] = write_dspark_dense(dspark_g, writer)
            else:
                nv = None
                writer.add_copy("dspark/gguf", args.dspark, 0, pathlib.Path(args.dspark).stat().st_size)
                dspark_meta = dspark_record(args.dspark)

        # 7. meta
        sources = [source_record(p) for p in hot_model.paths]
        if cold_model is not None:
            sources += [source_record(p) for p in cold_model.paths]
        if mmproj is not None:
            sources.append(source_record(mmproj))
        if args.dspark:
            sources.append(source_record(args.dspark))
        geometry = {k: kv[P + k] for k in GEOMETRY_KEYS if P + k in kv}
        meta = {
            "format": "basalt", "version": 2, "name": args.name or kv.get("general.name", "DeepSeek-V4.1-Flash"),
            "converter": {"tool": "tools/pack_deepseek41_basalt.py"},
            "sources": sources,
            "gguf_kv": kv,
            "tensors": tensors_meta,
            "conversions": {"compat_bf16": False, "tensors": []},
            "license": {"name": "MIT", "text": MIT, **(
                {"quantized_by": kv["general.quantized_by"]} if kv.get("general.quantized_by") else {})},
            "arch": "deepseek41",
            "geometry": geometry,
            "engram": engram_meta,
            "experts_layout": exp_layout_meta,
            "mtp": None,
            "vision": vision_meta,
        }
        if hybrid_meta is not None:
            meta["hybrid"] = hybrid_meta
        if dspark_meta is not None:
            meta["dspark"] = dspark_meta
        writer.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        writer.close()
        os.replace(partial, out)
        size_gib = out.stat().st_size / (1 << 30)
        print(f"done: {len(writer.entries)} sections, {size_gib:.3f} GiB, "
              f"{time.time() - t_start:.1f} s -> {out}", flush=True)
        return out
    except BaseException:
        try:
            writer.f.close()
        except OSError:
            pass
        partial.unlink(missing_ok=True)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", nargs="+", required=True,
                    help="first shard of a 7-shard GGUF, or a directory holding the shard set")
    ap.add_argument("--out", required=True, help="output .basalt file")
    ap.add_argument("--name", default=None)
    ap.add_argument("--mmproj", default=None, help="optional deepseek41v projector GGUF")
    ap.add_argument("--dspark", default=None, help="optional DSpark drafter GGUF")
    ap.add_argument('--dspark-top-experts', '--dspark-keep', type=int, metavar='N',
                    help='enable NVFP4 repack, keep N per stage (default 32 for 1214, 0 for all)')
    ap.add_argument('--dspark-profile', help='Basalt .prof or JSON rankings; embedded 1017 seed through Top-32')
    ap.add_argument("--dspark-nvfp4", action="store_true",
                    help="repack DSpark routed experts into NVFP4 type 40 (with --dspark)")
    ap.add_argument("--hybrid-cold-gguf", nargs="+", default=None,
                    help="cold IQ1_M shard 1/dir; hot experts come from --gguf, cold from here")
    ap.add_argument("--hot-profile", default=None,
                    help="JSON/text hot expert profile per layer (needs --hybrid-cold-gguf)")
    ap.add_argument("--engram-chunk-bytes", type=int, default=COPY_CHUNK,
                    help="streaming chunk size for the engram copy (multiple of 4096)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    try:
        build_pack(a)
    except ConvertError as e:
        raise SystemExit(f"pack_deepseek41_basalt: {e}")


if __name__ == "__main__":
    main()
