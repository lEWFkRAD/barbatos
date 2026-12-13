#!/usr/bin/env python3
"""Pack BF16 Qwen/Qwen4-35B-A3B (+ Gen-4 looped control weights) into a comprehensive
BASALTMF v2 (.basalt) model pack for Barbatos Twin-Reactor.

Sections written (2 MiB aligned, SHA-256 verified):
  experts          40 layers x 256 routed experts [gate | up | down]:
                     L0..35 NVFP4 (type 40, 36B/64-elem + 16B FP32 scale tail)
                     L36..39 Q8_0 (type 8, 34B/32-elem, q8coda)
  experts.layout   40-line `layer gu_type d_type section_offset blob_bytes`
  mtp/experts      1 MTP layer x 256 routed experts (NVFP4 type 40)
  gguf             All dense text + MTP tensors (Q8_0 proj, BF16 embd/head/HC/router/PLE/indexer,
                     F16 ple_conv1d, F32 norms w/ +1 folded except ssm_norm, GDN 16K/32V reordered)
  ple              Offloaded Q4_0 n-gram table (160,003,584 x 128 @ 72 B/row = 10.73 GiB)
  vision/mmproj    Lazy-loaded Qwen4 vision tower (BF16/F32)
  tokenizer/*      tiktoken.model, tokenizer.json, vocab.json, merges.txt,
                     tokenizer_config.json, chat_template.jinja
  meta             JSON manifest (`arch: "qwen4_moe"`, `gguf_kv`, `tensors`, `ple_layout`, `gen4_overlay`)
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import pathlib
import re
import struct
import sys
import time
from typing import Iterator

import numpy as np

BASALT_TOOLS = pathlib.Path("/home/jeffrey-watts/model-tests/basalt-inkling-20261121/basalt-0.6-main/tools")
sys.path.insert(0, str(BASALT_TOOLS))
from model_file import ModelFile, ModelWriter, TENSOR_ALIGN  # noqa: E402

TYPE_ID = {"F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 8, "I64": 27, "BF16": 30, "NVFP4": 40}

# --- Stick "IQ3-equivalent" recipe (portable-modesty-stick PLAN.md, Phase 1) ---
# Only formats the Barbatos loader/executor has kernels for, pushed to their
# floor: experts NVFP4 on all 40 layers (no Q8_0 coda), PLE stays Q4_0,
# token_embd / lm_head / hyper-connection down+up stored Q8_0 (the runtime
# already converts those BF16->Q8_0 at load; storing Q8_0 is byte-savings with
# no functional delta), MTP skipped (the slim engine dropped MTP; the
# production Obliterated pack ships no MTP either).
STICK_IQ3_LAYER_OVERRIDES = {
    "attn_hyper_connection.input_mix_weight_down.weight": ("hc_attn_down.weight", "Q8_0", "id"),
    "attn_hyper_connection.input_mix_weight_up.weight": ("hc_attn_up.weight", "Q8_0", "id"),
    "mlp_hyper_connection.input_mix_weight_down.weight": ("hc_ffn_down.weight", "Q8_0", "id"),
    "mlp_hyper_connection.input_mix_weight_up.weight": ("hc_ffn_up.weight", "Q8_0", "id"),
}
STICK_IQ3_GLOBAL_OVERRIDES = {
    "model.language_model.embed_tokens.weight": ("token_embd.weight", "Q8_0", "id"),
    "lm_head.weight": ("output.weight", "Q8_0", "id"),
    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": ("output_hc_down.weight", "Q8_0", "id"),
    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": ("output_hc_up.weight", "Q8_0", "id"),
}

GDN_K_HEADS = 16
GDN_V_HEADS = 32
GDN_HEAD_DIM = 128

# Canonical Qwen4 layer tensor rules: HF suffix -> (GGUF suffix, target_dtype, transform)
LAYER_RULES = {
    "attn_hyper_connection.block_inject_weight.weight": ("hc_attn_inject.weight", "BF16", "id"),
    "attn_hyper_connection.hc_norm.weight": ("hc_attn_norm.weight", "F32", "norm"),
    "attn_hyper_connection.input_mix_weight_down.weight": ("hc_attn_down.weight", "BF16", "id"),
    "attn_hyper_connection.input_mix_weight_up.weight": ("hc_attn_up.weight", "BF16", "id"),
    "mlp_hyper_connection.block_inject_weight.weight": ("hc_ffn_inject.weight", "BF16", "id"),
    "mlp_hyper_connection.hc_norm.weight": ("hc_ffn_norm.weight", "F32", "norm"),
    "mlp_hyper_connection.input_mix_weight_down.weight": ("hc_ffn_down.weight", "BF16", "id"),
    "mlp_hyper_connection.input_mix_weight_up.weight": ("hc_ffn_up.weight", "BF16", "id"),
    "linear_attn.A_log": ("ssm_a", "F32", "negexp"),
    "linear_attn.conv1d.weight": ("ssm_conv1d.weight", "F32", "gconv"),
    "linear_attn.dt_bias": ("ssm_dt.bias", "F32", "heads"),
    "linear_attn.in_proj_a.weight": ("ssm_alpha.weight", "BF16", "heads"),
    "linear_attn.in_proj_b.weight": ("ssm_beta.weight", "BF16", "heads"),
    "linear_attn.in_proj_qkv.weight": ("attn_qkv.weight", "Q8_0", "vrows"),
    "linear_attn.in_proj_z.weight": ("attn_gate.weight", "Q8_0", "zrows"),
    "linear_attn.norm.weight": ("ssm_norm.weight", "F32", "id"),  # NO +1 offset!
    "linear_attn.out_proj.weight": ("ssm_out.weight", "Q8_0", "vcols"),
    "mlp.gate.weight": ("ffn_gate_inp.weight", "BF16", "id"),
    "mlp.shared_expert.down_proj.weight": ("ffn_down_shexp.weight", "Q8_0", "id"),
    "mlp.shared_expert.gate_proj.weight": ("ffn_gate_shexp.weight", "Q8_0", "id"),
    "mlp.shared_expert.up_proj.weight": ("ffn_up_shexp.weight", "Q8_0", "id"),
    "mlp.shared_expert_gate.weight": ("ffn_gate_inp_shexp.weight", "BF16", "id"),
    "ple.conv1d.weight": ("ple_conv1d.weight", "F16", "conv"),
    "ple.key_proj.weight": ("ple_key.weight", "BF16", "id"),
    "ple.value_proj.weight": ("ple_value.weight", "BF16", "id"),
    "ple.norm_conv.weight": ("ple_norm_conv.weight", "F32", "norm"),
    "ple.norm_key.weight": ("ple_norm_key.weight", "F32", "norm"),
    "ple.norm_query.weight": ("ple_norm_query.weight", "F32", "norm"),
    "ple.ple_embedding.layer_multipliers": ("ple_multipliers", "I64", "i64"),
    "ple.ple_embedding.ngram_heads_offsets": ("ple_offsets", "I64", "i64"),
    "ple.ple_embedding.ngram_heads_vocab_sizes": ("ple_vocab_sizes", "I64", "i64"),
    "self_attn.indexer.k_layernorm.weight": ("indexer.k_norm.weight", "F32", "norm"),
    "self_attn.indexer.q_layernorm.weight": ("indexer.q_norm.weight", "F32", "norm"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "F32", "norm"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "F32", "norm"),
    "self_attn.k_proj.weight": ("attn_k.weight", "Q8_0", "id"),
    "self_attn.o_proj.weight": ("attn_output.weight", "Q8_0", "id"),
    "self_attn.q_proj.weight": ("attn_q.weight", "Q8_0", "id"),
    "self_attn.v_proj.weight": ("attn_v.weight", "Q8_0", "id"),
}

GLOBAL_RULES = {
    "model.language_model.embed_tokens.weight": ("token_embd.weight", "BF16", "id"),
    "lm_head.weight": ("output.weight", "BF16", "id"),
    "model.language_model.hyper_connection_mixer.hc_norm.weight": ("output_hc_norm.weight", "F32", "norm"),
    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": ("output_hc_down.weight", "BF16", "id"),
    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": ("output_hc_up.weight", "BF16", "id"),
    "mtp.fc_embedding.weight": ("mtp.fc_embedding.weight", "Q8_0", "id"),
    "mtp.fc_hidden.weight": ("mtp.fc_hidden.weight", "Q8_0", "id"),
    "mtp.pre_fc_norm_embedding.weight": ("mtp.pre_fc_norm_embedding.weight", "F32", "norm"),
    "mtp.pre_fc_norm_hidden.weight": ("mtp.pre_fc_norm_hidden.weight", "F32", "norm"),
    "mtp.hyper_connection_mixer.hc_norm.weight": ("mtp.output_hc_norm.weight", "F32", "norm"),
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight": ("mtp.output_hc_down.weight", "BF16", "id"),
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight": ("mtp.output_hc_up.weight", "BF16", "id"),
}


def fp8_e4m3_table() -> np.ndarray:
    """256-entry E4M3 float32 LUT; entries 0..126 are the 127 finite non-negative UE4M3 values."""
    tbl = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            tbl[b] = np.nan
        elif exp == 0:
            tbl[b] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            tbl[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return tbl


UE4M3 = np.ascontiguousarray(fp8_e4m3_table()[:127], dtype=np.float32)


class CudaQuantizer:
    def __init__(self, so_path: pathlib.Path):
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.qwen4_quant_init.argtypes = [ctypes.c_void_p]
        self.lib.qwen4_quant_init.restype = ctypes.c_int
        self.lib.qwen4_quant_free.argtypes = []
        self.lib.fp4q_rows_packed.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.c_void_p
        ]
        self.lib.fp4q_rows_packed.restype = ctypes.c_int
        self.lib.q8_0_rows.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        self.lib.q8_0_rows.restype = ctypes.c_int
        self.lib.q4_0_rows.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        self.lib.q4_0_rows.restype = ctypes.c_int
        rc = self.lib.qwen4_quant_init(UE4M3.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"qwen4_quant_init failed: {rc}")

    def close(self) -> None:
        self.lib.qwen4_quant_free()

    def nvfp4_matrix(self, bf16_u16: np.ndarray) -> tuple[np.ndarray, float]:
        """Quantize [rows, cols] BF16 uint16 -> (packed NVFP4 bytes, outer FP32 scale)."""
        arr = np.ascontiguousarray(bf16_u16, dtype="<u2")
        if arr.ndim != 2:
            raise ValueError(f"nvfp4_matrix expects 2D array, got shape {arr.shape}")
        rows, cols = arr.shape
        if cols == 0 or cols % 64 != 0:
            raise ValueError(f"nvfp4_matrix requires cols % 64 == 0 and cols > 0, got {cols}")
        f32 = bf16_u16_to_f32(arr)
        if not np.isfinite(f32).all():
            raise ValueError(f"nvfp4_matrix received non-finite values (NaN/Inf) in shape {arr.shape}")
        amax = float(np.max(np.abs(f32))) if f32.size else 0.0
        if not math.isfinite(amax):
            raise ValueError(f"nvfp4_matrix non-finite amax: {amax}")
        gs = max(amax / (6.0 * 448.0), 1e-12)
        out = np.empty((rows, (cols // 64) * 36), dtype=np.uint8)
        rc = self.lib.fp4q_rows_packed(arr.ctypes.data, rows, cols, float(gs), out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"fp4q_rows_packed failed: {rc}")
        return out.reshape(-1), gs

    def q8_0_matrix(self, bf16_u16: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(bf16_u16, dtype="<u2")
        if arr.ndim != 2:
            raise ValueError(f"q8_0_matrix expects 2D array, got shape {arr.shape}")
        rows, cols = arr.shape
        if cols == 0 or cols % 32 != 0:
            raise ValueError(f"q8_0_matrix requires cols % 32 == 0 and cols > 0, got {cols}")
        f32 = bf16_u16_to_f32(arr)
        if not np.isfinite(f32).all():
            raise ValueError(f"q8_0_matrix received non-finite values (NaN/Inf) in shape {arr.shape}")
        out = np.empty((rows, (cols // 32) * 34), dtype=np.uint8)
        rc = self.lib.q8_0_rows(arr.ctypes.data, rows, cols, out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"q8_0_rows failed: {rc}")
        return out.reshape(-1)

    def q4_0_matrix(self, bf16_u16: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(bf16_u16, dtype="<u2")
        if arr.ndim != 2:
            raise ValueError(f"q4_0_matrix expects 2D array, got shape {arr.shape}")
        rows, cols = arr.shape
        if cols == 0 or cols % 32 != 0:
            raise ValueError(f"q4_0_matrix requires cols % 32 == 0 and cols > 0, got {cols}")
        f32 = bf16_u16_to_f32(arr)
        if not np.isfinite(f32).all():
            raise ValueError(f"q4_0_matrix received non-finite values (NaN/Inf) in shape {arr.shape}")
        out = np.empty((rows, (cols // 32) * 18), dtype=np.uint8)
        rc = self.lib.q4_0_rows(arr.ctypes.data, rows, cols, out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"q4_0_rows failed: {rc}")
        return out.reshape(-1)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    round_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    out = ((u32 + round_bias) >> np.uint32(16)).astype("<u2")
    if np.isnan(f32).any():
        out = np.where(np.isnan(f32), np.uint16(0x7FC0), out).astype("<u2")
    return out


def gdn_block_source(v_heads: int = GDN_V_HEADS) -> np.ndarray:
    assert v_heads % GDN_K_HEADS == 0, f"v_heads={v_heads} must be divisible by GDN_K_HEADS={GDN_K_HEADS}"
    j = np.arange(v_heads)
    return (j % GDN_K_HEADS) * (v_heads // GDN_K_HEADS) + j // GDN_K_HEADS


def gdn_index(n: int, first: int, v_heads: int = GDN_V_HEADS) -> np.ndarray:
    assert first >= 0 and (n - first) == v_heads * GDN_HEAD_DIM, (
        f"gdn_index mismatch: n={n}, first={first}, expected (n - first) == {v_heads * GDN_HEAD_DIM}"
    )
    idx = np.arange(n)
    idx[first:] = first + (gdn_block_source(v_heads)[:, None] * GDN_HEAD_DIM + np.arange(GDN_HEAD_DIM)).reshape(-1)
    return idx


class SafetensorsIndex:
    def __init__(self, model_dir: pathlib.Path):
        self.dir = model_dir
        self.config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.text = self.config.get("text_config", self.config)
        self.t: dict[str, tuple[pathlib.Path, int, str, list[int], int]] = {}
        self.order: list[str] = []
        shards = sorted(model_dir.glob("model-*-of-*.safetensors"))
        if not shards:
            shards = sorted(p for p in model_dir.glob("*.safetensors") if p.is_file())
        if not shards:
            raise FileNotFoundError(f"No .safetensors shards found in {model_dir}")
        for shard in shards:
            with open(shard, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            base = 8 + hlen
            items = sorted(((k, v) for k, v in hdr.items() if k != "__metadata__"),
                           key=lambda kv: kv[1]["data_offsets"][0])
            for k, v in items:
                a, b = v["data_offsets"]
                self.t[k] = (shard, base + a, v["dtype"], list(v["shape"]), b - a)
                self.order.append(k)
        # Support both VL (`model.language_model.layers.*`) and text-only (`model.layers.*`) exports
        self.lm_prefix = (
            "model.language_model"
            if any(k.startswith("model.language_model.") for k in self.order)
            else "model"
        )

    def read_raw(self, name: str) -> np.ndarray:
        path, off, _, _, n = self.t[name]
        return np.fromfile(path, dtype=np.uint8, count=n, offset=off)

    def read_bf16_u16(self, name: str, overlay: dict[str, np.ndarray] | None = None) -> np.ndarray:
        if overlay is not None and name in overlay:
            return overlay[name]
        path, off, dt, shape, n = self.t[name]
        raw = np.fromfile(path, dtype=np.uint8, count=n, offset=off)
        if dt == "BF16":
            return raw.view("<u2").reshape(shape)
        if dt == "F32":
            return f32_to_bf16_u16(raw.view("<f4").reshape(shape))
        if dt == "F16":
            return f32_to_bf16_u16(raw.view("<f2").reshape(shape).astype(np.float32))
        raise ValueError(f"{name} expected BF16/F16/F32, got {dt}")

    def read_f32(self, name: str, overlay: dict[str, np.ndarray] | None = None) -> np.ndarray:
        if overlay is not None and name in overlay:
            return bf16_u16_to_f32(overlay[name])
        path, off, dt, shape, n = self.t[name]
        raw = np.fromfile(path, dtype=np.uint8, count=n, offset=off)
        if dt == "F32":
            return np.ascontiguousarray(raw.view("<f4").reshape(shape), dtype="<f4")
        if dt == "F16":
            return np.ascontiguousarray(raw.view("<f2").reshape(shape).astype("<f4"), dtype="<f4")
        if dt == "BF16":
            return bf16_u16_to_f32(raw.view("<u2").reshape(shape))
        raise ValueError(f"{name} expected BF16/F16/F32, got {dt}")


def load_gen4_overlay(pt_path: pathlib.Path, lm_prefix: str = "model.language_model") -> tuple[dict[str, np.ndarray], str]:
    import torch
    raw_bytes = pt_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    overlay: dict[str, np.ndarray] = {}
    for k, v in state.items():
        hf_key = f"{lm_prefix}.{k}.weight"
        u16 = v.detach().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().astype("<u2", copy=True)
        overlay[hf_key] = u16
    return overlay, sha


def run_self_test(q: CudaQuantizer) -> None:
    rng = np.random.default_rng(42)
    f32 = (rng.standard_normal((16, 256)) * 0.25).astype(np.float32)
    u16 = (f32.view(np.uint32) >> 16).astype("<u2")
    ref = bf16_u16_to_f32(u16)

    # 1. NVFP4 round-trip check
    packed, gs = q.nvfp4_matrix(u16)
    assert packed.size == 16 * (256 // 64) * 36
    e2 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    deq = np.zeros_like(ref)
    for r in range(16):
        row = packed[r * 4 * 36:(r + 1) * 4 * 36]
        for b in range(4):
            blk = row[b * 36:(b + 1) * 36]
            for s in range(4):
                sd = float(UE4M3[blk[s]]) * gs
                for j in range(8):
                    byte = int(blk[4 + s * 8 + j])
                    deq[r, b * 64 + s * 16 + j] = e2[byte & 0xF] * sd
                    deq[r, b * 64 + s * 16 + j + 8] = e2[byte >> 4] * sd
    nvfp4_rmse = float(np.sqrt(np.mean((deq - ref) ** 2)))
    assert nvfp4_rmse < 0.03, f"NVFP4 RMSE too high: {nvfp4_rmse}"

    # 2. Q8_0 round-trip check
    q8 = q.q8_0_matrix(u16)
    assert q8.size == 16 * (256 // 32) * 34
    deq8 = np.zeros_like(ref)
    for r in range(16):
        row = q8[r * 8 * 34:(r + 1) * 8 * 34]
        for b in range(8):
            blk = row[b * 34:(b + 1) * 34]
            d = float(blk[:2].view("<f2")[0])
            qs = blk[2:].view(np.int8).astype(np.float32)
            deq8[r, b * 32:(b + 1) * 32] = qs * d
    q8_rmse = float(np.sqrt(np.mean((deq8 - ref) ** 2)))
    assert q8_rmse < 0.004, f"Q8_0 RMSE too high: {q8_rmse}"

    # 3. Q4_0 round-trip check
    q4 = q.q4_0_matrix(u16)
    assert q4.size == 16 * (256 // 32) * 18
    deq4 = np.zeros_like(ref)
    for r in range(16):
        row = q4[r * 8 * 18:(r + 1) * 8 * 18]
        for b in range(8):
            blk = row[b * 18:(b + 1) * 18]
            d = float(blk[:2].view("<f2")[0])
            qs = blk[2:]
            lo = (qs & 0x0F).astype(np.int32) - 8
            hi = (qs >> 4).astype(np.int32) - 8
            deq4[r, b * 32:b * 32 + 16] = lo * d
            deq4[r, b * 32 + 16:(b + 1) * 32] = hi * d
    q4_rmse = float(np.sqrt(np.mean((deq4 - ref) ** 2)))
    assert q4_rmse < 0.04, f"Q4_0 RMSE too high: {q4_rmse}"
    print(f"[self-test PASS] NVFP4 rmse={nvfp4_rmse:.5f}, Q8_0 rmse={q8_rmse:.5f}, Q4_0 rmse={q4_rmse:.5f}")


def pack_experts_chunks(
    idx: SafetensorsIndex,
    q: CudaQuantizer,
    prefix: str,
    n_layers: int,
    q8_coda_start: int,
) -> tuple[Iterator[bytes], list[tuple[int, int, int, int, int]]]:
    tc = idx.text
    n_exp = int(tc["num_experts"])
    h = int(tc["hidden_size"])
    ff = int(tc["moe_intermediate_size"])
    nvfp4_blob = 2 * ff * (h // 64) * 36 + h * (ff // 64) * 36 + 16
    q8_blob = 2 * ff * (h // 32) * 34 + h * (ff // 32) * 34

    layout: list[tuple[int, int, int, int, int]] = []
    off = 0
    for l in range(n_layers):
        if l >= q8_coda_start:
            layout.append((l, TYPE_ID["Q8_0"], TYPE_ID["Q8_0"], off, q8_blob))
            off += n_exp * q8_blob
        else:
            layout.append((l, TYPE_ID["NVFP4"], TYPE_ID["NVFP4"], off, nvfp4_blob))
            off += n_exp * nvfp4_blob

    def gen() -> Iterator[bytes]:
        t0 = time.time()
        for l in range(n_layers):
            gu_key = f"{prefix}.{l}.mlp.experts.gate_up_proj"
            dn_key = f"{prefix}.{l}.mlp.experts.down_proj"
            gu = idx.read_bf16_u16(gu_key)  # [256, 1024, 2048]
            dn = idx.read_bf16_u16(dn_key)  # [256, 2048, 512]
            assert gu.shape == (n_exp, 2 * ff, h), f"{gu_key} shape {gu.shape} != {(n_exp, 2 * ff, h)}"
            assert dn.shape == (n_exp, h, ff), f"{dn_key} shape {dn.shape} != {(n_exp, h, ff)}"
            is_q8 = l >= q8_coda_start
            if is_q8:
                # Vectorized: quantize all 256 experts' gate, up, down in 3 GPU calls!
                g_all = q.q8_0_matrix(gu[:, :ff, :].reshape(n_exp * ff, h)).reshape(n_exp, -1)
                u_all = q.q8_0_matrix(gu[:, ff:, :].reshape(n_exp * ff, h)).reshape(n_exp, -1)
                d_all = q.q8_0_matrix(dn.reshape(n_exp * h, ff)).reshape(n_exp, -1)
                parts = []
                for e in range(n_exp):
                    parts.append(g_all[e].tobytes())
                    parts.append(u_all[e].tobytes())
                    parts.append(d_all[e].tobytes())
                blob = b"".join(parts)
                assert len(blob) == n_exp * q8_blob
                yield blob
            else:
                parts = []
                for e in range(n_exp):
                    gb, sg = q.nvfp4_matrix(gu[e, :ff, :])
                    ub, su = q.nvfp4_matrix(gu[e, ff:, :])
                    db, sd = q.nvfp4_matrix(dn[e, :, :])
                    tail = struct.pack("<4f", sg, su, sd, 0.0)
                    parts.append(gb.tobytes())
                    parts.append(ub.tobytes())
                    parts.append(db.tobytes())
                    parts.append(tail)
                blob = b"".join(parts)
                assert len(blob) == n_exp * nvfp4_blob
                yield blob
            if (l + 1) % 8 == 0 or l == n_layers - 1:
                print(f"  [{prefix}] packed layer {l + 1}/{n_layers} ({'Q8_0' if is_q8 else 'NVFP4'}) [{time.time() - t0:.1f}s]", flush=True)

    return gen(), layout


def transform_tensor_bytes(
    idx: SafetensorsIndex,
    q: CudaQuantizer,
    src_key: str,
    target_ty: str,
    how: str,
    overlay: dict[str, np.ndarray],
    row_slice: tuple[int, int] | None = None,
) -> tuple[bytes, list[int]]:
    _, _, dt, shape, _ = idx.t[src_key]
    if how == "i64":
        raw = idx.read_raw(src_key)
        assert dt == "I64", f"{src_key} expected I64 got {dt}"
        return raw.tobytes(), list(reversed(shape))

    if how == "norm":
        f32 = idx.read_f32(src_key, overlay)
        if row_slice is not None:
            f32 = np.ascontiguousarray(f32[row_slice[0]:row_slice[1]])
        f32 = f32 + 1.0
        assert target_ty == "F32"
        return f32.astype("<f4").tobytes(), list(reversed(f32.shape))

    if how == "negexp":
        f32 = idx.read_f32(src_key, overlay)
        if row_slice is not None:
            f32 = np.ascontiguousarray(f32[row_slice[0]:row_slice[1]])
        f64 = f32.astype(np.float64)
        vals = (-np.exp(f64)).astype("<f4")[gdn_block_source(GDN_V_HEADS)]
        return vals.tobytes(), [len(vals)]

    if how == "heads":
        perm = gdn_block_source(GDN_V_HEADS)
        if target_ty == "F32":
            f32 = idx.read_f32(src_key, overlay)
            if row_slice is not None:
                f32 = np.ascontiguousarray(f32[row_slice[0]:row_slice[1]])
            f32 = np.ascontiguousarray(f32[perm])
            return f32.astype("<f4").tobytes(), list(reversed(f32.shape))
        u16 = idx.read_bf16_u16(src_key, overlay)
        if row_slice is not None:
            u16 = np.ascontiguousarray(u16[row_slice[0]:row_slice[1]])
        u16 = np.ascontiguousarray(u16[perm])
        return u16.tobytes(), list(reversed(u16.shape))

    if how in ("conv", "gconv"):
        f32 = idx.read_f32(src_key, overlay)
        if row_slice is not None:
            f32 = np.ascontiguousarray(f32[row_slice[0]:row_slice[1]])
        assert f32.ndim == 3 and f32.shape[1] == 1, f"bad conv shape {f32.shape}"
        f32 = f32[:, 0, :]  # [C, K]
        if how == "gconv":
            # q_dim + k_dim = 16*128 + 16*128 = 4096
            f32 = np.ascontiguousarray(f32[gdn_index(f32.shape[0], 4096, GDN_V_HEADS)])
        ne = [f32.shape[1], f32.shape[0]]
        if target_ty == "F16":
            return f32.astype("<f2").tobytes(), ne
        return f32.astype("<f4").tobytes(), ne

    if target_ty == "F32":
        f32 = idx.read_f32(src_key, overlay)
        if row_slice is not None:
            f32 = np.ascontiguousarray(f32[row_slice[0]:row_slice[1]])
        if how == "vrows":
            f32 = np.ascontiguousarray(f32[gdn_index(f32.shape[0], 4096, GDN_V_HEADS)])
        elif how == "zrows":
            f32 = np.ascontiguousarray(f32[gdn_index(f32.shape[0], 0, GDN_V_HEADS)])
        elif how == "vcols":
            f32 = np.ascontiguousarray(f32[:, gdn_index(f32.shape[1], 0, GDN_V_HEADS)])
        elif how != "id":
            raise ValueError(f"unknown transform {how}")
        return f32.astype("<f4").tobytes(), list(reversed(f32.shape))

    u16 = idx.read_bf16_u16(src_key, overlay)
    if row_slice is not None:
        u16 = np.ascontiguousarray(u16[row_slice[0]:row_slice[1]])

    if how == "vrows":
        u16 = np.ascontiguousarray(u16[gdn_index(u16.shape[0], 4096, GDN_V_HEADS)])
    elif how == "zrows":
        u16 = np.ascontiguousarray(u16[gdn_index(u16.shape[0], 0, GDN_V_HEADS)])
    elif how == "vcols":
        u16 = np.ascontiguousarray(u16[:, gdn_index(u16.shape[1], 0, GDN_V_HEADS)])
    elif how != "id":
        raise ValueError(f"unknown transform {how}")

    ne = list(reversed(u16.shape))
    if target_ty == "BF16":
        return np.ascontiguousarray(u16, dtype="<u2").tobytes(), ne
    if target_ty == "Q8_0":
        return q.q8_0_matrix(u16).tobytes(), ne
    raise ValueError(f"unsupported target_ty {target_ty}")


def build_pack(
    model_dir: pathlib.Path,
    out_path: pathlib.Path,
    gen4_pt: pathlib.Path | None,
    so_path: pathlib.Path,
    q8_coda_start: int = 36,
    tokenizer_basalt: pathlib.Path | None = None,
    pack_name: str | None = None,
    recipe: str = "production",
) -> None:
    t_start = time.time()
    q = CudaQuantizer(so_path)
    run_self_test(q)

    idx = SafetensorsIndex(model_dir)
    stick = recipe == "stick-iq3"
    layer_rules = dict(LAYER_RULES)
    global_rules_src = dict(GLOBAL_RULES)
    if stick:
        layer_rules.update(STICK_IQ3_LAYER_OVERRIDES)
        global_rules_src.update(STICK_IQ3_GLOBAL_OVERRIDES)
        q8_coda_start = 10 ** 9  # all-NVFP4 experts, no Q8_0 coda
    print(f"[pack] recipe={recipe} q8_coda_start={q8_coda_start} skip_mtp={stick}", flush=True)
    tc = idx.text
    n_layers = int(tc["num_hidden_layers"])
    assert n_layers == 40
    assert int(tc["linear_num_key_heads"]) == GDN_K_HEADS
    assert int(tc["linear_num_value_heads"]) == GDN_V_HEADS
    assert int(tc["linear_key_head_dim"]) == GDN_HEAD_DIM

    overlay: dict[str, np.ndarray] = {}
    gen4_sha: str | None = None
    if gen4_pt is not None:
        overlay, gen4_sha = load_gen4_overlay(gen4_pt, lm_prefix=idx.lm_prefix)
        missing = [k for k in overlay if k not in idx.t]
        if missing:
            raise RuntimeError(f"Gen-4 overlay keys missing from checkpoint: {missing[:5]}")
        print(f"[pack] Loaded {len(overlay)} Gen-4 BF16 loop-control tensors (sha256={gen4_sha[:12]}...)", flush=True)

    partial = out_path.with_suffix(".basalt.partial")
    if partial.exists():
        partial.unlink()
    writer = ModelWriter(str(partial), exclusive=True)
    tensors_meta: dict[str, dict] = {}

    try:
        # 1. Routed experts (L0..35 NVFP4, L36..39 Q8_0)
        print(f"[pack] 1/6 Packing 40 layers x 256 routed experts (recipe={recipe})...", flush=True)
        lm_layers_pfx = f"{idx.lm_prefix}.layers"
        exp_gen, exp_layout = pack_experts_chunks(idx, q, lm_layers_pfx, n_layers, q8_coda_start)
        writer.add_chunks("experts", exp_gen)
        layout_lines = [f"# n_expert={tc['num_experts']}"]
        for l, gu_t, d_t, off, bbytes in exp_layout:
            layout_lines.append(f"{l} {gu_t} {d_t} {off} {bbytes}")
        writer.add_bytes("experts.layout", ("\n".join(layout_lines) + "\n").encode("utf-8"))

        # 2. MTP routed experts (1 layer NVFP4, optional if stripped)
        if not stick and "mtp.layers.0.mlp.experts.gate_up_proj" in idx.t:
            print("[pack] 2/6 Packing MTP routed experts (NVFP4)...", flush=True)
            mtp_gen, mtp_layout = pack_experts_chunks(idx, q, "mtp.layers", 1, 999)
            writer.add_chunks("mtp/experts", mtp_gen)
            mtp_layout_txt = f"# n_expert={tc['num_experts']}\n0 {mtp_layout[0][1]} {mtp_layout[0][2]} 0 {mtp_layout[0][4]}\n"
            writer.add_bytes("mtp/experts.layout", mtp_layout_txt.encode("utf-8"))
        else:
            print("[pack] 2/6 Skipping MTP routed experts (not present in checkpoint)", flush=True)

        # 3. Dense text + MTP tensors into `gguf` section (4096-byte aligned)
        print("[pack] 3/6 Packing dense text + MTP tensors...", flush=True)
        gguf_plan: list[tuple[str, str, str, str, tuple[int, int] | None]] = []
        idx_q_rows = int(tc["indexer_n_heads"]) * int(tc["indexer_head_dim"])  # 4 * 128 = 512

        global_rules = dict(global_rules_src)
        if idx.lm_prefix == "model":
            for k, val in list(global_rules_src.items()):
                if k.startswith("model.language_model."):
                    global_rules[k.replace("model.language_model.", "model.", 1)] = val
        lm_layer_re = re.compile(rf"^{re.escape(lm_layers_pfx)}\.(\d+)\.(.+)$")

        for k in idx.order:
            if stick and k.startswith("mtp."):
                continue
            if k in global_rules:
                dst, ty, how = global_rules[k]
                gguf_plan.append((dst, k, ty, how, None))
                continue
            m = lm_layer_re.fullmatch(k)
            if m:
                l, suf = int(m.group(1)), m.group(2)
                if suf.startswith("mlp.experts.") or suf.startswith("ple.ple_embedding.ngram_embedding."):
                    continue
                if suf == "self_attn.indexer.index_qk_proj.weight":
                    tot_r = idx.t[k][3][0]
                    gguf_plan.append((f"blk.{l}.indexer.q_proj.weight", k, "BF16", "id", (0, idx_q_rows)))
                    gguf_plan.append((f"blk.{l}.indexer.k_proj.weight", k, "BF16", "id", (idx_q_rows, tot_r)))
                    continue
                if suf in layer_rules:
                    dst, ty, how = layer_rules[suf]
                    gguf_plan.append((f"blk.{l}.{dst}", k, ty, how, None))
                else:
                    raise RuntimeError(f"Unmapped language_model tensor: {k}")
                continue
            m2 = re.fullmatch(r"mtp\.layers\.(\d+)\.(.+)", k)
            if m2:
                l, suf = int(m2.group(1)), m2.group(2)
                if suf.startswith("mlp.experts."):
                    continue
                if suf == "self_attn.indexer.index_qk_proj.weight":
                    tot_r = idx.t[k][3][0]
                    gguf_plan.append((f"mtp.blk.{l}.indexer.q_proj.weight", k, "BF16", "id", (0, idx_q_rows)))
                    gguf_plan.append((f"mtp.blk.{l}.indexer.k_proj.weight", k, "BF16", "id", (idx_q_rows, tot_r)))
                    continue
                if suf in layer_rules:
                    dst, ty, how = layer_rules[suf]
                    gguf_plan.append((f"mtp.blk.{l}.{dst}", k, ty, how, None))
                else:
                    raise RuntimeError(f"Unmapped mtp tensor: {k}")

        # Stream `gguf` section while recording exact offsets
        gguf_off = writer._start("gguf")
        h_gguf = hashlib.sha256()
        pos = 0
        for dst, src_k, ty, how, rslice in gguf_plan:
            pad = (-pos) % TENSOR_ALIGN
            if pad:
                z = b"\0" * pad
                h_gguf.update(z)
                writer.f.write(z)
                pos += pad
            data, ne = transform_tensor_bytes(idx, q, src_k, ty, how, overlay, rslice)
            tensors_meta[dst] = {
                "section": "gguf",
                "offset": pos,
                "bytes": len(data),
                "type_id": TYPE_ID[ty],
                "type": ty,
                "shape": ne,
            }
            h_gguf.update(data)
            writer.f.write(data)
            pos += len(data)
        writer.entries.append(("gguf", gguf_off, pos, h_gguf.digest()))
        print(f"  [gguf] {len(gguf_plan)} tensors, {pos / (1 << 30):.2f} GiB [{time.time() - t_start:.1f}s]", flush=True)

        # 4. Offloaded Q4_0 PLE n-gram table (128 shards streamed one-by-one through GPU!)
        print("[pack] 4/6 Packing offloaded Q4_0 PLE n-gram table (128 shards)...", flush=True)
        ple_shards = sorted(
            [k for k in idx.t if ".ple.ple_embedding.ngram_embedding.shard_" in k],
            key=lambda s: int(re.search(r"shard_(\d+)\.weight$", s).group(1)),
        )
        assert len(ple_shards) == 128, f"expected 128 PLE shards, got {len(ple_shards)}"
        ple_total_rows = 0
        ple_dim = 128

        def ple_chunks() -> Iterator[bytes]:
            nonlocal ple_total_rows
            t_ple = time.time()
            for si, k in enumerate(ple_shards):
                u16 = idx.read_bf16_u16(k)
                rows, dim = u16.shape
                assert dim == ple_dim, f"{k} dim={dim}"
                ple_total_rows += rows
                q4 = q.q4_0_matrix(u16)
                yield q4.tobytes()
                if (si + 1) % 32 == 0 or si == len(ple_shards) - 1:
                    print(f"  [ple] shard {si + 1}/128 ({ple_total_rows:,} rows) [{time.time() - t_ple:.1f}s]", flush=True)

        ple_bytes = writer.add_chunks("ple", ple_chunks())
        print(f"  [ple] total {ple_total_rows:,} x {ple_dim} Q4_0 = {ple_bytes / (1 << 30):.2f} GiB", flush=True)

        # 5. Lazy Vision Tower (`vision/mmproj`)
        print("[pack] 5/6 Packing lazy vision tower (`vision/mmproj`)...", flush=True)
        vis_keys = [k for k in idx.order if k.startswith("model.visual.")]
        vis_off = writer._start("vision/mmproj")
        h_vis = hashlib.sha256()
        vpos = 0
        for vk in vis_keys:
            pad = (-vpos) % TENSOR_ALIGN
            if pad:
                z = b"\0" * pad
                h_vis.update(z)
                writer.f.write(z)
                vpos += pad
            _, _, dt, shape, _ = idx.t[vk]
            raw = idx.read_raw(vk).tobytes()
            tensors_meta[vk] = {
                "section": "vision/mmproj",
                "offset": vpos,
                "bytes": len(raw),
                "type_id": TYPE_ID[dt],
                "type": dt,
                "shape": list(reversed(shape)),
            }
            h_vis.update(raw)
            writer.f.write(raw)
            vpos += len(raw)
        writer.entries.append(("vision/mmproj", vis_off, vpos, h_vis.digest()))
        print(f"  [vision/mmproj] {len(vis_keys)} tensors, {vpos / (1 << 20):.1f} MiB", flush=True)

        # 6. Tokenizer + Metadata
        print("[pack] 6/6 Writing tokenizer assets and meta JSON...", flush=True)
        fallback_mf = (
            ModelFile(str(tokenizer_basalt))
            if tokenizer_basalt is not None and tokenizer_basalt.is_file()
            else None
        )
        tok_files = [
            ("tokenizer/tiktoken.model", [model_dir / "tiktoken.model"]),
            ("tokenizer/tokenizer_config.json", [model_dir / "tokenizer_config.json"]),
            ("tokenizer/tokenizer.json", [model_dir / "tokenizer-compat" / "tokenizer.json", model_dir / "tokenizer.json"]),
            ("tokenizer/vocab.json", [model_dir / "tokenizer-compat" / "vocab.json", model_dir / "vocab.json"]),
            ("tokenizer/merges.txt", [model_dir / "tokenizer-compat" / "merges.txt", model_dir / "merges.txt"]),
            ("tokenizer/chat_template.jinja", [model_dir / "tokenizer-compat" / "chat_template.jinja", model_dir / "chat_template.jinja"]),
        ]
        for sec_name, candidates in tok_files:
            found = next((p for p in candidates if p.is_file()), None)
            if found is not None:
                writer.add_bytes(sec_name, found.read_bytes())
            elif fallback_mf is not None and sec_name in fallback_mf.sections:
                print(f"  [tokenizer] borrowing {sec_name} from {tokenizer_basalt.name}", flush=True)
                writer.add_bytes(sec_name, fallback_mf.read(sec_name))
            else:
                raise FileNotFoundError(f"Missing tokenizer asset {sec_name} (tried {candidates})")

        eff_name = pack_name or ("Qwen4-35B-A3B-Looped-Gen4-NVFP4-q8coda" if gen4_pt else "Qwen4-35B-A3B-Base-NVFP4-q8coda")
        layer_is_full = [lt in ("full_attention", "indexed_attention") for lt in tc["layer_types"]]
        assert sum(layer_is_full) == 10, f"expected 10 QSA full_attention/indexed_attention layers, got {sum(layer_is_full)}"
        partial_rotary = float(
            tc.get("partial_rotary_factor", tc.get("rope_parameters", {}).get("partial_rotary_factor", 0.25))
        )
        gguf_kv = {
            "general.architecture": "qwen4_moe",
            "general.name": pack_name or ("Qwen4-35B-A3B-Looped-Gen4" if gen4_pt else "Qwen4-35B-A3B"),
            "qwen4_moe.block_count": n_layers,
            "qwen4_moe.embedding_length": int(tc["hidden_size"]),
            "qwen4_moe.vocab_size": int(tc["vocab_size"]),
            "qwen4_moe.context_length": int(tc["max_position_embeddings"]),
            "qwen4_moe.hc_count": int(tc["hc_count"]),
            "qwen4_moe.hc_lowrank": int(tc["hc_lowrank"]),
            "qwen4_moe.attention.head_count": int(tc["num_attention_heads"]),
            "qwen4_moe.attention.head_count_kv": int(tc["num_key_value_heads"]),
            "qwen4_moe.attention.key_length": int(tc["head_dim"]),
            "qwen4_moe.attention.layer_norm_rms_epsilon": float(tc["rms_norm_eps"]),
            "qwen4_moe.attention.full_pattern": layer_is_full,
            "qwen4_moe.rope.dimension_count": int(round(int(tc["head_dim"]) * partial_rotary)),
            "qwen4_moe.rope.freq_base": float(tc["rope_parameters"]["rope_theta"]),
            "qwen4_moe.indexer.head_count": int(tc["indexer_n_heads"]),
            "qwen4_moe.indexer.head_count_kv": int(tc["indexer_kv_heads"]),
            "qwen4_moe.indexer.head_dim": int(tc["indexer_head_dim"]),
            "qwen4_moe.indexer.compress_ratio": int(tc["indexer_compress_ratio"]),
            "qwen4_moe.indexer.budget": int(tc["indexer_budget"]),
            "qwen4_moe.ssm.key_head_count": GDN_K_HEADS,
            "qwen4_moe.ssm.value_head_count": GDN_V_HEADS,
            "qwen4_moe.ssm.head_dim": GDN_HEAD_DIM,
            "qwen4_moe.ssm.conv_kernel": int(tc["linear_conv_kernel_dim"]),
            "qwen4_moe.expert_count": int(tc["num_experts"]),
            "qwen4_moe.expert_used_count": int(tc["num_experts_per_tok"]),
            "qwen4_moe.expert_feed_forward_length": int(tc["moe_intermediate_size"]),
            "qwen4_moe.shared_expert_feed_forward_length": int(tc["shared_expert_intermediate_size"]),
            "qwen4_moe.ple.layer_idx": 1,
            "qwen4_moe.ple.ngram_size": int(tc["ngram_size"]),
            "qwen4_moe.ple.heads_per_ngram": int(tc["heads_per_ngram"]),
            "qwen4_moe.ple.embed_dim": int(tc["ple_embed_dim"]),
            "qwen4_moe.ple.conv_kernel": int(tc["ple_conv_kernel_size"]),
            "qwen4_moe.ple.conv_dilation": 3,
            "qwen4_moe.ple.total_rows": ple_total_rows,
            "qwen4_moe.ple.row_bytes": 72,
            "qwen4_moe.ple.dtype": "Q4_0",
            "qwen4_moe.bos_token_id": int(tc.get("bos_token_id", 248044)),
            "qwen4_moe.eos_token_id": int(tc.get("eos_token_id", 248044)),
            "qwen4_moe.image_token_id": int(idx.config.get("image_token_id", 248056)),
            "qwen4_moe.loop.start": 16,
            "qwen4_moe.loop.end": 24,
            "qwen4_moe.loop.count": 2 if gen4_pt is not None else 1,
            "qwen4_moe.loop.alpha": 0.35 if gen4_pt is not None else 0.0,
            "qwen4_moe.loop.blend": "exit",
        }
        meta = {
            "arch": "qwen4_moe",
            "name": eff_name,
            "format_version": 2,
            "recipe": recipe,
            "gguf_kv": gguf_kv,
            "ple_layout": {
                "section": "ple",
                "rows": ple_total_rows,
                "dim": ple_dim,
                "dtype": "Q4_0",
                "type_id": TYPE_ID["Q4_0"],
                "row_bytes": 72,
                "bytes": ple_bytes,
            },
            "gen4_overlay": {
                "enabled": gen4_pt is not None,
                "source": str(gen4_pt) if gen4_pt else None,
                "sha256": gen4_sha,
                "n_tensors": len(overlay),
                "schedule": {
                    "start": 16,
                    "end": 24,
                    "passes": 2 if gen4_pt is not None else 1,
                    "alpha": 0.35 if gen4_pt is not None else 0.0,
                    "blend": "exit",
                },
            },
            "tensors": tensors_meta,
        }
        writer.add_bytes("meta", json.dumps(meta, indent=2).encode("utf-8"))
        writer.close()
        os.replace(partial, out_path)
        size_gib = out_path.stat().st_size / (1 << 30)
        print(f"[DONE] Wrote {out_path} ({size_gib:.2f} GiB) in {time.time() - t_start:.1f}s", flush=True)
    finally:
        q.close()
        if partial.exists():
            partial.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/jeffrey-watts/models/Qwen4-35B-A3B")
    ap.add_argument("--gen4-pt", default="/home/jeffrey-watts/models/Qwen4-35B-A3B-Looped-GGUF/best_controls_gen4.pt")
    ap.add_argument("--no-gen4", action="store_true")
    ap.add_argument("--out", default="/home/jeffrey-watts/models/Qwen4-35B-A3B-Looped-Gen4-NVFP4-q8coda.basalt")
    ap.add_argument("--name", default=None)
    ap.add_argument("--tokenizer-basalt", default="/home/jeffrey-watts/models/Qwen4-35B-A3B-Looped-Gen4-NVFP4-q8coda.basalt")
    ap.add_argument("--so", default="/home/jeffrey-watts/barbatos/tools/libqwen4_quant.so")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--recipe", choices=["production", "stick-iq3"], default="production")
    args = ap.parse_args()

    if args.self_test:
        q = CudaQuantizer(pathlib.Path(args.so))
        try:
            run_self_test(q)
        finally:
            q.close()
        return

    build_pack(
        model_dir=pathlib.Path(args.model_dir),
        out_path=pathlib.Path(args.out),
        gen4_pt=None if args.no_gen4 else pathlib.Path(args.gen4_pt),
        so_path=pathlib.Path(args.so),
        tokenizer_basalt=pathlib.Path(args.tokenizer_basalt) if args.tokenizer_basalt else None,
        pack_name=args.name,
        recipe=args.recipe,
    )


if __name__ == "__main__":
    main()
